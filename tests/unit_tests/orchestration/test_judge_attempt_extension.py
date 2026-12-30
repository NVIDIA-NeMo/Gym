# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""`gym eval resubmit --recover --extend-judge-attempts N --extend-judge-reason TEXT`: more judge attempts for the saved
answers whose judge failures used every attempt. No model attempt starts, and no recorded grade changes."""

import json
from unittest import mock

import pytest

from nemo_gym.cli import eval as eval_cli
from nemo_gym.cli import main as cli_main
from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.recovery.decision import RecoveryAction
from nemo_gym.eval.recovery.evidence import select_managed_evidence
from nemo_gym.eval.recovery.planner import decide_from_collected
from nemo_gym.eval.rollout_reverification import bind_judge_failures, due_judge_failures, rejudge_predecessor_id
from nemo_gym.orchestration.submit import inspect_recovery, recover
from nemo_gym.rollouts.rollout_collection import RolloutAggregationHelper
from nemo_gym.rollouts.rollout_records import logical_rollout_id
from nemo_gym.rollouts.rollout_recovery import RunManifest
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.helpers.recovery_store_runs import collect_isolated, provider_failures_jsonl, save_store_run
from tests.unit_tests.eval.recovery.test_eval_recovery_gate import judge_failed, scored
from tests.unit_tests.eval.test_reverify_saved_results import verifier as verifier  # noqa: F401 - fixture
from tests.unit_tests.orchestration.test_eval_resubmit import _handle
from tests.unit_tests.orchestration.test_eval_resubmit import (
    _local_index as _local_index,  # noqa: F401 - autouse fixture
)
from tests.unit_tests.orchestration.test_slurm_judge_only_job import (
    _model_served_run,
    _queued_reverify_config,
    _queued_script,
)
from tests.unit_tests.orchestration.test_slurm_judge_only_job import (
    judge_slurm_bin as judge_slurm_bin,  # noqa: F401 - fixture
)


JOURNAL = "rollouts_judge_extension_journal.jsonl"
FLAGS = "--extend-judge-attempts N --extend-judge-reason TEXT"


def _spend_judge_attempts(output, times=2):
    """Judge the run's selected judge failure ``times`` more times; each re-judgment fails again."""
    for n in range(times):
        (failure,) = bind_judge_failures(output)["failures"].values()
        with RolloutStore.open_for_rejudgment(output) as store:
            pending = store.admit_rejudgment(failure)
            again = {k: v for k, v in failure.items() if not k.startswith("_ng_rejudge")} | {
                "_ng_failure_id": f"judge-again-{n}",
                "_ng_rejudged_failure_id": rejudge_predecessor_id(failure),
                "_ng_rejudge_operation_id": pending.operation_id,
                "_ng_rejudge_admitted_at": pending.admitted_at,
            }
            store.record_rejudgment(failure, again)
            store.close_rejudgment(logical_rollout_id(failure), pending.operation_id)


def _spent_run(tmp_path, last=None, **options):
    """Five graded rollouts (``last`` replaces the fifth) and one judge failure that used its three attempts."""
    failed = judge_failed(0) | {"_ng_failure_id": "judge-0"}
    graded = [scored(i, i / 10) for i in range(1, 5)]
    job_dir = _model_served_run(tmp_path, outcomes=[failed, *graded, last or scored(5, 0.5)], **options)
    _spend_judge_attempts(job_dir / "artifacts" / "rollouts.jsonl")
    return job_dir


def _inputs(job_dir):
    """What a later start of ``_model_served_run``'s run prepares."""
    rows = [json.loads(line) for line in (job_dir / "source.jsonl").read_text().splitlines()]

    def prepare():
        inputs = json.loads(json.dumps(rows))
        manifest = RunManifest.create(job_dir / "source.jsonl", inputs, {}, {"agent": {"responses_api_agents": {}}})
        return inputs, manifest.model_copy(update={"max_rollout_attempts": 3})

    return prepare


def _extend(job_dir, n=1, reason="the grader is fixed", **options):
    return recover(
        *_handle(job_dir), judge_partition="cpu", extend_judge_attempts=n, extend_judge_reason=reason, **options
    )


def _journal(job_dir):
    path = job_dir / "artifacts" / JOURNAL
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _snapshot(job_dir):
    return {p.name: p.read_bytes() for p in (job_dir / "artifacts").iterdir() if p.is_file()}


def _decide(job, **options):
    selected = select_managed_evidence(collect_isolated(job), job)
    assert selected.managed_reader_error is None
    return decide_from_collected(selected, max_infra_retries=3, max_walltime_s=None, live_job=False, **options)


def test_without_the_option_a_spent_judge_failure_stays_and_the_stop_names_the_way_on(tmp_path, judge_slurm_bin):
    job_dir = _spent_run(tmp_path)
    before = _snapshot(job_dir)

    out = recover(*_handle(job_dir), judge_partition="cpu")

    assert not out.ok and out.dispatched is None and out.decision.action == RecoveryAction.STOP
    assert out.decision.counts == {"scored": 5, "exhausted": 1}
    assert "--extend-judge-attempts N" in out.decision.reason
    assert FLAGS in out.operator_verdict["action"] and "--extend-attempts N" not in out.operator_verdict["action"]
    assert not (judge_slurm_bin / "sbatch_count").exists()
    assert due_judge_failures(job_dir / "artifacts" / "rollouts.jsonl") == []
    assert _snapshot(job_dir) == before


def test_the_extension_grades_the_spent_answer_and_leaves_every_other_row_as_it_was(
    tmp_path,
    judge_slurm_bin,
    monkeypatch,
    verifier,  # noqa: F811
):
    job_dir = _spent_run(tmp_path)
    output = job_dir / "artifacts" / "rollouts.jsonl"
    graded = output.read_bytes()

    out = _extend(job_dir, reason="  the grader is fixed  ")

    assert out.ok and out.dispatched == "reverify" and out.job_id == "4242"
    assert "judge attempt cap 4: 3 configured + 0 recorded extension + 1 requested now" in out.decision.reason
    [entry] = _journal(job_dir)
    assert entry["by"] == 1 and entry["reason"] == "the grader is fixed" and entry["user"] and entry["at"]
    assert len(due_judge_failures(output)) == 1
    assert RolloutStore.read(output, import_legacy=False).pending() == []  # no rollout runs the policy again

    async def run_from_config(self, config):
        pass

    monkeypatch.setattr(RolloutAggregationHelper, "run_from_config", run_from_config)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    config = _queued_reverify_config(_queued_script(job_dir))
    eval_cli._reverify_with_receipt({"config_paths": ["fixture.yaml"], "health_check_workers": 1}, config)

    assert verifier["posted"] == [("rs", "/verify")]
    saved = output.read_bytes()
    assert saved.startswith(graded) and len(saved.splitlines()) == 6
    settled = json.loads(saved.splitlines()[-1])
    assert (settled["_ng_task_index"], settled["reward"], settled["_ng_attempt_index"]) == (0, 1.0, 0)
    (judge_slurm_bin / "judge_accounting").write_text("4242|COMPLETED|30|0:0\n")
    assert inspect_recovery(*_handle(job_dir)).decision.complete


def test_a_failed_extra_attempt_is_spent_and_a_later_extension_adds_to_the_first(tmp_path, judge_slurm_bin):
    job_dir = _spent_run(tmp_path)
    output = job_dir / "artifacts" / "rollouts.jsonl"
    assert _extend(job_dir).dispatched == "reverify"
    _spend_judge_attempts(output, times=1)
    (judge_slurm_bin / "judge_accounting").write_text("4242|FAILED|30|1:0\n")
    assert due_judge_failures(output) == []

    again = _extend(job_dir, n=2, reason="fixed again")

    assert again.dispatched == "reverify", again.decision.reason
    assert "judge attempt cap 6: 3 configured + 1 recorded extension + 2 requested now" in again.decision.reason
    assert [(entry["by"], entry["reason"]) for entry in _journal(job_dir)] == [
        (1, "the grader is fixed"),
        (2, "fixed again"),
    ]


@pytest.mark.parametrize("earlier", [None, b'{"at": "x", "by": 1, "reason": "earlier", "user": "u"}\n'])
def test_an_extension_whose_job_is_not_queued_is_taken_back(tmp_path, judge_slurm_bin, earlier):
    job_dir = _spent_run(tmp_path)
    journal = job_dir / "artifacts" / JOURNAL
    if earlier:
        journal.write_bytes(earlier)
        _spend_judge_attempts(job_dir / "artifacts" / "rollouts.jsonl", times=1)
    before = _snapshot(job_dir)
    seen = judge_slurm_bin / "journal_at_sbatch"
    (judge_slurm_bin / "sbatch").write_text(
        f"#!/bin/bash\ncp '{journal}' '{seen}'\necho 'sbatch: error: Invalid qos specification' >&2\nexit 1\n"
    )

    out = _extend(job_dir)

    assert not out.ok and out.dispatched is None
    assert len(seen.read_text().splitlines()) == (2 if earlier else 1)  # it was in place when the job was submitted
    assert _snapshot(job_dir) == before


def test_a_cpu_only_run_takes_the_extension(tmp_path, judge_slurm_bin):
    job_dir = _spent_run(tmp_path, cpu_only=True)

    out = recover(*_handle(job_dir), extend_judge_attempts=1, extend_judge_reason="the grader is fixed")

    assert out.ok and out.dispatched == "reverify", out.decision.reason
    assert [entry["by"] for entry in _journal(job_dir)] == [1]
    assert len(due_judge_failures(job_dir / "artifacts" / "rollouts.jsonl")) == 1
    assert (job_dir / ".gym_job_chain").read_text() == "100\n4242\n"


def test_a_cpu_only_run_grades_the_opened_answer_beside_one_that_stays_spent(
    tmp_path,
    judge_slurm_bin,
    monkeypatch,
    verifier,  # noqa: F811
):
    failures = [json.loads(line) for line in provider_failures_jsonl(5, 4, 5).splitlines()]
    job_dir = _spent_run(tmp_path, last=failures[0], cpu_only=True)
    output = job_dir / "artifacts" / "rollouts.jsonl"
    # Two more policy attempts were allowed earlier, and the judge failed on the last of task 5's five attempts.
    (output.parent / "rollouts_attempt_extension").write_text("2\n")
    with RolloutStore.start_or_resume(output, _inputs(job_dir), resume=True) as store:
        for outcome in [*failures[1:], judge_failed(5) | {"_ng_failure_id": "judge-5"}]:
            (row,) = store.pending()
            store.record_dispatch(row)
            store.record_outcome(row | {k: v for k, v in outcome.items() if not k.startswith(("_ng_task", "_ng_att"))})

    out = recover(*_handle(job_dir), extend_judge_attempts=1, extend_judge_reason="the grader is fixed")

    assert out.ok and out.dispatched == "reverify", out.decision.reason
    assert out.decision.counts == {"scored": 4, "judge_recoverable": 1, "exhausted": 1}

    async def run_from_config(self, config):
        pass

    monkeypatch.setattr(RolloutAggregationHelper, "run_from_config", run_from_config)
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    config = _queued_reverify_config(_queued_script(job_dir))
    eval_cli._reverify_with_receipt({"config_paths": ["fixture.yaml"], "health_check_workers": 1}, config)

    assert verifier["posted"] == [("rs", "/verify")]
    settled = [json.loads(line) for line in output.read_text().splitlines()]
    assert sorted(row["_ng_task_index"] for row in settled) == [0, 1, 2, 3, 4]


def test_a_fresh_run_at_the_same_path_does_not_inherit_the_extension(tmp_path, judge_slurm_bin):
    job_dir = _spent_run(tmp_path)
    output = job_dir / "artifacts" / "rollouts.jsonl"
    assert _extend(job_dir, n=10).dispatched == "reverify"
    with RolloutStore.start_or_resume(output, _inputs(job_dir), resume=True) as resumed:
        assert resumed.judge_attempt_cap == 13

    with RolloutStore.start_or_resume(output, _inputs(job_dir), resume=False) as fresh:
        assert fresh.started_fresh and fresh.judge_attempt_cap == 3
        row = fresh.pending()[0]
        fresh.record_dispatch(row)
        failed = judge_failed(0) | {"_ng_failure_id": "judge-0"}
        fresh.record_outcome(row | {k: v for k, v in failed.items() if not k.startswith("_ng_task")})
    _spend_judge_attempts(output)

    assert _journal(job_dir) == []
    assert RolloutStore.read(output, import_legacy=False).judge_attempt_cap == 3
    assert due_judge_failures(output) == []


def test_a_cpu_only_run_whose_job_is_refused_keeps_no_extension(tmp_path, judge_slurm_bin):
    job_dir = _spent_run(tmp_path, cpu_only=True)
    (judge_slurm_bin / "sbatch").write_text("#!/bin/bash\necho 'sbatch: error: Invalid qos' >&2\nexit 1\n")

    with pytest.raises(RuntimeError, match="judge allocation not admitted"):
        recover(*_handle(job_dir), extend_judge_attempts=1, extend_judge_reason="the grader is fixed")

    assert _journal(job_dir) == [] and due_judge_failures(job_dir / "artifacts" / "rollouts.jsonl") == []


def test_inspect_reports_the_plan_and_writes_nothing(tmp_path, judge_slurm_bin):
    job_dir = _spent_run(tmp_path)
    before = _snapshot(job_dir)

    out = inspect_recovery(*_handle(job_dir), extend_judge_attempts=1, extend_judge_reason="look first")

    assert out.decision.action == RecoveryAction.REVERIFY and out.dispatched is None
    assert _snapshot(job_dir) == before and not (judge_slurm_bin / "sbatch_count").exists()


def test_an_earlier_attempt_extension_does_not_reach_the_judge_cap(tmp_path, judge_slurm_bin):
    job_dir = _spent_run(tmp_path)
    output = job_dir / "artifacts" / "rollouts.jsonl"
    (output.parent / "rollouts_attempt_extension").write_text("2\n")

    assert due_judge_failures(output) == []
    assert recover(*_handle(job_dir), judge_partition="cpu").decision.counts == {"scored": 5, "exhausted": 1}
    assert _extend(job_dir).dispatched == "reverify"
    assert RolloutStore.read(output, import_legacy=False).judge_attempt_cap == 4


def test_an_exhausted_infrastructure_failure_never_runs_on_judge_attempts(tmp_path):
    save_store_run(tmp_path, "exhausted", n=2)

    refused = _decide(tmp_path, extend_judge_attempts=1)

    assert (refused.action, refused.counts) == (RecoveryAction.STOP, {"exhausted": 1, "scored": 1})
    assert "--extend-judge-attempts 1 is refused: no saved answer has used every judge attempt" in refused.reason
    # Recorded for another rollout's answer, the extension still leaves the Store nothing to run.
    output = tmp_path / "artifacts" / "rollouts.jsonl"
    (output.parent / JOURNAL).write_text('{"by": 5}\n')
    assert RolloutStore.read(output, import_legacy=False).pending() == []
    assert _decide(tmp_path).counts == {"exhausted": 1, "scored": 1}


def test_a_run_with_policy_work_left_is_recovered_first(tmp_path, judge_slurm_bin):
    job_dir = _spent_run(tmp_path, last=json.loads(provider_failures_jsonl(5, 1, 3)))
    assert _decide(job_dir).action == RecoveryAction.RESUBMIT
    before = _snapshot(job_dir)

    out = _extend(job_dir)

    assert not out.ok and out.dispatched is None and out.decision.action == RecoveryAction.STOP
    assert "the run still has policy work" in out.decision.reason and "recover it first" in out.decision.reason
    assert _snapshot(job_dir) == before and not (judge_slurm_bin / "sbatch_count").exists()


def test_a_run_whose_store_reader_predates_the_option_needs_a_repin(tmp_path, judge_slurm_bin):
    job_dir = _spent_run(tmp_path)
    selected = select_managed_evidence(collect_isolated(job_dir), job_dir)
    old = selected.model_copy(
        update={
            "judge_extension_applied": None,
            "managed_selection": [
                fact.model_copy(update={"max_judge_attempts": None}) for fact in selected.managed_selection
            ],
        }
    )

    decision = decide_from_collected(
        old, max_infra_retries=3, max_walltime_s=None, live_job=False, extend_judge_attempts=1
    )

    assert decision.action == RecoveryAction.STOP and "predates judge attempt extensions" in decision.reason
    assert "--repin COMMIT --repin-reason TEXT" in decision.reason


@pytest.mark.parametrize("line", ["not json", "{}", '{"by": 0}', '{"by": true}', '{"by": "1"}', "[]"])
def test_an_unreadable_journal_stops_the_run_instead_of_guessing_its_cap(tmp_path, line):
    output = save_store_run(tmp_path, "judge")
    (output.parent / JOURNAL).write_text(line + "\n")
    with pytest.raises(ConfigError, match="Cannot read the recorded judge attempt extension"):
        RolloutStore.read(output, import_legacy=False)


@pytest.mark.parametrize(
    "options,message",
    [
        ({"extend_judge_attempts": 1}, "needs a nonempty --extend-judge-reason"),
        ({"extend_judge_attempts": 1, "extend_judge_reason": "  "}, "needs a nonempty --extend-judge-reason"),
        ({"extend_judge_reason": "why"}, "goes with --extend-judge-attempts"),
        ({"extend_judge_attempts": 101, "extend_judge_reason": "why"}, "a whole number from 1 to 100"),
        ({"extend_judge_attempts": -1, "extend_judge_reason": "why"}, "a whole number from 1 to 100"),
    ],
)
def test_an_incomplete_request_is_refused_and_writes_nothing(tmp_path, judge_slurm_bin, options, message):
    job_dir = _spent_run(tmp_path)
    before = _snapshot(job_dir)
    with pytest.raises(ValueError, match=message):
        recover(*_handle(job_dir), judge_partition="cpu", **options)
    assert _snapshot(job_dir) == before


@pytest.mark.parametrize(
    "args,message",
    [
        (["--extend-judge-attempts", "1", "--extend-judge-reason", "why"], "need --recover"),
        (["--recover", "--extend-judge-attempts", "1"], "needs a nonempty --extend-judge-reason"),
        (["--recover", "--extend-judge-reason", "why"], "goes with --extend-judge-attempts"),
        (["--recover", "--extend-judge-attempts", "0", "--extend-judge-reason", "why"], "from 1 to 100"),
    ],
)
def test_the_command_refuses_an_incomplete_request(monkeypatch, capsys, args, message):
    monkeypatch.setattr("sys.argv", ["gym", "eval", "resubmit", "gym-job-x", "bench", *args])
    with mock.patch("nemo_gym.orchestration.submit.recover") as called, pytest.raises(SystemExit):
        cli_main.main()
    assert message in capsys.readouterr().err and not called.called
