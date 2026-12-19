# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The in-place re-judgment of a run's saved judge failures at the end of its collection."""

import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import orjson
import pytest

from nemo_gym import rollout_reverification
from nemo_gym.config.config_types import ConfigError
from nemo_gym.core.evaluation_exclusion import accepted_evaluation_exclusion
from nemo_gym.eval.rollout_reverification import (
    OutputPaths,
    RolloutReverificationConfig,
    _prepare_payloads,
    _ungraded_reverification,
    bind_judge_failures,
    due_judge_failures,
    rejudge_saved_judge_failures,
    settle_rejudgments,
)
from nemo_gym.rollouts.rollout_records import (
    is_rejudgment_failure_of,
    is_rejudgment_of,
    logical_rollout_id,
    materialized_path_for,
)
from nemo_gym.rollouts.rollout_recovery import RunManifest, manifest_path_for
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.unit_tests.artifacts.test_rollout_rows import DATA_URL, REFERENCE, request_with
from tests.unit_tests.rollouts.test_rollout_store import snapshot


ANSWER = {"object": "response", "id": "resp_saved", "status": "completed", "output": []}


def _run(
    tmp_path: Path,
    *,
    judge_failures: int,
    rollouts: int = 3,
    evidence: dict | None = None,
    failure_fields: dict | Callable[[int], dict] | None = None,
) -> tuple[Path, list[dict]]:
    """A managed run of ``rollouts`` rollouts: the first ``judge_failures`` failed to judge, the others scored 1.0."""
    rows = [{"_ng_task_index": i, "_ng_rollout_index": 0, "agent_ref": {"name": "agent"}} for i in range(rollouts)]
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
    prepare = Mock(
        side_effect=lambda: (rows, RunManifest.create(source, rows, {}, {"agent": {"responses_api_agents": {}}}))
    )
    output = tmp_path / "rollouts.jsonl"
    failures = []
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        for index, row in enumerate(store.pending()):
            store.record_dispatch(row)
            if index < judge_failures:
                failure = (
                    row
                    | {
                        "_ng_failure_class": "judge_failed",
                        "_ng_failure_id": f"judge-{index}",
                        "failure_kind": "judge_failed",
                        "mask_sample": True,
                        "reward": 0.0,
                        "response": ANSWER,
                    }
                    | (evidence or {})
                    | (failure_fields(index) if callable(failure_fields) else failure_fields or {})
                )
                store.record_outcome(failure)
                failures.append(failure)
            else:
                store.record_outcome(row | {"reward": 1.0, "response": ANSWER})
    return output, failures


def _settle(output: Path, failure: dict, reward: float) -> None:
    """What the reverify helper does for one judged failure: admit, then settle the scored result."""
    with RolloutStore.open_for_rejudgment(output) as store:
        pending = store.admit_rejudgment(failure)
        result = {k: v for k, v in failure.items() if not k.startswith("_ng_failure")} | {
            "failure_kind": None,
            "mask_sample": False,
            "reward": reward,
            "_ng_rejudged_failure_id": failure["_ng_failure_id"],
            "_ng_rejudge_operation_id": pending.operation_id,
            "_ng_rejudge_admitted_at": pending.admitted_at,
        }
        assert store.record_rejudgment(failure, result)
        store.close_rejudgment(logical_rollout_id(failure), pending.operation_id)


def test_a_settled_row_keeps_the_evidence_of_the_judge_failure_it_settles(tmp_path):
    evidence = {
        "ng_perf": {"model_calls": 3, "total_tokens": 1200},
        "_ng_elapsed_s": 12.5,
        "ng_model_call_capture": {"calls": [{"model_call_id": "policy-0"}]},
        "document_delivery": {"pages": 4},
    }
    output, [failure] = _run(tmp_path, judge_failures=1, evidence=evidence)
    with RolloutStore.open_for_rejudgment(output) as store:
        pending = store.admit_rejudgment(failure)
        # What /verify returns: the grade and its own fields, none of the row's evidence.
        result = {
            "_ng_task_index": failure["_ng_task_index"],
            "_ng_rollout_index": failure["_ng_rollout_index"],
            "agent_ref": failure["agent_ref"],
            "_ng_run_id": failure["_ng_run_id"],
            "_ng_attempt_index": failure["_ng_attempt_index"],
            "response": ANSWER,
            "reward": 0.5,
            "mask_sample": False,
            "_ng_rejudged_failure_id": failure["_ng_failure_id"],
            "_ng_rejudge_operation_id": pending.operation_id,
            "_ng_rejudge_admitted_at": pending.admitted_at,
        }
        assert store.record_rejudgment(failure, result)
        store.close_rejudgment(logical_rollout_id(failure), pending.operation_id)
    settled = next(row for row in RolloutStore.read(output).selected("success") if row["reward"] == 0.5)
    assert {key: settled[key] for key in evidence} == evidence
    assert settled["mask_sample"] is False and "failure_kind" not in settled
    assert not any(key.startswith("_ng_failure") for key in settled)
    assert settled["_ng_rejudged_failure_observations"]["ng_perf"] == evidence["ng_perf"]


# A verdict that did not parse is saved under its own kind; the producer's routing class stays in the legacy field.
JUDGE_CLASSES = [
    {"_ng_failure_class": "judge_failed"},
    {"_ng_failure_class": "judge_unparseable", "_ng_failure_legacy_class": "judge_failed"},
]


@pytest.mark.parametrize("classes", JUDGE_CLASSES)
def test_every_due_judge_failure_is_bound_and_settled(tmp_path, classes):
    output, [failure] = _run(tmp_path, judge_failures=1, evidence=classes)
    identity = logical_rollout_id(failure)
    assert due_judge_failures(output) == [identity]
    assert list(bind_judge_failures(output)["failures"]) == [identity]

    _settle(output, failure, 0.5)

    assert due_judge_failures(output) == []
    assert sorted(row["reward"] for row in RolloutStore.read(output).selected("success")) == [0.5, 1.0, 1.0]


@pytest.mark.parametrize("classes", JUDGE_CLASSES)
def test_a_rejudgment_that_fails_again_spends_a_failure_attempt(tmp_path, classes):
    output, [failure] = _run(tmp_path, judge_failures=1, evidence=classes)
    identity = logical_rollout_id(failure)
    spent = RolloutStore.read(output)._state.failure_count(identity)
    with RolloutStore.open_for_rejudgment(output) as store:
        pending = store.admit_rejudgment(failure)
        again = failure | {
            "_ng_failure_id": "judge-0-again",
            "_ng_rejudged_failure_id": failure["_ng_failure_id"],
            "_ng_rejudge_operation_id": pending.operation_id,
            "_ng_rejudge_admitted_at": pending.admitted_at,
        }
        assert store.record_rejudgment(failure, again)
        store.close_rejudgment(identity, pending.operation_id)

    assert RolloutStore.read(output)._state.failure_count(identity) == spent + 1


def test_a_rejudgment_that_fails_again_is_saved_once_without_inline_media(tmp_path):
    media = {"ng_agent_observations": {"records": [{"conversation": [{"content": [{"image_url": DATA_URL}]}]}]}}
    output, _ = _run(tmp_path, judge_failures=1, evidence=media)
    # The judge failure as the run saved it, which is what a re-judging pass binds.
    [failure] = RolloutStore.read(output).failures()
    assert failure["ng_agent_observations"]["records"][0]["conversation"][0]["content"][0]["image_url"] == REFERENCE
    identity = logical_rollout_id(failure)
    with RolloutStore.open_for_rejudgment(output) as store:
        pending = store.admit_rejudgment(failure)
        # The verifier's reply echoes the task's request, image included.
        again = failure | {
            "_ng_failure_id": "judge-0-again",
            "responses_create_params": request_with(DATA_URL),
            "_ng_rejudged_failure_id": failure["_ng_failure_id"],
            "_ng_rejudge_operation_id": pending.operation_id,
            "_ng_rejudge_admitted_at": pending.admitted_at,
        }
        assert store.record_rejudgment(failure, again)
        # A pass that runs again after an interruption finds the settlement already saved.
        assert store.record_rejudgment(failure, again) is False
        store.close_rejudgment(identity, pending.operation_id)

    [settled] = RolloutStore.read(output).failures()
    assert settled["_ng_failure_id"] == "judge-0-again"
    assert settled["responses_create_params"] == request_with(REFERENCE)


def test_a_judge_failure_is_judged_again_with_its_full_input(tmp_path):
    # A judge that reads the task's image gets it from the materialized inputs, not from the shortened failure row.
    rows = [{"_ng_task_index": 0, "_ng_rollout_index": 0, "responses_create_params": request_with(DATA_URL)}]
    source = tmp_path / "source.jsonl"
    source.write_bytes(orjson.dumps(rows[0]) + b"\n")
    output = tmp_path / "rollouts.jsonl"
    with RolloutStore.start_or_resume(
        output, lambda: (rows, RunManifest.create(source, rows, {}, {})), resume=False
    ) as store:
        [row] = store.pending()
        store.record_dispatch(row)
        store.record_outcome(row | {"_ng_failure_class": "judge_failed", "_ng_failure_id": "j-0", "response": ANSWER})
    [failure] = RolloutStore.read(output).failures()
    assert failure["responses_create_params"] == request_with(REFERENCE)

    [payload] = _prepare_payloads(
        materialized_path_for(output),
        output,
        OutputPaths(output=tmp_path / "out.jsonl", failures=tmp_path / "out_failures.jsonl"),
        resume_from_cache=False,
        selected_rollouts=[failure],
    )

    assert payload["responses_create_params"] == request_with(DATA_URL)
    assert payload["response"] == ANSWER


@pytest.mark.parametrize("classes", JUDGE_CLASSES)
def test_a_spent_judge_failure_is_refused_whichever_class_names_it(tmp_path, monkeypatch, classes):
    """The budget check is the binding's other single-field comparison, which neither case above reaches."""
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
    output, _ = _run(tmp_path, judge_failures=1, evidence=classes)
    with pytest.raises(ConfigError, match="has spent its 1 saved failure attempts"):
        bind_judge_failures(output)
    assert bind_judge_failures(output, skip_spent=True)["failures"] == {}


async def test_a_run_with_nothing_due_runs_no_pass(tmp_path, monkeypatch):
    output, _ = _run(tmp_path, judge_failures=0)
    before = output.read_bytes()
    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 0
    assert output.read_bytes() == before and not (output.parent / "reverification").exists()


def test_due_judge_failures_are_the_selected_ones_with_failure_attempts_left(tmp_path, monkeypatch):
    output, failures = _run(tmp_path, judge_failures=2)
    assert due_judge_failures(output) == sorted(logical_rollout_id(f) for f in failures)

    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
    (tmp_path / "spent").mkdir()
    spent, _ = _run(tmp_path / "spent", judge_failures=1)
    assert due_judge_failures(spent) == []  # its one failure attempt is spent
    assert due_judge_failures(tmp_path / "missing.jsonl") == []


def test_a_spent_judge_failure_is_left_out_of_the_binding_only_when_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
    output, _ = _run(tmp_path, judge_failures=1)
    with pytest.raises(ConfigError, match="has spent its 1 saved failure attempts"):
        bind_judge_failures(output)
    assert bind_judge_failures(output, skip_spent=True)["failures"] == {}
    with pytest.raises(ValueError, match="only valid together with `settle_into_source`"):
        RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(materialized_path_for(output)),
            rollouts_jsonl_fpath=str(output),
            output_jsonl_fpath=str(tmp_path / "other.jsonl"),
            judge_failed_only=True,
            skip_spent_judge_failures=True,
        )


_UNPARSEABLE_JUDGE_FAILURE = {"_ng_failure_class": "judge_unparseable", "_ng_failure_legacy_class": "judge_failed"}


def test_the_binding_takes_the_judge_failures_the_ordinary_selection_takes(tmp_path):
    # A judge failure whose canonical class is judge_unparseable keeps judge_failed as its retained classification.
    output, failures = _run(tmp_path, judge_failures=4, rollouts=6, failure_fields=_UNPARSEABLE_JUDGE_FAILURE)
    expected = sorted(logical_rollout_id(failure) for failure in failures)
    assert due_judge_failures(output) == expected  # the ordinary selection takes all four
    assert sorted(bind_judge_failures(output)["failures"]) == expected  # and so does the binding


def test_a_spent_judge_failure_with_a_retained_classification_is_still_spent(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1")
    output, _ = _run(tmp_path, judge_failures=1, failure_fields=_UNPARSEABLE_JUDGE_FAILURE)
    assert due_judge_failures(output) == []
    with pytest.raises(ConfigError, match="has spent its 1 saved failure attempts"):
        bind_judge_failures(output)
    assert bind_judge_failures(output, skip_spent=True)["failures"] == {}


async def test_a_pass_settles_judge_failures_of_both_classes_in_one_batch(tmp_path, monkeypatch):
    output, failures = _run(
        tmp_path, judge_failures=2, failure_fields=lambda index: _UNPARSEABLE_JUDGE_FAILURE if index == 1 else {}
    )

    async def reply(task, json):
        return json | {"reward": 1.0}

    posted = _verifier(monkeypatch, reply)

    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 2

    assert sorted(posted) == [0, 1]
    scored, failed, pending = _state(output)  # reopened from disk: both grades were saved
    assert all(scored[logical_rollout_id(failure)] == 1.0 for failure in failures)
    assert pending == {}
    assert due_judge_failures(output) == []
    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 0
    assert sorted(posted) == [0, 1]  # a second pass makes no verifier call


async def test_a_repeat_judge_failure_with_a_retained_classification_is_saved_and_counted(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "2")
    output, (failure,) = _run(tmp_path, judge_failures=1, rollouts=1, failure_fields=_UNPARSEABLE_JUDGE_FAILURE)

    async def reply(task, json):
        # The judge fails again: the same saved answer, a fresh failure, the canonical class and the retained one.
        event = {"event_id": "judge-again", "boundary": "resources_server", "failure_kind": "judge_failed"}
        return json | {
            "_ng_failure_events": {"judge-again": event},
            "_ng_failure_id": "judge-again",
            "_ng_failure_class": "judge_unparseable",
            "_ng_failure_legacy_class": "judge_failed",
            "failure_kind": "judge_failed",
            "mask_sample": True,
            "reward": 0.0,
        }

    posted = _verifier(monkeypatch, reply)

    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 0
    assert posted == [0]
    store = RolloutStore.read(output, import_legacy=False)  # reopened from disk
    (saved,) = store.failures()
    assert saved["_ng_failure_id"] == "judge-again"  # the new failure persisted, it was not withdrawn
    assert saved["_ng_rejudged_failure_id"] == failure["_ng_failure_id"]
    assert len(store.failures()) == 1 and store.manifest.pending_rejudge == {}
    assert due_judge_failures(output) == []  # both attempts are spent
    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 0
    assert posted == [0]  # a second pass makes no verifier call


@pytest.mark.parametrize("fields", [{}, _UNPARSEABLE_JUDGE_FAILURE], ids=["judge_failed", "judge_unparseable"])
def test_a_judge_failure_of_either_class_binds_its_rejudgment_and_a_repeat_failure(tmp_path, fields):
    _, (first, *_) = _run(tmp_path, judge_failures=1, failure_fields=fields)
    run = {"_ng_run_id": "run-1", "_ng_attempt_index": 0}
    failure = first | run
    scored = {k: v for k, v in failure.items() if not k.startswith("_ng_failure")} | {
        "failure_kind": None,
        "mask_sample": False,
        "reward": 1.0,
        "_ng_rejudged_failure_id": failure["_ng_failure_id"],
    }
    again = failure | {"_ng_failure_id": "judge-again", "_ng_rejudged_failure_id": failure["_ng_failure_id"]}
    assert is_rejudgment_of(failure, scored)
    assert is_rejudgment_failure_of(failure, again)
    classless = {k: v for k, v in failure.items() if not k.startswith("_ng_failure")}
    assert not is_rejudgment_failure_of(classless, again)  # a classless saved result is not a judge failure


# A judge refusal that the benchmark's refusal policy excludes from the score: unmeasured, but decided.
EXCLUDED = {
    "reward": 0.0,
    "mask_sample": True,
    "evaluation_completed": False,
    "failure_kind": None,
    "judge_failure_cause": "judge_refused",
    "evaluation_exclusion": {"reason": "judge_refused", "policy": "swe_together.accept_judge_refusals"},
}


def test_an_accepted_exclusion_settles_a_judge_failure_and_a_contradictory_one_does_not(tmp_path):
    _, (first, *_) = _run(tmp_path, judge_failures=1)
    failure = first | {"_ng_run_id": "run-1", "_ng_attempt_index": 0}
    excluded = {k: v for k, v in failure.items() if not k.startswith("_ng_failure")} | EXCLUDED
    excluded["_ng_rejudged_failure_id"] = failure["_ng_failure_id"]
    assert is_rejudgment_of(failure, excluded) and not _ungraded_reverification(excluded)
    contradictory = excluded | {"judge_failure_cause": "judge_error"}
    assert not is_rejudgment_of(failure, contradictory) and _ungraded_reverification(contradictory)


# A saved answer with usage, as the response schema of the collecting run wrote it.
USAGE_ANSWER = ANSWER | {
    "usage": {"input_tokens": 3, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 2}
}


def _reparsed(answer: dict) -> dict:
    """``answer`` as a newer response schema parses it again: two fields the saved answer lacks, with no value."""
    details = answer["usage"]["input_tokens_details"] | {"cache_write_tokens": None}
    return answer | {"prompt_cache_options": None, "usage": answer["usage"] | {"input_tokens_details": details}}


def test_a_rejudgment_binds_its_saved_answer_when_the_schema_adds_or_drops_empty_fields(tmp_path):
    _, (first, *_) = _run(tmp_path, judge_failures=1, failure_fields={"response": USAGE_ANSWER | {"user": None}})
    failure = first | {"_ng_run_id": "run-1", "_ng_attempt_index": 0}
    scored = {k: v for k, v in failure.items() if not k.startswith("_ng_failure")} | {
        "failure_kind": None,
        "mask_sample": False,
        "reward": 1.0,
        "_ng_rejudged_failure_id": failure["_ng_failure_id"],
    }
    again = failure | {"_ng_failure_id": "judge-again", "_ng_rejudged_failure_id": failure["_ng_failure_id"]}
    saved = failure["response"]
    # Fields added with no value, and an empty field dropped, leave the saved answer as it was.
    for same in (_reparsed(saved), {k: v for k, v in saved.items() if k != "user"}):
        assert is_rejudgment_of(failure, scored | {"response": same})
        assert is_rejudgment_failure_of(failure, again | {"response": same})
    # A field added with a value, a changed value or a dropped value is another answer.
    for other in (
        _reparsed(saved) | {"prompt_cache_options": {"key": "k"}},
        saved | {"id": "resp_other"},
        {k: v for k, v in saved.items() if k != "usage"},
        saved | {"output": [{"type": "message"}]},
    ):
        assert not is_rejudgment_of(failure, scored | {"response": other})
        assert not is_rejudgment_failure_of(failure, again | {"response": other})


async def test_a_grade_returned_with_a_newer_response_schema_settles_the_judge_failure(tmp_path, monkeypatch):
    output, [failure] = _run(tmp_path, judge_failures=1, failure_fields={"response": USAGE_ANSWER})

    async def reply(task, json):
        # The resources server parses the saved answer with its own response schema and returns it with the grade.
        return json | {"response": _reparsed(json["response"]), "reward": 1.0}

    posted = _verifier(monkeypatch, reply)

    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 1

    assert posted == [failure["_ng_task_index"]]
    scored, failed, pending = _state(output)
    assert scored[logical_rollout_id(failure)] == 1.0 and failed == [] and pending == {}
    assert due_judge_failures(output) == []


async def test_a_run_without_due_judge_failures_judges_nothing(tmp_path, monkeypatch):
    output, _ = _run(tmp_path, judge_failures=0)

    async def must_not_run(self, config):
        raise AssertionError("no judge failure is due, so nothing is judged")

    monkeypatch.setattr(rollout_reverification.RolloutReverificationHelper, "run_from_config", must_not_run)
    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 0


async def test_the_pass_settles_saved_answers_in_place_once_and_counts_what_it_scored(tmp_path, monkeypatch):
    output, failures = _run(tmp_path, judge_failures=2)
    passes: list[RolloutReverificationConfig] = []

    async def judge_saved_answers(self, config):
        passes.append(config)
        _settle(output, failures[0], 1.0)  # the first judge answers; the second stays down

    monkeypatch.setattr(rollout_reverification.RolloutReverificationHelper, "run_from_config", judge_saved_answers)
    run_config = {
        "output_jsonl_fpath": str(output),
        "materialized_inputs_jsonl_fpath": "collection-only.jsonl",
        "resume_from_cache": True,
        "require_complete": True,
        "num_samples_in_parallel": 4,
    }
    assert await rejudge_saved_judge_failures(run_config, output) == 1

    (config,) = passes
    assert (config.judge_failed_only, config.settle_into_source, config.skip_spent_judge_failures) == (True,) * 3
    assert config.disable_aggregation and not config.resume_from_cache and config.num_samples_in_parallel == 4
    assert Path(config.rollouts_jsonl_fpath) == output
    assert Path(config.materialized_inputs_jsonl_fpath) == materialized_path_for(output)
    judged = Path(config.output_jsonl_fpath)
    assert judged.name == output.name and judged.parent.parent == output.parent / "reverification"
    assert judged.parent.name.startswith("auto-")

    store = RolloutStore.read(output, import_legacy=False)
    settled = {logical_rollout_id(r): r for r in store.selected("success")}[logical_rollout_id(failures[0])]
    assert settled["reward"] == 1.0 and settled["response"] == ANSWER  # the saved answer, not a new one
    assert settled["_ng_rejudged_failure_observations"]["_ng_failure_id"] == "judge-0"
    assert store.manifest.pending_rejudge == {}  # the admission is closed
    # The settled rollout is no longer due; the one whose judge stayed down is, while it has attempts left.
    assert due_judge_failures(output) == [logical_rollout_id(failures[1])]


async def test_a_collection_limit_does_not_cap_the_rows_a_re_judge_pass_re_verifies(tmp_path, monkeypatch):
    # A collection `limit` counts tasks; in reverify `limit` caps the rows re-verified. The pass must cover every due
    # judge failure, so the run's limit stays with its collection.
    output, _ = _run(tmp_path, judge_failures=2)
    passes: list[RolloutReverificationConfig] = []

    async def judge_saved_answers(self, config):
        passes.append(config)

    monkeypatch.setattr(rollout_reverification.RolloutReverificationHelper, "run_from_config", judge_saved_answers)
    await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output), "limit": 1}, output)

    (config,) = passes
    assert config.limit is None


async def test_a_run_collected_with_a_limit_re_judges_every_due_judge_failure(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    output, _ = _run(tmp_path, judge_failures=10, rollouts=10)
    posted: list[str] = []

    async def post(*, server_name, url_path, json, **kwargs):
        posted.append(url_path)
        reply = MagicMock()
        reply.verified = json | {"reward": 1.0}
        return reply

    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification.setup_server_client",
        lambda: MagicMock(global_config_dict={}, post=post),
    )
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
        lambda _: {"agent": "judge_rs"},
    )
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification.get_response_json", AsyncMock(side_effect=lambda reply: reply.verified)
    )

    # The run was collected with `limit: 4` (tasks); the pass still re-judges all 10 judge failures.
    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output), "limit": 4}, output) == 10
    assert posted == ["/verify"] * 10
    assert due_judge_failures(output) == []


async def test_the_real_reverify_path_settles_a_saved_judge_failure_without_any_policy_call(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    output, failures = _run(tmp_path, judge_failures=1)
    posted: list[tuple[str, str]] = []

    async def post(*, server_name, url_path, json, **kwargs):
        posted.append((server_name, url_path))
        reply = MagicMock()
        reply.verified = json | {"reward": 1.0}  # the resources server grades the saved answer it was sent
        return reply

    client = MagicMock(global_config_dict={}, post=post)
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: client)
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
        lambda _: {"agent": "judge_rs"},
    )
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification.get_response_json", AsyncMock(side_effect=lambda reply: reply.verified)
    )

    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 1

    assert posted == [("judge_rs", "/verify")]  # one verify call to the resources server, nothing else
    store = RolloutStore.read(output, import_legacy=False)
    settled = {logical_rollout_id(r): r for r in store.selected("success")}[logical_rollout_id(failures[0])]
    assert settled["reward"] == 1.0 and settled["response"] == ANSWER
    assert settled["_ng_rejudged_failure_id"] == "judge-0" and settled["_ng_rejudge_operation_id"]
    assert store.manifest.pending_rejudge == {}
    assert due_judge_failures(output) == []
    # Running the pass again judges nothing: the settled failure is not due any more.
    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 0
    assert len(posted) == 1


async def test_an_environment_server_that_judges_itself_settles_its_saved_judge_failure(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    output, failures = _run(tmp_path, judge_failures=1, failure_fields={"_ng_environment_server": "swe_together"})
    posted: list[tuple[str, str]] = []

    async def post(*, server_name, url_path, json, **kwargs):
        posted.append((server_name, url_path))
        reply = MagicMock()
        reply.verified = json | {"reward": 1.0}
        return reply

    # The run's config, as SWE-Together's: no resources server, and agents that name none.
    config = {
        "agent": {"responses_api_agents": {"opencode_agent": {"resources_server": None}}},
        "swe_together": {"environment_servers": {"swe_together": {"agent_server": {"name": "agent"}}}},
    }
    client = MagicMock(global_config_dict=config, post=post)
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: client)
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification.get_response_json", AsyncMock(side_effect=lambda reply: reply.verified)
    )

    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 1

    assert posted == [("swe_together", "/verify")]
    store = RolloutStore.read(output, import_legacy=False)
    settled = {logical_rollout_id(r): r for r in store.selected("success")}[logical_rollout_id(failures[0])]
    assert settled["reward"] == 1.0 and settled["_ng_rejudged_failure_id"] == "judge-0"
    assert due_judge_failures(output) == []


async def test_a_rejudged_refusal_the_benchmark_excludes_settles_its_saved_judge_failure(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    trajectory = {
        "task_id": "t",
        "rollout_id": "0-0",
        "model_calls": [],
        "verifier_invocations": [
            {"invocation_id": "old-verifier", "status": "failed", "failure_kind": "judge_failed"}
        ],
    }
    fields = {"_ng_environment_server": "swe_together", "ng_trajectory": trajectory}
    output, [failure] = _run(tmp_path, judge_failures=1, failure_fields=fields)
    attempts = RolloutStore.read(output, import_legacy=False).manifest.next_attempt

    async def post(*, server_name, url_path, json, **kwargs):
        reply = MagicMock()
        # The verify boundary records an unmeasured result's invocation as incomplete.
        invocation = {"invocation_id": "new-verifier", "status": "incomplete"}
        reply.verified = json | EXCLUDED | {"ng_verifier_invocations": [invocation]}
        return reply

    config = {
        "agent": {"responses_api_agents": {"opencode_agent": {"resources_server": None}}},
        "swe_together": {"environment_servers": {"swe_together": {"agent_server": {"name": "agent"}}}},
    }
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification.setup_server_client",
        lambda: MagicMock(global_config_dict=config, post=post),
    )
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification.get_response_json", AsyncMock(side_effect=lambda reply: reply.verified)
    )

    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 1

    store = RolloutStore.read(output, import_legacy=False)
    settled = {logical_rollout_id(r): r for r in store.selected("success")}[logical_rollout_id(failure)]
    assert accepted_evaluation_exclusion(settled).reason == "judge_refused"
    assert settled["_ng_rejudged_failure_id"] == "judge-0" and "_ng_failure_class" not in settled
    assert settled["ng_trajectory"]["verifier_invocations"][0]["status"] == "incomplete"
    # Settled in place: no new attempt, and nothing left to judge.
    assert store.manifest.next_attempt == attempts and store.manifest.pending_rejudge == {}
    assert due_judge_failures(output) == []


def _verifier(monkeypatch, reply) -> list[int]:
    """The run's resources server: ``reply(task, json)`` answers each /verify of a saved answer, or raises."""
    from unittest.mock import AsyncMock, MagicMock

    posted: list[int] = []

    async def post(*, server_name, url_path, json, **kwargs):
        posted.append(json["_ng_task_index"])
        response = MagicMock()
        response.verified = await reply(json["_ng_task_index"], json)
        return response

    client = MagicMock(global_config_dict={}, post=post)
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: client)
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
        lambda _: {"agent": "judge_rs"},
    )
    monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
    monkeypatch.setattr(
        "nemo_gym.eval.rollout_reverification.get_response_json", AsyncMock(side_effect=lambda r: r.verified)
    )
    return posted


def _job(tmp_path: Path, judge_failures: int) -> tuple[Path, Path, list[str]]:
    job = tmp_path / "job"
    (job / "artifacts").mkdir(parents=True)
    output, failures = _run(job / "artifacts", judge_failures=judge_failures)
    return job, output, [logical_rollout_id(f) for f in failures]


def _decision(job: Path, live_job: bool | None = False):
    import subprocess
    import sys

    from nemo_gym.eval.recovery.evidence import (
        COLLECT_SCRIPT,
        CollectedEvidence,
        select_managed_evidence,
    )
    from nemo_gym.eval.recovery.planner import decide_from_collected

    raw = subprocess.run([sys.executable, "-c", COLLECT_SCRIPT, str(job)], capture_output=True, text=True, check=True)
    collected = select_managed_evidence(CollectedEvidence.model_validate_json(raw.stdout), job)
    return decide_from_collected(collected, max_infra_retries=3, max_walltime_s=3600, live_job=live_job)


def _state(output: Path) -> tuple[dict, list[str], dict]:
    store = RolloutStore.read(output, import_legacy=False)
    scored = {logical_rollout_id(r): r["reward"] for r in store.selected("success")}
    assert store.unresolved_rejudgments() == []
    return scored, sorted(logical_rollout_id(r) for r in store.failures()), store.manifest.pending_rejudge


async def test_a_pass_that_fails_after_admitting_leaves_the_judge_failure_for_reverify(tmp_path, monkeypatch):
    from nemo_gym.eval.recovery.decision import RecoveryAction

    job, output, (identity,) = _job(tmp_path, judge_failures=1)

    async def reply(task, json):
        raise RuntimeError("Event loop is closed")  # the pass fails in-process after its admission

    _verifier(monkeypatch, reply)
    with pytest.raises(RuntimeError, match="Event loop is closed"):
        await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output)

    _, failed, pending = _state(output)
    assert pending == {} and failed == [identity]  # the admission is withdrawn; the row stays judge_failed
    assert due_judge_failures(output) == [identity]  # a later pass may judge it again
    decision = _decision(job)
    assert decision.action == RecoveryAction.REVERIFY, decision.reason


async def test_a_regrade_that_answered_is_settled_when_a_later_one_disconnects(tmp_path, monkeypatch):
    import asyncio

    from aiohttp import ServerDisconnectedError

    from nemo_gym.eval.recovery.decision import RecoveryAction

    job, output, (answered, lost) = _job(tmp_path, judge_failures=2)

    async def reply(task, json):
        if task == 1:
            await asyncio.sleep(0.05)  # the first re-grade has answered by then
            raise ServerDisconnectedError()
        return json | {"reward": 1.0}

    _verifier(monkeypatch, reply)
    with pytest.raises(ServerDisconnectedError):
        await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output)

    scored, failed, pending = _state(output)
    assert scored[answered] == 1.0 and pending == {}  # the known outcome is settled and its admission closed
    assert failed == [lost] and due_judge_failures(output) == [lost]  # the lost one is withdrawn, not unknown
    decision = _decision(job)
    assert decision.action == RecoveryAction.REVERIFY, decision.reason


async def test_a_failed_pass_records_what_it_settled_and_is_not_counted_as_settling_nothing(tmp_path, monkeypatch):
    import asyncio

    from aiohttp import ServerDisconnectedError

    from nemo_gym.eval.recovery.decision import failed_judge_jobs_blocking
    from nemo_gym.eval.rollout_reverification import (
        RolloutReverificationConfig,
        RolloutReverificationHelper,
        write_settle_receipt,
    )

    _, output, (answered, lost) = _job(tmp_path, judge_failures=2)

    async def reply(task, json):
        if task == 1:
            await asyncio.sleep(0.05)  # the first re-grade has answered by then
            raise ServerDisconnectedError()
        return json | {"reward": 1.0}

    _verifier(monkeypatch, reply)
    helper = RolloutReverificationHelper()
    config = RolloutReverificationConfig.model_validate(
        {
            "rollouts_jsonl_fpath": str(output),
            "materialized_inputs_jsonl_fpath": str(materialized_path_for(output)),
            "output_jsonl_fpath": str(output.parent / "reverification" / "failed-pass" / output.name),
            "judge_failed_only": True,
            "settle_into_source": True,
            "skip_spent_judge_failures": True,
            "disable_aggregation": True,
        }
    )
    with pytest.raises(ServerDisconnectedError):
        await helper.run_from_config(config)

    # The failed receipt counts the grade the pass settled and the admission it withdrew.
    receipt = write_settle_receipt(
        tmp_path / "receipt.json",
        state="failed",
        source=str(output),
        job_id="1",
        settlement=helper.settlement,
        started_at="2026-01-01T00:00:00Z",
    )
    assert {name: receipt[name] for name in ("selected", "judged", "settled", "withdrawn")} == {
        "selected": 2,
        "judged": 1,
        "settled": 1,
        "withdrawn": 1,
    }
    # Two failed jobs that each settled a saved answer made progress: recovery is not stopped for settling nothing.
    failed = {"state": "failed", "settled": receipt["settled"]}
    assert failed_judge_jobs_blocking([failed | {"job_id": "1"}, failed | {"job_id": "2"}]) is None
    nothing = {"state": "failed", "settled": 0}
    assert failed_judge_jobs_blocking([nothing | {"job_id": "1"}, nothing | {"job_id": "2"}]) == ["1", "2"]


def _settling_pass(helper, output: Path, tmp_path: Path):
    """A settling judge-only pass over ``output``, and a reader of the counts its failed receipt records."""
    from nemo_gym.eval.rollout_reverification import RolloutReverificationConfig, write_settle_receipt

    config = RolloutReverificationConfig.model_validate(
        {
            "rollouts_jsonl_fpath": str(output),
            "materialized_inputs_jsonl_fpath": str(materialized_path_for(output)),
            "output_jsonl_fpath": str(output.parent / "reverification" / "failed-pass" / output.name),
            "judge_failed_only": True,
            "settle_into_source": True,
            "skip_spent_judge_failures": True,
            "disable_aggregation": True,
        }
    )
    return config, lambda: {
        name: value
        for name, value in write_settle_receipt(
            tmp_path / "receipt.json",
            state="failed",
            source=str(output),
            job_id="1",
            settlement=helper.settlement,
            started_at="2026-01-01T00:00:00Z",
        ).items()
        if name in ("selected", "judged", "settled", "withdrawn")
    }


async def test_a_grade_saved_before_the_coverage_write_failed_counts_as_settled(tmp_path, monkeypatch):
    from nemo_gym.eval.recovery.decision import failed_judge_jobs_blocking
    from nemo_gym.eval.rollout_reverification import RolloutReverificationHelper

    _, output, identities = _job(tmp_path, judge_failures=2)

    async def reply(task, json):
        return json | {"reward": 1.0}

    _verifier(monkeypatch, reply)
    # One exit-time coverage write fails, after the pass has fsynced its grades and closed their admissions.
    record_rejudgment, write_coverage = RolloutStore.record_rejudgment, RolloutStore.write_coverage
    state = {"graded": False, "failed": False}

    def recording(self, failure, result):
        state["graded"] = True
        return record_rejudgment(self, failure, result)

    def failing_once(self, *args, **kwargs):
        if state["graded"] and not state["failed"] and self._results_file is None:  # the exit-time write
            state["failed"] = True
            raise OSError("disk full")
        return write_coverage(self, *args, **kwargs)

    monkeypatch.setattr(RolloutStore, "record_rejudgment", recording)
    monkeypatch.setattr(RolloutStore, "write_coverage", failing_once)
    helper = RolloutReverificationHelper()
    config, receipt = _settling_pass(helper, output, tmp_path)
    with pytest.raises(OSError, match="disk full"):
        await helper.run_from_config(config)

    scored, failed, pending = _state(output)
    assert {identity: scored[identity] for identity in identities} == {identity: 1.0 for identity in identities}
    assert failed == [] and pending == {}  # the new grades stay selected and their admissions closed
    assert receipt() == {"selected": 2, "judged": 2, "settled": 2, "withdrawn": 0}
    # Two such failed jobs made progress: recovery is not stopped for settling nothing.
    failed_job = {"state": "failed", "settled": 2}
    assert failed_judge_jobs_blocking([failed_job | {"job_id": "1"}, failed_job | {"job_id": "2"}]) is None


async def test_a_failed_pass_counts_each_withdrawn_admission_once(tmp_path, monkeypatch):
    from nemo_gym.eval.rollout_reverification import RolloutReverificationHelper

    _, output, identities = _job(tmp_path, judge_failures=2)

    async def reply(task, json):
        if task == 0:
            return json | {"reward": 0.0, "mask_sample": True}  # answered without a grade: withdrawn
        return json | {"reward": 1.0, "response": ANSWER | {"id": "resp_other"}}  # grades another answer: refused

    _verifier(monkeypatch, reply)
    helper = RolloutReverificationHelper()
    config, receipt = _settling_pass(helper, output, tmp_path)
    with pytest.raises(ConfigError):
        await helper.run_from_config(config)

    _, failed, pending = _state(output)
    assert failed == sorted(identities) and pending == {}  # both rows stay as they were; both admissions withdrawn
    assert receipt() == {"selected": 2, "judged": 2, "settled": 0, "withdrawn": 2}


@pytest.mark.parametrize(
    ("counts", "says"),
    [
        (
            {"selected": 2, "settled": 1, "withdrawn": 1},
            "before it failed it settled 1 of 2 selected saved answer(s), which counts as progress, and withdrew 1, "
            "left as they were; the others stay as they were",
        ),
        (
            {"selected": 2, "settled": 0, "withdrawn": 2},
            "before it failed it settled 0 of 2 selected saved answer(s) and withdrew 2, left as they were; the "
            "others stay as they were",
        ),
        ({"selected": 2, "settled": 0, "withdrawn": 0}, "the saved answers it was to grade again stay as they were"),
    ],
)
def test_the_note_on_a_failed_judge_job_says_what_it_settled_and_withdrew(counts, says):
    from nemo_gym.eval.recovery.gate import judge_job_note

    job = {"job_id": "1", "state": "failed", "ended_at": "2026-01-01T00:00:00Z", "error": "OSError: disk full"}
    assert judge_job_note(job | counts) == f"judge-only job 1 failed: OSError: disk full; {says}"


@pytest.mark.parametrize(
    "masked",
    [
        {"reward": 0.0, "mask_sample": True},
        {"reward": 0.0, "mask_sample": True, "_ng_failure_class": "verifier_error"},
    ],
)
async def test_a_masked_reply_does_not_keep_another_regrade_from_settling(tmp_path, monkeypatch, masked):
    import asyncio

    job, output, (answered, masked_identity) = _job(tmp_path, judge_failures=2)

    async def reply(task, json):
        if task == 1:
            await asyncio.sleep(0.05)
            return json | masked
        return json | {"reward": 1.0}

    posted = _verifier(monkeypatch, reply)
    assert await rejudge_saved_judge_failures({"output_jsonl_fpath": str(output)}, output) == 1

    scored, failed, pending = _state(output)
    assert scored[answered] == 1.0 and pending == {}
    # The verifier answered without a grade: the judge failure stays as it was, and its admission is closed.
    assert failed == [masked_identity] and sorted(posted) == [0, 1]


def test_only_a_judge_failure_with_no_saved_outcome_is_withdrawn(tmp_path):
    output, failures = _run(tmp_path, judge_failures=1)
    identity = logical_rollout_id(failures[0])
    with RolloutStore.open_for_rejudgment(output) as store:
        pending = store.admit_rejudgment(failures[0])
        with pytest.raises(ConfigError, match="no admitted saved-result re-verification"):
            store.withdraw_rejudgment(identity, pending.operation_id)  # its re-judgment saves its failed outcome
        store.withdraw_rejudgment(identity, pending.operation_id, unsaved_judge_failure=True)
        assert store.manifest.pending_rejudge == {}
    assert due_judge_failures(output) == [identity]


# --- an admission whose pass died ------------------------------------------------------------------------------


def _admitted_by_a_dead_pass(tmp_path: Path) -> tuple[Path, Path, str]:
    """A run whose re-judge pass admitted its judge failure and was then killed: no outcome was saved."""
    job, output, (identity,) = _job(tmp_path, judge_failures=1)
    store = RolloutStore.open_for_rejudgment(output)
    store.admit_rejudgment(next(iter(store.failures())))
    assert RolloutStore.read(output, import_legacy=False).unresolved_rejudgments() == [identity]
    return job, output, identity


@pytest.mark.parametrize(
    ("live_job", "action"),
    [(False, "reverify"), (True, "noop"), (None, "stop")],
    ids=["no-live-job", "live-job", "scheduler-unknown"],
)
def test_an_admission_whose_pass_died_is_reverified_once_no_job_is_live(tmp_path, live_job, action):
    job, _, identity = _admitted_by_a_dead_pass(tmp_path)

    decision = _decision(job, live_job=live_job)

    assert decision.action.value == action, decision.reason
    if live_job is False:
        assert [f"{t}-{r}" for t, r in decision.identities["judge_recoverable"]] == [identity]
    if live_job is None:
        assert "admitted re-judgment outcome unknown" in decision.reason


def test_the_recovery_pass_withdraws_an_admission_whose_pass_died(tmp_path):
    _, output, identity = _admitted_by_a_dead_pass(tmp_path)
    with pytest.raises(ConfigError, match="has an admitted re-judgment"):
        bind_judge_failures(output)  # an ordinary pass still refuses it

    binding = bind_judge_failures(output, withdraw_unresolved=True)

    assert list(binding["failures"]) == [identity]  # bound again for its re-judgment
    assert RolloutStore.read(output, import_legacy=False).manifest.pending_rejudge == {}
    with pytest.raises(ValueError, match="only valid together with `settle_into_source`"):
        RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(materialized_path_for(output)),
            rollouts_jsonl_fpath=str(output),
            output_jsonl_fpath=str(tmp_path / "other.jsonl"),
            judge_failed_only=True,
            withdraw_unresolved_admissions=True,
        )


def _admit_binding(output: Path) -> dict:
    binding = bind_judge_failures(output)
    with RolloutStore.open_for_rejudgment(output) as store:
        binding["admitted"] = {
            identity: store.admit_rejudgment(failure) for identity, failure in binding["failures"].items()
        }
    binding["admitted_monotonic"] = time.monotonic()
    return binding


def _judged_answer(failure: dict) -> dict:
    return {
        "_ng_task_index": failure["_ng_task_index"],
        "_ng_rollout_index": failure["_ng_rollout_index"],
        "agent_ref": failure["agent_ref"],
        "response": ANSWER,
        "reward": 0.5,
    }


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("duplicate", "name a rollout more than once"),
        ("unbound", "not a bound judge failure"),
        ("foreign_run", "not the bound value"),
        ("foreign_attempt", "not the bound value"),
    ],
)
def test_settlement_validates_the_entire_batch_before_saving_any_grade(tmp_path, invalid, message):
    output, failures = _run(tmp_path, judge_failures=2)
    binding = _admit_binding(output)
    valid = [_judged_answer(failure) for failure in failures]
    rejected = [dict(row) for row in valid]
    if invalid == "duplicate":
        rejected[1] = dict(rejected[0])
    elif invalid == "unbound":
        rejected[1]["_ng_task_index"] = 999
    elif invalid == "foreign_run":
        rejected[1]["_ng_run_id"] = "another-run"
    else:
        rejected[1]["_ng_attempt_index"] = failures[1]["_ng_attempt_index"] + 1
    before = snapshot(output)

    with pytest.raises(ConfigError, match=message):
        settle_rejudgments(output, rejected, binding)

    assert snapshot(output) == before
    assert settle_rejudgments(output, valid, binding) == 2
    store = RolloutStore.read(output, import_legacy=False)
    settled = {logical_rollout_id(row): row for row in store.selected("success")}
    for failure in failures:
        row = settled[logical_rollout_id(failure)]
        assert row["reward"] == 0.5 and row["response"] == ANSWER
        assert row["_ng_run_id"] == failure["_ng_run_id"]
        assert row["_ng_attempt_index"] == failure["_ng_attempt_index"]
    assert store.manifest.pending_rejudge == {}


def test_settlement_refuses_an_admission_withdrawn_after_binding(tmp_path):
    output, [failure] = _run(tmp_path, judge_failures=1)
    binding = _admit_binding(output)
    identity = logical_rollout_id(failure)
    with RolloutStore.open_for_rejudgment(output) as store:
        store.withdraw_rejudgment(identity, binding["admitted"][identity].operation_id, unsaved_judge_failure=True)
    before = snapshot(output)

    with pytest.raises(ConfigError, match="changed between re-judgment and settlement"):
        settle_rejudgments(output, [_judged_answer(failure)], binding)

    assert snapshot(output) == before
    assert due_judge_failures(output) == [identity]


@pytest.mark.parametrize("recover", ["bind", "settle"])
def test_saved_rejudgment_is_closed_after_an_interruption_without_being_counted_twice(tmp_path, recover):
    output, [failure] = _run(tmp_path, judge_failures=1)
    binding = _admit_binding(output)
    identity = logical_rollout_id(failure)
    pending = binding["admitted"][identity]
    result = _judged_answer(failure) | {
        "_ng_run_id": failure["_ng_run_id"],
        "_ng_attempt_index": failure["_ng_attempt_index"],
        "_ng_rejudged_failure_id": failure["_ng_failure_id"],
        "_ng_rejudge_operation_id": pending.operation_id,
        "_ng_rejudge_admitted_at": pending.admitted_at,
    }
    with RolloutStore.open_for_rejudgment(output) as store:
        assert store.record_rejudgment(failure, result)
    # The outcome is durable, but the pass stopped before closing its admission.
    saved = output.read_bytes()
    assert RolloutStore.read(output, import_legacy=False).manifest.pending_rejudge

    if recover == "bind":
        assert bind_judge_failures(output)["failures"] == {}
    else:
        binding["settled_operations"] = {pending.operation_id}
        assert settle_rejudgments(output, [result], binding) == 0
        after = snapshot(output)
        assert settle_rejudgments(output, [result], binding) == 0
        assert snapshot(output) == after

    assert output.read_bytes() == saved
    assert RolloutStore.read(output, import_legacy=False).manifest.pending_rejudge == {}
    assert due_judge_failures(output) == []


def test_judge_only_binding_refuses_a_saved_run_without_a_failure_cap(tmp_path):
    output, _ = _run(tmp_path, judge_failures=1)
    path = manifest_path_for(output)
    manifest = orjson.loads(path.read_bytes())
    manifest.pop("max_rollout_attempts")
    path.write_bytes(orjson.dumps(manifest))
    before = snapshot(output)

    with pytest.raises(ConfigError, match="no saved failure cap"):
        bind_judge_failures(output)

    assert snapshot(output) == before


def _referenced_judge_failure(tmp_path: Path, root: str) -> tuple[Path, dict, dict[str, str]]:
    """A run whose only rollout failed to judge, saved with ``row_media: reference`` under ``root``.

    The policy call and the agent's tool output hold one screenshot, the failed judge call another. Returns the run's
    rollouts file, the saved failure row and the images.
    """
    from nemo_gym.trajectory.row_media import capture_media_location, reference_row_media, rollouts_media_location
    from nemo_gym.utils.path_utils import resolved_config_path_for
    from tests.helpers.single_agent_turn import _agent_response

    images = {name: "data:image/png;base64," + text * 3000 for name, text in (("screen", "QUFB"), ("judge", "QkJC"))}
    rows = [
        {
            "_ng_task_index": 0,
            "_ng_rollout_index": 0,
            "agent_ref": {"name": "agent"},
            "responses_create_params": {"input": "Solve the task"},
        }
    ]
    source = tmp_path / "source.jsonl"
    source.write_bytes(orjson.dumps(rows[0]) + b"\n")
    prepare = Mock(
        side_effect=lambda: (rows, RunManifest.create(source, rows, {}, {"agent": {"responses_api_agents": {}}}))
    )
    output = tmp_path / "rollouts.jsonl"
    location = rollouts_media_location(output, "0-0")
    if root == "model_call_capture_dir":
        # The collector saves the run's config beside the rows; it names the capture dir their media is in.
        resolved_config_path_for(output).write_text(f"model_call_capture_dir: {tmp_path / 'captures'}\n")
        location = capture_media_location(tmp_path / "captures", "0-0")

    def call(call_id: str, url: str) -> dict:
        content = [{"type": "input_image", "image_url": url, "detail": "auto"}]
        return {"model_call_id": call_id, "request": {"input": [{"role": "user", "content": content}]}}

    screenshot = [{"type": "input_image", "image_url": images["screen"], "detail": "auto"}]
    tool_output = {"type": "function_call_output", "call_id": "view-1", "output": screenshot}
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        (row,) = store.pending()
        store.record_dispatch(row)
        failure = row | {
            "_ng_failure_class": "judge_failed",
            "_ng_failure_id": "judge-0",
            "failure_kind": "judge_failed",
            "mask_sample": True,
            "reward": 0.0,
            "response": _agent_response().model_dump(mode="json"),
            "ng_agent_observations": {
                "source": "agent",
                "records": [{"kind": "agent_invocation", "invocation_id": "root", "conversation": [tool_output]}],
            },
            "ng_trajectory": {
                "task_id": "t",
                "rollout_id": "0-0",
                # The judge's call comes first, so the policy call's index changes when it is dropped.
                "model_calls": [call("judge-1", images["judge"]), call("policy-1", images["screen"])],
                "verifier_invocations": [
                    {
                        "invocation_id": "old-verifier",
                        "status": "failed",
                        "failure_kind": "judge_failure",
                        "model_calls": [{"model_call_id": "judge-1"}],
                    }
                ],
            },
        }
        assert reference_row_media(failure, location).references == 3
        store.record_outcome(failure)
    return output, failure, images


@pytest.mark.parametrize("root", ["rollouts_dir", "model_call_capture_dir"])
async def test_a_rejudgment_forwards_referenced_images_and_its_settled_row_restores_them(tmp_path, monkeypatch, root):
    """``forward_agent_evidence`` sends the verifier the images a ``row_media: reference`` row keeps as blobs, not
    its null placeholders, and the selected row that settles the judge failure restores every image it holds."""
    from pydantic import Field

    from nemo_gym.server_runtime.base_resources_server import BaseVerifyRequest, BaseVerifyResponse
    from nemo_gym.trajectory.row_media import NG_ROW_MEDIA_KEY, restore_row_media, row_media_dirs
    from nemo_gym.trajectory.trajectory_record import AgentObservationBundle, TrajectoryRecord
    from nemo_gym.utils.path_utils import failures_path_for

    class EvidenceVerifyRequest(BaseVerifyRequest):
        """A /verify that grades from the agent evidence it is forwarded, and echoes it back."""

        ng_trajectory: TrajectoryRecord | None = Field(default=None, exclude_if=lambda value: value is None)
        ng_agent_observations: AgentObservationBundle | None = Field(
            default=None, exclude_if=lambda value: value is None
        )

    class EvidenceVerifyResponse(EvidenceVerifyRequest, BaseVerifyResponse):
        pass

    output, failure, images = _referenced_judge_failure(tmp_path, root)
    saved_failure = orjson.dumps(failure)
    seen: list[tuple[str | None, list[str | None]]] = []

    async def reply(task, json):
        received = EvidenceVerifyRequest.model_validate(json).model_dump(mode="json")
        [invocation] = received["ng_agent_observations"]["records"]
        calls = received["ng_trajectory"]["model_calls"]
        seen.append(
            (
                invocation["conversation"][0]["output"][0]["image_url"],
                [call["request"]["input"][0]["content"][0]["image_url"] for call in calls],
            )
        )
        graded = received | {
            "reward": 1.0,
            "ng_verifier_invocations": [{"invocation_id": "new-verifier", "status": "completed"}],
        }
        return json | EvidenceVerifyResponse.model_validate(graded).model_dump(mode="json")

    _verifier(monkeypatch, reply)
    run_config = {"output_jsonl_fpath": str(output), "forward_agent_evidence": True}
    assert await rejudge_saved_judge_failures(run_config, output) == 1

    # The verifier graded what the agent saw.
    assert seen == [(images["screen"], [images["judge"], images["screen"]])]
    # The judge failure the settlement is bound to stays as it was saved, its media still referenced.
    assert failures_path_for(output).read_bytes() == saved_failure + b"\n"
    (settled,) = RolloutStore.read(output, import_legacy=False).selected("success")
    assert settled["reward"] == 1.0
    capture_dirs, rollouts_dir = row_media_dirs(output)
    restored = restore_row_media(settled, capture_dirs=capture_dirs, rollouts_dir=rollouts_dir)
    assert NG_ROW_MEDIA_KEY not in restored
    [policy] = restored["ng_trajectory"]["model_calls"]  # the failed judge's call is dropped
    assert policy["request"]["input"][0]["content"][0]["image_url"] == images["screen"]
    [invocation] = restored["ng_agent_observations"]["records"]
    assert invocation["conversation"][0]["output"][0]["image_url"] == images["screen"]
    # The trajectory, rebuilt from the saved failure, keeps its policy image by reference; the verifier's echo of the
    # observations replaced them, so they are inline.
    assert [path[0] for path, _ in settled[NG_ROW_MEDIA_KEY]["blobs"]] == ["ng_trajectory"]
    # Settled once: a later pass has nothing left to judge.
    assert await rejudge_saved_judge_failures(run_config, output) == 0
    assert len(seen) == 1
