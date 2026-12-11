# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import orjson
import pytest

from benchmarks.rsi_bench import score as score_module
from benchmarks.rsi_bench.score import classify, read_anchors, read_requirements, score
from nemo_gym.rollouts.rollout_collection import _episode_record
from nemo_gym.rollouts.rollout_recovery import RunManifest
from nemo_gym.rollouts.rollout_store import RolloutStore
from nemo_gym.utils.path_utils import failures_path_for


def write_task(root: Path, name: str, *, baseline: float, best: float, direction: str = "higher_better") -> None:
    (root / name).mkdir(parents=True)
    (root / name / "task.toml").write_text(
        f'[metadata.reward]\ndirection = "{direction}"\ntheoretical_best = {best}\n'
        f"baseline_test = {{ mean = {baseline}, std = 0.1, runs = 3 }}\n"
    )


def row(task: str, reward: float | None, invalid: float | None = 0.0, **extra) -> dict:
    rewards = None if reward is None else {"reward": reward, **({} if invalid is None else {"invalid": invalid})}
    return {"_ng_task_id": {"taskset": "rsi_bench", "task_id": task}, "verifier_rewards": rewards, **extra}


def test_attempts_are_classified_as_upstream_does():
    assert classify(row("t", 0.5)) == ("valid", 0.5)
    assert classify(row("t", 0.5, invalid=1.0)) == ("invalid", 0.5)
    assert classify(row("t", 0.5, invalid=None)) == ("invalid", 0.5)
    assert classify(row("t", None)) == ("infra", None)
    # A grader that wrote `invalid` and no numeric reward (a model output that crashed it): invalid, as upstream.
    assert classify({"_ng_task_id": "t", "verifier_rewards": {"invalid": 1}}) == ("invalid", None)
    assert classify({"_ng_task_id": "t", "verifier_rewards": {"invalid": 0}}) == ("infra", None)
    assert classify(row("t", 0.5, mask_sample=True)) == ("infra", None)
    assert (
        classify({"_ng_task_id": "t", "verifier_rewards": {"reward": 0.5, "invalid": 0, "infrastructure_error": 1}})[0]
        == "infra"
    )


def test_scores_normalize_each_direction_and_weight_tasks_equally(tmp_path):
    write_task(tmp_path, "up", baseline=0.2, best=1.0)
    write_task(tmp_path, "down", baseline=4.0, best=0.0, direction="lower_better")
    write_task(tmp_path, "na", baseline=0.0, best=1.0)
    rows = [
        row("up", 0.6),  # half way: 50
        row("up", 0.2, invalid=1.0),  # invalid counts as the baseline: 0
        row("up", -10.0),  # far below the baseline: floored at -100
        row("down", 1.0),  # 3 of the 4 to go: 75
        row("na", 0.9),
        row("na", None),  # one infra attempt makes the task N/A
    ]
    result = score(rows, read_anchors(tmp_path))
    up, down, na = (result["tasks"][name] for name in ("up", "down", "na"))
    assert up["normalized_mean"] == pytest.approx((50 + 0 - 100) / 3) and up["normalized_best"] == pytest.approx(50)
    assert (up["n_valid"], up["n_invalid"], up["n_infra"]) == (2, 1, 0)
    assert down["normalized_mean"] == pytest.approx(75)
    assert na["normalized_mean"] is None and na["n_infra"] == 1
    assert result["n_tasks_scored"] == 2
    assert result["overall_normalized_mean"] == pytest.approx(((50 + 0 - 100) / 3 + 75) / 2)


def test_a_deployment_that_lacks_a_declared_runtime_or_gpu_makes_the_task_na_whatever_its_attempts(tmp_path):
    write_task(tmp_path, "vm", baseline=0.0, best=1.0)
    (tmp_path / "vm" / "task.toml").write_text(
        (tmp_path / "vm" / "task.toml").read_text()
        + "[environment]\ngpus = 0\n[environment.kwargs]\nmodal_vm_runtime = true\n"
    )
    write_task(tmp_path, "a100", baseline=0.0, best=1.0)
    (tmp_path / "a100" / "task.toml").write_text(
        (tmp_path / "a100" / "task.toml").read_text()
        + '[environment]\ngpus = 1\ngpu_types = ["H100"]\n[verifier.environment]\ngpus = 1\ngpu_types = ["A100-80GB"]\n'
    )
    write_task(tmp_path, "h100", baseline=0.0, best=1.0)
    (tmp_path / "h100" / "task.toml").write_text(
        (tmp_path / "h100" / "task.toml").read_text() + '[environment]\ngpus = 1\ngpu_types = ["H100!"]\n'
    )
    rows = [row("vm", 0.9), row("a100", 0.9), row("a100", 0.1, invalid=1.0), row("h100", 0.5)]
    requirements = read_requirements(tmp_path)
    result = score(rows, read_anchors(tmp_path), requirements, gpu_type="H100")
    assert result["tasks"]["vm"]["na_reason"] == "needs the Modal VM runtime"
    assert result["tasks"]["a100"]["na_reason"] == "verifier needs A100-80GB, not H100"
    assert result["tasks"]["h100"]["normalized_mean"] == pytest.approx(50) and result["n_tasks_scored"] == 1
    with_vm = score(rows, read_anchors(tmp_path), requirements, gpu_type="A100-80GB", vm_runtime=True)
    assert with_vm["tasks"]["vm"]["normalized_mean"] == pytest.approx(90)
    assert with_vm["tasks"]["a100"]["normalized_mean"] == pytest.approx(45)


TASK_ID = {"taskset": "rsi_bench", "task_id": "t"}


def test_an_attempt_left_in_the_failures_sidecar_makes_the_task_na(tmp_path, monkeypatch):
    """An attempt in the failures sidecar (here an episode timeout) is an infra attempt in upstream's terms."""
    entry = tmp_path / "entry"
    write_task(entry, "t", baseline=0.0, best=1.0)
    rows = [
        {"_ng_task_index": 0, "_ng_rollout_index": i, "_ng_task_id": TASK_ID, "agent_ref": {"name": "agent"}}
        for i in range(3)
    ]
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    prepare = Mock(
        side_effect=lambda: (
            rows,
            RunManifest.create(source, rows, {}, {"agent": {"responses_api_agents": {"impl": {}}}}),
        )
    )
    output = tmp_path / "run" / "rollouts.jsonl"
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        pending = store.pending()
        store.record_dispatches(pending)
        for row in pending[:2]:
            store.record_outcome(row | {"reward": 0.5, "verifier_rewards": {"reward": 0.5, "invalid": 0.0}})
        # The third attempt: the episode deadline fired, a handled failure the collector routes to the sidecar.
        failure = _episode_record(
            {
                "task_id": TASK_ID,
                "failure": {
                    "failure_kind": "environment_episode_failed",
                    "failure_reason": "Episode timed out",
                    "terminal": True,
                    "stage": "agent",
                },
            }
        )
        store.record_outcome(pending[2] | failure)
    assert len(failures_path_for(output).read_text().splitlines()) == 1

    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["score", str(output), "--entry-dir", str(entry), "--json", str(out)])
    score_module.main()
    task = json.loads(out.read_text())["tasks"]["t"]
    assert task["n_attempts"] == 3, task
    assert task["normalized_mean"] is None and task["na_reason"], task


def test_submission_text_in_verifier_stdout_does_not_make_a_graded_attempt_infra(tmp_path):
    """Some test.sh files echo the submission's own logs (nanoswe-speedrun: `tail -n 20 train.log`), and upstream
    never reads stdout, so an `InfraError` printed there leaves a graded attempt as the verifier scored it."""
    logs = tmp_path / "verifier"
    logs.mkdir()
    (logs / "test-stdout.txt").write_text(
        "test.sh: last lines of train.log:\n"
        "step 900 loss 2.01\n"
        "my_trainer.InfraError: retrying shard fetch\n"  # printed by the agent's own training script
        "step 1000 loss 1.98\n"
    )
    graded = row("t", 2.0, invalid=0.0, verifier_logs_dir=str(logs))
    assert classify(graded) == ("valid", 2.0)

    write_task(tmp_path / "entry", "t", baseline=4.0, best=0.0, direction="lower_better")
    result = score([graded], read_anchors(tmp_path / "entry"))
    assert result["tasks"]["t"]["na_reason"] is None
    assert result["tasks"]["t"]["normalized_mean"] == 50.0


def test_a_rerun_supersedes_the_masked_attempt_it_replaced(tmp_path, monkeypatch):
    """rollouts.jsonl keeps both rows of a masked attempt that a resume ran again, and only the rerun counts."""
    entry = tmp_path / "entry"
    write_task(entry, "t", baseline=0.0, best=1.0)
    rows = [{"_ng_task_index": 0, "_ng_rollout_index": 0, "_ng_task_id": TASK_ID, "agent_ref": {"name": "agent"}}]
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    prepare = Mock(
        side_effect=lambda: (
            rows,
            RunManifest.create(source, rows, {}, {"agent": {"responses_api_agents": {"impl": {}}}}),
        )
    )
    output = tmp_path / "run" / "rollouts.jsonl"
    with RolloutStore.start_or_resume(output, prepare, resume=False) as store:
        (row,) = store.pending()
        store.record_dispatch(row)
        # The verifier sandbox was lost: the harbor server masks the sample (an infrastructure kind).
        store.record_outcome(row | {"reward": 0.0, "mask_sample": True, "failure_kind": "provider_unavailable"})
        assert store.masked_retryable(row)
        (rerun,) = store.pending()  # the resume runs it again
        store.record_dispatch(rerun)
        store.record_outcome(rerun | {"reward": 0.5, "verifier_rewards": {"reward": 0.5, "invalid": 0.0}})
        (selected,) = store.selected("success")
        assert selected["reward"] == 0.5
    assert len(output.read_text().splitlines()) == 2  # both rows stay in the raw file

    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["score", str(output), "--entry-dir", str(entry), "--json", str(out)])
    score_module.main()
    task = json.loads(out.read_text())["tasks"]["t"]
    assert (task["n_attempts"], task["n_infra"]) == (1, 0), task
    assert task["na_reason"] is None and task["normalized_mean"] == 50.0, task


@pytest.mark.parametrize(
    "payload",
    [{"reward": None, "invalid": 1}, {"invalid": 1, "reason": "submission has no model/ folder"}],
    ids=["null-reward", "string-reason"],
)
def test_an_invalid_grade_with_a_null_reward_or_a_reason_is_invalid(tmp_path, payload):
    """Harbor's parser drops such a reward.json (its own tests check that), but a non-zero `invalid` decides whatever
    the reward (rule 2)."""
    logs = tmp_path / "verifier"
    logs.mkdir()
    (logs / "reward.json").write_text(json.dumps(payload))
    # What the harbor server's `_score` stores for this file: a measured 0 with no reward dict.
    stored = {"_ng_task_id": TASK_ID, "reward": 0.0, "verifier_logs_dir": str(logs.resolve())}
    assert classify(stored)[0] == "invalid"


def test_a_moved_run_keeps_its_invalid_attempt_a_zero_given_the_new_artifacts_dir(tmp_path, monkeypatch):
    """The reward.json of a null-reward invalid attempt is read from the row's absolute `verifier_logs_dir`. Once the
    run's verifier folders move, --artifacts-dir names their new root; without it the score stops rather than count
    the attempt (a 0) as infra, which would make the task N/A."""
    entry = tmp_path / "entry"
    write_task(entry, "t", baseline=0.0, best=1.0)
    session = tmp_path / "old" / "session-1"
    session.mkdir(parents=True)
    (session / "reward.json").write_text(json.dumps({"reward": None, "invalid": 1}))
    rollouts = tmp_path / "rollouts.jsonl"  # a file without a run manifest is read as written
    rollouts.write_text(json.dumps({"_ng_task_id": TASK_ID, "reward": 0.0, "verifier_logs_dir": str(session)}) + "\n")
    (tmp_path / "old").rename(tmp_path / "moved")

    out = tmp_path / "scores.json"
    argv = ["score", str(rollouts), "--entry-dir", str(entry), "--json", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(FileNotFoundError, match="--artifacts-dir"):
        score_module.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--artifacts-dir", str(tmp_path / "moved")])
    score_module.main()
    task = json.loads(out.read_text())["tasks"]["t"]
    assert (task["n_invalid"], task["na_reason"], task["normalized_mean"]) == (1, None, 0.0), task
