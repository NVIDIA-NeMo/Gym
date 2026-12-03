# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from benchmarks.rsi_bench.score import classify, read_anchors, read_requirements, score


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


def test_an_infra_error_in_the_verifier_output_makes_the_attempt_infra(tmp_path):
    logs = tmp_path / "session"
    logs.mkdir()
    (logs / "test-stdout.txt").write_text("t1eval.runtime.InfraError: dockerd is not available\n")
    assert classify(row("t", 0.0, invalid=1.0, verifier_logs_dir=str(logs))) == ("infra", None)
    (logs / "test-stdout.txt").write_text("invalid: submission has no wanda_task/ folder\n")
    assert classify(row("t", 0.0, invalid=1.0, verifier_logs_dir=str(logs))) == ("invalid", 0.0)
    assert classify(row("t", 0.5, verifier_logs_dir=str(tmp_path / "missing"))) == ("valid", 0.5)
