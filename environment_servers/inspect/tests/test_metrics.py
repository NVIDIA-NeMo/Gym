# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The task's metrics: computed from the task's own metric objects, and never silently missing."""

from pathlib import Path
from typing import Any

import pytest

from environment_servers.inspect.tests.conftest import (
    TOY_TASKS,
    expected_reward,
    live_server,
    prepare,
    requires_worker,
    toy_ref,
)


COUNT = 12


def _rows_for_metrics(replies: list[tuple[int, Any]]) -> list[dict[str, Any]]:
    return [
        {**reply["result"], "_ng_task_index": index, "_ng_rollout_index": 0}
        for index, (_, reply) in enumerate(replies)
    ]


@requires_worker
def test_a_metric_is_the_tasks_own_when_another_metric_is_registered_under_the_same_name(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_same_name_metric"), task_args={"count": COUNT})["rows"]

    with live_server(tmp_path) as live:
        replies = live.run_all(rows)
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": _rows_for_metrics(replies)})

    assert status == 200
    rewards = [expected_reward(f"Say the word output. ({index})") for index in range(COUNT)]
    # The task's own metric is a share of the samples; the other metric of that name always gives 42.
    found = metrics["agent_metrics"]
    assert found["inspect/toy_same_name_metric/includes/precision"] == pytest.approx(sum(rewards) / COUNT)
    assert "inspect/metrics_error" not in found


LAZY = f"inspect:{TOY_TASKS.parent / 'lazy_import_tasks.py'}@toy_grouped_metric_needs_module"
MISSING = "a_module_no_environment_has"


@requires_worker
def test_prepare_stops_a_task_whose_code_imports_a_missing_module_inside_a_grouped_metric(tmp_path: Path):
    message = prepare(tmp_path, LAZY)

    assert message["type"] == "stopped", message
    assert not (tmp_path / "prepare" / "samples.jsonl").exists()
    [finding] = message["findings"]
    assert finding["code"] == "eval_module_missing"
    assert MISSING in finding["message"]
    assert "worker_packages" in finding["fix"] and "allow_missing_modules" in finding["fix"]


@requires_worker
def test_metrics_that_fail_are_reported_with_the_runs_metrics_and_name_the_missing_module(tmp_path: Path):
    # The run goes ahead only because the module is named as one the run can do without.
    rows = prepare(tmp_path, LAZY, allow_missing_modules=[MISSING])["rows"]

    with live_server(tmp_path, allow_missing_modules=[MISSING]) as live:
        replies = live.run_all(rows)
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": _rows_for_metrics(replies)})

    assert status == 200
    # The samples ran and were scored; Gym's own metrics are reported.
    assert [code for code, _ in replies] == [200] * 4
    assert "mean/reward" in metrics["agent_metrics"]
    assert not any(name.startswith("inspect/toy_grouped_metric_needs_module/") for name in metrics["agent_metrics"])
    problem = metrics["agent_metrics"]["inspect/metrics_error"]
    assert metrics["key_metrics"]["inspect/metrics_error"] == problem
    assert "ModuleNotFoundError" in problem and MISSING in problem
    assert f"Add the package that provides {MISSING!r} to worker_packages" in problem


def test_samples_reach_inspect_in_dataset_order_whatever_order_the_rows_were_written_in(tmp_path: Path, monkeypatch):
    import asyncio
    import json
    import random

    import environment_servers.inspect.app as app_module

    sent: list[dict[str, Any]] = []

    def worker(python, command, settings, *, home, timeout_s=None):
        request = json.loads(Path(settings["request_path"]).read_text())
        sent.append(
            {run: [(sample["id"], sample["epoch"]) for sample in samples] for run, samples in request["runs"].items()}
        )
        return [{"type": "metrics", "task": "toy", "runs": {run: [] for run in request["runs"]}}]

    monkeypatch.setattr(app_module, "run_worker_command", worker)
    rows = [
        {
            "task": toy_ref("toy"),
            "task_args": {},
            "sample_id": f"q{index}",
            "inspect_header": "digest",
            "inspect_samples": [{"id": f"q{index}", "epoch": epoch, "scores": {}} for epoch in (1, 2)],
            "_ng_task_index": index,
            "_ng_rollout_index": repeat,
        }
        for repeat in (0, 1)
        for index in range(12)
    ]
    with live_server(tmp_path, worker_python=Path("/unused/python")) as live:
        headers = tmp_path / "artifacts" / "headers"
        headers.mkdir(parents=True, exist_ok=True)
        (headers / "digest.json").write_text("{}")
        for seed in (1, 2):
            shuffled = rows[:]
            random.Random(seed).shuffle(shuffled)
            asyncio.run(live.server.task_metrics(shuffled))

    # As episodes finish, rows are written in any order; Inspect is always handed the dataset's order, per repeat.
    # Sample by sample, each sample's epochs in order.
    in_order = [(f"q{index}", epoch) for index in range(12) for epoch in (1, 2)]
    assert sent == [{"0": in_order, "1": in_order}] * 2
