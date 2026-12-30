# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A task metric is reported across repeats only when every repeat of the rows has a value for it."""

import json
from pathlib import Path
from typing import Any

import pytest

import environment_servers.inspect.app as app_module
from environment_servers.inspect.tests.conftest import live_server, prepare, requires_worker, toy_ref


ACCURACY, STDERR = "inspect/toy/includes/accuracy", "inspect/toy/includes/stderr"


def _published(metrics: dict[str, Any], name: str) -> list[str]:
    """Every aggregate key that reports ``name``, alone or as a statistic across repeats."""
    return [key for key in {**metrics["key_metrics"], **metrics["agent_metrics"]} if key.endswith(name)]


@requires_worker
def test_a_repeat_with_every_sample_masked_keeps_the_other_repeats_metrics_from_standing_for_the_run(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 3})["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        results = []
        for repeat in (0, 1):
            for index, row in enumerate(rows):
                _, reply = live.run(row, f"r{index}-{repeat}")
                results.append({**reply["result"], "_ng_task_index": index, "_ng_rollout_index": repeat})
        # Every sample of the second repeat had a failed model call, so that repeat measured nothing.
        results[3:] = [{**row, "mask_sample": True, "failure_kind": "model_request_error"} for row in results[3:]]
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": results})

    assert status == 200
    # The first repeat's accuracy and standard error are not published as the run's, under any key.
    assert _published(metrics, ACCURACY) == []
    assert _published(metrics, STDERR) == []
    explanation = metrics["agent_metrics"]["inspect/metrics_incomplete"]
    assert metrics["key_metrics"]["inspect/metrics_incomplete"] == explanation
    assert "repeat 1" in explanation
    assert ACCURACY in explanation and STDERR in explanation
    # Gym's own statistics still cover the rows that were measured.
    assert "mean/reward" in metrics["agent_metrics"]


def _metrics_per_repeat(per_repeat: dict[str, dict[str, float]], monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the metrics worker: each repeat it is handed gets the metrics listed for it."""

    def worker(
        python: Path, command: str, settings: dict[str, Any], *, home: Path, timeout_s: float | None = None
    ) -> list[dict[str, Any]]:
        request = json.loads(Path(settings["request_path"]).read_text())
        runs = {
            run: [{"scorer": "includes", "reducer": None, "unscored_samples": 0, "metrics": per_repeat[run]}]
            for run in request["runs"]
        }
        return [{"type": "metrics", "task": "toy", "runs": runs}]

    monkeypatch.setattr(app_module, "run_worker_command", worker)


def _aggregate(tmp_path: Path, repeats: int) -> dict[str, Any]:
    rows = [
        {
            "task": toy_ref("toy"),
            "task_args": {},
            "sample_id": f"q{index}",
            "reward": 1.0,
            "inspect_header": "digest",
            "inspect_samples": [{"id": f"q{index}", "epoch": 1, "scores": {}}],
            "_ng_task_index": index,
            "_ng_rollout_index": repeat,
        }
        for repeat in range(repeats)
        for index in range(2)
    ]
    with live_server(tmp_path, worker_python=Path("/unused/python")) as live:
        headers = tmp_path / "artifacts" / "headers"
        headers.mkdir(parents=True, exist_ok=True)
        (headers / "digest.json").write_text("{}")
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": rows})
    assert status == 200
    return metrics


def test_metrics_every_repeat_has_are_reported_across_repeats_without_a_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _metrics_per_repeat({"0": {"accuracy": 0.25}, "1": {"accuracy": 0.75}}, monkeypatch)

    metrics = _aggregate(tmp_path, repeats=2)

    assert metrics["key_metrics"][ACCURACY] == pytest.approx(0.5)
    assert "inspect/metrics_incomplete" not in metrics["agent_metrics"]
    assert "inspect/metrics_incomplete" not in metrics["key_metrics"]


def test_a_metric_one_repeat_lacks_is_left_out_with_a_note_and_the_others_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _metrics_per_repeat({"0": {"accuracy": 0.25, "g1": 1.0}, "1": {"accuracy": 0.75}}, monkeypatch)

    metrics = _aggregate(tmp_path, repeats=2)

    assert metrics["key_metrics"][ACCURACY] == pytest.approx(0.5)
    assert _published(metrics, "inspect/toy/includes/g1") == []
    explanation = metrics["agent_metrics"]["inspect/metrics_incomplete"]
    assert "inspect/toy/includes/g1" in explanation and "repeat 1" in explanation
    assert ACCURACY not in explanation


def test_a_run_whose_every_sample_was_masked_says_that_no_task_metric_is_reported(tmp_path: Path):
    rows = [
        {
            "task": toy_ref("toy"),
            "task_args": {},
            "sample_id": f"q{index}",
            "mask_sample": True,
            "failure_kind": "model_request_error",
            "inspect_header": "digest",
            "inspect_samples": [{"id": f"q{index}", "epoch": 1, "scores": {}}],
            "_ng_task_index": index,
            # Rows that carry no repeat number are one repeat.
            "_ng_rollout_index": None,
        }
        for index in range(2)
    ]
    with live_server(tmp_path, worker_python=Path("/unused/python")) as live:
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": rows})

    assert status == 200
    # Without the note the aggregate would read as that of a task that defines no metric.
    assert not [name for name in metrics["agent_metrics"] if name.startswith("inspect/toy/")]
    assert "inspect/metrics_error" not in metrics["agent_metrics"]
    explanation = metrics["agent_metrics"]["inspect/metrics_incomplete"]
    assert metrics["key_metrics"]["inspect/metrics_incomplete"] == explanation
    assert "No Inspect task metric is reported" in explanation and "masked" in explanation


@requires_worker
def test_a_task_whose_scorer_defines_no_metric_is_not_said_to_have_every_sample_masked(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_scorer_without_metrics"))["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        results = [
            {**live.run(row, f"r{index}")[1]["result"], "_ng_task_index": index, "_ng_rollout_index": 0}
            for index, row in enumerate(rows)
        ]
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": results})

    assert status == 200
    assert [row["mask_sample"] for row in results] == [False, False]
    # The samples counted; the task simply has no metric of its own to report.
    assert "inspect/metrics_incomplete" not in metrics["agent_metrics"]
    assert "inspect/metrics_error" not in metrics["agent_metrics"]
