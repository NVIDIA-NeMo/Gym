# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metric names: every task definition and every epoch reducer in the rows keeps its own metrics and counts."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

import environment_servers.inspect.app as app_module
from environment_servers.inspect.tests.conftest import expected_reward, live_server, prepare, requires_worker
from nemo_gym.data.tasks.inspect import parse_ref


TASKS = Path(__file__).parent / "fixtures" / "metric_identity_tasks.py"


def _ref(name: str) -> str:
    return f"inspect:{TASKS}@{name}"


def _label(reference: str, task_args: dict[str, Any]) -> str:
    """How rows of several task definitions name one of them: its taskset, without the prefix."""
    return parse_ref(reference).taskset(task_args).removeprefix("inspect:")


def _inspect_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in metrics["agent_metrics"].items() if name.startswith("inspect/")}


@requires_worker
def test_two_argument_variants_of_a_task_each_keep_their_metrics_whatever_the_row_order(tmp_path: Path):
    variants = [{"correct": True}, {"correct": False}]
    prepared = [
        prepare(tmp_path / f"variant{position}", _ref("toy_fixed"), task_args=task_args)["rows"]
        for position, task_args in enumerate(variants)
    ]

    with live_server(tmp_path) as live:
        replies = live.run_all(prepared[0] + prepared[1])
        assert [status for status, _ in replies] == [200] * 4
        rows = [
            {**reply["result"], "_ng_task_index": index, "_ng_rollout_index": 0}
            for index, (_, reply) in enumerate(replies)
        ]
        in_order = live.post("/aggregate_metrics", {"verify_responses": rows})[1]
        reversed_order = live.post("/aggregate_metrics", {"verify_responses": rows[::-1]})[1]

    always, never = (_label(_ref("toy_fixed"), task_args) for task_args in variants)
    assert always != never
    for metrics in (in_order, reversed_order):
        found = _inspect_metrics(metrics)
        assert found[f"inspect/{always}/fixed/accuracy"] == 1.0
        assert found[f"inspect/{never}/fixed/accuracy"] == 0.0
        assert found[f"inspect/{always}/fixed/unscored_samples"] == 0.0
        assert found[f"inspect/{never}/fixed/unscored_samples"] == 0.0
        # The short name stands for both variants, so nothing is published under it.
        assert not [name for name in found if name.startswith("inspect/toy_fixed/")]
        assert metrics["key_metrics"][f"inspect/{never}/fixed/accuracy"] == 0.0
    assert _inspect_metrics(in_order) == _inspect_metrics(reversed_order)


def _computed_by(accuracies: dict[tuple[str, str], float], monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the metrics worker: each (package, header) group gets the accuracy listed for it."""

    def worker(
        python: Path, command: str, settings: dict[str, Any], *, home: Path, timeout_s: float | None = None
    ) -> list[dict[str, Any]]:
        request = json.loads(Path(settings["request_path"]).read_text())
        value = accuracies[(settings["task"]["package"], request["header"]["name"])]
        scores = [{"scorer": "match", "reducer": None, "unscored_samples": 1, "metrics": {"accuracy": value}}]
        return [
            {"type": "metrics", "task": settings["task"]["name"], "runs": {run: scores for run in request["runs"]}}
        ]

    monkeypatch.setattr(app_module, "run_worker_command", worker)


def _package_rows(package: str, header: str, *, load_seed: int = 0, first: int = 0) -> list[dict[str, Any]]:
    return [
        {
            "task": f"inspect:{package}/quiz",
            "task_args": {},
            "sample_id": f"q{index}",
            "inspect_header": header,
            "inspect_run": {"load_seed": load_seed},
            "inspect_samples": [{"id": f"q{index}", "epoch": 1, "scores": {}}],
            "_ng_task_index": index,
            "_ng_rollout_index": 0,
        }
        for index in range(first, first + 2)
    ]


def _task_metrics(tmp_path: Path, rows: list[dict[str, Any]]) -> list[dict[int, dict[str, float]]]:
    """The task metrics of ``rows`` as written and reversed, with a recorded header per ``inspect_header``."""
    with live_server(tmp_path, worker_python=Path("/unused/python")) as live:
        headers = tmp_path / "artifacts" / "headers"
        headers.mkdir(parents=True, exist_ok=True)
        for name in {row["inspect_header"] for row in rows}:
            (headers / f"{name}.json").write_text(json.dumps({"name": name}))
        return [asyncio.run(live.server.task_metrics(order)) for order in (rows, rows[::-1])]


def test_tasks_of_one_name_from_two_packages_each_keep_their_metrics_whatever_the_row_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _computed_by({("first_evals", "one"): 0.25, ("second_evals", "two"): 0.75}, monkeypatch)
    rows = _package_rows("first_evals", "one") + _package_rows("second_evals", "two")

    in_order, reversed_order = _task_metrics(tmp_path, rows)

    assert in_order == reversed_order
    assert in_order == {
        0: {
            "inspect/first_evals/quiz/match/accuracy": 0.25,
            "inspect/first_evals/quiz/match/unscored_samples": 1.0,
            "inspect/second_evals/quiz/match/accuracy": 0.75,
            "inspect/second_evals/quiz/match/unscored_samples": 1.0,
        }
    }


def test_one_task_loaded_two_ways_keeps_the_metrics_of_each_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The same reference and arguments under two headers, as when rows of two load seeds are scored together.
    _computed_by({("first_evals", "0123456789abcdef"): 0.25, ("first_evals", "fedcba9876543210"): 0.75}, monkeypatch)
    rows = _package_rows("first_evals", "0123456789abcdef", load_seed=1) + _package_rows(
        "first_evals", "fedcba9876543210", load_seed=2
    )

    in_order, reversed_order = _task_metrics(tmp_path, rows)

    assert in_order == reversed_order
    assert in_order[0]["inspect/first_evals/quiz@01234567/match/accuracy"] == 0.25
    assert in_order[0]["inspect/first_evals/quiz@fedcba98/match/accuracy"] == 0.75
    assert len(in_order[0]) == 4


def test_two_load_seeds_that_recorded_one_header_keep_the_rows_of_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    handed: list[list[str]] = []

    def worker(
        python: Path, command: str, settings: dict[str, Any], *, home: Path, timeout_s: float | None = None
    ) -> list[dict[str, Any]]:
        request = json.loads(Path(settings["request_path"]).read_text())
        handed.append([sample["id"] for sample in request["runs"]["0"]])
        scores = [{"scorer": "match", "reducer": None, "unscored_samples": 0, "metrics": {"n": 2.0}}]
        return [{"type": "metrics", "task": "quiz", "runs": {"0": scores}}]

    monkeypatch.setattr(app_module, "run_worker_command", worker)
    rows = _package_rows("first_evals", "samedigest", load_seed=1) + _package_rows(
        "first_evals", "samedigest", load_seed=2, first=2
    )

    in_order, reversed_order = _task_metrics(tmp_path, rows)

    # All four rows are scored, two per load seed, whatever order they came in.
    assert sorted(handed) == [["q0", "q1"], ["q0", "q1"], ["q2", "q3"], ["q2", "q3"]]
    assert in_order == reversed_order


def test_a_run_continued_with_another_worker_setting_has_one_set_of_metrics_over_all_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # The first two samples ran before the run was continued with, say, another timeout or from another folder:
    # the continued run recorded another header for the same task, arguments and load seed.
    handed: list[dict[str, Any]] = []

    def worker(
        python: Path, command: str, settings: dict[str, Any], *, home: Path, timeout_s: float | None = None
    ) -> list[dict[str, Any]]:
        request = json.loads(Path(settings["request_path"]).read_text())
        handed.append(request)
        count = float(len(request["runs"]["0"]))
        scores = [{"scorer": "match", "reducer": None, "unscored_samples": 0, "metrics": {"n": count}}]
        return [{"type": "metrics", "task": "quiz", "runs": {"0": scores}}]

    monkeypatch.setattr(app_module, "run_worker_command", worker)
    rows = _package_rows("first_evals", "0123456789abcdef") + _package_rows("first_evals", "fedcba9876543210", first=2)

    in_order, reversed_order = _task_metrics(tmp_path, rows)

    # One call per aggregation, over all four samples in dataset order, under the task's short name.
    assert [[sample["id"] for sample in request["runs"]["0"]] for request in handed] == [["q0", "q1", "q2", "q3"]] * 2
    assert in_order == reversed_order == {0: {"inspect/quiz/match/n": 4.0, "inspect/quiz/match/unscored_samples": 0.0}}


def test_one_task_definition_keeps_its_short_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _computed_by({("first_evals", "one"): 0.25}, monkeypatch)

    in_order, _ = _task_metrics(tmp_path, _package_rows("first_evals", "one"))

    assert in_order == {0: {"inspect/quiz/match/accuracy": 0.25, "inspect/quiz/match/unscored_samples": 1.0}}


@requires_worker
def test_a_task_with_two_epoch_reducers_keeps_the_metrics_of_both(tmp_path: Path):
    count = 6
    rows = prepare(tmp_path, _ref("toy_two_reducers"), task_args={"count": count})["rows"]

    with live_server(tmp_path, max_workers=2) as live:
        replies = live.run_all(rows)
        results = [
            {**reply["result"], "_ng_task_index": index, "_ng_rollout_index": 0}
            for index, (_, reply) in enumerate(replies)
        ]
        metrics = live.post("/aggregate_metrics", {"verify_responses": results})[1]

    attempts = [
        [expected_reward(f"Say the word output. ({index}) attempt {epoch}") for epoch in (1, 2)]
        for index in range(count)
    ]
    best = sum(max(pair) for pair in attempts) / count
    mean = sum(sum(pair) / 2 for pair in attempts) / count
    assert best != mean
    found = _inspect_metrics(metrics)
    assert found["inspect/toy_two_reducers/includes/max/accuracy"] == pytest.approx(best)
    assert found["inspect/toy_two_reducers/includes/mean/accuracy"] == pytest.approx(mean)
    assert found["inspect/toy_two_reducers/includes/max/unscored_samples"] == 0.0
    assert found["inspect/toy_two_reducers/includes/mean/unscored_samples"] == 0.0
    # Neither reducer's metrics are published as the task's one set.
    assert "inspect/toy_two_reducers/includes/accuracy" not in found
    # The reward is still the first reducer's value.
    assert [reply["result"]["reward"] for _, reply in replies] == [max(pair) for pair in attempts]


def test_a_definition_whose_metrics_cannot_be_computed_leaves_the_other_definitions_theirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _computed_by({("first_evals", "one"): 0.25}, monkeypatch)
    # The second definition is a task file the run no longer lists, so its task cannot be loaded.
    gone = [{**row, "task": "inspect:quiz@0123abcd/quiz"} for row in _package_rows("unused", "two")]
    rows = _package_rows("first_evals", "one") + gone

    with live_server(tmp_path, worker_python=Path("/unused/python"), source_file_path=[]) as live:
        headers = tmp_path / "artifacts" / "headers"
        headers.mkdir(parents=True, exist_ok=True)
        for name in ("one", "two"):
            (headers / f"{name}.json").write_text(json.dumps({"name": name}))
        problems: list[str] = []
        found = asyncio.run(live.server.task_metrics(rows, problems))

    assert found == {
        0: {
            "inspect/first_evals/quiz/match/accuracy": 0.25,
            "inspect/first_evals/quiz/match/unscored_samples": 1.0,
        }
    }
    (problem,) = problems
    assert problem.startswith("inspect:quiz@0123abcd/quiz:") and "lists no file" in problem
    # Nothing of the definition that could not be computed is left on disk.
    workers = tmp_path / "artifacts" / "workers"
    assert not workers.exists() or list(workers.iterdir()) == []
