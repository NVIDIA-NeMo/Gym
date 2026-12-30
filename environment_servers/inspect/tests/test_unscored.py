# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A sample whose scorer returns no value: masked as Inspect leaves it out, and counted as Inspect counts it."""

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from environment_servers.inspect.app import _NoRewardScore, _unscored_values, _with_unscored_values
from environment_servers.inspect.tests.conftest import (
    TOY_TASKS,
    live_server,
    prepare,
    requires_worker,
    toy_ref,
    worker_python,
)
from environment_servers.inspect.tests.stub_model_server import StubModelServer


JUDGE = {"type": "responses_api_models", "name": "judge_model"}
COUNT = 12
SCORER = "model_graded_qa"
PREFIX = f"inspect/toy_unreadable_grades/{SCORER}"
# Inspect's number for a grade: C is 1, I is 0.
GRADES = {"C": 1.0, "I": 0.0}


def _plain_inspect(tmp_path: Path) -> dict[str, Any]:
    """The toy task run by Inspect alone against a stub endpoint that gives the same answers to the same prompts."""
    stub = StubModelServer().start()
    try:
        environment = {name: value for name, value in os.environ.items() if not name.lower().endswith("_proxy")} | {
            "NO_PROXY": "127.0.0.1"
        }
        done = subprocess.run(
            [
                str(worker_python()),
                str(TOY_TASKS.parent / "plain_inspect_eval.py"),
                str(TOY_TASKS),
                "toy_unreadable_grades",
                json.dumps({"count": COUNT}),
                stub.url,
                str(tmp_path / "plain_inspect_logs"),
            ],
            capture_output=True,
            cwd=tmp_path,
            env=environment,
            timeout=600,
        )
    finally:
        stub.stop()
    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")[-2000:]
    return json.loads(done.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])


def _rows_for_metrics(replies: list[tuple[int, Any]]) -> list[dict[str, Any]]:
    return [
        {**reply["result"], "_ng_task_index": index, "_ng_rollout_index": 0}
        for index, (_, reply) in enumerate(replies)
    ]


@requires_worker
def test_an_unscored_sample_is_masked_and_inspects_metrics_and_unscored_count_equal_plain_inspect(tmp_path: Path):
    plain = _plain_inspect(tmp_path)
    unscored_ids = {sample for sample, scores in plain["samples"].items() if scores[SCORER] is None}
    # The stub leaves some samples without a grade and grades the others, or the test compares nothing.
    assert 0 < len(unscored_ids) < COUNT
    rows = prepare(tmp_path, toy_ref("toy_unreadable_grades"), task_args={"count": COUNT})["rows"]

    with live_server(tmp_path, model_roles={"grader": JUDGE}) as live:
        replies = live.run_all(rows)
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": _rows_for_metrics(replies)})

    # No episode failed: an unscored sample is a result.
    assert [code for code, _ in replies] == [200] * COUNT
    assert all(reply.get("failure") is None for _, reply in replies)
    results = {str(reply["result"]["sample_id"]): reply["result"] for _, reply in replies}
    assert {sample for sample, result in results.items() if result["mask_sample"]} == unscored_ids
    for sample, result in results.items():
        if sample in unscored_ids:
            assert result["failure_kind"] == "inspect:unscored"
            # No reward at all, so Gym counts the row as unscored and not as a zero.
            assert "reward" not in result
            assert result["reward_scorer"] == SCORER
            # The scorer's own account of why, and the sample as Inspect recorded it, are kept.
            [entry] = result["inspect_unscored"]
            assert entry["scorer"] == SCORER and entry["key"] is None and entry["reason"] == "grader_failed"
            assert entry["explanation"] == "Grade not found in model output: I cannot decide."
            assert "grader_failed" in result["failure_reason"] and "I cannot decide." in result["failure_reason"]
            assert len(result["inspect_samples"]) == 1 and SCORER in result["inspect_scores"]
        else:
            assert result["failure_kind"] is None and result["inspect_unscored"] == []
            assert result["reward"] == GRADES[plain["samples"][sample][SCORER]]

    assert status == 200
    found = metrics["agent_metrics"]
    expected = plain["scores"][SCORER]
    assert found[f"{PREFIX}/unscored_samples"] == expected["unscored_samples"] == len(unscored_ids)
    assert found[f"{PREFIX}/accuracy"] == pytest.approx(expected["metrics"]["accuracy"])
    assert found[f"{PREFIX}/stderr"] == pytest.approx(expected["metrics"]["stderr"])
    # Inspect's accuracy is over the scored samples only, as is Gym's mean reward.
    scored = [result["reward"] for sample, result in results.items() if sample not in unscored_ids]
    assert found[f"{PREFIX}/accuracy"] == pytest.approx(sum(scored) / len(scored))
    assert found["mean/reward"] == pytest.approx(sum(scored) / len(scored))


@requires_worker
def test_reward_if_unscored_gives_an_unscored_sample_that_reward_and_leaves_inspects_metrics_alone(tmp_path: Path):
    plain = _plain_inspect(tmp_path)
    unscored_ids = {sample for sample, scores in plain["samples"].items() if scores[SCORER] is None}
    rows = prepare(tmp_path, toy_ref("toy_unreadable_grades"), task_args={"count": COUNT})["rows"]

    with live_server(tmp_path, model_roles={"grader": JUDGE}, reward_if_unscored=0.25) as live:
        replies = live.run_all(rows)
        _, metrics = live.post("/aggregate_metrics", {"verify_responses": _rows_for_metrics(replies)})

    results = {str(reply["result"]["sample_id"]): reply["result"] for _, reply in replies}
    assert len(results) == COUNT and not any(result["mask_sample"] for result in results.values())
    for sample in unscored_ids:
        result = results[sample]
        assert result["reward"] == 0.25 and result["failure_kind"] is None
        assert any("reward_if_unscored=0.25 is the reward" in notice for notice in result["notices"])
        assert [entry["reason"] for entry in result["inspect_unscored"]] == ["grader_failed"]
    found = metrics["agent_metrics"]
    # Gym's mean counts the sample with the configured reward; Inspect still leaves it out and counts it.
    assert found["mean/reward"] == pytest.approx(sum(result["reward"] for result in results.values()) / COUNT)
    expected = plain["scores"][SCORER]
    assert found[f"{PREFIX}/accuracy"] == pytest.approx(expected["metrics"]["accuracy"])
    assert found[f"{PREFIX}/unscored_samples"] == len(unscored_ids)


@requires_worker
def test_a_reward_scorer_the_sample_does_not_have_still_fails_the_episode(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 1})["rows"]

    with live_server(tmp_path, reward_scorer="no_such_scorer", reward_if_unscored=0.5) as live:
        status, reply = live.run(rows[0])

    assert status == 200
    assert reply.get("result") is None
    assert reply["failure"]["failure_kind"] == "inspect:sample_error"
    assert reply["failure"]["terminal"] is True
    assert "names no scorer of the sample; its scorers are ['includes']" in reply["failure"]["failure_reason"]


def test_the_reward_is_unscored_only_where_inspect_holds_nan_and_anything_else_missing_is_an_error(tmp_path: Path):
    nan = float("nan")
    with live_server(tmp_path) as live:
        select = live.server.select_reward
        assert select({"first": 0.5, "second": nan}) == (0.5, "first")
        assert select({"first": nan, "second": 1.0}) == (None, "first")
        assert select({"several": {"a": nan, "b": 1.0}}) == (None, "several/a")
        with pytest.raises(_NoRewardScore, match="The sample has no scores"):
            select({})
        # A value Inspect's rule could not turn into a number is not an unscored sample.
        with pytest.raises(_NoRewardScore, match="is not a number \\(NoneType\\)"):
            select({"first": None})
    with live_server(tmp_path, reward_scorer="several/b") as live:
        select = live.server.select_reward
        assert select({"several": {"a": nan, "b": 1.0}}) == (1.0, "several/b")
        assert select({"several": {"a": 1.0, "b": nan}}) == (None, "several/b")
        # NaN in place of the whole value: unscored, whichever key was asked for.
        assert select({"several": nan}) == (None, "several")
        with pytest.raises(_NoRewardScore, match="has no value 'b'; its values are \\['a'\\]"):
            select({"several": {"a": 1.0}})
        with pytest.raises(_NoRewardScore, match="returns one value, not several"):
            select({"several": 1.0})
        with pytest.raises(_NoRewardScore, match="names no scorer of the sample"):
            select({"other": 1.0})


def test_unscored_values_are_found_and_put_back_per_epoch_key_and_list_position():
    nan = float("nan")
    epochs = [
        {
            "epoch": 1,
            "sample": {
                "epoch": 1,
                "scores": {
                    "whole": {"value": nan, "reason": "grader_failed", "explanation": "no grade"},
                    "keyed": {"value": {"a": 1.0, "b": nan}, "reason": None, "explanation": None},
                    "listed": {"value": [0.5, nan]},
                    "fine": {"value": 1.0},
                },
            },
        },
        {"epoch": 2, "sample": {"epoch": 2, "scores": {"whole": {"value": 1.0}, "keyed": {"value": {"a": nan}}}}},
    ]

    found = _unscored_values(epochs)

    assert [(entry["epoch"], entry["scorer"], entry["key"]) for entry in found] == [
        (1, "whole", None),
        (1, "keyed", "b"),
        (1, "listed", "1"),
        (2, "keyed", "a"),
    ]
    assert found[0]["reason"] == "grader_failed" and found[0]["explanation"] == "no grade"
    # As the row is written: JSON has no NaN, so the values are null there.
    row = json.loads(json.dumps({"inspect_samples": [epoch["sample"] for epoch in epochs]}).replace("NaN", "null"))
    row["inspect_unscored"] = found

    first, second = _with_unscored_values(row)

    assert math.isnan(first["scores"]["whole"]["value"])
    assert first["scores"]["keyed"]["value"]["a"] == 1.0 and math.isnan(first["scores"]["keyed"]["value"]["b"])
    assert first["scores"]["listed"]["value"][0] == 0.5 and math.isnan(first["scores"]["listed"]["value"][1])
    assert first["scores"]["fine"]["value"] == 1.0
    assert second["scores"]["whole"]["value"] == 1.0 and math.isnan(second["scores"]["keyed"]["value"]["a"])
    # The row itself is left as it was.
    assert row["inspect_samples"][0]["scores"]["whole"]["value"] is None
