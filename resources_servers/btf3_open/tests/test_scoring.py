# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest

from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME
from nemo_gym.core import NeMoGymResponse

from ..app import run_metrics
from ..scoring import (
    ACCEPTED_FORECAST,
    average_repeats,
    bootstrap_interval,
    brier,
    first_accepted_forecast,
    summarize,
)


# BTF-3 open's resolutions: 67 of the 216 questions resolved YES. Only the counts are kept here, not the rows.
YES, NO = 67, 149


def _output(*items: tuple[str, dict, str]) -> list:
    """Response output items for (tool name, arguments, tool output) calls, in order."""
    output = []
    for n, (name, arguments, text) in enumerate(items):
        output.append(
            {
                "type": "function_call",
                "id": f"fc{n}",
                "call_id": f"call{n}",
                "name": name,
                "arguments": json.dumps(arguments),
                "status": "completed",
            }
        )
        output.append({"type": "function_call_output", "call_id": f"call{n}", "output": text})
    response = NeMoGymResponse.model_validate(
        {
            "id": "r",
            "created_at": 0,
            "model": "m",
            "object": "response",
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    )
    return response.output


def _records(probability: float) -> list[dict]:
    resolutions = [1.0] * YES + [0.0] * NO
    return [
        {"question_id": f"q{i}", "brier": brier(probability, y), "searches": 0, "reads": 0}
        for i, y in enumerate(resolutions)
    ]


def test_brier_is_the_squared_error() -> None:
    assert brier(0.8, 1.0) == pytest.approx(0.04)
    assert brier(0.8, 0.0) == pytest.approx(0.64)
    assert brier(0.5, 1.0) == brier(0.5, 0.0) == 0.25


def test_always_half_scores_a_quarter_and_always_31_percent_scores_the_leaderboards_0_214() -> None:
    assert summarize(_records(0.5), expected_questions=216)["brier"] == pytest.approx(0.25)
    # The BTF-3 open leaderboard's "always forecast 31%" row: 0.214.
    assert round(summarize(_records(0.31), expected_questions=216)["brier"], 3) == 0.214


def test_questions_without_a_forecast_count_as_a_quarter_in_the_second_mean() -> None:
    records = [
        {"question_id": "a", "brier": 0.0, "searches": 2, "reads": 1},
        {"question_id": "b", "brier": None, "searches": 4, "reads": 3},
    ]
    metrics = summarize(records, expected_questions=4)
    assert (metrics["scored"], metrics["failed"], metrics["missing"]) == (1, 1, 2)
    assert metrics["brier"] == 0.0
    assert metrics["brier/failed_as_0.25"] == pytest.approx(0.75 / 4)
    assert (metrics["searches_per_question"], metrics["reads_per_question"]) == (3.0, 2.0)


def test_the_interval_is_the_leaderboards_bootstrap() -> None:
    scores = np.random.default_rng(7).random(216) ** 2
    # INTEGRATING.md section 7, as the leaderboard computes it.
    idx = np.random.default_rng(0).integers(0, len(scores), (5000, len(scores)))
    expected = np.percentile(scores[idx].mean(1), [2.5, 97.5])
    assert bootstrap_interval(scores.tolist()) == pytest.approx(tuple(expected))


def test_the_first_accepted_forecast_counts() -> None:
    refused = json.dumps({"error": "binary questions need `probability` in [0, 1]"})
    output = _output(
        ("search", {"query": "q"}, "[]"),
        ("submit_forecast", {"probability": 1.5}, refused),
        ("submit_forecast", {"probability": "0.3", "rationale": "r"}, ACCEPTED_FORECAST),
        ("submit_forecast", {"probability": 0.9}, ACCEPTED_FORECAST),
    )
    assert first_accepted_forecast(output) == 0.3


def test_no_accepted_forecast_is_none() -> None:
    refused = json.dumps({"error": "binary questions need `probability` in [0, 1]"})
    assert first_accepted_forecast(_output(("submit_forecast", {"probability": 2}, refused))) is None
    # The accepted text from another tool is not a forecast.
    assert first_accepted_forecast(_output(("search", {"query": "q"}, ACCEPTED_FORECAST))) is None


def test_repeats_are_averaged_per_question_and_reported_one_by_one() -> None:
    def rollout(question_id: str, score: float | None, repeat: int) -> dict:
        metadata = {"question_id": question_id, "release_questions": 2}
        return {
            "verifier_metadata": metadata,
            "brier": score,
            "searches": 1,
            "reads": 0,
            "turns": 3,
            ROLLOUT_INDEX_KEY_NAME: repeat,
        }

    rollouts = [rollout("a", 0.1, 0), rollout("a", 0.3, 1), rollout("b", None, 0), rollout("b", 0.5, 1)]
    averaged = average_repeats([{**r, "question_id": r["verifier_metadata"]["question_id"]} for r in rollouts])
    assert {r["question_id"]: r["brier"] for r in averaged} == pytest.approx({"a": 0.2, "b": 0.5})
    metrics = run_metrics(rollouts)
    assert metrics["brier"] == pytest.approx(0.35)
    assert (metrics["brier/repeat_0"], metrics["brier/repeat_1"]) == pytest.approx((0.1, 0.4))
    assert metrics["turns_per_question"] == 3


def test_the_interval_does_not_depend_on_the_order_rollouts_were_collected_in() -> None:
    scores = (np.random.default_rng(3).random(216) ** 2).tolist()
    rollouts = [
        {
            "verifier_metadata": {"question_id": f"q{i}", "release_questions": 216},
            "brier": score,
            "searches": 0,
            "reads": 0,
            TASK_INDEX_KEY_NAME: i,
        }
        for i, score in enumerate(scores)
    ]
    shuffled = [rollouts[i] for i in np.random.default_rng(5).permutation(216)]
    # Upstream resamples in the release's order, which the task index gives.
    assert (run_metrics(shuffled)["brier/ci95_low"], run_metrics(shuffled)["brier/ci95_high"]) == pytest.approx(
        bootstrap_interval(scores)
    )
