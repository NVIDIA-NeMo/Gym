# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from nemo_gym.client import ServerClient
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME, AggregateMetricsRequest
from nemo_gym.core import NeMoGymResponse

from ..app import (
    REFUSED_BEFORE_TOOLS,
    Btf3OpenResourcesServer,
    Btf3OpenResourcesServerConfig,
    _ran,
    run_metrics,
)
from ..scoring import (
    ACCEPTED_FORECAST,
    RolloutRecord,
    bootstrap_interval,
    brier,
    count_calls,
    first_accepted_forecast,
    summarize,
    tool_calls,
)


# BTF-3 open's resolutions: 67 of the 216 questions resolved YES. Only the counts are kept here, not the rows.
YES, NO = 67, 149


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "type": "function_call",
        "id": f"fc-{call_id}-{name}",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
        "status": "completed",
    }


def _result(call_id: str, text: str) -> dict:
    return {"type": "function_call_output", "call_id": call_id, "output": text}


def _response_output(items: list[dict]) -> list:
    response = NeMoGymResponse.model_validate(
        {
            "id": "r",
            "created_at": 0,
            "model": "m",
            "object": "response",
            "output": items,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    )
    return response.output


def _output(*calls: tuple[str, dict, str | None]) -> list:
    """Output items for (tool name, arguments, tool output) calls in order; an output of None leaves the call unanswered."""
    items = []
    for n, (name, arguments, text) in enumerate(calls):
        items.append(_call(f"call{n}", name, arguments))
        if text is not None:
            items.append(_result(f"call{n}", text))
    return _response_output(items)


def _record(release_index: int, score: float | None, *, repeat: int = 0, searches: int = 0) -> RolloutRecord:
    return RolloutRecord(
        question_id=f"q{release_index}",
        release_index=release_index,
        repeat=repeat,
        brier=score,
        searches=searches,
        reads=0,
        turns=None,
    )


def _always(probability: float) -> list[RolloutRecord]:
    resolutions = [1.0] * YES + [0.0] * NO
    return [_record(i, brier(probability, y)) for i, y in enumerate(resolutions)]


def test_brier_is_the_squared_error() -> None:
    assert brier(0.8, 1.0) == pytest.approx(0.04)
    assert brier(0.8, 0.0) == pytest.approx(0.64)
    assert brier(0.5, 1.0) == brier(0.5, 0.0) == 0.25


def test_always_half_scores_a_quarter_and_always_31_percent_scores_the_leaderboards_0_214() -> None:
    assert summarize(_always(0.5), release_questions=216)["brier"] == pytest.approx(0.25)
    # The BTF-3 open leaderboard's "always forecast 31%" row: 0.214.
    assert round(summarize(_always(0.31), release_questions=216)["brier"], 3) == 0.214


def test_questions_without_a_forecast_count_as_a_quarter_in_the_second_mean() -> None:
    metrics = summarize([_record(0, 0.0, searches=2), _record(1, None, searches=4)], release_questions=4)
    counts = (metrics["forecast/accepted_total"], metrics["forecast/none_total"], metrics["forecast/missing_total"])
    assert counts == (1, 1, 2)
    assert metrics["brier"] == 0.0
    assert metrics["brier/no_forecast_as_0.25"] == pytest.approx(0.75 / 4)
    assert metrics["searches_per_question"] == 3.0


def test_with_repeats_a_repeat_without_a_forecast_still_counts_a_quarter() -> None:
    # Question 0: one repeat at 0.1, one without a forecast. Question 1: both repeats at 0.3. Question 2: never run.
    records = [_record(0, 0.1), _record(0, None, repeat=1), _record(1, 0.3), _record(1, 0.3, repeat=1)]
    metrics = summarize(records, release_questions=3)
    counts = (metrics["forecast/accepted_total"], metrics["forecast/none_total"], metrics["forecast/missing_total"])
    assert counts == (3, 1, 2)
    assert metrics["brier"] == pytest.approx((0.1 + 0.3) / 2)
    assert metrics["brier/no_forecast_as_0.25"] == pytest.approx(((0.1 + 0.25) / 2 + 0.3 + 0.25) / 3)
    assert (metrics["brier/repeat_0"], metrics["brier/repeat_1"]) == pytest.approx((0.2, 0.3))


def test_the_interval_is_the_leaderboards_bootstrap_in_release_order() -> None:
    scores = np.random.default_rng(7).random(216) ** 2
    # INTEGRATING.md section 7, as the leaderboard computes it.
    idx = np.random.default_rng(0).integers(0, len(scores), (5000, len(scores)))
    expected = np.percentile(scores[idx].mean(1), [2.5, 97.5])
    assert bootstrap_interval(scores.tolist()) == pytest.approx(tuple(expected))
    # Records collected out of order, as a resumed run collects them, resample in the release's order.
    records = [_record(i, float(score)) for i, score in enumerate(scores)]
    shuffled = [records[i] for i in np.random.default_rng(5).permutation(216)]
    metrics = summarize(shuffled, release_questions=216)
    assert (metrics["brier/ci95_low"], metrics["brier/ci95_high"]) == pytest.approx(tuple(expected))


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


def test_a_reused_call_id_pairs_each_call_with_its_own_output() -> None:
    # A provider that reuses an id within a turn: the outputs come in the calls' order.
    output = _response_output(
        [
            _call("same", "submit_forecast", {"probability": 0.2}),
            _call("same", "search", {"query": "q"}),
            _result("same", ACCEPTED_FORECAST),
            _result("same", "[]"),
        ]
    )
    assert [(call.name, text) for call, text in tool_calls(output)] == [
        ("submit_forecast", ACCEPTED_FORECAST),
        ("search", "[]"),
    ]
    assert first_accepted_forecast(output) == 0.2


def test_searches_count_only_calls_that_reached_the_tools() -> None:
    output = _output(
        ("search", {"query": "a"}, "[]"),
        ("search", {"query": ""}, json.dumps({"error": "`query` (a string of search words) is required"})),
        ("search", {"query": "b"}, REFUSED_BEFORE_TOOLS[0]),
        ("search", {"query": "c"}, '{"error": "Invalid tool call arguments: JSONDecodeError(...)"}'),
        ("search", {"query": "d"}, None),
    )
    # Upstream counts the first two (the tools answered them), not a budget refusal, arguments that are not JSON, or a
    # call that was never answered.
    assert count_calls(output, "search", ran=_ran) == 2


def test_run_metrics_reads_the_release_position_and_repeat_from_each_rollout() -> None:
    def rollout(release_index: int, score: float | None, repeat: int) -> dict:
        metadata = {"question_id": f"q{release_index}", "release_index": release_index, "release_questions": 2}
        return {
            "verifier_metadata": metadata,
            "brier": score,
            "searches": 1,
            "reads": 0,
            "turns": 3,
            ROLLOUT_INDEX_KEY_NAME: repeat,
        }

    metrics = run_metrics([rollout(0, 0.1, 0), rollout(0, 0.3, 1), rollout(1, None, 0), rollout(1, 0.5, 1)])
    assert metrics["brier"] == pytest.approx((0.2 + 0.5) / 2)
    assert metrics["turns_per_question"] == 3


def test_a_cut_off_reply_s_calls_with_cut_off_arguments_are_not_searches_or_reads() -> None:
    # btf_forecast answers them with upstream's message for arguments that are not JSON; the tools never saw them.
    refused = json.dumps({"error": "arguments are not valid JSON: Unterminated string starting at: line 1 column 11"})
    output = _output(("search", {"query": "q"}, refused), ("read_page", {"doc_id": "d"}, refused))
    assert count_calls(output, "search", ran=_ran) == count_calls(output, "read_page", ran=_ran) == 0


async def test_a_repeat_whose_rollouts_were_all_masked_still_counts_as_missing() -> None:
    # One question, two repeats: repeat 0 scored 0, repeat 1 masked (an environment failure). Gym's aggregation hands
    # the metrics hook only unmasked rollouts; the run's repeats still come from every verify response.
    metadata = {"question_id": "q0", "release_index": 0, "release_questions": 1}
    scored = {
        "verifier_metadata": metadata,
        "reward": 1.0,
        "brier": 0.0,
        "searches": 0,
        "reads": 0,
        "turns": 1,
        TASK_INDEX_KEY_NAME: 0,
        ROLLOUT_INDEX_KEY_NAME: 0,
    }
    masked = {
        "verifier_metadata": metadata,
        "reward": 0.0,
        "mask_sample": True,
        "failure_kind": "session_lost",
        TASK_INDEX_KEY_NAME: 0,
        ROLLOUT_INDEX_KEY_NAME: 1,
    }
    server = Btf3OpenResourcesServer(
        config=Btf3OpenResourcesServerConfig(host="0.0.0.0", port=1, entrypoint="", name="btf3_open"),
        server_client=MagicMock(spec=ServerClient),
    )
    result = await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=[scored, masked]))
    metrics = result.agent_metrics
    assert metrics["num_repeats"] == 2
    counts = (metrics["forecast/accepted_total"], metrics["forecast/none_total"], metrics["forecast/missing_total"])
    assert counts == (1, 0, 1)
    # The masked repeat is not a model failure: the headline scores only the accepted forecast.
    assert metrics["brier"] == 0.0
    assert metrics["brier/no_forecast_as_0.25"] == pytest.approx(0.125)
