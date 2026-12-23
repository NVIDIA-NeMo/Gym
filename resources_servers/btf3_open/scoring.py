# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Brier scoring for BTF-3 open, as `futuresearch-btf`'s scorer and the BTF-3 open leaderboard compute it.

A question's score is the Brier score of its forecast, (p - outcome)^2: lower is better, and 0.5 scores 0.25. The
headline is the mean over the questions that have a forecast. Upstream also asks for the mean with every question that
has none scored as 0.25, and for a 95% interval from a percentile bootstrap over questions in the release's order (5,000
resamples, NumPy's default generator seeded with 0), as in section 7 of `futuresearch-btf`'s INTEGRATING.md
(https://github.com/futuresearch/futuresearch-btf/blob/fa11d7043d083c4e000f4a67c9f5a830eadf6b48/INTEGRATING.md,
Apache-2.0).
"""

import json
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypedDict

import numpy as np


# What `submit_forecast` answers when it accepts a forecast (futuresearch_btf.tools.call_tool).
ACCEPTED_FORECAST = "forecast recorded"
# What upstream scores a question with no forecast as, when it reports a mean over every question.
NO_FORECAST_SCORE = 0.25
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 0


class RolloutRecord(TypedDict):
    """What the metrics need from one verified rollout."""

    question_id: str
    # The question's position in the release, the order upstream's bootstrap resamples in.
    release_index: int
    repeat: int
    brier: float | None
    searches: int
    reads: int
    turns: int | None


def brier(probability: float, resolution: float) -> float:
    return (probability - resolution) ** 2


def _probability(arguments: str) -> float | None:
    """The `probability` of an accepted `submit_forecast` call, read as upstream reads it ("0.3" is 0.3)."""
    try:
        value = json.loads(arguments).get("probability")
        return float(value)
    except (AttributeError, TypeError, ValueError):
        return None


def tool_calls(output: Iterable[Any]) -> list[tuple[Any, str | None]]:
    """Each function call in the response with the text of its output (None when it has none), in order.

    Outputs are matched to calls by `call_id`, oldest first, so a provider that reuses an id within a turn still pairs
    each call with its own output.
    """
    pairs: list[list[Any]] = []
    pending: dict[str, deque[list[Any]]] = {}
    for item in output:
        kind = getattr(item, "type", None)
        if kind == "function_call":
            pair = [item, None]
            pairs.append(pair)
            pending.setdefault(item.call_id, deque()).append(pair)
        elif kind == "function_call_output" and pending.get(item.call_id):
            pending[item.call_id].popleft()[1] = item.output if isinstance(item.output, str) else None
    return [(call, text) for call, text in pairs]


def first_accepted_forecast(output: Iterable[Any]) -> float | None:
    """The probability of the episode's first `submit_forecast` call that the tool accepted, or None.

    The reference agent stops at the first accepted forecast, so a later submission never counts.
    """
    for call, text in tool_calls(output):
        if call.name == "submit_forecast" and text == ACCEPTED_FORECAST:
            return _probability(call.arguments)
    return None


def count_calls(output: Iterable[Any], name: str, *, ran: Callable[[str | None], bool]) -> int:
    """Calls of `name` that reached the tools, as the reference agent counts its searches and reads: `ran` tells a call
    the tools answered from one refused before them (out of budget, after the forecast, arguments that are not JSON)."""
    return sum(1 for call, text in tool_calls(output) if call.name == name and ran(text))


def bootstrap_interval(scores: Sequence[float]) -> tuple[float, float]:
    """The 95% percentile bootstrap interval of the mean, computed as the BTF-3 open leaderboard computes it."""
    values = np.asarray(scores, dtype=float)
    index = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(values), (BOOTSTRAP_RESAMPLES, len(values)))
    low, high = np.percentile(values[index].mean(1), [2.5, 97.5])
    return float(low), float(high)


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def summarize(
    records: Sequence[RolloutRecord], *, release_questions: int, repeats: Sequence[int] | None = None
) -> dict[str, Any]:
    """Upstream's scorer summary over a run's verified rollouts.

    Counts are of rollouts. `brier` is the mean over the questions with an accepted forecast, each question's repeats
    averaged first, and its interval resamples those questions in the release's order. `brier/no_forecast_as_0.25`
    scores every repeat of every release question, with 0.25 for a repeat that has no forecast or no rollout.
    `repeats` are the run's repeat ids, including a repeat whose rollouts were all masked and so are absent from
    `records`; by default, the repeats present in `records`.
    """
    repeats = sorted(set(repeats) if repeats is not None else {record["repeat"] for record in records}) or [0]
    by_question: dict[int, list[RolloutRecord]] = {}
    for record in records:
        by_question.setdefault(record["release_index"], []).append(record)
    question_scores = []
    with_no_forecast_at_quarter = []
    for release_index in sorted(by_question):
        group = by_question[release_index]
        accepted = [record["brier"] for record in group if record["brier"] is not None]
        if accepted:
            question_scores.append(float(np.mean(accepted)))
        repeat_scores = [NO_FORECAST_SCORE if record["brier"] is None else record["brier"] for record in group]
        repeat_scores += [NO_FORECAST_SCORE] * max(len(repeats) - len(group), 0)
        with_no_forecast_at_quarter.append(float(np.mean(repeat_scores)))
    with_no_forecast_at_quarter += [NO_FORECAST_SCORE] * max(release_questions - len(by_question), 0)
    accepted_total = sum(record["brier"] is not None for record in records)
    turns = [record["turns"] for record in records if record["turns"] is not None]
    metrics: dict[str, Any] = {
        "questions_total": release_questions,
        "forecast/accepted_total": accepted_total,
        "forecast/none_total": len(records) - accepted_total,
        "forecast/missing_total": max(release_questions * len(repeats) - len(records), 0),
        "brier": _mean(question_scores),
        "brier/no_forecast_as_0.25": _mean(with_no_forecast_at_quarter),
        "searches_per_question": _mean([record["searches"] for record in records]),
        "reads_per_question": _mean([record["reads"] for record in records]),
        "turns_per_question": _mean(turns),
    }
    if len(question_scores) > 1:
        metrics["brier/ci95_low"], metrics["brier/ci95_high"] = bootstrap_interval(question_scores)
    if len(repeats) > 1:
        for repeat in repeats:
            accepted = [r["brier"] for r in records if r["repeat"] == repeat and r["brier"] is not None]
            metrics[f"brier/repeat_{repeat}"] = _mean(accepted)
    return metrics
