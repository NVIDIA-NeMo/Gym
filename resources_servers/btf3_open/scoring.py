# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Brier scoring for BTF-3 open, as `futuresearch-btf`'s scorer and the BTF-3 open leaderboard compute it.

A question's score is the Brier score of its forecast, (p - outcome)^2: lower is better, and 0.5 scores 0.25. The
headline is the mean over the questions that have a forecast. Upstream also asks for the mean with every question that
has none scored as 0.25, and for a 95% interval from a percentile bootstrap over questions (5,000 resamples, NumPy's
default generator seeded with 0).
"""

import json
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


# What `submit_forecast` answers when it accepts a forecast (futuresearch_btf.tools.call_tool).
ACCEPTED_FORECAST = "forecast recorded"
# What upstream scores a question with no forecast as, when it reports a mean over every question.
NO_FORECAST_SCORE = 0.25
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 0


def brier(probability: float, resolution: float) -> float:
    return (probability - resolution) ** 2


def _probability(arguments: str) -> float | None:
    """The `probability` of an accepted `submit_forecast` call, read as upstream reads it ("0.3" is 0.3)."""
    try:
        value = json.loads(arguments).get("probability")
        return float(value)
    except (AttributeError, TypeError, ValueError):
        return None


def first_accepted_forecast(output: Iterable[Any]) -> float | None:
    """The probability of the episode's first `submit_forecast` call that the tool accepted, or None.

    The reference agent stops at the first accepted forecast, so a later submission never counts.
    """
    calls: dict[str, Any] = {}
    for item in output:
        kind = getattr(item, "type", None)
        if kind == "function_call":
            calls[item.call_id] = item
        elif kind == "function_call_output":
            call = calls.get(item.call_id)
            if call is not None and call.name == "submit_forecast" and item.output == ACCEPTED_FORECAST:
                return _probability(call.arguments)
    return None


def count_calls(output: Iterable[Any], name: str) -> int:
    return sum(1 for item in output if getattr(item, "type", None) == "function_call" and item.name == name)


def bootstrap_interval(scores: Sequence[float]) -> tuple[float, float]:
    """The 95% percentile bootstrap interval of the mean, computed as the BTF-3 open leaderboard computes it."""
    values = np.asarray(scores, dtype=float)
    index = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(values), (BOOTSTRAP_RESAMPLES, len(values)))
    low, high = np.percentile(values[index].mean(1), [2.5, 97.5])
    return float(low), float(high)


def average_repeats(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per question: the mean Brier of its repeats that have a forecast (None when none has), and its mean
    searches and reads. The bootstrap then resamples questions, as upstream's does, not repeats of one question."""
    by_question: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_question.setdefault(record["question_id"], []).append(record)
    averaged = []
    for question_id, group in by_question.items():
        scored = [record["brier"] for record in group if record["brier"] is not None]
        averaged.append(
            {
                "question_id": question_id,
                "brier": float(np.mean(scored)) if scored else None,
                "searches": float(np.mean([record["searches"] for record in group])),
                "reads": float(np.mean([record["reads"] for record in group])),
            }
        )
    return averaged


def summarize(records: Sequence[dict[str, Any]], *, expected_questions: int) -> dict[str, Any]:
    """Upstream's scorer summary over one record per question: counts, the mean, its interval, and the mean with every
    question without a forecast at 0.25. Each record has `brier` (None without a forecast), `searches` and `reads`."""
    scored = [record["brier"] for record in records if record["brier"] is not None]
    failed = len(records) - len(scored)
    missing = max(expected_questions - len(records), 0)
    metrics: dict[str, Any] = {
        "questions": expected_questions,
        "scored": len(scored),
        "failed": failed,
        "missing": missing,
        "brier": float(np.mean(scored)) if scored else None,
        "brier/failed_as_0.25": (
            (sum(scored) + NO_FORECAST_SCORE * (failed + missing)) / expected_questions if expected_questions else None
        ),
        "searches_per_question": float(np.mean([record["searches"] for record in records])) if records else None,
        "reads_per_question": float(np.mean([record["reads"] for record in records])) if records else None,
    }
    if len(scored) > 1:
        metrics["brier/ci95_low"], metrics["brier/ci95_high"] = bootstrap_interval(scored)
    return metrics
