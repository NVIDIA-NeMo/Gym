# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execution-based majority vote over a task's rollouts: ``pass@1[<vote>-of-k]/accuracy``.

For each task, the first k rollouts (by rollout index) that extracted a query which executed are the candidates; a
rollout with no SQL, a failing query or a timed-out query never votes. Two results are the same answer when their row
sets are equal, the rule BIRD grades by, so every member of a group has the same grade. The largest group wins, and
the metric is its accuracy, averaged over tasks. A task with no candidate scores 0.

- ``mv``: every executed query votes.
- ``mv-nonempty``: queries whose result has no rows are left out of the vote.

Ties between the largest groups count the mean accuracy of the tied groups: the expected score of breaking the tie at
random, as ``majority@k`` does in ``nemo_gym.metrics``.

``verify()`` records what the vote needs on every rollout whose query executed (``summarize_result``), so the vote
needs no database at metric time. A task whose rollouts lack those fields (rollouts verified before they existed)
gets no vote metrics; reverify the rollouts to add them.
"""

import hashlib
from collections import defaultdict
from typing import Any, Callable, Sequence

from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME


RESULT_DIGEST_KEY = "pred_result_digest"
RESULT_ROW_COUNT_KEY = "pred_result_row_count"

# Metric name of each vote, with whether it keeps results with no rows.
VOTES: dict[str, bool] = {
    "mv": True,
    "mv-nonempty": False,
}


def vote_metric_pattern(vote: str) -> str:
    """The ``highest_k_metrics`` pattern of a vote's metric, e.g. ``pass@1[mv-of-{k}]``."""
    return f"pass@1[{vote}-of-{{k}}]"


def _canonical(value: Any) -> Any:
    # An integral float equals the int (SQLite returns 3.0 for some expressions that give 3 in others), and BIRD's set
    # comparison treats them as equal; give both the same repr.
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def summarize_result(rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """What the majority vote needs from one executed query's result, as fields of the verify response.

    - ``pred_result_digest``: a hash of the result's row set (order and duplicate rows ignored, as BIRD compares).
    - ``pred_result_row_count``: the number of rows.
    """
    row_set = sorted({repr(tuple(_canonical(v) for v in row)) for row in rows})
    digest = hashlib.sha256("\n".join(row_set).encode("utf-8", errors="replace")).hexdigest()
    return {RESULT_DIGEST_KEY: digest, RESULT_ROW_COUNT_KEY: len(rows)}


def _vote(candidates: list[int], digests: list[str], accuracies: list[float]) -> float:
    groups: dict[str, list[float]] = defaultdict(list)
    for i in candidates:
        groups[digests[i]].append(accuracies[i])
    largest = max(len(group) for group in groups.values())
    tied = [sum(group) / len(group) for group in groups.values() if len(group) == largest]
    return sum(tied) / len(tied)


def _task_votes(rollouts: list[dict[str, Any]], accuracy: Callable[[dict[str, Any]], float]) -> dict[str, list[float]]:
    """Each vote's accuracy on one task, for k = 1 .. len(rollouts)."""
    rollouts = sorted(rollouts, key=lambda r: r.get(ROLLOUT_INDEX_KEY_NAME, 0))
    accuracies = [accuracy(r) for r in rollouts]
    digests = [r.get(RESULT_DIGEST_KEY) for r in rollouts]
    executed = [i for i, digest in enumerate(digests) if digest is not None]
    nonempty = {i for i in executed if rollouts[i].get(RESULT_ROW_COUNT_KEY)}

    votes: dict[str, list[float]] = {vote: [] for vote in VOTES}
    for k in range(1, len(rollouts) + 1):
        for vote, keep_empty in VOTES.items():
            candidates = [i for i in executed if i < k and (keep_empty or i in nonempty)]
            votes[vote].append(_vote(candidates, digests, accuracies) if candidates else 0.0)
    return votes


def compute_majority_vote_metrics(
    tasks: list[list[dict[str, Any]]], accuracy: Callable[[dict[str, Any]], float]
) -> dict[str, float]:
    """``pass@1[<vote>-of-k]/accuracy`` for every vote in ``VOTES`` and k = 1 .. the most rollouts of a task, in percent.

    ``accuracy`` gives one rollout's 0/1 accuracy. As in ``majority@k``, a task with fewer than k rollouts votes over
    all of them. Returns nothing when no rollout recorded its result (see the module docstring).
    """
    if not any(RESULT_DIGEST_KEY in r for task in tasks for r in task):
        return {}
    per_task = [_task_votes(task, accuracy) for task in tasks if task]
    max_k = max(len(task) for task in tasks)
    metrics: dict[str, float] = {}
    for vote in VOTES:
        for k in range(1, max_k + 1):
            values = [votes[vote][min(k, len(votes[vote])) - 1] for votes in per_task]
            metrics[f"{vote_metric_pattern(vote).format(k=k)}/accuracy"] = 100.0 * sum(values) / len(values)
    return metrics
