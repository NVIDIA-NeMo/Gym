# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execution-based majority vote over a task's rollouts: ``pass@1[<vote>-of-k]/accuracy``.

For each task, the first k rollouts (by rollout index) that extracted a query which executed are the candidates; a
rollout with no SQL, a failing query or a timed-out query never votes. One candidate is picked and the metric is that
candidate's accuracy, averaged over tasks. A task with no candidate scores 0.

Two votes, each reported with and without empty results among the candidates:

- ``mv``: plain majority over execution results. Two results are the same answer when their row sets are equal, the
  rule BIRD grades by, so every member of a group has the same grade. The largest group wins.
- ``weighted-mv``: each candidate scores the sum of its soft result similarity to every candidate, itself included,
  and the highest score wins. The soft similarity is the soft-denotation score of Arctic-Text2SQL-R1's self-consistency
  evaluation (https://github.com/snowflakedb/ArcticTraining, ``projects/arctic_text2sql_r1/bird_eval``): per column,
  the multiset overlap of the column's values (sum of the smaller count over sum of the larger count, summed over all
  columns before dividing). Unlike that evaluation, columns are paired by position rather than by name, because BIRD
  grades rows by position and ignores column names, and two results with equal row sets are always similarity 1.

The ``-nonempty`` variants also drop candidates whose result has no rows, as that evaluation does for its weighted vote.

Ties between winners count the mean accuracy of the tied choices: the expected score of breaking the tie at random,
as ``majority@k`` does in ``nemo_gym.metrics``.

``verify()`` records what the vote needs on every rollout whose query executed (``summarize_result``), so the vote
needs no database at metric time. A task whose rollouts lack those fields (rollouts verified before they existed)
gets no vote metrics; reverify the rollouts to add them.
"""

import hashlib
from collections import Counter, defaultdict
from typing import Any, Callable, Sequence

from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME


RESULT_DIGEST_KEY = "pred_result_digest"
RESULT_ROW_COUNT_KEY = "pred_result_row_count"
RESULT_VALUE_COUNTS_KEY = "pred_result_value_counts"

# Most distinct (column, value) pairs a rollout records for the weighted vote. A larger result records only its digest
# and is similar only to results with the same row set. Bounds the row size: the largest BIRD dev gold result has about
# 50k distinct values, and 99% have under 9k.
MAX_RECORDED_VALUES = 10_000

# Score differences below this are ties in the weighted vote (sums of floats).
_TIE_TOLERANCE = 1e-9

# Metric name of each vote, with whether it is weighted and whether it keeps results with no rows.
VOTES: dict[str, tuple[bool, bool]] = {
    "mv": (False, True),
    "mv-nonempty": (False, False),
    "weighted-mv": (True, True),
    "weighted-mv-nonempty": (True, False),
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


def _value_key(value: Any) -> str:
    return hashlib.blake2b(repr(value).encode("utf-8", errors="replace"), digest_size=8).hexdigest()


def summarize_result(rows: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """What the majority vote needs from one executed query's result, as fields of the verify response.

    - ``pred_result_digest``: a hash of the result's row set (order and duplicate rows ignored, as BIRD compares).
    - ``pred_result_row_count``: the number of rows.
    - ``pred_result_value_counts``: per column, by position, how often each value occurs (values are hashed); ``None``
      when the result has more than ``MAX_RECORDED_VALUES`` distinct (column, value) pairs.
    """
    canonical_rows = [tuple(_canonical(v) for v in row) for row in rows]
    row_set = sorted({repr(row) for row in canonical_rows})
    digest = hashlib.sha256("\n".join(row_set).encode("utf-8", errors="replace")).hexdigest()

    width = max((len(row) for row in canonical_rows), default=0)
    columns: list[Counter] = [Counter() for _ in range(width)]
    distinct = 0
    value_counts: list[dict[str, int]] | None = None
    for row in canonical_rows:
        for column, value in zip(columns, row):
            key = _value_key(value)
            if key not in column:
                distinct += 1
            column[key] += 1
        if distinct > MAX_RECORDED_VALUES:
            break
    else:
        value_counts = [dict(column) for column in columns]

    return {
        RESULT_DIGEST_KEY: digest,
        RESULT_ROW_COUNT_KEY: len(canonical_rows),
        RESULT_VALUE_COUNTS_KEY: value_counts,
    }


def result_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Soft similarity in [0, 1] of two rollouts' results (see the module docstring); 1 for equal row sets."""
    if a[RESULT_DIGEST_KEY] == b[RESULT_DIGEST_KEY]:
        return 1.0
    counts_a, counts_b = a.get(RESULT_VALUE_COUNTS_KEY), b.get(RESULT_VALUE_COUNTS_KEY)
    if counts_a is None or counts_b is None:
        return 0.0
    agreement = possible = 0
    for i in range(max(len(counts_a), len(counts_b))):
        column_a = counts_a[i] if i < len(counts_a) else {}
        column_b = counts_b[i] if i < len(counts_b) else {}
        for key in column_a.keys() | column_b.keys():
            count_a, count_b = column_a.get(key, 0), column_b.get(key, 0)
            agreement += min(count_a, count_b)
            possible += max(count_a, count_b)
    return agreement / possible if possible else 0.0


def _plain_vote(candidates: list[int], digests: list[str], accuracies: list[float]) -> float:
    groups: dict[str, list[float]] = defaultdict(list)
    for i in candidates:
        groups[digests[i]].append(accuracies[i])
    largest = max(len(group) for group in groups.values())
    tied = [sum(group) / len(group) for group in groups.values() if len(group) == largest]
    return sum(tied) / len(tied)


def _weighted_vote(candidates: list[int], similarity: list[list[float]], accuracies: list[float]) -> float:
    scores = [sum(similarity[i][j] for j in candidates) for i in candidates]
    best = max(scores)
    tied = [accuracies[i] for i, score in zip(candidates, scores) if best - score <= _TIE_TOLERANCE]
    return sum(tied) / len(tied)


def _task_votes(rollouts: list[dict[str, Any]], accuracy: Callable[[dict[str, Any]], float]) -> dict[str, list[float]]:
    """Each vote's accuracy on one task, for k = 1 .. len(rollouts)."""
    rollouts = sorted(rollouts, key=lambda r: r.get(ROLLOUT_INDEX_KEY_NAME, 0))
    accuracies = [accuracy(r) for r in rollouts]
    digests = [r.get(RESULT_DIGEST_KEY) for r in rollouts]
    executed = [i for i, digest in enumerate(digests) if digest is not None]
    nonempty = {i for i in executed if rollouts[i].get(RESULT_ROW_COUNT_KEY)}

    similarity = [[0.0] * len(rollouts) for _ in rollouts]
    for n, i in enumerate(executed):
        for j in executed[n:]:
            similarity[i][j] = similarity[j][i] = result_similarity(rollouts[i], rollouts[j])

    votes: dict[str, list[float]] = {vote: [] for vote in VOTES}
    for k in range(1, len(rollouts) + 1):
        for vote, (weighted, keep_empty) in VOTES.items():
            candidates = [i for i in executed if i < k and (keep_empty or i in nonempty)]
            if not candidates:
                votes[vote].append(0.0)
            elif weighted:
                votes[vote].append(_weighted_vote(candidates, similarity, accuracies))
            else:
                votes[vote].append(_plain_vote(candidates, digests, accuracies))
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
