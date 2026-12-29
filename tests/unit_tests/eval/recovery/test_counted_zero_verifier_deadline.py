# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A result row the Harbor environment server scored 0 because ``test.sh`` ran past its verifier deadline.

The server saves such a row with reward 0, unmasked, ``failure_kind`` ``harbor:verifier_timeout``, the
scored-despite-failure event it recorded at verification, and the decision it applied: ``count_as_zero`` with the
shared classification of a verification-stage failure (``evaluation``). Inspect counts it as a scored trial and an
evaluation-side fault, judged against the failure-rate limit. Without the applied decision the same kind on a scored
row is an unclassified trial failure, which leaves the run unverified.
"""

import pytest

from nemo_gym.core.failure_transport import SCORED_DESPITE_FAILURE_OPERATION
from nemo_gym.eval.recovery.trials import final_zero_trials
from tests.helpers.recovery_health import _gate, _run


def _with_verifier_deadline(
    trials: int,
    *,
    kind: str = "harbor:verifier_timeout",
    action: str | None = "count_as_zero",
    attribution: str | None = "evaluation",
):
    """``trials`` graded trials, the last one saved as the Harbor environment server saves a verifier deadline."""
    collected = _run(trials)
    row = collected.results[-1]
    reason = "test.sh exceeded [verifier].timeout_sec=900.0; tail: Downloading triton"
    row.update(reward=0.0, mask_sample=False, failure_kind=kind, failure_reason=reason)
    row["_ng_failure_events"] = {
        "deadline": {
            "event_id": "deadline",
            "boundary": "environment",
            "failure_kind": kind,
            "failure_reason": reason,
            "operation": SCORED_DESPITE_FAILURE_OPERATION,
            "stage": "verification",
        }
    }
    if action is not None:
        row["failure_outcome_action"] = action
    if attribution is not None:
        row["failure_outcome_attribution"] = attribution
    return collected


def test_a_verifier_deadline_below_the_limit_is_a_scored_evaluation_side_zero():
    collected = _with_verifier_deadline(100)
    decision, (passed, reason, report), _ = _gate(collected)

    assert decision.counts == {"scored": 100}
    assert final_zero_trials(decision, collected) == {(99, 0): "harbor:verifier_timeout"}
    assert passed is True, reason
    assert report["evaluation"]["kinds"] == {"harbor:verifier_timeout": 1}
    assert report["model"]["count"] == 0 and report["unknown"]["count"] == 0


def test_verifier_deadlines_at_the_limit_fail_evaluation_health():
    decision, (passed, reason, report), _ = _gate(_with_verifier_deadline(3))

    assert decision.counts == {"scored": 3}
    assert passed is False and "harbor:verifier_timeout 1" in reason, reason
    assert report["evaluation"]["count"] == 1


@pytest.mark.parametrize(
    "row",
    [
        {"action": None, "attribution": None},
        {"kind": "harbor:missing_reward", "action": None, "attribution": None},
    ],
    ids=["no-applied-decision", "other-kind"],
)
def test_a_zero_without_the_applied_decision_still_leaves_the_run_unverified(row):
    _, (passed, reason, report), _ = _gate(_with_verifier_deadline(100, **row))

    assert passed is None and "unknown classification" in reason, reason
    assert report["unknown"]["count"] == 1
