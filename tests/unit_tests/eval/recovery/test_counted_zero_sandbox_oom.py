# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A result row an environment server scored 0 for a sandbox killed at its memory limit during the agent's turn.

The Harbor environment server saves such a row with no verifier run: reward 0, unmasked, ``failure_kind``
``provider_oom_killed`` and the decision it applied (``count_as_zero``, attributed to the model). Inspect counts it as
a scored trial and the model's final zero, which needs no grading observation. Without the applied decision the
same kind on a scored row is an unclassified trial failure, which leaves the run unverified.
"""

import pytest

from nemo_gym.eval.recovery.trials import final_zero_trials
from tests.helpers.recovery_health import _gate, _run


def _with_agent_oom(*, action: str | None = "count_as_zero", attribution: str | None = "model"):
    """Three graded trials, the last one saved as the Harbor environment server saves an agent-stage OOM kill."""
    collected = _run(3)
    row = collected.results[2]
    row.update(reward=0.0, mask_sample=False, failure_kind="provider_oom_killed")
    row["failure_reason"] = (
        "The sandbox provider killed the task's sandbox at its memory limit during the agent's turn"
    )
    row["response"] |= {"status": "failed", "output": []}
    # No verifier ran, so the row has no verifier invocation and no grading to bind.
    row["ng_trial_observations"]["verifier_invocations"] = []
    del row["_ng_collected_grading_binding"]
    if action is not None:
        row["failure_outcome_action"] = action
    if attribution is not None:
        row["failure_outcome_attribution"] = attribution
    return collected


def test_an_agent_oom_counted_as_zero_is_a_scored_model_zero():
    collected = _with_agent_oom()
    decision, (passed, reason, report), _ = _gate(collected)

    assert decision.counts == {"scored": 3}
    assert final_zero_trials(decision, collected) == {(2, 0): "provider_oom_killed"}
    assert passed is True, reason
    assert report["model"]["kinds"] == {"provider_oom_killed": 1} and report["evaluation"]["count"] == 0
    assert "cover every identity and repeat that is not a recorded failure" in reason


@pytest.mark.parametrize(
    ("decision", "passed", "phrase"),
    [
        ({"attribution": "evaluation"}, False, "evaluation-side faults: 1 of 3"),
        ({"action": None, "attribution": None}, None, "unknown classification"),
    ],
    ids=["evaluation-attribution", "no-applied-decision"],
)
def test_the_same_zero_without_a_model_decision_is_not_a_model_result(decision, passed, phrase):
    collected = _with_agent_oom(**decision)
    _, (verdict, reason, _), _ = _gate(collected)

    assert verdict is passed and phrase in reason, reason
