# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from nemo_gym.core.evaluation_exclusion import accepted_evaluation_exclusion


REFUSED = {
    "reward": 0.0,
    "mask_sample": True,
    "evaluation_completed": False,
    "judge_failure_cause": "judge_refused",
    "evaluation_exclusion": {"reason": "judge_refused", "policy": "benchmark.accept_judge_refusals"},
}


def test_exclusion_needs_an_explicit_policy_receipt():
    assert accepted_evaluation_exclusion({}) is None
    assert accepted_evaluation_exclusion(REFUSED).reason == "judge_refused"


@pytest.mark.parametrize(
    "changed",
    [
        {"mask_sample": False},
        {"evaluation_completed": True},
        {"reward": 1.0},
        {"reward": False},
        {"failure_kind": "judge_failed"},
        {"_ng_failure_class": "judge_failed"},
        {"judge_failure_cause": "judge_transport_error"},
        {"evaluation_exclusion": {"reason": "judge_timeout", "policy": "benchmark.accept_judge_refusals"}},
        {"evaluation_exclusion": {"reason": "judge_refused", "policy": ""}},
    ],
)
def test_contradictory_or_unsupported_exclusion_is_not_accepted(changed):
    with pytest.raises(ValueError):
        accepted_evaluation_exclusion(REFUSED | changed)
