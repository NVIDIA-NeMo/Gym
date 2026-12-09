# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The committed verifier cases hold, scored against the synthetic tasks in fixture_tasks.py."""

import asyncio

from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.geobenchx.app import VERIFIER_FIXTURE


def test_verifier_fixture() -> None:
    results = asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="unknown",
        )
    )
    kinds = {result.kind for result in results}
    assert {"full_reward", "zero_reward", "malformed"} <= kinds
