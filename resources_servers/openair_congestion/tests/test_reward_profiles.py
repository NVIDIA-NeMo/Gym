# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import pytest
from openair_congestion.replay_env import ReplayEnv
from openair_congestion.reward_profiles import (
    RewardProfile,
    select_reward_profile,
)
from openair_congestion.rewards import compute_breakdown
from openair_congestion.schemas import ToolCall


def _reset(env: ReplayEnv, *, tier: str):
    return env.reset(
        seed=555,
        difficulty=0.95,
        regime_mix={"prb_exhaustion": 1.0},
        scenario_id=f"reward-profile-{tier}",
        tier=tier,
        max_steps=2,
    )


@pytest.mark.parametrize("tier", ["T1", "T2", "T3", "unknown"])
def test_reward_profile_rejects_unsupported_tier(tier):
    with pytest.raises(ValueError, match="not supported"):
        select_reward_profile(tier)


def test_reward_profile_contract():
    assert select_reward_profile("replay") == RewardProfile(
        version="openair_v1",
        prb_pressure_threshold=0.85,
    )


def test_v1_replay_matches_frozen_default_contract():
    env = ReplayEnv(pool_size=1, max_steps_default=2)
    first, meta = _reset(env, tier="replay")
    second, reward, _, info = env.step(
        meta.episode_id,
        ToolCall(name="noop", arguments={}),
    )
    env.close(meta.episode_id)
    expected = compute_breakdown(
        prev_obs=first,
        curr_obs=second,
        action=ToolCall(name="noop", arguments={}),
    )

    assert info["reward_version"] == "openair_v1"
    assert reward == pytest.approx(expected["total"])
    assert info["reward_terms"] == pytest.approx(expected["terms"])
