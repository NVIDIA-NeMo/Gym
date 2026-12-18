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

from openair_congestion.render import to_user_text
from openair_congestion.replay_env import ReplayEnv
from openair_congestion.schemas import SUPPORTED_REGIMES


def test_user_text_omits_generator_metadata():
    env = ReplayEnv(pool_size=1, max_steps_default=2)
    observation, meta = env.reset(
        seed=555,
        difficulty=0.95,
        regime_mix={"interference": 1.0},
        scenario_id="interference",
        tier="replay",
        max_steps=2,
    )
    env.close(meta.episode_id)

    text = to_user_text(observation)
    normalized = text.lower().replace("-", "_").replace(" ", "_")

    assert "difficulty" not in text.lower()
    assert "regime mix" not in text.lower()
    assert not any(regime in normalized for regime in SUPPORTED_REGIMES)
