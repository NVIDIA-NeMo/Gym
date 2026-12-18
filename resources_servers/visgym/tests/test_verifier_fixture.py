# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import asyncio

from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.visgym.app import VERIFIER_FIXTURE


def test_exported_verifier_fixture():
    results = asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=[0.0, 1.0],
            determinism="unknown",
        )
    )
    assert [(r.name, r.observed_rewards) for r in results] == [
        ("solved", (1.0,)),
        ("positive_partial_failure", (0.0,)),
        ("missing_state", (0.0,)),
        ("missing_response", ()),
    ]
