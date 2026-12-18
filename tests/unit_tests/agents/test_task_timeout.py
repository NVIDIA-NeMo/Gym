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

import pytest

from nemo_gym.agents.utils.task_timeout import resolve_agent_timeout


@pytest.mark.parametrize(
    "metadata,expected",
    [
        (None, 1800),
        ({}, 1800),
        ({"instance_id": "task"}, 1800),
        ({"agent_timeout_sec": "900.0"}, 900),
        ({"agent_timeout_sec": "12.5"}, 12.5),
        ({"agent_timeout_sec": "3600"}, 1800),
    ],
)
def test_task_timeout_respects_task_budget_and_server_ceiling(
    metadata: dict[str, str] | None, expected: float
) -> None:
    assert resolve_agent_timeout(metadata, ceiling=1800) == expected


@pytest.mark.parametrize("raw", ["", "invalid", "0", "-1", "nan", "inf", "-inf", "1e1000"])
def test_invalid_task_timeout_keeps_server_ceiling_and_warns(raw: str, caplog: pytest.LogCaptureFixture) -> None:
    assert resolve_agent_timeout({"agent_timeout_sec": raw}, ceiling=1800) == 1800
    assert "Ignoring invalid agent_timeout_sec" in caplog.text
