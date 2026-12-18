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

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from environments.pdf_analyst_qa import check_sandbox


@pytest.mark.asyncio
async def test_deployment_probe_switches_task_user(monkeypatch):
    sandbox = MagicMock(default_user=0)
    sandbox.start = AsyncMock()
    sandbox.stop = AsyncMock()
    sandbox.set_default_user.side_effect = lambda user: setattr(sandbox, "default_user", user)
    calls = []

    async def execute(command, *, user=None, timeout_s):
        uid = sandbox.default_user if user is None else user
        calls.append((command, uid))
        return SimpleNamespace(
            return_code=0,
            error_type=None,
            stdout=str(uid) if command == "id -u" else "",
            stderr="",
        )

    sandbox.exec = execute
    monkeypatch.setattr(check_sandbox, "AsyncSandbox", lambda provider: sandbox)
    monkeypatch.setattr(check_sandbox, "create_provider", lambda config: None)
    monkeypatch.setattr(check_sandbox, "resolve_provider_config", lambda *args: None)
    report = await check_sandbox.check(
        "test-image", "environments/pdf_analyst_qa/example.yaml", "http://model.example:8000"
    )
    assert report["root"]["stdout"] == "0"
    assert report["default"]["stdout"] == "65534"
    assert next(uid for command, uid in calls if "network_probe.py" in command) == 65534
    assert ("id -u", 0) in calls
    sandbox.stop.assert_awaited_once()
