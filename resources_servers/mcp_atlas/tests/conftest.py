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
import os

import aiohttp
import pytest

import nemo_gym.client.http_client as http_client
from resources_servers.mcp_atlas.credentials import SERVICE_ENV_NAMES


@pytest.fixture(autouse=True)
async def global_aiohttp_client(monkeypatch):
    """Gym's shared aiohttp client, bound to this test's event loop and built without a run config."""
    session = aiohttp.ClientSession()
    monkeypatch.setattr(http_client, "_GLOBAL_AIOHTTP_CLIENT", session)
    yield session
    await session.close()


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    from resources_servers.mcp_atlas import sandbox

    monkeypatch.setattr(sandbox, "POLL_INTERVAL_S", 0.01)


@pytest.fixture(autouse=True)
def isolated_workload_environment(monkeypatch):
    """Tests supply synthetic service credentials and inherited aliases explicitly."""
    for name in list(os.environ):
        if name in SERVICE_ENV_NAMES or name.startswith(("APPTAINERENV_", "SINGULARITYENV_")):
            monkeypatch.delenv(name, raising=False)
