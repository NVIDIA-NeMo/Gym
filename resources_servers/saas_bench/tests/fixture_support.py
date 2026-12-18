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
"""Offline reward projection fixtures; these do not claim a live application rollout."""

import sys
from unittest.mock import MagicMock

from nemo_gym.client import ServerClient
from resources_servers.saas_bench.app import SaasResources, SaasResourcesConfig
from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE


def fixture_server() -> SaasResources:
    """Skip external bundle admission while exercising the real verifier projection."""
    server = SaasResources(
        config=SaasResourcesConfig(
            host="127.0.0.1",
            port=1234,
            name="saas_bench_resources",
            entrypoint="app.py",
            domain="agent",
            verified=False,
            description="Offline SaaS verifier fixture",
            model_name="policy",
            output_root="unused-offline-fixture",
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    if str(RELEASE) not in sys.path:
        sys.path.insert(0, str(RELEASE))
    server._prepared = True
    return server
