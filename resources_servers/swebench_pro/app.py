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

"""Public SWE-bench Pro dataset, session and verification endpoints."""

from typing import Annotated, Any

from fastapi import Body, Request, Response

from nemo_gym.config import EnvironmentServerRef
from nemo_gym.server_runtime import BaseResourcesServerConfig, ResourcesSeedSessionRequest
from nemo_gym.server_runtime.workspace_sessions import WorkspaceSessionResourcesServer, forward_workspace_session
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swebench_pro.models import SWEBenchProSeedSessionRequest, SWEBenchProVerifyRequest


class SWEBenchProResourcesServerConfig(BaseResourcesServerConfig):
    workspace_environment: EnvironmentServerRef


class SWEBenchProResourcesServer(WorkspaceSessionResourcesServer):
    config: SWEBenchProResourcesServerConfig

    async def seed_session(
        self, request: Request, body: SWEBenchProSeedSessionRequest | ResourcesSeedSessionRequest
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: SWEBenchProVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )

    async def close_resources_session(
        self, request: Request, body: Annotated[dict[str, Any] | None, Body()] = None
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "close_session", body
        )


if __name__ == "__main__":
    SWEBenchProResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SWEBenchProResourcesServer.run_webserver()
