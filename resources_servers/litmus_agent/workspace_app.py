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
"""Serve the configured Litmus tool and point episode requests at its Environment Server."""

from typing import Annotated

from fastapi import FastAPI, Request, Response
from pydantic import BeforeValidator

from nemo_gym.server_runtime import BaseSeedSessionRequest, ResourcesSeedSessionRequest, reject_partial_typed_seed
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.litmus_agent.app import LitmusAgentVerifyRequest, LitmusMetrics


class LitmusToolInterfaceConfig(CheckpointedWorkspaceResourcesConfig):
    code_exec_tool_name: str = "stateful_python_code_exec"


class LitmusToolResourcesServer(LitmusMetrics, CheckpointedWorkspaceResourcesServer):
    config: LitmusToolInterfaceConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post(f"/{self.config.code_exec_tool_name}")(self.execute_code)
        return app

    async def execute_code(self, request: Request) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "code_exec", None, raw_body=True
        )

    async def seed_session(
        self,
        request: Request,
        body: ResourcesSeedSessionRequest
        | Annotated[BaseSeedSessionRequest, BeforeValidator(reject_partial_typed_seed)],
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: LitmusAgentVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    LitmusToolResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = LitmusToolResourcesServer.run_webserver()
