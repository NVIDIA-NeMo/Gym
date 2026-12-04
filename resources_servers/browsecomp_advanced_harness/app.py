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

"""Public BrowseComp endpoints for search, page reading and grading."""

from fastapi import FastAPI, Request, Response

from nemo_gym.server_runtime import BaseSeedSessionRequest, ResourcesSeedSessionRequest
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.browsecomp_advanced_harness.models import (
    BashCommandRequest,
    BashCommandResponse,
    BrowseRequest,
    BrowseResponse,
    TavilySearchRequest,
    TavilySearchResponse,
    TavilySearchVerifyRequest,
)


class TavilySearchResourcesServer(CheckpointedWorkspaceResourcesServer):
    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/search", response_model=TavilySearchResponse)(self.search)
        app.post("/browse", response_model=BrowseResponse)(self.browse)
        app.post("/bash_command", response_model=BashCommandResponse)(self.bash_command)
        return app

    async def seed_session(
        self, request: Request, body: ResourcesSeedSessionRequest | BaseSeedSessionRequest
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def search(self, request: Request, body: TavilySearchRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "search", body
        )

    async def browse(self, request: Request, body: BrowseRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "browse", body
        )

    async def bash_command(self, request: Request, body: BashCommandRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "bash_command", body
        )

    async def verify(self, request: Request, body: TavilySearchVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    TavilySearchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = TavilySearchResourcesServer.run_webserver()
