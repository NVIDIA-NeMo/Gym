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

"""Public tools, scoring and metrics for GDPVal workspaces."""

from typing import ClassVar

from fastapi import FastAPI, Request, Response

from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.server_runtime import ResourcesSeedSessionRequest, ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.gdpval.models import (
    ABANDON_TASK_FINISH_TOOL_DESCRIPTION,
    FETCH_WEB_PAGE_TOOL_DESCRIPTION,
    FINISH_TOOL_DESCRIPTION,
    WEB_SEARCH_TOOL_DESCRIPTION,
    AbandonTaskFinishRequest,
    FetchWebPageRequest,
    FinishRequest,
    GDPValVerifyRequest,
    WebSearchRequest,
)


class GDPValResourcesServerConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class GDPValResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: GDPValResourcesServerConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/finish", description=FINISH_TOOL_DESCRIPTION)(self.finish)
        app.post("/abandon_task_finish", description=ABANDON_TASK_FINISH_TOOL_DESCRIPTION)(self.abandon_task_finish)
        app.post("/web_search", description=WEB_SEARCH_TOOL_DESCRIPTION)(self.web_search)
        app.post("/fetch_web_page", description=FETCH_WEB_PAGE_TOOL_DESCRIPTION)(self.fetch_web_page)
        return app

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def finish(self, request: Request, body: FinishRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "finish", body
        )

    async def abandon_task_finish(self, request: Request, body: AbandonTaskFinishRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "abandon_task_finish", body
        )

    async def web_search(self, request: Request, body: WebSearchRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "web_search", body
        )

    async def fetch_web_page(self, request: Request, body: FetchWebPageRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "fetch_web_page", body
        )

    async def verify(self, request: Request, body: GDPValVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        result = await self.server_client.post(
            server_name=self.config.workspace_environment.name,
            url_path="/aggregate_metrics",
            json=body.model_dump(mode="json"),
        )
        await raise_for_status(result)
        return AggregateMetrics.model_validate(await get_response_json(result))


if __name__ == "__main__":
    GDPValResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = GDPValResourcesServer.run_webserver()
