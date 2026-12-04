# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish per-task tool schemas and route calls to the Environment Server holding the session."""

from typing import ClassVar

from fastapi import FastAPI, Request, Response
from pydantic import JsonValue, PrivateAttr

from nemo_gym.server_runtime import ResourcesSeedSessionRequest, ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.partner_if.app import VerifyRequest
from resources_servers.partner_if.metrics import PartnerIFMetricsMixin
from resources_servers.partner_if.mock_tools_app import MockToolCatalog, task_catalog
from resources_servers.partner_if.package import RepoPath


class MockToolInterfaceConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
    tasks_path: RepoPath


class MockToolInterface(MockToolCatalog, PartnerIFMetricsMixin, CheckpointedWorkspaceResourcesServer):
    config: MockToolInterfaceConfig
    _tools: dict[str, dict[str, dict[str, JsonValue]]] = PrivateAttr(default_factory=dict)

    def model_post_init(self, context: object) -> None:
        super().model_post_init(context)
        self._tools = {
            contract.task_id: advertised for _, contract, advertised in task_catalog(self.config.tasks_path)
        }

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/{tool_name}")(self.call_tool)
        return app

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: VerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )

    async def call_tool(self, request: Request, tool_name: str, body: dict[str, JsonValue]) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "call_tool", body, tool_name=tool_name
        )


if __name__ == "__main__":
    MockToolInterface.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = MockToolInterface.run_webserver()
