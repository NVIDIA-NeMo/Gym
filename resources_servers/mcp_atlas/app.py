# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public session, tool, verification and metrics routes for MCP-Atlas."""

from typing import Annotated, Any, ClassVar

from fastapi import FastAPI, Request, Response
from pydantic import BeforeValidator

from nemo_gym.server_runtime import ResourcesSeedSessionRequest, ReverifyMode, reject_partial_typed_seed
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.mcp_atlas.models import MCPAtlasSeedSessionRequest, MCPAtlasVerifyRequest


class MCPAtlasInterfaceConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class MCPAtlasResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: MCPAtlasInterfaceConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/{tool_name}")(self.call_tool)
        return app

    async def seed_session(
        self,
        request: Request,
        body: ResourcesSeedSessionRequest
        | Annotated[MCPAtlasSeedSessionRequest, BeforeValidator(reject_partial_typed_seed)],
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def call_tool(self, request: Request, tool_name: str, body: dict[str, Any]) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "call_tool", body, tool_name=tool_name
        )

    async def verify(self, request: Request, body: MCPAtlasVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    MCPAtlasResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = MCPAtlasResourcesServer.run_webserver()  # noqa: F401
