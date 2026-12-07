# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public session protocol for video benchmarks with optional environment-owned media workspaces."""

from typing import Annotated, Any

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from pydantic import BeforeValidator

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    SimpleResourcesServer,
    reject_partial_typed_seed,
)
from nemo_gym.server_runtime.workspace_sessions import forward_workspace_session
from resources_servers.video_mcqa.workspace_config import VideoSandboxServerConfig


class VideoSandboxServer(SimpleResourcesServer):
    config: VideoSandboxServerConfig

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        if self.config.sandbox_provider and self.config.workspace_environment is None:
            raise ValueError("A video sandbox provider requires its composed workspace Environment Server")

    def get_session_middleware_key(self) -> str:
        if self.config.workspace_environment is not None:
            return f"WorkspaceInterface___{self.config.name}"
        return super().get_session_middleware_key()

    async def seed_session(
        self,
        request: Request,
        body: ResourcesSeedSessionRequest
        | Annotated[BaseSeedSessionRequest, BeforeValidator(reject_partial_typed_seed)],
    ) -> Response:
        if owner := self.config.workspace_environment:
            return await forward_workspace_session(self.server_client, owner.name, request, "seed_session", body)
        return JSONResponse((await super().seed_session(body)).model_dump(mode="json"))

    async def close_resources_session(self, request: Request, body: ResourcesCloseSessionRequest) -> Response:
        if owner := self.config.workspace_environment:
            return await forward_workspace_session(self.server_client, owner.name, request, "close_session", body)
        return JSONResponse((await super().close_resources_session(body)).model_dump(mode="json"))
