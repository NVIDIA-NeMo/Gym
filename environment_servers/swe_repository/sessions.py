# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Repository task and grading workspaces with version-compatible checkpoint identity."""

from typing import ClassVar

from fastapi import FastAPI
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from nemo_gym.server_runtime._checkpoint.control import CHECKPOINT_ROUTE_PREFIX
from nemo_gym.server_runtime.request_handling.rollout_context import scope_with_routed_path
from nemo_gym.server_runtime.workspace_sessions import WORKSPACE_CHECKPOINT_PREFIX
from resources_servers.swebench.repo_task_sessions import RepoTaskSessionResourcesServer


class _WorkspaceCheckpointRoutes:
    """The public Resources endpoint is the discovery address for this single logical participant."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope["path"]
            if path.startswith(CHECKPOINT_ROUTE_PREFIX + "/"):
                await Response(status_code=404)(scope, receive, send)
                return
            if path.startswith(WORKSPACE_CHECKPOINT_PREFIX + "/"):
                scope = scope_with_routed_path(
                    scope, CHECKPOINT_ROUTE_PREFIX + path[len(WORKSPACE_CHECKPOINT_PREFIX) :]
                )
        await self.app(scope, receive, send)


class RepositoryWorkspaces(RepoTaskSessionResourcesServer):
    """Run the benchmark's original task, patch capture, isolated grading, and snapshot protocol on its Environment Server."""

    legacy_session_class: ClassVar[str]

    @property
    def checkpoint_owner_name(self) -> str:
        return self.config.resources_name or self.config.name

    def get_session_middleware_key(self) -> str:
        # A checkpointed agent may resume with its pre-migration signed Resources cookie.
        return f"{self.legacy_session_class}___{self.checkpoint_owner_name}"

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        if self.config.resources_name:
            app.add_middleware(_WorkspaceCheckpointRoutes)
        return app
