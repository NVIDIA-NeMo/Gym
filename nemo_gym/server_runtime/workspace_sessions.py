# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward benchmark session calls to their designated workspace Environment Server."""

from collections.abc import Callable
from typing import Any, ClassVar, Literal

from fastapi import FastAPI, Request, Response
from pydantic import BaseModel
from starlette.types import ASGIApp, Receive, Scope, Send

from nemo_gym.client import SESSION_ID_KEY, ServerClient, rollout_path_prefix
from nemo_gym.config import EnvironmentServerRef
from nemo_gym.core import current_rollout_id
from nemo_gym.server_runtime._checkpoint.control import CHECKPOINT_ROUTE_PREFIX
from nemo_gym.server_runtime._checkpoint.settings import checkpoint_settings
from nemo_gym.server_runtime._checkpoint.steps import CHECKPOINT_CLOSE_FOLLOWS_HEADER
from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    SimpleResourcesServer,
)
from nemo_gym.server_runtime.request_handling.rollout_context import scope_with_routed_path


class WorkspaceSessionResourcesServer(SimpleResourcesServer):
    """Serve the normal public session protocol and preserve the workspace owner's verifier observations."""

    def verification_endpoint(self) -> Callable[..., Any]:
        return self.verify


async def forward_workspace_session(
    client: ServerClient,
    owner_name: str,
    request: Request,
    operation: Literal[
        "seed_session",
        "verify",
        "close_session",
        "call_tool",
        "search",
        "browse",
        "bash_command",
        "code_exec",
        "finish",
        "abandon_task_finish",
        "web_search",
        "fetch_web_page",
    ],
    body: BaseModel | dict[str, Any] | None,
    *,
    prefix: str = "",
    tool_name: str | None = None,
    raw_body: bool = False,
) -> Response:
    """Preserve the owner's session cookies, rollout attribution and verifier observations across the HTTP hop."""
    headers = {}
    if CHECKPOINT_CLOSE_FOLLOWS_HEADER in request.headers:
        headers[CHECKPOINT_CLOSE_FOLLOWS_HEADER] = request.headers[CHECKPOINT_CLOSE_FOLLOWS_HEADER]
    payload = {"json": body.model_dump(mode="json", exclude_unset=True) if isinstance(body, BaseModel) else body}
    if operation in {
        "finish",
        "abandon_task_finish",
        "web_search",
        "fetch_web_page",
        "code_exec",
        "search",
        "browse",
        "bash_command",
    }:
        payload["_resend_after_disconnect"] = False
    if raw_body or (tool_name is not None and body is None):
        headers["Content-Type"] = request.headers.get("content-type", "application/json")
        payload = {"data": await request.body(), "_resend_after_disconnect": False}
    if tool_name is not None:
        payload["params"] = {"tool_name": tool_name}
        payload["_resend_after_disconnect"] = False
    upstream = await client.post(
        server_name=owner_name,
        url_path=f"{rollout_path_prefix(current_rollout_id())}{prefix}/{operation}",
        cookies=request.cookies,
        headers=headers,
        **payload,
    )
    response = Response(
        await upstream.read(),
        status_code=upstream.status,
        media_type=upstream.headers.get("Content-Type", "application/json"),
    )
    for name, value in upstream.headers.items():
        if name.lower() == "set-cookie" or name.lower().startswith(("x-ng-", "x-nemo-")):
            response.raw_headers.append((name.lower().encode("latin-1"), value.encode("latin-1")))
    if upstream.status < 300 and isinstance(body, ResourcesSeedSessionRequest):
        request.session[SESSION_ID_KEY] = body.resources_session_id
    return response


WORKSPACE_CHECKPOINT_PREFIX = "/task_workspaces/ng-control/v1/checkpoint"


class CheckpointedWorkspaceResourcesConfig(BaseResourcesServerConfig):
    workspace_environment: EnvironmentServerRef


class CheckpointedWorkspaceResourcesServer(WorkspaceSessionResourcesServer):
    """Forward repository trials and their authenticated checkpoint operations to the same session workers."""

    config: CheckpointedWorkspaceResourcesConfig
    routes_sessions_to_owner: ClassVar[bool] = False

    def get_session_middleware_key(self) -> str:
        # The owner still reads the cookie signed under the old Resources Server class and instance name.
        return f"WorkspaceInterface___{self.config.name}"

    def setup_resources_checkpoint(self, app: FastAPI) -> None:
        if checkpoint_settings(getattr(self.server_client, "global_config_dict", None)) is None:
            return

        async def control(request: Request, operation: str) -> Response:
            # Forward only the caller's bearer. The owner's existing control plane authenticates and validates it.
            headers = {
                key: request.headers[key] for key in ("authorization", "content-type") if key in request.headers
            }
            reply = await self.server_client.request(
                server_name=self.config.workspace_environment.name,
                url_path=f"{WORKSPACE_CHECKPOINT_PREFIX}/{operation}",
                method=request.method,
                headers=headers,
                data=await request.body(),
                _control=True,
            )
            return Response(await reply.read(), status_code=reply.status, media_type="application/json")

        app.add_api_route(f"{CHECKPOINT_ROUTE_PREFIX}/{{operation}}", control, methods=["GET", "POST"])
        app.state.nemo_gym_resources_checkpoint_installed = True

    async def close_resources_session(
        self, request: Request, body: ResourcesCloseSessionRequest | dict[str, Any]
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "close_session", body
        )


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


class WorkspaceCheckpointIdentity:
    """Keep the deployed checkpoint participant and its session cookie addressable by the original Resources name."""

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
