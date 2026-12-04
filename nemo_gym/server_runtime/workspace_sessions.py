# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward benchmark session calls to their designated workspace Environment Server."""

from collections.abc import Callable
from typing import Any, Literal

from fastapi import Request, Response
from pydantic import BaseModel

from nemo_gym.client import SESSION_ID_KEY, ServerClient, rollout_path_prefix
from nemo_gym.core import current_rollout_id
from nemo_gym.server_runtime._checkpoint.steps import CHECKPOINT_CLOSE_FOLLOWS_HEADER
from nemo_gym.server_runtime.base_resources_server import ResourcesSeedSessionRequest, SimpleResourcesServer


class WorkspaceSessionResourcesServer(SimpleResourcesServer):
    """Serve the normal public session protocol and preserve the workspace owner's verifier observations."""

    def verification_endpoint(self) -> Callable[..., Any]:
        return self.verify


async def forward_workspace_session(
    client: ServerClient,
    owner_name: str,
    request: Request,
    operation: Literal["seed_session", "verify", "close_session"],
    body: BaseModel | dict | None,
    *,
    prefix: str = "",
) -> Response:
    """Preserve the owner's session cookies, rollout attribution and verifier observations across the HTTP hop."""
    headers = {}
    if CHECKPOINT_CLOSE_FOLLOWS_HEADER in request.headers:
        headers[CHECKPOINT_CLOSE_FOLLOWS_HEADER] = request.headers[CHECKPOINT_CLOSE_FOLLOWS_HEADER]
    upstream = await client.post(
        server_name=owner_name,
        url_path=f"{rollout_path_prefix(current_rollout_id())}{prefix}/{operation}",
        cookies=request.cookies,
        headers=headers,
        json=body.model_dump(mode="json", exclude_unset=True) if isinstance(body, BaseModel) else body,
    )
    response = Response(await upstream.read(), status_code=upstream.status, media_type="application/json")
    for name, value in upstream.headers.items():
        if name.lower() == "set-cookie" or name.lower().startswith(("x-ng-", "x-nemo-")):
            response.raw_headers.append((name.lower().encode("latin-1"), value.encode("latin-1")))
    if upstream.status < 300 and isinstance(body, ResourcesSeedSessionRequest):
        request.session[SESSION_ID_KEY] = body.resources_session_id
    return response
