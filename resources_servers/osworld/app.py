# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish the OSWorld desktop API and relay each call to its configured worker pool."""

from fastapi import FastAPI, Request, Response

from nemo_gym.client import rollout_path_prefix
from nemo_gym.config import EnvironmentServerRef
from nemo_gym.core import current_rollout_id
from nemo_gym.server_runtime import ResourcesCloseSessionRequest
from nemo_gym.server_runtime.workspace_sessions import WorkspaceSessionResourcesServer
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.osworld.config import OSWorldAccessConfig, require_osworld_bearer
from resources_servers.osworld.models import (
    OSWorldResetRequest,
    OSWorldSeedSessionRequest,
    OSWorldStepRequest,
    OSWorldVerifyRequest,
)


class OSWorldResourcesServerConfig(OSWorldAccessConfig):
    workspace_environment: EnvironmentServerRef


class OSWorldResourcesServer(WorkspaceSessionResourcesServer):
    config: OSWorldResourcesServerConfig

    def get_session_middleware_key(self) -> str:
        # The Environment Server signs the original session cookie.
        return f"WorkspaceInterface___{self.config.name}"

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        require_osworld_bearer(app, self.config)
        for path in ("session", "observe", "healthz"):
            app.add_api_route("/" + path, self._relay, methods=["GET"])
        for path in ("evaluate", "close"):
            app.add_api_route("/" + path, self._relay, methods=["POST"])
        app.post("/step")(self.step)
        app.post("/reset")(self.reset_session)
        return app

    async def _relay(self, request: Request) -> Response:
        # Only registered routes call this method. A desktop action may be non-idempotent.
        operation = request.scope["route"].path
        upstream = await self.server_client.request(
            server_name=self.config.workspace_environment.name,
            url_path=rollout_path_prefix(current_rollout_id()) + operation,
            method=request.method,
            data=await request.body(),
            cookies=request.cookies,
            headers={key: request.headers[key] for key in ("authorization", "content-type") if key in request.headers},
            allow_redirects=False,
            _resend_after_disconnect=False,
        )
        reply = Response(
            await upstream.read(), status_code=upstream.status, media_type=upstream.headers.get("Content-Type")
        )
        for name, value in upstream.headers.items():
            if name.lower() == "set-cookie" or name.lower().startswith(("x-ng-", "x-nemo-")):
                reply.headers.append(name, value)
        return reply

    async def seed_session(self, request: Request, body: OSWorldSeedSessionRequest) -> Response:
        return await self._relay(request)

    async def close_resources_session(self, request: Request, body: ResourcesCloseSessionRequest | dict) -> Response:
        return await self._relay(request)

    async def verify(self, request: Request, body: OSWorldVerifyRequest) -> Response:
        return await self._relay(request)

    async def step(self, request: Request, body: OSWorldStepRequest) -> Response:
        return await self._relay(request)

    async def reset_session(self, request: Request, body: OSWorldResetRequest) -> Response:
        return await self._relay(request)


if __name__ == "__main__":
    OSWorldResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = OSWorldResourcesServer.run_webserver()
