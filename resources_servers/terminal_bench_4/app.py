# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terminal-Bench dataset and verification interface for environment-hosted task sessions."""

from typing import ClassVar

from fastapi import FastAPI, Request, Response
from pydantic import BaseModel

from nemo_gym.client import rollout_path_prefix
from nemo_gym.config import EnvironmentServerRef
from nemo_gym.core import current_rollout_id
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.terminal_bench_4.models import (
    ResourcesSessionVerifyRequest,
    SandboxedVerifyRequest,
    TerminalBench4RunRequest,
)


class TerminalBench4Config(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
    workspace_environment: EnvironmentServerRef


class TerminalBench4ResourcesServer(SimpleResourcesServer):
    """Forward the existing agents' session contract to the owner, including its signed session cookie."""

    config: TerminalBench4Config

    def register_protocol_routes(self, app: FastAPI) -> None:
        # Grading observations are recorded where the agent and verifier containers run.
        app.post("/seed_session")(self.seed_session)
        app.post("/verify")(self.verify)
        app.post("/close_session")(self.close_resources_session)

    async def _forward(self, request: Request, path: str, body: BaseModel) -> Response:
        upstream = await self.server_client.post(
            server_name=self.config.workspace_environment.name,
            url_path=f"{rollout_path_prefix(current_rollout_id())}/task_workspaces/{path}",
            cookies=request.cookies,
            json=body.model_dump(mode="json", exclude_unset=True),
        )
        response = Response(await upstream.read(), status_code=upstream.status, media_type="application/json")
        for name, value in upstream.headers.items():
            if name.lower() == "set-cookie" or name.lower().startswith(("x-ng-", "x-nemo-")):
                response.raw_headers.append((name.lower().encode("latin-1"), value.encode("latin-1")))
        return response

    async def seed_session(
        self, request: Request, body: ResourcesSeedSessionRequest | TerminalBench4RunRequest
    ) -> Response:
        return await self._forward(request, "seed_session", body)

    async def verify(self, request: Request, body: SandboxedVerifyRequest | ResourcesSessionVerifyRequest) -> Response:
        return await self._forward(request, "verify", body)

    async def close_resources_session(self, request: Request, body: ResourcesCloseSessionRequest) -> Response:
        return await self._forward(request, "close_session", body)


if __name__ == "__main__":
    TerminalBench4ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = TerminalBench4ResourcesServer.run_webserver()
