# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terminal-Bench dataset and verification interface for environment-hosted task sessions."""

from typing import ClassVar

from fastapi import Request, Response

from nemo_gym.config import EnvironmentServerRef
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    ReverifyMode,
)
from nemo_gym.server_runtime.workspace_sessions import WorkspaceSessionResourcesServer, forward_workspace_session
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.terminal_bench_4.models import (
    ResourcesSessionVerifyRequest,
    SandboxedVerifyRequest,
    TerminalBench4RunRequest,
)


class TerminalBench4Config(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
    workspace_environment: EnvironmentServerRef


class TerminalBench4ResourcesServer(WorkspaceSessionResourcesServer):
    """Forward the existing agents' session contract to the owner, including its signed session cookie."""

    config: TerminalBench4Config

    async def seed_session(
        self, request: Request, body: ResourcesSeedSessionRequest | TerminalBench4RunRequest
    ) -> Response:
        return await forward_workspace_session(
            self.server_client,
            self.config.workspace_environment.name,
            request,
            "seed_session",
            body,
            prefix="/task_workspaces",
        )

    async def verify(self, request: Request, body: SandboxedVerifyRequest | ResourcesSessionVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client,
            self.config.workspace_environment.name,
            request,
            "verify",
            body,
            prefix="/task_workspaces",
        )

    async def close_resources_session(self, request: Request, body: ResourcesCloseSessionRequest) -> Response:
        return await forward_workspace_session(
            self.server_client,
            self.config.workspace_environment.name,
            request,
            "close_session",
            body,
            prefix="/task_workspaces",
        )


if __name__ == "__main__":
    TerminalBench4ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = TerminalBench4ResourcesServer.run_webserver()
