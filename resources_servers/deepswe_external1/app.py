# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public dataset, session and verification endpoints for deepswe_external1."""

from fastapi import Request, Response

from nemo_gym.server_runtime import ResourcesSeedSessionRequest, ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.deepswe_external1.models import (
    DeepsweExternal1SeedSessionRequest,
    DeepsweExternal1VerifyRequest,
)


class DeepsweExternal1ResourcesConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE = ReverifyMode.UNSUPPORTED


class DeepsweExternal1ResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: DeepsweExternal1ResourcesConfig

    async def seed_session(
        self, request: Request, body: DeepsweExternal1SeedSessionRequest | ResourcesSeedSessionRequest
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: DeepsweExternal1VerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    DeepsweExternal1ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = DeepsweExternal1ResourcesServer.run_webserver()
