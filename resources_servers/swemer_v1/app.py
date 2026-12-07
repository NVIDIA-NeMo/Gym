# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public dataset, session and verification endpoints for swemer_v1."""

from fastapi import Request, Response

from nemo_gym.server_runtime import ResourcesSeedSessionRequest
from nemo_gym.server_runtime.workspace_sessions import CheckpointedWorkspaceResourcesServer, forward_workspace_session
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swemer_v1.models import SwemerV1SeedSessionRequest, SwemerV1VerifyRequest


class SwemerV1ResourcesServer(CheckpointedWorkspaceResourcesServer):
    async def seed_session(
        self, request: Request, body: SwemerV1SeedSessionRequest | ResourcesSeedSessionRequest
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: SwemerV1VerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    SwemerV1ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SwemerV1ResourcesServer.run_webserver()
