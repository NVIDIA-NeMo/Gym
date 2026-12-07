# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public session, scoring and metrics endpoints for Prime instruction following."""

from typing import ClassVar

from fastapi import Request, Response

from nemo_gym.server_runtime import ResourcesSeedSessionRequest, ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.partner_if.app import VerifyRequest
from resources_servers.partner_if.metrics import PartnerIFMetricsMixin


class PrimeIFInterfaceConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED


class PrimeIFResourcesServer(PartnerIFMetricsMixin, CheckpointedWorkspaceResourcesServer):
    config: PrimeIFInterfaceConfig

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: VerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    PrimeIFResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = PrimeIFResourcesServer.run_webserver()
