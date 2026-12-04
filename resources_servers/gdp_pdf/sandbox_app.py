# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public GDP.pdf workspace session and grading endpoints."""

from typing import ClassVar

from fastapi import Request, Response

from nemo_gym.server_runtime import ResourcesSeedSessionRequest, ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.gdp_pdf.app import GdpPdfResourcesServer, GdpPdfVerifyRequest


class GdpPdfSandboxConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class GdpPdfSandboxResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: GdpPdfSandboxConfig
    _score_fn = staticmethod(GdpPdfResourcesServer._score_fn)
    compute_metrics = GdpPdfResourcesServer.compute_metrics
    get_key_metrics = GdpPdfResourcesServer.get_key_metrics

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: GdpPdfVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    GdpPdfSandboxResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = GdpPdfSandboxResourcesServer.run_webserver()
