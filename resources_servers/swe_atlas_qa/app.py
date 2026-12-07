# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public routes for the SWE Atlas Q&A task and rubric verifier."""

from fastapi import Request, Response

from nemo_gym.server_runtime import ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.swe_atlas_qa.models import SWEAtlasQARequest, SWEAtlasQAVerifyRequest


class SWEAtlasQAResourcesServerConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE = ReverifyMode.UNSUPPORTED
    # Existing harness recipes interpolate the model relay URL from the public configuration.
    sandbox_model_base_url: str | None = None


class SWEAtlasQAResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: SWEAtlasQAResourcesServerConfig

    async def seed_session(self, request: Request, body: SWEAtlasQARequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: SWEAtlasQAVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    SWEAtlasQAResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SWEAtlasQAResourcesServer.run_webserver()
