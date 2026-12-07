# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public endpoint for the DeepCAD geometry verifier."""

from fastapi import Request, Response

from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    WorkspaceSessionResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.deepcad.models import DeepCADVerifyRequest


class DeepCADResourcesServer(WorkspaceSessionResourcesServer):
    config: CheckpointedWorkspaceResourcesConfig

    async def verify(self, request: Request, body: DeepCADVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    DeepCADResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = DeepCADResourcesServer.run_webserver()
