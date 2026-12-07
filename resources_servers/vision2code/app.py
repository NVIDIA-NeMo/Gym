# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2026 Vision2Code Authors
# SPDX-License-Identifier: Apache-2.0
# Judge recovery adapted from https://github.com/image2code/vision2code
# Source: vision2code/benchmark/run_benchmark.py; revision 000f2e162dd62fac5637c718e018d7123b3aff1e.
# License: Apache-2.0; see NOTICE.
"""Public verifier for the Vision2Code render-and-grade Environment Server."""

from fastapi import Request, Response
from pydantic import Field

from nemo_gym.config import EnvironmentServerRef
from nemo_gym.server_runtime import BaseResourcesServerConfig
from nemo_gym.server_runtime.workspace_sessions import WorkspaceSessionResourcesServer, forward_workspace_session
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.vision2code.models import Vision2CodeVerifyRequest
from resources_servers.vision2code.prepare import PreparationConfig
from resources_servers.vision2code.tests.verifier_fixture import VERIFIER_FIXTURE as VERIFIER_FIXTURE


class Vision2CodeConfig(BaseResourcesServerConfig):
    workspace_environment: EnvironmentServerRef
    preparation: PreparationConfig = Field(default_factory=PreparationConfig)


class Vision2CodeServer(WorkspaceSessionResourcesServer):
    config: Vision2CodeConfig

    async def verify(self, request: Request, body: Vision2CodeVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    Vision2CodeServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = Vision2CodeServer.run_webserver()
