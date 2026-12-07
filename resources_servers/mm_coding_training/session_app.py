# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public endpoints for multimodal coding tasks that retain a workspace answer through verification."""

from fastapi import Request, Response

from nemo_gym.server_runtime import ResourcesSeedSessionRequest
from nemo_gym.server_runtime.workspace_sessions import forward_workspace_session
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.mm_coding_training.app import VERIFIER_FIXTURE as VERIFIER_FIXTURE
from resources_servers.mm_coding_training.app import CodingTrainingServer


class SessionCodingTrainingServer(CodingTrainingServer):
    checkpoint_mode = "restart_only"
    checkpoint_verify = "wait"

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )


if __name__ == "__main__":
    SessionCodingTrainingServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SessionCodingTrainingServer.run_webserver()
