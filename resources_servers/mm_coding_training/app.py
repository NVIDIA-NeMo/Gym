# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public scoring and workspace session routes for mm_coding_training."""

from pathlib import Path
from typing import ClassVar

from fastapi import Request, Response

from nemo_gym.server_runtime import ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.mm_coding_training.models import CodingRequest
from resources_servers.mm_coding_training.quality import QualityVerifier, ScoringInput


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=QualityVerifier,
    request_model=ScoringInput,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


class CodingInterfaceConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class CodingTrainingServer(CheckpointedWorkspaceResourcesServer):
    config: CodingInterfaceConfig
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"

    async def verify(self, request: Request, body: CodingRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


if __name__ == "__main__":
    CodingTrainingServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = CodingTrainingServer.run_webserver()
