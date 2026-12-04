# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public session, metrics and verifier endpoints for live SWE instruction following."""

from functools import partial
from pathlib import Path
from typing import ClassVar

from fastapi import Request, Response

from environment_servers.partner_if_swe.app import SWEIFConfig, SWEIFWorkspaces
from nemo_gym.server_runtime import ResourcesSeedSessionRequest, ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.partner_if.metrics import PartnerIFMetricsMixin
from resources_servers.partner_if.swe_models import SWEIFVerifyRequest
from resources_servers.partner_if.verifier_fixture import create_fixture_server


class SWEIFResourcesConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED


class SWEIFResourcesServer(PartnerIFMetricsMixin, CheckpointedWorkspaceResourcesServer):
    config: SWEIFResourcesConfig

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: SWEIFVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=partial(
        create_fixture_server,
        SWEIFWorkspaces,
        SWEIFConfig,
        entrypoint="swe_app.py",
        sandbox_provider="sandbox",
        sandbox_config={},
    ),
    request_model=SWEIFVerifyRequest,
    cases_path=Path(__file__).parent / "tests/swe_verifier_cases.jsonl",
    invoke=SWEIFWorkspaces.grade_if,
)


if __name__ == "__main__":
    SWEIFResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SWEIFResourcesServer.run_webserver()
