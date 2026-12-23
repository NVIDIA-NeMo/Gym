# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Non-Agentic IF verification and aggregate metrics for the shipped single-turn environment."""

import json
import os
from functools import cached_property
from pathlib import Path

from fastapi import HTTPException

from benchmarks.non_agentic_if.prepare import DEFAULT_DATA_DIR, ROOT, fetch_release, private_directory
from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.server_runtime import BaseResourcesServerConfig, SimpleResourcesServer
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.non_agentic_if.fixtures import VERIFIER_FIXTURE as VERIFIER_FIXTURE
from resources_servers.non_agentic_if.judge import DIRECT_CODEX_PROFILE
from resources_servers.non_agentic_if.reporting import aggregate
from resources_servers.non_agentic_if.verifier import Verifier, VerifyRequest, VerifyResponse


class ResourcesConfig(BaseResourcesServerConfig):
    receipt_dir: Path
    capture_dir: Path


class ResourcesServer(SimpleResourcesServer):
    config: ResourcesConfig

    @cached_property
    def verifier(self) -> Verifier:
        dataset = fetch_release(
            Path(os.environ.get("NON_AGENTIC_IF_DATA_DIR") or DEFAULT_DATA_DIR),
            json.loads((ROOT / "source_manifest.json").read_bytes()),
        )
        return Verifier(
            dataset,
            private_directory(self.config.receipt_dir),
            private_directory(self.config.capture_dir),
            os.getenv("NON_AGENTIC_IF_JUDGE_PROFILE", DIRECT_CODEX_PROFILE),
        )

    async def verify(self, body: VerifyRequest) -> VerifyResponse:
        return await self.verifier.verify(body)

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        try:
            return aggregate(body.verify_responses)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error


if __name__ == "__main__":
    ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = ResourcesServer.run_webserver()
