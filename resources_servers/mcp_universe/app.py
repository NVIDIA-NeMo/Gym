# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import Any, ClassVar

from pydantic import ConfigDict, Field

from nemo_gym.server_runtime.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture

from .evaluator.runner import evaluate_task


class McpUniverseResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class McpUniverseVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: dict[str, Any] = Field(default_factory=dict)


class McpUniverseVerifier:
    async def verify(self, body: McpUniverseVerifyRequest) -> BaseVerifyResponse:
        evaluators = body.verifier_metadata.get("evaluators") or []
        passed, _ = await evaluate_task(evaluators, body.response.output_text or "")
        return BaseVerifyResponse(**body.model_dump(), reward=float(passed))


class McpUniverseResourcesServer(McpUniverseVerifier, SimpleResourcesServer):
    config: McpUniverseResourcesServerConfig


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=McpUniverseVerifier,
    request_model=McpUniverseVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    McpUniverseResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = McpUniverseResourcesServer.run_webserver()  # noqa: F401
