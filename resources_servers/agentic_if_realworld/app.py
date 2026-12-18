# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""HTTP configuration and routes for frozen Agentic IF verification."""

import os
from pathlib import Path
from typing import ClassVar, Literal

from fastapi import FastAPI, HTTPException
from pydantic import PositiveInt

from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.server_runtime import BaseResourcesServerConfig, ReverifyMode, SimpleResourcesServer
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.agentic_if_realworld.benchmark.core import (
    DEFAULT_JUDGE_MODEL,
    judge,
    summarize,
    summary_metrics,
)
from resources_servers.agentic_if_realworld.benchmark.scoring import validate_judge_config
from resources_servers.agentic_if_realworld.benchmark.transport import RetryableTransportError
from resources_servers.agentic_if_realworld.verifier import (
    VERIFIER_FIXTURE as VERIFIER_FIXTURE,
)
from resources_servers.agentic_if_realworld.verifier import (
    FixtureVerifier as FixtureVerifier,
)
from resources_servers.agentic_if_realworld.verifier import (
    Verifier as Verifier,
)
from resources_servers.agentic_if_realworld.verifier import (
    VerifyRequest as VerifyRequest,
)
from resources_servers.agentic_if_realworld.verifier import (
    VerifyResponse as VerifyResponse,
)
from resources_servers.agentic_if_realworld.verifier import (
    cached_dataset as cached_dataset,
)
from resources_servers.agentic_if_realworld.verifier import (
    cached_preflight as cached_preflight,
)
from resources_servers.agentic_if_realworld.verifier import (
    project_gym_response as project_gym_response,
)


class ResourcesConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    dataset_dir: str = ""
    receipt_dir: str
    judge_endpoint: str
    judge_model: str = DEFAULT_JUDGE_MODEL
    judge_api_key_env: str = "AGENTIC_IF_JUDGE_API_KEY"
    judge_reasoning: str = "medium"
    judge_evidence_transport: Literal["quotes", "evidence_ids_v1", "evidence_ids_or_quotes_v1"] = "quotes"
    synthetic: bool = False
    split_registry_path: str = ""
    ground_truth_path: str = ""
    response_source: Literal["raw_receipt", "gym_response"] = "raw_receipt"
    output_permissions: Literal["private", "umask"] = "private"
    policy_output_token_limit: PositiveInt | None = None


class ResourcesServer(SimpleResourcesServer):
    config: ResourcesConfig

    def setup_webserver(self) -> FastAPI:
        # Config construction stays secret-free for Gym's dry run; serving must be ready to judge.
        validate_judge_config(self.config.judge_endpoint, self.config.judge_model)
        if not os.environ.get(self.config.judge_api_key_env):
            raise ValueError(f"{self.config.judge_api_key_env} is not set")
        return super().setup_webserver()

    async def verify(self, body: VerifyRequest) -> VerifyResponse:
        if not self.config.synthetic:
            cached_preflight(self.config.split_registry_path, self.config.ground_truth_path, self.config.dataset_dir)
        verifier = Verifier(
            dataset=cached_dataset(self.config.dataset_dir, self.config.synthetic),
            receipt_dir=Path(self.config.receipt_dir),
            endpoint=self.config.judge_endpoint,
            model=self.config.judge_model,
            key_env=self.config.judge_api_key_env,
            reasoning=self.config.judge_reasoning,
            evidence_transport=self.config.judge_evidence_transport,
            response_source=self.config.response_source,
        )
        try:
            return await verifier.verify(body)
        except RetryableTransportError as error:
            if error.http_status in (401, 403):
                raise HTTPException(status_code=error.http_status, detail=str(error)) from error
            # 503 tells the driver this task alone waits for a resume; other verify errors stay 500.
            raise HTTPException(status_code=503, detail=str(error)) from error

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        """Keep the frozen full-cohort denominator for native, reverify and reaggregate runs."""
        if not self.config.synthetic:
            cached_preflight(self.config.split_registry_path, self.config.ground_truth_path, self.config.dataset_dir)
        dataset = cached_dataset(self.config.dataset_dir, self.config.synthetic)
        for row in body.verify_responses:
            identifier = row.get("item_id")
            if not isinstance(identifier, str) or identifier not in dataset.inputs or row.get("task_id") != identifier:
                raise ValueError("Aggregate result has an unknown or inconsistent frozen task identifier")
            if row.get("verifier_metadata") != {
                "item_id": identifier,
                "dataset_sha256": dataset.manifest_sha256,
                "input_sha256": judge.sha(dataset.request(identifier)),
            }:
                raise ValueError("Aggregate result provenance differs from frozen dataset")
            scored = row.get("scoring_status") == "scored"
            if (
                row.get("mask_sample") is not (not scored)
                or row.get("evaluation_completed", scored) is not scored
                or row.get("reward") != float(scored and row.get("item_verdict") == "pass")
            ):
                raise ValueError("Aggregate result has inconsistent grade, reward or masking")
        metrics = summary_metrics(summarize(body.verify_responses, dataset))
        aggregate = await super().aggregate_metrics(body)
        aggregate.agent_metrics.update(metrics)
        aggregate.key_metrics = metrics
        return aggregate


if __name__ == "__main__":
    ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = ResourcesServer.run_webserver()  # noqa: F401
