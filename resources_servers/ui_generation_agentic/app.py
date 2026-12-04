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

"""Public scoring and workspace session routes for ui_generation_agentic."""

from collections import defaultdict
from statistics import fmean
from typing import Annotated, Any, ClassVar

from fastapi import Request, Response
from pydantic import BeforeValidator

from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    ResourcesSeedSessionRequest,
    ReverifyMode,
    reject_partial_typed_seed,
)
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.ui_generation_agentic.models import UiGenVerifyRequest


class UiGenerationInterfaceConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED


class UiGenerationAgenticResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: UiGenerationInterfaceConfig

    async def seed_session(
        self,
        request: Request,
        body: ResourcesSeedSessionRequest
        | Annotated[BaseSeedSessionRequest, BeforeValidator(reject_partial_typed_seed)],
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: UiGenVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Per-stack means over scored rollouts: reward, build pass rate, judge quality, tamper and agent-incomplete
        rates. The shared aggregation passes only scored (unmasked) rollouts here; see ``aggregate_metrics``."""
        values: dict[tuple[str, str], list[float]] = defaultdict(list)
        for rollout in (rollout for task in tasks for rollout in task):
            if rollout.get("mask_sample"):
                continue
            stack = rollout.get("stack") or "unknown"
            values[stack, "reward"].append(float(rollout.get("reward") or 0.0))
            values[stack, "build_passed"].append(float(bool(rollout.get("build_passed"))))
            values[stack, "tamper_detected"].append(float(bool(rollout.get("tamper_detected"))))
            stop = rollout.get("agent_stop_reason") or ""
            values[stack, "agent_incomplete"].append(float(stop.startswith("incomplete")))
            if isinstance(rollout.get("judge_quality"), int):
                values[stack, "judge_quality"].append(float(rollout["judge_quality"]))
        return {f"{stack}/mean/{key}": fmean(xs) for (stack, key), xs in sorted(values.items()) if xs}

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        """The shared aggregation plus each stack's masked rate, counted over every rollout (masked ones included)."""
        result = await super().aggregate_metrics(body)
        masked: dict[str, list[float]] = defaultdict(list)
        for rollout in body.verify_responses:
            masked[rollout.get("stack") or "unknown"].append(float(bool(rollout.get("mask_sample"))))
        result.agent_metrics.update({f"{stack}/mean/masked": fmean(xs) for stack, xs in sorted(masked.items())})
        return result


if __name__ == "__main__":
    UiGenerationAgenticResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = UiGenerationAgenticResourcesServer.run_webserver()
