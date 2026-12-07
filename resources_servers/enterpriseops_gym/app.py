# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public EnterpriseOps-Gym task, tool and verification endpoints."""

from pathlib import Path
from typing import Any, Dict, List

from fastapi import Body, FastAPI, Request, Response
from pydantic import JsonValue

from nemo_gym.metrics import compute_pass_majority_metrics, compute_subset_metrics, highest_k_metrics
from nemo_gym.server_runtime import ResourcesSeedSessionRequest
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.enterpriseops_gym.models import EnterpriseOpsGymVerifyRequest, GymToolCall
from resources_servers.enterpriseops_gym.verifier import FinalStateVerifier, FinalStateVerifyRequest


class EnterpriseOpsGymResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: CheckpointedWorkspaceResourcesConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/{tool_name}")(self.call_tool)
        return app

    async def call_tool(
        self, request: Request, tool_name: str, arguments: dict[str, JsonValue] = Body(default_factory=dict)
    ) -> Response:
        return await forward_workspace_session(
            self.server_client,
            self.config.workspace_environment.name,
            request,
            "call_tool",
            GymToolCall(tool_name=tool_name, arguments=arguments),
        )

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: EnterpriseOpsGymVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )

    @staticmethod
    def _scores(rollout: Dict[str, Any]) -> Dict[str, float]:
        return {"success": rollout["reward"], "verifier_pass_rate": rollout.get("verifier_pass_rate", 0.0)}

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        metrics, _, _, _ = compute_pass_majority_metrics(tasks, score_fn=self._scores)
        metrics.pop("per_sample_aggregate", None)
        metrics.update(compute_subset_metrics(tasks, subset_key="domain", score_fn=self._scores))
        return metrics

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        key = {
            name: agent_metrics[name] for name in ("mean/input_tokens", "mean/output_tokens") if name in agent_metrics
        }
        key.update(
            highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]", score_names=["success", "verifier_pass_rate"])
        )
        return key


# Exercises the server's scoring against final database states built in SQLite: the verifiers need no gym servers.
VERIFIER_FIXTURE = VerifierFixture(
    server_factory=FinalStateVerifier,
    request_model=FinalStateVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    EnterpriseOpsGymResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = EnterpriseOpsGymResourcesServer.run_webserver()  # noqa: F401
