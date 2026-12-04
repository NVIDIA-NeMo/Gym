# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public session, tool, verification and metrics routes for Toolathlon."""

from typing import ClassVar

from fastapi import FastAPI, Request, Response
from pydantic import JsonValue

from nemo_gym.server_runtime import ResourcesSeedSessionRequest, ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.toolathlon_verified.models import ToolathlonSeedRequest, ToolathlonVerifyRequest
from resources_servers.toolathlon_verified.trajectory import STATUS_MAX_TURNS
from resources_servers.toolathlon_verified.verifier_fixture import VERIFIER_FIXTURE as VERIFIER_FIXTURE


SERVER_NAME = "toolathlon_verified"


class ToolathlonInterfaceConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED


class ToolathlonVerifiedResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: ToolathlonInterfaceConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/{tool_name}")(self.call_tool)
        return app

    async def seed_session(
        self, request: Request, body: ResourcesSeedSessionRequest | ToolathlonSeedRequest
    ) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def call_tool(self, request: Request, tool_name: str) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "call_tool", None, tool_name=tool_name
        )

    async def verify(self, request: Request, body: ToolathlonVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )

    def compute_metrics(self, tasks: list[list[dict[str, JsonValue]]]) -> dict[str, JsonValue]:
        """Pass rate and how rollouts ended. Gym passes only unmasked rows and reports the masked ones as coverage."""
        rows = [row for task in tasks for row in task]
        time_limit_kind = f"{SERVER_NAME}:task_time_limit"
        return {
            f"{SERVER_NAME}/scored_rollouts": len(rows),
            f"{SERVER_NAME}/pass_rate": sum(float(row["reward"]) for row in rows) / len(rows) if rows else None,
            f"{SERVER_NAME}/ran_out_of_steps": sum(row.get("agent_status") == STATUS_MAX_TURNS for row in rows),
            f"{SERVER_NAME}/ran_out_of_time": sum(row.get("failure_kind") == time_limit_kind for row in rows),
        }

    def get_key_metrics(self, agent_metrics: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return {key: value for key, value in agent_metrics.items() if key.startswith(f"{SERVER_NAME}/")}


if __name__ == "__main__":
    ToolathlonVerifiedResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = ToolathlonVerifiedResourcesServer.run_webserver()  # noqa: F401
