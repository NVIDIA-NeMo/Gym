# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public document session and answer-scoring endpoints."""

from typing import ClassVar

from fastapi import Request, Response
from pydantic import JsonValue

from nemo_gym.server_runtime import ResourcesSeedSessionRequest, ReverifyMode
from nemo_gym.server_runtime.workspace_sessions import (
    CheckpointedWorkspaceResourcesConfig,
    CheckpointedWorkspaceResourcesServer,
    forward_workspace_session,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.pdf_analyst_qa.models import PdfAnalystQaVerifyRequest
from resources_servers.pdf_analyst_qa.verifier_fixture import (
    FIXTURE_CASES_PATH,
    create_fixture_server,
    fixture_request_model,
    invoke_fixture,
)


class PdfAnalystQaResourcesServerConfig(CheckpointedWorkspaceResourcesConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED


class PdfAnalystQaResourcesServer(CheckpointedWorkspaceResourcesServer):
    config: PdfAnalystQaResourcesServerConfig

    def compute_metrics(self, tasks: list[list[dict[str, JsonValue]]]) -> dict[str, JsonValue]:
        rows = [row for task in tasks for row in task]
        measured = [row for row in rows if row.get("evaluation_completed") and not row.get("mask_sample")]
        result: dict[str, JsonValue] = {
            "pdf_analyst_qa/scored_rollouts": len(measured),
            "pdf_analyst_qa/accuracy": sum(float(row["reward"]) for row in measured) / len(measured)
            if measured
            else None,
        }
        for field in ("semantic_correct", "format_compliant"):
            result[f"pdf_analyst_qa/{field}"] = (
                sum(row.get(field) is True for row in measured) / len(measured) if measured else None
            )
        return result

    def get_key_metrics(self, agent_metrics: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return {key: value for key, value in agent_metrics.items() if key.startswith("pdf_analyst_qa/")}

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "seed_session", body
        )

    async def verify(self, request: Request, body: PdfAnalystQaVerifyRequest) -> Response:
        return await forward_workspace_session(
            self.server_client, self.config.workspace_environment.name, request, "verify", body
        )


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_fixture_server,
    request_model=fixture_request_model(),
    cases_path=FIXTURE_CASES_PATH,
    invoke=invoke_fixture,
)


if __name__ == "__main__":
    PdfAnalystQaResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = PdfAnalystQaResourcesServer.run_webserver()
