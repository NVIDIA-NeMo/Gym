# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Toolathlon grading against recorded evaluation results."""

from __future__ import annotations

from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from pydantic import Field, JsonValue

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.verification import VerifierFixture
from resources_servers.toolathlon_verified.models import ToolathlonVerifyRequest, ToolathlonVerifyResponse
from resources_servers.toolathlon_verified.sandbox import TaskSandboxError


if TYPE_CHECKING:
    from environment_servers.toolathlon_verified.app import ToolathlonWorkspaces


def _fixture_server() -> ToolathlonWorkspaces:
    from environment_servers.toolathlon_verified.app import (
        ToolathlonVerifiedResourcesServerConfig,
        ToolathlonWorkspaces,
    )

    config = ToolathlonVerifiedResourcesServerConfig(
        host="127.0.0.1",
        port=9000,
        name="toolathlon_verified_fixture",
        entrypoint="app.py",
        toolathlon_checkout="fixture",
        task_image="fixture",
    )
    return ToolathlonWorkspaces.model_construct(config=config)


class _FixtureRequest(ToolathlonVerifyRequest):
    """A verify request plus what the fixture's stand-in task container reports."""

    fixture_evaluation: dict[str, JsonValue] | None = Field(default=None, exclude=True)
    fixture_failure: list[str] | None = Field(default=None, exclude=True)


class _FixtureBox:
    def __init__(self, evaluation: dict[str, JsonValue] | None) -> None:
        self.evaluation = evaluation
        self.sandbox = self

    async def evaluate(self, trajectory: dict[str, Any], **_: Any) -> dict[str, Any]:
        if self.evaluation is None:
            raise TaskSandboxError("evaluation_failed", "no evaluation result")
        return dict(self.evaluation)

    async def stop(self, **_: Any) -> None:
        return None


async def _invoke_fixture(server: ToolathlonWorkspaces, body: _FixtureRequest) -> ToolathlonVerifyResponse:
    from environment_servers.toolathlon_verified.app import _Session

    session_id = "fixture-session"
    state = _Session(body.verifier_metadata, box=_FixtureBox(body.fixture_evaluation), ready_at=monotonic())
    if body.fixture_failure is not None:
        state.failure = (body.fixture_failure[0], body.fixture_failure[1])
    server._sessions[session_id] = state
    server._verification_receipts.pop(session_id, None)
    return await server.verify(SimpleNamespace(session={SESSION_ID_KEY: session_id}), body)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_fixture_server,
    request_model=_FixtureRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
    invoke=_invoke_fixture,
)
