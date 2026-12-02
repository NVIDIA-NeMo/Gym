# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session input and grading evidence exchanged by the VS-Bench components."""

from typing import Literal

from fastapi import Request
from pydantic import BaseModel, JsonValue

from nemo_gym.agents import (
    AgentCloseSessionResponse,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionState,
    SimpleResponsesAPIAgent,
)
from nemo_gym.core import NeMoGymResponse


EVIDENCE_KEY = "vs_bench_evidence"


class ReferenceContext(BaseModel):
    track: Literal["reasoning", "perception"]
    game: str
    author_revision: str
    dataset_revision: str
    source_prompt_text: dict[str, str]
    next_legal_actions: dict[str, JsonValue] | list[JsonValue] | None = None


class GameplayContext(BaseModel):
    track: Literal["gameplay"]
    game: str
    author_revision: str
    protocol: str | None = None
    paper_episode: dict[str, JsonValue] | None = None


class VSBenchSessionAgent(SimpleResponsesAPIAgent):
    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AgentSessionState:
        if body.sandbox_access is not None or self.effective_tool_accesses(body):
            raise AgentSeedRejectedError("VS-Bench does not accept tool or sandbox grants")
        return AgentSessionState(request=body)

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        return AgentCloseSessionResponse(agent_session_id=state.request.agent_session_id)

    def session_context(self, request: Request) -> BaseModel:
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise AgentSessionConflictError("Seed a VS-Bench session before inference")
        context = self.parse_agent_context(self._require_agent_session(session_id).request)
        assert context is not None
        return context


def with_evidence(response: NeMoGymResponse, **evidence: JsonValue) -> NeMoGymResponse:
    return NeMoGymResponse.model_validate({**response.model_dump(), EVIDENCE_KEY: evidence})


def get_evidence(response: NeMoGymResponse) -> dict[str, JsonValue] | None:
    evidence = (response.model_extra or {}).get(EVIDENCE_KEY)
    if evidence is None:
        return None
    if not isinstance(evidence, dict):
        raise ValueError("Invalid VS-Bench agent evidence")
    return evidence
