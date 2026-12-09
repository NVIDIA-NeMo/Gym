# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Session adapter for the pinned OpenCode and Browser-Use worker."""

import asyncio
from dataclasses import dataclass
from typing import ClassVar

from fastapi import Request
from pydantic import BaseModel

from nemo_gym.agents import (
    AgentCloseSessionResponse,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionState,
    SimpleResponsesAPIAgent,
)
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming, skip_token_capture_context
from nemo_gym.trajectory import AgentObservationBundle, ObservationGap
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.saas_bench_agent.response import actor_response
from responses_api_agents.saas_bench_agent.schemas import SaasBenchRunRequest
from responses_api_agents.saas_bench_agent.v11_runner import SaasV11Config, SaasV11WorkerRunner


class SaasContext(BaseModel):
    row: SaasBenchRunRequest


@dataclass
class SaasSession(AgentSessionState):
    row: SaasBenchRunRequest
    activation: asyncio.Task | None = None
    params: dict | None = None


class SaasV11Agent(SaasV11WorkerRunner, SimpleResponsesAPIAgent):
    """Run one isolated worker per seeded session; the environment owns grading."""

    config: SaasV11Config
    agent_context_model: ClassVar[type[BaseModel]] = SaasContext

    def setup_webserver(self):
        app = super().setup_webserver()
        # This adapter exposes sessions and Responses, never the deprecated agent endpoint.
        app.router.routes = [route for route in app.router.routes if getattr(route, "path", None) != "/run"]
        return app

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest):
        if body.sandbox_access is not None or body.tool_accesses or body.continuation is not None:
            raise AgentSeedRejectedError("SaaS uses its own isolated apps and one activation per episode")
        context = self.parse_agent_context(body)
        row = context.row.model_copy(update={"capture_rollout_id": body.episode_id.capture_key})
        if row.verifier_metadata["task_id"] != body.task_id.task_id:
            raise AgentSeedRejectedError("SaaS task metadata differs from the seeded task")
        self._prepare_runtime()
        return SaasSession(request=body, row=row)

    async def responses(self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming):
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise AgentSessionConflictError("Seed a SaaS agent session before activation")
        state = self._require_agent_session(session_id)
        if not isinstance(state, SaasSession):
            raise AgentSessionConflictError("Unexpected SaaS session state")
        rollout_id = request.path_params.get("rollout_id")
        if rollout_id != state.request.episode_id.capture_key:
            raise AgentSessionConflictError("Activation rollout differs from the seeded episode")
        params = body.model_dump(mode="json")
        if params != state.row.responses_create_params.model_dump(mode="json"):
            raise AgentSessionConflictError("Activation input differs from the seeded request")
        if state.params is not None and state.params != params:
            raise AgentSessionConflictError("Activation retry changed its input")
        if state.activation is None:
            state.params = params

            async def generate():
                with skip_token_capture_context(bool(state.row.skip_token_capture)):
                    result = await self._execute(state.row)
                return actor_response(
                    state.row, result, harness=self.config.harness, model_name=self.config.model_name
                )

            state.activation = asyncio.create_task(generate())
        return await state.activation

    async def _close_agent_session_state(self, state: SaasSession):
        if state.activation is not None and not state.activation.done():
            state.activation.cancel()
        if state.activation is not None:
            outcomes = await asyncio.gather(state.activation, return_exceptions=True)
            if isinstance(outcomes[0], Exception):
                raise outcomes[0]
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            cleanup_confirmed=True,
            agent_observations=AgentObservationBundle(
                source="saas_bench",
                gaps=[
                    ObservationGap(code="observation_capture_failed", detail="Worker evidence is in episode artifacts")
                ],
            ),
        )


if __name__ == "__main__":
    SaasV11Agent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SaasV11Agent.run_webserver()
