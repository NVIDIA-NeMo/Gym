# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gym session adapter for original-harness and OpenCode AgentVista activation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Literal

from fastapi import Request

from nemo_gym.agents import (
    AgentCloseSessionResponse,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionState,
    SimpleResponsesAPIAgent,
)
from nemo_gym.agents.workspace_trial import WorkspaceTrialAgentConfig
from nemo_gym.client import get_response_json, raise_for_status, rollout_path_prefix
from nemo_gym.config import ResourcesServerRef
from nemo_gym.core import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    current_model_sampling_segment,
    current_rollout_id,
    model_sampling_path_segment,
)
from nemo_gym.server_runtime.workspace_trials import workspace_agent_headers
from nemo_gym.trajectory import AgentObservationBundle, ObservationGap
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.agentvista_agent.models import (
    AgentVistaContext,
    AgentVistaRunRequest,
    WorkspaceActivation,
    WorkspaceClose,
)


class AgentVistaConfig(WorkspaceTrialAgentConfig):
    resources_server: ResourcesServerRef | None = None
    model_name: str


@dataclass
class AgentVistaSession(AgentSessionState):
    context: AgentVistaContext
    activation: asyncio.Task | None = None


class AgentVistaAgent(SimpleResponsesAPIAgent):
    """Execute episodes in separate processes so runtime globals cannot cross slots."""

    config: AgentVistaConfig
    agent_context_model = AgentVistaContext

    def multiple_workers_unsupported_reason(self) -> str:
        return "AgentVista worker admission and in-flight episode bindings are process-local; use one server worker"

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AgentVistaSession:
        if body.sandbox_access is not None:
            raise AgentSeedRejectedError("AgentVista uses its Environment Server for the code tool workspace")
        if any(access.required for access in self.effective_tool_accesses(body)):
            raise AgentSeedRejectedError("AgentVista does not support required external tool grants")
        context = self.parse_agent_context(body)
        if context is None:
            raise AgentSeedRejectedError("AgentVista requires verifier_metadata in agent_context")
        required = {"task_id", "source_sha256", "category_id", "harness_version"}
        if not required.issubset(context.verifier_metadata):
            raise AgentSeedRejectedError("AgentVista task context is incomplete; prepare the dataset again")
        return AgentVistaSession(request=body, context=context)

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        assert isinstance(state, AgentVistaSession)
        if state.activation is not None:
            await self._workspace_request("close", WorkspaceClose(agent_session_id=state.request.agent_session_id))
        if state.activation is not None and not state.activation.done():
            state.activation.cancel()
            try:
                await state.activation
            except asyncio.CancelledError:
                pass
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            cleanup_confirmed=True,
            agent_observations=AgentObservationBundle(
                source="agentvista",
                gaps=[
                    ObservationGap(
                        code="observation_capture_failed",
                        detail="Native events are retained in the result; typed tool/model joins are unavailable",
                    )
                ],
            ),
        )

    async def responses(self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise AgentSessionConflictError("Seed an AgentVista agent session before activation")
        state = self._require_agent_session(session_id)
        assert isinstance(state, AgentVistaSession)
        legacy = AgentVistaRunRequest(
            responses_create_params=body,
            verifier_metadata=state.context.verifier_metadata,
            _ng_rollout_id=state.request.episode_id.capture_key,
        )
        if state.activation is not None and not state.activation.done():
            raise AgentSessionConflictError("AgentVista session already has an active activation")
        state.activation = asyncio.create_task(self._execute(legacy, session_id))
        result = await state.activation
        # The worker has no judge credentials and never assigns a measured reward.
        # The Resources Server receives the evidence, applies the original judge, and aggregates scores.
        from responses_api_agents.agentvista_agent.runtime.results import policy_response

        return policy_response(legacy, result, self.config.model_name)

    async def _workspace_request(
        self, operation: Literal["activate", "close"], body: WorkspaceActivation | WorkspaceClose
    ) -> dict:
        prefix = rollout_path_prefix(current_rollout_id()) + model_sampling_path_segment(
            current_model_sampling_segment()
        )
        upstream = await self.server_client.post(
            server_name=self.config.workspace_environment.name,
            url_path=f"{prefix}/{operation}",
            json=body.model_dump(mode="json", by_alias=True),
            headers=workspace_agent_headers(),
            allow_redirects=False,
            _resend_after_disconnect=False,
        )
        await raise_for_status(upstream)
        return await get_response_json(upstream)

    async def _execute(self, body: AgentVistaRunRequest, session_id: str) -> dict:
        try:
            return await self._workspace_request(
                "activate",
                WorkspaceActivation(
                    rollout_id=body.capture_rollout_id,
                    agent_session_id=session_id,
                    episode=body,
                    model_url=self.resolve_model_base_url(self.config.model_server.name, body.capture_rollout_id),
                ),
            )
        except asyncio.CancelledError:
            await self._workspace_request("close", WorkspaceClose(agent_session_id=session_id))
            raise


if __name__ == "__main__":
    AgentVistaAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AgentVistaAgent.run_webserver()
