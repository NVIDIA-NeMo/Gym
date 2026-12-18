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

"""Deprecated local episode entry point; new configurations use agent sessions."""

from contextlib import nullcontext
from typing import ClassVar

from fastapi import HTTPException, Request

from nemo_gym.agents import (
    AgentSessionConflictError,
    OutcomeAction,
    agent_outcome_policy,
    verification_failure_fields,
)
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.core import NeMoGymResponse
from nemo_gym.trajectory import AgentObservationBundle, TrajectoryRecord
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.opencode_agent.app import (
    _INTERNAL_OBSERVATIONS_KEY,
    _INTERNAL_TRAJECTORY_KEY,
    OpenCodeAgent,
    OpenCodeAgentRunRequest,
    OpenCodeAgentVerifyResponse,
)
from responses_api_agents.opencode_agent.observability import scope_opencode_trajectory


class OpenCodeLegacyAgent(OpenCodeAgent):
    """Preserve the local resources/agent/verifier relay for legacy configurations."""

    supports_row_reasoning_effort: ClassVar[bool] = True

    async def run(self, request: Request, body: OpenCodeAgentRunRequest) -> OpenCodeAgentVerifyResponse:
        if self._agent_session_id_from_request(request) is not None:
            raise AgentSessionConflictError("OpenCode sandbox sessions must use EnvironmentServer /run")
        if self.config.gzip_requests_enabled:
            raise HTTPException(
                422, "OpenCode requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
            )
        if self.config.resources_server is None:
            raise HTTPException(422, "Local OpenCode /run requires resources_server")
        participant = self.checkpoint_participant
        # Nothing of a local run is in a checkpoint: with checkpointing on it is a restart.
        async with (
            participant.restart_call(self.rollout_id_from_run(body)) if participant is not None else nullcontext()
        ):
            return await self._run_locally(request, body)

    async def _run_locally(self, request: Request, body: OpenCodeAgentRunRequest) -> OpenCodeAgentVerifyResponse:
        async with self.sem:
            cookies = request.cookies

            seed_resp = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/seed_session",
                json=body.model_dump(),
                cookies=cookies,
            )
            await raise_for_status(seed_resp)
            cookies = seed_resp.cookies

            rollout_id = self.rollout_id_from_run(body)
            agent_resp = await self.server_client.post(
                server_name=self.config.name,
                url_path=self.url_path_for_run("/v1/responses", body),
                json=body.responses_create_params,
                cookies=cookies,
            )
            await raise_for_status(agent_resp)
            cookies = agent_resp.cookies
            agent_resp_json = await get_response_json(agent_resp)
            raw_trajectory = agent_resp_json.pop(_INTERNAL_TRAJECTORY_KEY, None)
            trajectory = (
                scope_opencode_trajectory(TrajectoryRecord.model_validate(raw_trajectory), body, rollout_id)
                if isinstance(raw_trajectory, dict) and rollout_id is not None
                else None
            )
            raw_observations = (
                agent_resp_json.pop(_INTERNAL_OBSERVATIONS_KEY, None) if rollout_id is not None else None
            )
            observations = (
                AgentObservationBundle.model_validate(raw_observations) if isinstance(raw_observations, dict) else None
            )

            gym_resp = NeMoGymResponse.model_validate(agent_resp_json)
            if agent_outcome_policy(gym_resp) != OutcomeAction.VERIFY:
                # A failure the outcome policy does not grade, such as an endpoint outage or an unexplained OpenCode
                # exit, is not the model's score. The rollout fails without a reward, as it would through an
                # Environment Server, and collection may run it again.
                raise HTTPException(502, gym_resp.error.message if gym_resp.error else "OpenCode run failed")

            verify_resp = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/verify",
                json=body.model_dump() | {"response": agent_resp_json} | verification_failure_fields(gym_resp),
                cookies=cookies,
            )
            await raise_for_status(verify_resp)
            verify_json = await get_response_json(verify_resp)

            turns = sum(
                1
                for item in gym_resp.output
                if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant"
            )
            last = gym_resp.output[-1] if gym_resp.output else None
            naturally = getattr(last, "type", None) == "message" and getattr(last, "role", None) == "assistant"

            return OpenCodeAgentVerifyResponse.model_validate(
                verify_json
                | {"turns_used": turns, "finished_naturally": naturally}
                | ({"ng_agent_observations": observations} if observations is not None else {})
                | ({"ng_trajectory": trajectory.model_dump(mode="json")} if trajectory is not None else {})
            )


if __name__ == "__main__":
    OpenCodeLegacyAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = OpenCodeLegacyAgent.run_webserver()  # noqa: F401
