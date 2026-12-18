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
"""Session adapter for the pinned OpenCode and Browser-Use worker."""

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from fastapi import HTTPException, Request
from pydantic import BaseModel

from nemo_gym.agents import (
    AgentCloseSessionResponse,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionState,
    SimpleResponsesAPIAgent,
)
from nemo_gym.core import (
    NeMoGymResponseCreateParamsNonStreaming,
    current_model_sampling_segment,
    decode_model_sampling,
)
from nemo_gym.trajectory import AgentObservationBundle, ModelCallRef, ObservationGap, TrajectoryRecord, TrajectoryTurn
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
    trajectory: TrajectoryRecord | None = None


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
        segment = current_model_sampling_segment()
        sampling = decode_model_sampling(segment) if segment else None
        self._bind_sampling(state.request.episode_id.capture_key, sampling)
        params["sampling"] = sampling.model_dump(mode="json") if sampling else None
        if state.params is not None and state.params != params:
            raise AgentSessionConflictError("Activation retry changed its input")
        if state.activation is None:
            state.params = params

            async def generate():
                row = state.row.model_copy(update={"responses_create_params": body, "model_sampling": sampling})
                try:
                    result = await self._execute(row)
                except Exception as error:
                    raise HTTPException(503, "SaaS worker unavailable") from error
                response = actor_response(row, result, harness=self.config.harness, model_name=self.config.model_name)
                if self.config.purpose == "grpo":
                    if not result.get("training_judge_pending"):
                        raise HTTPException(503, "SaaS actor produced no gradeable training evidence")
                    try:
                        from saas_bench.opencode.training import captured_history, read_calls
                        from saas_bench.wrapper.training_capture import select_inner_calls

                        rollout_id = state.request.episode_id.capture_key
                        calls = read_calls(
                            Path(self.config.training_capture_root)
                            / (hashlib.sha256(rollout_id.encode()).hexdigest() + ".jsonl")
                        )
                        calls, terminal = select_inner_calls(calls, result.get("inner_model_witnesses"), rollout_id)
                        response = type(response).model_validate(
                            {
                                **response.model_dump(mode="json"),
                                "id": terminal,
                                "output": captured_history(calls, rollout_id, terminal),
                            }
                        )
                        state.trajectory = TrajectoryRecord(
                            task_id=state.request.task_id.task_id,
                            rollout_id=rollout_id,
                            turns=[
                                TrajectoryTurn(
                                    invocation_id=state.request.agent_session_id,
                                    task_id=state.request.task_id.task_id,
                                    rollout_id=rollout_id,
                                    turn_no=i,
                                    step_count=i,
                                    timestamp=time.time(),
                                    model_calls=[
                                        ModelCallRef(
                                            model_ref=self.config.model_server, response_id=call["response"]["id"]
                                        )
                                    ],
                                )
                                for i, call in enumerate(calls, 1)
                            ],
                        )
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        raise HTTPException(503, "SaaS actor capture unavailable") from error
                return type(response).model_validate({**response.model_dump(mode="json"), "saas_bench_result": result})

            state.activation = asyncio.create_task(generate())
        return await state.activation

    def _bind_sampling(self, rollout_id, sampling):
        if self.config.purpose != "grpo":
            return
        if sampling is None or sampling.temperature != 1 or sampling.top_p != 1 or sampling.max_output_tokens is None:
            raise HTTPException(422, "GRPO requires framework temperature=1, top_p=1 and output cap")
        if sampling.max_output_tokens < self.config.output_tokens:
            raise HTTPException(422, "Framework output cap is smaller than the actor profile")
        root = Path(self.config.training_capture_root)
        root.mkdir(parents=True, exist_ok=True)
        value = {
            "rollout_id": rollout_id,
            "sampling": {
                "temperature": sampling.temperature,
                "top_p": sampling.top_p,
                "max_tokens": sampling.max_output_tokens,
            },
        }
        path = root / (hashlib.sha256(rollout_id.encode()).hexdigest() + ".request.json")
        try:
            with path.open("x") as stream:
                json.dump(value, stream)
        except FileExistsError:
            if json.loads(path.read_text()) != value:
                raise AgentSessionConflictError("Sampling changed during a rollout retry") from None

    async def _close_agent_session_state(self, state: SaasSession):
        if state.activation is not None:
            if not state.activation.done():
                state.activation.cancel()
            # Activation failure is separate from cleanup. Never poison close retries.
            await asyncio.gather(state.activation, return_exceptions=True)
        identity = hashlib.sha256(state.request.episode_id.capture_key.encode()).hexdigest()
        output = Path(self.config.output_root).resolve() / identity
        await self._stop_recorded_apps(output, self._worker_environment(dict(__import__("os").environ)))
        remaining = list((output / "enroot-state").glob("*.enroot.pid"))
        if remaining:
            raise RuntimeError("SaaS application cleanup is incomplete")
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            cleanup_confirmed=True,
            trajectory=state.trajectory,
            agent_observations=AgentObservationBundle(
                source="saas_bench",
                gaps=[
                    ObservationGap(
                        code="observation_capture_failed", detail="Worker tool evidence is in episode artifacts"
                    )
                ],
            ),
        )


if __name__ == "__main__":
    SaasV11Agent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SaasV11Agent.run_webserver()
