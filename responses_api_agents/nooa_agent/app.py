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

from __future__ import annotations

import asyncio
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from fastapi import Body, HTTPException, Request

from nemo_gym.agents import (
    AgentCloseSessionResponse,
    AgentContinuationCapabilities,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    SimpleResponsesAPIAgent,
    restrict_sandbox_network,
)
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_TIMEOUT,
    MODEL_OUTPUT_LIMIT,
    MODEL_REQUEST_ERROR,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    rollout_context,
)
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxSpec,
    create_provider,
    resolve_provider_config,
    resolve_provider_metadata,
)
from nemo_gym.server_runtime import DirectHTTPToolAccess
from nemo_gym.trajectory import AgentInvocation
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.nooa_agent.config import NOOAAgentConfig
from responses_api_agents.nooa_agent.result import finalize_run_result, is_transient_infrastructure_error
from responses_api_agents.nooa_agent.runner import (
    InProcessNOOARunner,
    NOOARunFailure,
    NOOARunner,
    NOOARunRequest,
    NOOARunResult,
)
from responses_api_agents.nooa_agent.sandbox_runner import SandboxNOOARunner
from responses_api_agents.nooa_agent.sandbox_runtime import prepare_nooa_runtime
from responses_api_agents.nooa_agent.termination import NOOATerminationReason


# The failure kind of each NOOA limit that ends a run.
_LIMIT_KINDS = {
    NOOATerminationReason.TIMEOUT_EXCEEDED: AGENT_TIMEOUT,
    NOOATerminationReason.POLICY_BUDGET_EXCEEDED: AGENT_LIMIT,
    NOOATerminationReason.MAX_ITERATIONS_EXCEEDED: AGENT_LIMIT,
    NOOATerminationReason.MAX_OUTPUT_TOKENS_EXCEEDED: MODEL_OUTPUT_LIMIT,
}


@dataclass
class NOOASessionState(AgentSessionState):
    tool_access: DirectHTTPToolAccess | None = None
    resources_cookies: dict[str, str] = field(default_factory=dict)
    model_cookies: dict[str, str] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closing: bool = False
    activation_key: tuple[NeMoGymResponseCreateParamsNonStreaming, str] | None = None
    execution: asyncio.Task[NeMoGymResponse] | None = None
    result: NOOARunResult | None = None
    runner: NOOARunner | None = None
    # A window session's first activation request; later activations repeat it.
    window_request: NeMoGymResponseCreateParamsNonStreaming | None = None
    window_route: str | None = None


# The reply field of a window session's activation: why it ended (``cut`` at a change of the window file, or
# ``finished`` with the run) and, for a cut, the response ids of its policy calls.
NOOA_WINDOW_KEY = "nooa_window"


class NOOAAgent(SimpleResponsesAPIAgent):
    """Run one NOOA activation per Environment Server-owned episode."""

    config: NOOAAgentConfig
    # Sandboxed mode runs NOOA inside the task sandbox, which calls the model server from there. Embedded mode
    # calls it from this host, which reaches the advertised node address as well.
    calls_model_from_sandbox: ClassVar[bool] = True

    def classify_outcome(self, native_result: Mapping[str, object]) -> AgentOutcome:
        """Report a trusted model rejection; the environment owns grading and retry policy."""
        status = native_result.get("model_status_code")
        if (
            native_result.get("termination_reason") == NOOATerminationReason.MODEL_REJECTED
            and type(status) is int
            and 400 <= status <= 599
        ):
            return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=status)
        limit = _LIMIT_KINDS.get(native_result.get("termination_reason"))
        if limit is not None:
            return AgentOutcome(failure_kind=limit)
        return AgentOutcome(failure_kind="unknown")

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> NOOASessionState:
        accesses = self.effective_tool_accesses(body)
        if any(access.required and not isinstance(access, DirectHTTPToolAccess) for access in accesses):
            raise HTTPException(422, "NOOA supports direct HTTP tool grants only")
        direct = [access for access in accesses if isinstance(access, DirectHTTPToolAccess)]
        if len(direct) > 1:
            raise HTTPException(422, "NOOA supports at most one direct HTTP tool grant")
        access = direct[0] if direct else None
        if body.continuation is not None and self.config.nooa.execution_mode != "sandboxed":
            raise AgentSeedRejectedError("NOOA window sessions need nooa.execution_mode: sandboxed")
        state = NOOASessionState(
            request=body,
            tool_access=access,
            resources_cookies=dict(access.cookies) if access else {},
        )
        tool_urls = [str(access.base_url)] if access else []
        required_tool_urls = [str(access.base_url)] if access and access.required else []
        if self.config.nooa.execution_mode == "embedded":
            state.runner = InProcessNOOARunner(
                invocation=self.config.nooa,
                server_client=self.server_client,
                model_server_name=self.config.model_server.name,
                max_policy_calls=self.config.max_policy_calls,
                policy=self.config.policy_settings,
                trace_dir=self.config.artifacts_dir / "embedded",
            )
        else:
            owns_sandbox = body.sandbox_access is None
            if owns_sandbox:
                if self.config.sandbox_provider is None:
                    raise AgentSeedRejectedError("NOOA requires sandbox_access or a configured sandbox_provider")
                if (
                    self.config.network_access != "inherit"
                    and self.config.runtime_wheelhouse is None
                    and self.config.runtime_wheelhouse_musl is None
                ):
                    raise AgentSeedRejectedError(
                        "Restricted NOOA sandboxes require an offline runtime_wheelhouse or runtime_wheelhouse_musl"
                    )
                provider_ref = self.config.sandbox_provider
                sandbox_config = {"workdir": "/app", **self.config.sandbox_config}
                sandbox_config.setdefault("ttl_s", self.config.sandbox_runner_timeout_seconds + 2400)
                sandbox_config["metadata"] = {
                    **resolve_provider_metadata(provider_ref, self.server_client.global_config_dict),
                    **sandbox_config.get("metadata", {}),
                    "episode_id": body.episode_id.capture_key[:63],
                }
                spec = SandboxSpec(**sandbox_config)
                workdir = spec.workdir
                if not isinstance(workdir, str) or not workdir.startswith("/"):
                    raise AgentSeedRejectedError("NOOA sandbox workdir must be absolute")
            else:
                connection = body.sandbox_access.connection
                if not isinstance(connection, DirectSandboxConnection):
                    raise AgentSeedRejectedError("NOOA requires direct sandbox_access")
                if self.config.network_access != "inherit":
                    raise AgentSeedRejectedError("NOOA network_access applies only to a sandbox it creates")
                provider_ref = connection.provider_config_ref
                workdir = body.sandbox_access.workdir
            # The runner prefixes every call path with its rollout segment, so the base URL carries no trace segment.
            model_base_url = self.resolve_model_base_url(
                self.config.model_server.name, trace_context=False
            ).removesuffix("/v1")
            provider = create_provider(resolve_provider_config(provider_ref, self.server_client.global_config_dict))
            try:
                if owns_sandbox:
                    spec = restrict_sandbox_network(
                        spec,
                        network_access=self.config.network_access,
                        provider=provider,
                        model_base_url=model_base_url,
                        tool_urls=tool_urls,
                        required_tool_urls=required_tool_urls,
                    )
                    sandbox = AsyncSandbox(provider)
                else:
                    sandbox = await AsyncSandbox.connect(connection.descriptor, provider=provider)
            except BaseException:
                await provider.aclose()
                raise
            runner = SandboxNOOARunner(
                sandbox=sandbox,
                workdir=workdir,
                python="",
                invocation=self.config.nooa,
                model_base_url=model_base_url,
                model_server_name=self.config.model_server.name,
                timeout=self.config.sandbox_runner_timeout_seconds,
                close_timeout=self.config.session_close_timeout_seconds,
                max_policy_calls=self.config.max_policy_calls,
                policy=self.config.policy_settings,
                artifacts_dir=self.config.artifacts_dir,
                owns_sandbox=owns_sandbox,
                window_file=self.config.window_file if body.continuation is not None else None,
            )
            state.runner = runner
            try:
                if owns_sandbox:
                    await sandbox.start(spec)
                    workspace = await sandbox.exec(f"mkdir -p -- {shlex.quote(workdir)}", cwd="/", timeout_s=30)
                    if workspace.return_code != 0 or workspace.error_type:
                        raise RuntimeError(f"Could not create NOOA workdir: {workspace.stderr or workspace.stdout}")
                runner.python = await prepare_nooa_runtime(
                    sandbox,
                    wheelhouse_path=self.config.runtime_wheelhouse,
                    musl_wheelhouse_path=self.config.runtime_wheelhouse_musl,
                )
                await runner.prepare()
            except BaseException as error:
                # Main retains this state for close while rejecting activation
                # and seed retries against an incompletely initialized runtime.
                raise AgentSessionSetupError(state, error=error) from error
        return state

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise AgentSessionConflictError("NOOA requires an agent session")
        state = self._require_agent_session(session_id)
        assert isinstance(state, NOOASessionState)
        if request.path_params.get("rollout_id") != state.request.episode_id.capture_key:
            raise AgentSessionConflictError("Agent session does not match the rollout route")
        if body.tools and state.tool_access is None:
            raise HTTPException(422, "Resource tools require a direct HTTP grant")
        route = self.url_path_for_request("/v1/responses", request)
        if state.request.continuation is not None:
            # Every activation of a window session arrives on the episode's one rollout route.
            state.window_route = state.window_route or route
            return await self.activate_agent_session(request, body)
        async with state.lock:
            if state.closing:
                raise AgentSessionConflictError("Agent session is closing")
            key = (body.model_copy(deep=True), route)
            if state.activation_key is not None and state.activation_key != key:
                raise AgentSessionConflictError("Session already has another activation")
            if state.execution is None:
                state.activation_key = key
                state.execution = asyncio.create_task(self._execute_session(state, body, route))
            execution = state.execution
        try:
            return await asyncio.shield(execution)
        except asyncio.CancelledError:
            request_task = asyncio.current_task()
            if state.closing and request_task is not None and not request_task.cancelling():
                raise AgentSessionConflictError("Agent session is closing") from None
            raise

    async def _execute_session(
        self, state: NOOASessionState, body: NeMoGymResponseCreateParamsNonStreaming, route: str
    ) -> NeMoGymResponse:
        assert state.runner is not None
        try:
            with rollout_context(state.request.episode_id.capture_key):
                state.result = await state.runner.run(
                    NOOARunRequest(
                        responses_create_params=body,
                        model_url_path=route,
                        model_cookies=state.model_cookies,
                        resource_cookies=state.resources_cookies,
                        tool_access=state.tool_access,
                        task_id=state.request.task_id.task_id,
                        rollout_id=state.request.episode_id.capture_key,
                    )
                )
        except asyncio.CancelledError as error:
            state.result = getattr(error, "nooa_result", None)
            if state.result is not None:
                state.result.termination_reason = NOOATerminationReason.CANCELLED
            raise
        except Exception as error:
            if isinstance(error, NOOARunFailure):
                state.result = error.result
                state.result.termination_reason = NOOATerminationReason.INFRASTRUCTURE_ERROR
                state.result.termination_error = str(error)
            if is_transient_infrastructure_error(error):
                raise HTTPException(503, "NOOA dependency request failed") from error
            raise
        return self.report_outcome(
            finalize_run_result(state.result)[0],
            {
                "termination_reason": state.result.termination_reason,
                "model_status_code": state.result.model_status_code,
            },
        )

    def _agent_continuation_capabilities(self) -> AgentContinuationCapabilities | None:
        """Window sessions: one NOOA run across activations, each ending where the window file changed."""
        if self.config.window_file is None:
            return None
        return AgentContinuationCapabilities(observations=["trajectory"])

    def _continuation_close_timeout(self) -> float:
        return self.config.session_close_timeout_seconds

    def _validate_agent_activation(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> None:
        assert isinstance(state, NOOASessionState)
        if state.window_request is not None and body != state.window_request:
            raise HTTPException(422, "Every activation of a NOOA window session repeats the first one's request")

    async def _activate_agent_session_state(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming, *, activation_id: int
    ) -> NeMoGymResponse:
        """Run the episode's NOOA invocation until its worker cuts activation ``activation_id``, or the run ends.

        Activation 1 starts the run and ends before its first policy call. Each later activation releases the policy
        call the previous cut held. A cut replies with the response ids of the activation's policy calls; the end of
        the run replies with the run's own response.
        """
        assert isinstance(state, NOOASessionState) and isinstance(state.runner, SandboxNOOARunner)
        async with state.lock:
            if state.closing:
                raise AgentSessionConflictError("Agent session is closing")
            if activation_id == 1:
                state.window_request = body.model_copy(deep=True)
                state.execution = asyncio.create_task(self._execute_session(state, body, state.window_route))
            execution = state.execution
        assert execution is not None
        if activation_id > 1:
            await state.runner.release_window(activation_id)
        call_ids = await state.runner.next_window(activation_id, execution)
        if call_ids is not None:
            return NeMoGymResponse.model_validate(
                {
                    "id": call_ids[-1] if call_ids else f"nooa_window_{activation_id}",
                    "created_at": 0,
                    "model": "nooa",
                    "object": "response",
                    "output": [],
                    "parallel_tool_calls": False,
                    "tool_choice": "auto",
                    "tools": [],
                    "status": "completed",
                    NOOA_WINDOW_KEY: {"end": "cut", "call_ids": call_ids},
                }
            )
        response = await asyncio.shield(execution)
        return NeMoGymResponse.model_validate(
            response.model_dump(mode="json") | {NOOA_WINDOW_KEY: {"end": "finished"}}
        )

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        assert isinstance(state, NOOASessionState)
        async with state.lock:
            state.closing = True
            execution = state.execution
        if isinstance(state.runner, SandboxNOOARunner):
            # Stop the worker and capture its final evidence before cancelling
            # the controller task that may still be waiting for provider I/O.
            # An unconfirmed stop raises here and leaves this state retryable.
            await state.runner.close()
        if execution is not None:
            if not execution.done():
                execution.cancel()
                done, _ = await asyncio.wait({execution}, timeout=self.config.session_close_timeout_seconds)
                if not done:
                    raise TimeoutError(
                        "NOOA activation did not stop within the session close timeout; close must retry"
                    )
            await asyncio.gather(execution, return_exceptions=True)
        if isinstance(state.runner, SandboxNOOARunner):
            recovered = state.runner.artifact or state.runner.checkpoint
            if recovered is not None:
                state.resources_cookies.update(recovered.resource_cookies)
                state.model_cookies.update(recovered.model_cookies)
                if state.result is None and recovered.response is not None:
                    state.result = recovered.run_result()
                    # Late evidence cannot turn a failed activation into a
                    # successful or gradable result.
                    if execution is not None and execution.cancelled():
                        state.result.termination_reason = NOOATerminationReason.CANCELLED
                    elif execution is not None and (error := execution.exception()) is not None:
                        state.result.termination_reason = NOOATerminationReason.INFRASTRUCTURE_ERROR
                        state.result.termination_error = str(error)
                if state.result is not None:
                    state.result.resource_cookies.update(recovered.resource_cookies)
                    state.result.model_cookies.update(recovered.model_cookies)
        return self._session_evidence(state)

    def _session_evidence(self, state: NOOASessionState) -> AgentCloseSessionResponse:
        observations = state.runner.observations if isinstance(state.runner, SandboxNOOARunner) else None
        if state.result is not None:
            _, finalized = finalize_run_result(state.result)
            if observations is None:
                observations = finalized
            else:
                # The runner may have captured newer records and cleanup gaps
                # after the activation produced its result. Keep both sets of
                # gaps, including the normalized activation failure.
                observations = observations.model_copy(
                    update={
                        "records": list(
                            {
                                ("invocation", record.invocation_id)
                                if isinstance(record, AgentInvocation)
                                else ("record", record.model_dump_json()): record
                                for record in [*finalized.records, *observations.records]
                            }.values()
                        ),
                        "gaps": list(
                            {gap.model_dump_json(): gap for gap in [*observations.gaps, *finalized.gaps]}.values()
                        ),
                    }
                )
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=observations,
            resources_cookies=dict(
                state.result.resource_cookies if state.result is not None else state.resources_cookies
            )
            if state.tool_access is not None
            else None,
        )


if __name__ == "__main__":
    NOOAAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = NOOAAgent.run_webserver()  # noqa: F401
