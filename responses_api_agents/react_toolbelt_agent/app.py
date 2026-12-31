# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run Mercor's ReAct Toolbelt in a task sandbox borrowed from the environment server."""

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from shlex import quote
from typing import Any, ClassVar, Literal
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.agents import (
    AgentCloseSessionResponse,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    Body,
    SandboxCommand,
    SandboxSession,
    SimpleResponsesAPIAgent,
    check_sandbox_access_env,
    resolve_agent_timeout,
    sandbox_server_url,
)
from nemo_gym.config import ModelServerRef, get_global_config_dict
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_TIMEOUT,
    MODEL_REQUEST_ERROR,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    create_provider,
    read_text,
    resolve_provider_config,
    upload_text,
)
from nemo_gym.server_runtime import MCPToolAccess, mcp_grants_over, unusable_required_grants
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.react_toolbelt_agent.runtime import ARCHIPELAGO_COMMIT, RUNTIME, install_runtime
from responses_api_agents.react_toolbelt_agent.transcript import observations, response_from_report


class Sampling(BaseModel):
    """Allow sampling overrides only. The rollout route and credentials belong to Gym."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    max_tokens: int = Field(default=131072, gt=0)
    reasoning_effort: Literal["low", "medium", "high", "max"] | None = "high"
    temperature: float = Field(default=1.0, ge=0)
    top_p: float = Field(default=0.95, gt=0, le=1)


# The MCP transport of the sandbox runner's client, which connects to each grant by its URL.
TOOLBELT_MCP_TRANSPORTS = frozenset({"streamable_http"})


class ReactToolbeltAgentConfig(BaseResponsesAPIAgentConfig):
    """Policy and execution limits for a single Mercor task."""

    model_server: ModelServerRef
    model_name: str = Field(default="policy-model", min_length=1)
    max_steps: int = Field(default=1000, gt=0)
    wall_clock_timeout_sec: int = Field(default=21600, gt=0)
    context_window_tokens: int = Field(default=262144, gt=0)
    orchestrator_extra_args: Sampling = Field(default_factory=Sampling)
    concurrency: int = Field(default=4, gt=0)
    sandbox_install_timeout_seconds: float = Field(default=1800, gt=0, allow_inf_nan=False)


@dataclass
class ToolbeltSession(AgentSessionState):
    session: SandboxSession[dict[str, Any]]
    grants: list[MCPToolAccess]
    prompt: str = ""
    activation: NeMoGymResponseCreateParamsNonStreaming | None = None
    task: asyncio.Task[NeMoGymResponse] | None = None

    async def execute(self, payload: dict[str, Any], *, timeout: float, close_timeout: float) -> dict[str, Any]:
        """Keep the input, credentials and report in the supervisor's private session directory."""
        directory = self.session.session_dir
        sandbox = self.session.sandbox

        async def stage() -> SandboxCommand:
            await upload_text(sandbox, path=f"{directory}/input.json", text=json.dumps(payload))
            grants = [
                grant.model_dump(mode="json", include={"name", "connection", "required"}) for grant in self.grants
            ]
            await upload_text(sandbox, path=f"{directory}/grants.json", text=json.dumps(grants))
            # The task uses libfaketime. Only the harness needs the real clock for TLS and its wall-time budget.
            return SandboxCommand(
                argv=[
                    "env",
                    "FAKETIME_SKIP_CMDS=python,python3,python3.13",
                    RUNTIME.python,
                    "-I",
                    f"{directory}/sandbox_runner.py",
                    f"{directory}/input.json",
                ]
            )

        async def collect() -> dict[str, Any]:
            if not self.session.expired_before_launch:
                try:
                    return json.loads(await read_text(sandbox, path=f"{directory}/trajectory.json"))
                except Exception as error:
                    if not self.session.expired:
                        # Session close removes the log. Preserve the traceback without copying the full run.
                        log = (await self.session.read_output_log())[-4000:]
                        raise RuntimeError(f"ReAct Toolbelt exited without a readable ATIF report: {log}") from error
                    # Only an explicit stop before a report was written can legitimately leave no output.
                    probe = await sandbox.exec(
                        f"test ! -e {quote(directory + '/trajectory.json')}", cwd="/", timeout_s=10
                    )
                    if probe.error_type is not None or probe.return_code != 0:
                        raise RuntimeError("Could not recover the stopped Toolbelt run") from error
            return {
                "session_id": payload["trajectory_id"],
                "steps": [],
                "extra": {"status": "cancelled", "time_elapsed": 0, "calls": []},
            }

        return await self.session.execute(
            stage_activation=stage, collect=collect, timeout=timeout, close_timeout=close_timeout
        )

    async def close(self, timeout: float) -> None:
        """Confirm termination before disconnecting from the borrowed sandbox."""
        await self.session.close(timeout=timeout)
        if self.task is not None and not self.task.done():
            self.task.cancel()
            await asyncio.wait_for(asyncio.gather(self.task, return_exceptions=True), timeout)


def _instruction(body: NeMoGymResponseCreateParamsNonStreaming) -> str:
    # Harbor can send the schema defaults explicitly, including automatic and parallel tool calls.
    params = body.model_dump(mode="json", exclude_defaults=True, exclude_none=True)
    if (body.metadata or {}).get("chat_template_kwargs"):
        raise HTTPException(422, "ReAct Toolbelt does not support metadata.chat_template_kwargs")
    supported = {"input", "metadata", "model", "max_output_tokens", "temperature", "top_p"}
    for name, value in params.items():
        if name in supported or value in ("", [], {}):
            continue
        if name in {"stream", "background"} and value is False:
            continue
        if name == "text" and value == {"format": {"type": "text"}}:
            continue
        raise HTTPException(422, f"ReAct Toolbelt does not support request field {name}")

    value = params["input"]
    if isinstance(value, list) and len(value) == 1 and value[0].get("role") == "user":
        value = value[0]["content"]
        if isinstance(value, list) and len(value) == 1 and value[0]["type"] == "input_text":
            value = value[0]["text"]
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(422, "ReAct Toolbelt requires a single text instruction")
    return value


class ReactToolbeltAgent(SimpleResponsesAPIAgent):
    """Serve one supervised Toolbelt activation per borrowed sandbox session."""

    config: ReactToolbeltAgentConfig
    calls_model_from_sandbox: ClassVar[bool] = True
    model_config = ConfigDict(arbitrary_types_allowed=True)
    sem: asyncio.Semaphore = Field(default_factory=lambda data: asyncio.Semaphore(data["config"].concurrency))

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> ToolbeltSession:
        access = body.sandbox_access
        if access is None or not isinstance(access.connection, DirectSandboxConnection):
            raise AgentSeedRejectedError("ReAct Toolbelt requires direct sandbox access")
        # This MCP-only harness consumes no task-supplied process settings or provider credentials.
        check_sandbox_access_env(access, harness="ReAct Toolbelt", reserved_names=tuple(access.env))
        accesses = self.effective_tool_accesses(body)
        if unusable := unusable_required_grants(accesses, TOOLBELT_MCP_TRANSPORTS):
            raise AgentSeedRejectedError(
                "ReAct Toolbelt takes only streamable HTTP MCP grants; required grants it cannot use: "
                + ", ".join(unusable)
            )
        # An optional grant of another kind, or over another transport, is left out.
        grants = mcp_grants_over(accesses, TOOLBELT_MCP_TRANSPORTS)
        if not grants:
            raise AgentSeedRejectedError("ReAct Toolbelt requires at least one MCP server")
        # FastMCP exposes a flat {server}_{tool} catalog. An overlapping namespace could make
        # an absent required server appear to be present when only its peer connected.
        names = [grant.name for grant in grants]
        if any(name.startswith(other + "_") for name in names for other in names):
            raise AgentSeedRejectedError("ReAct Toolbelt requires unambiguous MCP server prefixes")
        connection = access.connection
        provider = create_provider(resolve_provider_config(connection.provider_config_ref, get_global_config_dict()))
        try:
            if provider.name != "local":
                sandbox_server_url(self.config.model_server.name, require_reachable=True)
            sandbox = await AsyncSandbox.connect(connection.descriptor, provider=provider)
        except BaseException:
            await provider.aclose()
            raise
        directory = f"/tmp/nemo-gym-react-toolbelt-sessions/{uuid4().hex}"
        state = ToolbeltSession(
            request=body,
            grants=grants,
            session=SandboxSession(
                sandbox=sandbox,
                workdir=access.workdir,
                session_dir=directory,
                owns_sandbox=False,
                harness="ReAct Toolbelt",
            ),
        )
        try:
            if access.user is not None:
                sandbox.set_default_user(access.user)
            state.prompt = await install_runtime(
                sandbox, session_dir=directory, timeout_s=self.config.sandbox_install_timeout_seconds
            )
            await sandbox.upload(Path(__file__).with_name("sandbox_runner.py"), f"{directory}/sandbox_runner.py")
        except BaseException as error:
            try:
                await state.close(self.config.session_close_timeout_seconds)
            except BaseException:
                raise AgentSessionSetupError(state, error=error) from error
            raise
        return state

    def _rollout_sandbox_session(self, state: AgentSessionState) -> SandboxSession | None:
        return state.session if isinstance(state, ToolbeltSession) else None

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        if not isinstance(state, ToolbeltSession):
            raise TypeError("Expected a Toolbelt session")
        await state.close(self.config.session_close_timeout_seconds)
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=observations(state.session.artifacts, self.config.model_server),
        )

    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """Distinguish a scored budget stop from an infrastructure failure."""
        budget = (native_result.get("fault") or {}).get("budget")
        if budget == "wall_clock" or native_result["status"] == "cancelled":
            return AgentOutcome(failure_kind=AGENT_TIMEOUT)
        if budget == "steps":
            return AgentOutcome(failure_kind=AGENT_LIMIT)
        if status := native_result.get("model_error_status"):
            return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=status)
        return super().classify_outcome(native_result)

    async def _activate(
        self, body: NeMoGymResponseCreateParamsNonStreaming, state: ToolbeltSession, *, instruction: str
    ) -> NeMoGymResponse:
        config = self.config
        limit = config.wall_clock_timeout_sec
        timeout = resolve_agent_timeout(body.metadata, ceiling=min(limit, state.request.agent_timeout_sec or limit))
        sampling = config.orchestrator_extra_args.model_dump(exclude_none=True)
        if body.max_output_tokens is not None:
            sampling["max_tokens"] = min(sampling["max_tokens"], body.max_output_tokens)
        if body.temperature is not None:
            sampling["temperature"] = body.temperature
        if body.top_p is not None:
            sampling["top_p"] = body.top_p
        key = state.request.episode_id.capture_key
        model = body.model or config.model_name
        payload = {
            "instruction": instruction,
            "system_prompt": state.prompt,
            "model": model,
            "base_url": self.resolve_model_base_url(config.model_server.name, key),
            "trajectory_id": key,
            "archipelago_commit": ARCHIPELAGO_COMMIT,
            "agent_config": {
                "max_steps": config.max_steps,
                "wall_clock_timeout_sec": timeout,
                "context_window_tokens": config.context_window_tokens,
            },
            "orchestrator_extra_args": sampling,
        }
        async with self.sem:
            try:
                report = await state.execute(
                    payload, timeout=timeout, close_timeout=config.session_close_timeout_seconds
                )
            except TimeoutError:
                # The supervisor can overrun while the runner is exporting its partial history.
                partial = state.session.artifacts
                extra = (partial or {}).get("extra", {})
                if not partial or (
                    extra.get("status") != "cancelled" and (extra.get("fault") or {}).get("budget") != "wall_clock"
                ):
                    raise
                report = partial
        response = response_from_report(report, model=model, timeout=timeout)
        if state.session.expired and response.status == "incomplete":
            # A deliberate rollout stop has its own marker and is not a budget failure.
            if response.metadata:
                response.metadata.pop("stop_reason", None)
            return self.report_rollout_stop(response, state.session)
        return self.report_outcome(response, report["extra"])

    async def responses(  # type: ignore[override]
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        """Join identical retries. Only the session owner may cancel the supervised task."""
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise AgentSessionConflictError("ReAct Toolbelt requires an agent session")
        state = self._require_agent_session(session_id)
        if not isinstance(state, ToolbeltSession):
            raise TypeError("Expected a Toolbelt session")
        if request.path_params.get("rollout_id") != state.request.episode_id.capture_key:
            raise AgentSessionConflictError("Rollout route does not match the seeded episode")
        if state.task is None:
            instruction = _instruction(body)
            state.activation = body.model_copy(deep=True)
            state.task = asyncio.create_task(self._activate(body, state, instruction=instruction))
        elif body != state.activation:
            raise AgentSessionConflictError("Toolbelt sessions support a single activation")
        return (await asyncio.shield(state.task)).model_copy(deep=True)


if __name__ == "__main__":
    ReactToolbeltAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = ReactToolbeltAgent.run_webserver()
