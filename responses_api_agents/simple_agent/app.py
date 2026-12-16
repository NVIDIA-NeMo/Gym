# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from time import monotonic, perf_counter, time
from typing import TYPE_CHECKING, Any, ClassVar
from uuid import uuid4

from aiohttp import ClientResponseError
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from nemo_gym.agents import (
    AGENT_ACTIVATION_HEADER,
    AGENT_EPISODE_STEP_LIMIT_HEADER,
    AGENT_OUTCOME_METADATA_KEY,
    AgentCloseSessionResponse,
    AgentContinuationCapabilities,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    Body,
    OutcomeAction,
    OutcomePolicyConfig,
    SimpleResponsesAPIAgent,
    check_sandbox_access_env,
    confirmed_policy_response_timeout,
    failure_outcome_policy,
    sandbox_server_url,
)
from nemo_gym.agents.agent_outcome import POLICY_TIMEOUT_OPERATION, policy_timeout_failure
from nemo_gym.client import GlobalAIOHTTPAsyncClientConfig, get_response_json, raise_for_status, rollout_path_prefix
from nemo_gym.client import request as http_request
from nemo_gym.config import (
    ROLLOUT_PATH_PREFIX,
    AggregateMetrics,
    AggregateMetricsRequest,
    ModelServerRef,
    ResourcesServerRef,
    maybe_get_global_config_dict,
)
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_RUN_ERROR,
    MODEL_POLICY_RESPONSE_TIMEOUT,
    MODEL_REQUEST_ERROR,
    SAVED_FAILURE_REPORT_KEY,
    TOOL_OUTPUT_IMAGES_KEY,
    EpisodeId,
    FailureBoundary,
    FailureClassificationConfig,
    FailureHeader,
    FailureReportRow,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseInput,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseUsage,
    NgFailureEvent,
    RequestFailureLog,
    ToolOutputImage,
    accumulate_response_usage,
    observe_scored_despite_failure,
    report_for_current_request,
    restore_saved_failure_report,
    split_tool_output_images,
    with_saved_failure_report,
)
from nemo_gym.rollouts.health.timeouts import TimeoutEvent
from nemo_gym.server_runtime import (
    CHECKPOINT_CLOSE_FOLLOWS_HEADER,
    END_ACTIVATION_HEADER,
    SESSION_OWNER_HEADER,
    TOOL_CALL_ID_HEADER,
    TOOL_ERROR_HEADER,
    Activation,
    ActivationOutOfOrderError,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    DirectHTTPToolAccess,
    LegacyRun,
    MCPToolAccess,
    ResourcesCloseSessionRequest,
    RestoredAgentSession,
    RolloutIdRequiredError,
    StepType,
    borrow,
    is_retryable_dependency_status,
    require_rollout,
    seed_resources_session_id,
    seed_restarts,
    seed_verify_step_type,
)
from nemo_gym.telemetry.contrib import inject_trace_context
from nemo_gym.telemetry.setup import is_trace_exporter_active
from nemo_gym.trajectory import (
    AgentInvocation,
    AgentObservationBundle,
    ModelCallRef,
    ObservationGap,
    TrajectoryRecord,
    TrajectoryToolCall,
    TrajectoryTurn,
    failure_observations,
)
from nemo_gym.utils import explicit_causes, is_nemo_gym_fastapi_entrypoint, reachable_host
from responses_api_agents.simple_agent.python_tool import PythonToolConfig, PythonToolSpec


if TYPE_CHECKING:
    from responses_api_agents.simple_agent.python_tool_client import PythonTools
    from responses_api_agents.simple_agent.sandbox import SandboxLoop


LOG = logging.getLogger(__name__)

_INTERNAL_TRAJECTORY_KEY = "_ng_trajectory"
RESOURCE_ONLY_METADATA_KEYS = frozenset(
    {"baseline_response", "baseline_model", "baseline_dataset_file", "baseline_row_index"}
)
# A continuation activation runs in this process, so a cancelled one stops at its next await.
_CONTINUATION_CLOSE_TIMEOUT_SECONDS = 30.0

# The settings a sandboxed agent loop is staged with: the ones _create_episode reads, and the ones a config requires.
_SANDBOX_LOOP_CONFIG = {
    "name",
    "host",
    "port",
    "entrypoint",
    "model_server",
    "resources_server",
    "max_steps",
    "max_model_retries",
}

# Legacy /run episodes are checkpointed under their logical rollout ID so a replacement attempt finds them.
_LEGACY_SESSION_PREFIX = "run:"
_INPUT_ITEMS_ADAPTER = TypeAdapter(NeMoGymResponseInput)


class SimpleAgentLoopState(BaseModel):
    """Loop position at a boundary: before a model call, or after a model response whose tools are pending."""

    model_config = ConfigDict(extra="forbid")

    step: int
    pending_tools: bool
    new_outputs: list[dict[str, Any]]
    usage: dict[str, Any] | None
    last_model_response: dict[str, Any] | None
    model_server_cookies: dict[str, str]
    resources_server_cookies: dict[str, str]
    # Each turn without its question, which repeats the request's input and the loop's outputs before the turn.
    turns: list[dict[str, Any]]
    # For each turn, how many of the loop's outputs its question holds after the request's input.
    # A restore rebuilds each question from the input the caller sends again and the restored outputs.
    question_outputs: list[int]
    tool_records: list[dict[str, Any]]
    model_calls: list[dict[str, Any]]
    gaps: list[dict[str, Any]]


def _to_json(item: Any) -> Any:
    return item.model_dump(mode="json") if isinstance(item, BaseModel) else item


def _cookie_values(cookies: Any) -> dict[str, str]:
    """Flatten a plain dict or an aiohttp cookie jar of morsels into name-to-value pairs."""
    return {str(name): str(getattr(value, "value", value)) for name, value in (cookies or {}).items()}


@dataclass
class SimpleAgentSessionState(AgentSessionState):
    tool_access: DirectHTTPToolAccess | None
    # None means the session holds no resources cookie jar, so close leaves the Environment Server's jar unchanged.
    resources_cookies: dict[str, str] | None
    observations: AgentObservationBundle | None = None
    activations: int = 0
    # With checkpointing, the last activation that finished and the reply it gave:
    # an environment server restored from a checkpoint before that reply invokes it again and gets the same reply.
    # The saved reply's response is kept as the object the activation returned,
    # and serialized only to return or export it;
    # a restored reply holds the JSON it was exported as.
    completed_activation: int = 0
    completed_reply: dict[str, Any] | None = None
    # A continuation session keeps its conversation as JSON input items, so each activation sends only new input.
    history: list[dict[str, Any]] = field(default_factory=list)
    # The first activation's request without its input. Later activations keep its tools and instructions.
    settings: NeMoGymResponseCreateParamsNonStreaming | None = None
    # Where a continuation activation sends its model calls, read from the route of its request.
    model_url_path: str = "/v1/responses"
    # The model server's cookies, so every activation stays on one model-server session (and conversation ID):
    # each activation of a continuation session, and each step of a session a caller drives one step per
    # activation (AGENT_EPISODE_STEP_LIMIT_HEADER), as the agent's own loop does.
    model_server_cookies: dict[str, str] = field(default_factory=dict)
    # The turns of every continuation activation, returned at close.
    trajectory: TrajectoryRecord | None = None
    # For a seed that lends a sandbox: the borrowed sandbox the session's agent loop runs in, and the model server's
    # host and port as that sandbox reaches them.
    sandbox_loop: "SandboxLoop | None" = None
    model_server_endpoint: tuple[str, int] | None = None
    python_tool_specs: dict[str, PythonToolSpec] = field(default_factory=dict)
    # Without checkpointing, the latest step of a session a caller drives one step per activation
    # (AGENT_EPISODE_STEP_LIMIT_HEADER): a step sent again, as after a dropped connection, shares its run. Only the
    # latest step is kept, and the close drops it.
    step_run: "_StepRun | None" = None


def _dump_reply(reply: dict[str, Any] | None) -> dict[str, Any] | None:
    """A completed reply as a checkpoint records it."""
    if reply is None:
        return None
    saved = {SAVED_FAILURE_REPORT_KEY: reply[SAVED_FAILURE_REPORT_KEY]} if SAVED_FAILURE_REPORT_KEY in reply else {}
    return {"response": _to_json(reply["response"]), "cookies": reply["cookies"], **saved}


@dataclass
class _LegacyLoopReply:
    """The reply of a legacy /run's turn loop, the /run's one activation, kept while the /run runs.

    A checkpoint after the loop replied, and before /run recorded its next boundary, exports it with the session.
    The replacement /run continues at the loop step and gets this reply instead of running the loop again.
    """

    completed_activation: int = 0
    completed_reply: dict[str, Any] | None = None


class SimpleAgentOutcomePolicyConfig(OutcomePolicyConfig):
    """The legacy /run boundary can retry or stop; it has no output to verify after a timeout."""

    supported_actions: ClassVar[frozenset[OutcomeAction]] = frozenset(
        {OutcomeAction.RETRY, OutcomeAction.FAIL, OutcomeAction.COUNT_AS_ZERO}
    )
    classification: FailureClassificationConfig = Field(default_factory=FailureClassificationConfig)
    default_action: OutcomeAction = OutcomeAction.RETRY


class SimpleAgentConfig(BaseResponsesAPIAgentConfig):
    resources_server: ResourcesServerRef | None = None
    model_server: ModelServerRef
    max_steps: int = None
    max_model_retries: int = Field(
        default=2,
        ge=0,
        description="Additional attempts for model HTTP 408, 425, 429 and 5xx responses, with bounded exponential backoff.",
    )
    execute_tools: bool = Field(
        default=True,
        description=(
            "Whether to execute model-requested tools. Disabling tool execution is supported only for agent-session "
            "requests, where unresolved function calls are returned to the Environment Server."
        ),
    )
    outcome_policy: SimpleAgentOutcomePolicyConfig = Field(default_factory=SimpleAgentOutcomePolicyConfig)
    final_on_model_timeout: bool = Field(
        default=False,
        exclude=True,
        description="Compatibility alias for the confirmed policy-response timeout rule in outcome_policy.",
    )
    sandbox_install_timeout_seconds: float = Field(
        default=900,
        gt=0,
        allow_inf_nan=False,
        description="How long installing the agent loop's runtime in a lent sandbox may take.",
    )
    sandbox_runner_timeout_seconds: float = Field(
        default=21600,
        gt=0,
        allow_inf_nan=False,
        description="How long one activation of a sandboxed agent loop may run.",
    )
    tools: dict[str, PythonToolConfig] = Field(
        default_factory=dict,
        description="Python tools installed in the lent sandbox. Requests offer them by name in their function tools.",
    )

    @model_validator(mode="before")
    @classmethod
    def resolve_timeout_alias(cls, value: Any) -> Any:
        """Resolve the old opt-in once; conflicting explicit policy is rejected instead of silently overridden."""
        if not isinstance(value, Mapping) or "final_on_model_timeout" not in value:
            return value
        value = dict(value)
        enabled = TypeAdapter(bool).validate_python(value["final_on_model_timeout"])
        action = OutcomeAction.COUNT_AS_ZERO if enabled else OutcomeAction.RETRY
        supplied = value.get("outcome_policy") or {}
        if isinstance(supplied, OutcomePolicyConfig):
            supplied = supplied.model_dump(exclude_unset=True)
        policy = dict(supplied)
        rules = dict(policy.get("by_failure_kind") or {})
        selected = rules.get(MODEL_POLICY_RESPONSE_TIMEOUT, policy.get("default_action"))
        if selected is not None and selected != action:
            raise ValueError("final_on_model_timeout conflicts with the explicit outcome_policy timeout action")
        policy["by_failure_kind"] = rules | {MODEL_POLICY_RESPONSE_TIMEOUT: action}
        value["outcome_policy"] = policy
        return value


def _selected_model_body_failure(error: ClientResponseError) -> bool:
    """Whether the reply's selected failure chain holds a model request that failed after successful headers.

    The provider may have generated that answer, so neither a resend nor a session reply may give the model another
    chance. An omitted, missing or cyclic chain is not proof of one; it keeps its existing handling.
    """
    report = FailureHeader.decode(error.headers)
    if report is None:
        return False
    current, seen = report.failure_id, set()
    while current is not None and current not in seen:
        seen.add(current)
        event = report.events.get(current)
        if event is None:
            return False
        if (
            event.boundary == FailureBoundary.MODEL
            and event.failure_kind == MODEL_REQUEST_ERROR
            and event.operation == "model_request"
            and event.http_status is not None
            and 200 <= event.http_status < 300
        ):
            return True
        current = event.cause_id
    return False


def _selected_failure_unknown(error: ClientResponseError) -> bool:
    """Whether the reply carries a failure report whose selected failure cannot be read.

    An omitted or invalid report, or a selected chain with a missing or repeated event, may hide a model body
    failure, so it gives no resend and no session reply either. A reply without a report, or with only recovered
    observations and no selected failure, keeps its existing handling.
    """
    report = FailureHeader.decode(error.headers)
    if report is None:
        return False
    if report.omitted:
        return True
    current, seen = report.failure_id, set()
    while current is not None:
        if current in seen or current not in report.events:
            return True
        seen.add(current)
        current = report.events[current].cause_id
    return False


def _policy_request_timed_out(error: ClientResponseError) -> bool:
    """Whether the policy model server's failed reply shows that its final model call timed out on every attempt.

    The reply's ``failure_id`` names the model attempt the failure ended on. Only that call's attempts count, so an
    earlier call or a recovered attempt is not taken for the final failure, and each must have timed out waiting for
    the model's response rather than while connecting. A reply that names no model attempt, or whose report was
    omitted, is not a known request timeout.
    """
    report = FailureHeader.decode(error.headers)
    return confirmed_policy_response_timeout(report)


def _policy_timeout_failure(error: ClientResponseError) -> NgFailureEvent | None:
    """The agent's policy-timeout failure among ``error``'s explicit causes, or ``None``."""
    for cause in explicit_causes(error):
        if (
            isinstance(cause, NgFailureEvent)
            and cause.boundary == FailureBoundary.AGENT
            and cause.failure_kind == MODEL_POLICY_RESPONSE_TIMEOUT
            and cause.operation == POLICY_TIMEOUT_OPERATION
        ):
            return cause
    return None


class SimpleAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class SimpleAgentVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class SimpleAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


def mark_missing_assistant_output(response: NeMoGymResponse) -> str:
    """Share the ordinary agent's reasoning-only/empty-output termination semantics."""
    termination_message = (
        "Ending trajectory: model returned no assistant message or tool calls "
        "(reasoning-only or empty output) without reported truncation. "
        "This is the stop-token case (finish_reason='stop'), not length truncation "
        "(finish_reason='length', handled separately via incomplete_details). "
        "This indicates either a badly trained model requiring training-level fixes "
        "or a bug in the inference engine."
    )
    termination_reason = "incomplete_reasoning" if response.output else "empty_output"
    response.status = "incomplete"
    response.metadata = {
        **(response.metadata or {}),
        "ng_termination_reason": termination_reason,
        "ng_termination_message": termination_message,
    }
    return termination_message


class SimpleAgent(SimpleResponsesAPIAgent):
    checkpoint_mode = "exported"
    config: SimpleAgentConfig
    # Continuation runs this class's turn loop on the session's history. A subclass can replace that loop, as
    # DeepAgentsAgent replaces responses(), so only a class that sets this in its own body supports continuation.
    continuation_supported: ClassVar[bool] = True
    # The runner instantiates SimpleAgent. A concrete subclass must opt in to using that same loop.
    runs_loop_in_lent_sandbox: ClassVar[bool] = True
    # Harbor uses this declaration to advertise a model server reachable from the lent sandbox.
    calls_model_from_sandbox: ClassVar[bool] = True
    # With checkpointing, each legacy /run's loop reply, by its session key.
    # An entry leaves with its /run, or with a retire.
    _legacy_replies: dict[str, _LegacyLoopReply] = PrivateAttr(default_factory=dict)

    @staticmethod
    def _strip_resource_only_metadata(
        body: NeMoGymResponseCreateParamsNonStreaming,
    ) -> NeMoGymResponseCreateParamsNonStreaming:
        # Keep judge-only baseline data out of policy requests to avoid unnecessary payload.
        metadata = dict(body.metadata or {})
        for key in RESOURCE_ONLY_METADATA_KEYS:
            metadata.pop(key, None)
        return body.model_copy(update={"metadata": metadata or None})

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> SimpleAgentSessionState:
        state = self._new_session_state(body)
        if body.sandbox_access is not None:
            check_sandbox_access_env(body.sandbox_access, harness="Simple Agent")
            # The environment owns where the loop runs: a lent sandbox runs it there, never in this process.
            await self._borrow_sandbox(state)
        return state

    async def _borrow_sandbox(self, state: SimpleAgentSessionState) -> None:
        """Borrow the session's lent sandbox and install the agent loop in it.

        A setup that fails releases the borrowed client; if that release fails too, the session is kept for close.
        """
        # Imported here, so an agent whose loop runs in process never loads the sandbox runtime's helpers.
        from responses_api_agents.simple_agent.sandbox import SandboxLoop, model_server_endpoint

        access = state.request.sandbox_access
        assert access is not None  # only a seed that lends a sandbox borrows one
        try:
            # The loop calls the model server from the sandbox, which cannot reach a loopback address.
            model_host, model_port = model_server_endpoint(
                sandbox_server_url(self.config.model_server.name, require_reachable=True)
            )
        except ValueError as error:
            raise AgentSeedRejectedError(f"A sandboxed Simple Agent cannot reach its model server: {error}") from error
        if state.tool_access is not None and state.tool_access.sandbox_sidecar is None:
            try:
                # Tool calls leave from the sandbox too, so the grant must name an address the sandbox reaches.
                reachable_host(str(state.tool_access.base_url))
            except ValueError as error:
                raise AgentSeedRejectedError(
                    f"A sandboxed Simple Agent cannot reach its tool grant {state.tool_access.name!r}: {error}"
                ) from error
        try:
            sandbox = await borrow(access)
        except ImportError as error:
            raise AgentSeedRejectedError(f"Simple Agent cannot borrow the lent sandbox: {error}") from error
        state.sandbox_loop = SandboxLoop.borrowed(sandbox, workdir=access.workdir)
        state.model_server_endpoint = (model_host, model_port)
        try:
            if state.tool_access is not None and state.tool_access.sandbox_sidecar is not None:
                from nemo_gym.server_runtime.tool_sidecar import checked_tool_sidecar_host

                try:
                    await checked_tool_sidecar_host(
                        sandbox, state.tool_access.sandbox_sidecar, str(state.tool_access.base_url)
                    )
                except (ValueError, NotImplementedError) as error:
                    raise AgentSeedRejectedError(
                        f"The sandboxed Simple Agent cannot use the tool sidecar: {error}"
                    ) from error
            await state.sandbox_loop.install(timeout=self.config.sandbox_install_timeout_seconds)
            if self.config.tools:
                state.python_tool_specs = await state.sandbox_loop.install_python_tools(
                    self.config.tools, timeout=self.config.sandbox_install_timeout_seconds
                )
        except BaseException as error:
            try:
                await state.sandbox_loop.close(timeout=self.config.session_close_timeout_seconds)
            except BaseException:
                raise AgentSessionSetupError(state, error=error) from error
            raise

    def _new_session_state(self, body: AgentSeedSessionRequest) -> SimpleAgentSessionState:
        """Validate a seed request's grants and build its session state; a restore rebuilds sessions the same way."""
        if body.sandbox_access is not None and not type(self).__dict__.get("runs_loop_in_lent_sandbox", False):
            # A subclass can dispatch from responses() or customize any loop helper. Never run that work on the host.
            raise AgentSeedRejectedError(
                f"{type(self).__name__} has not declared it can run SimpleAgent's loop in the sandbox this seed lends"
            )

        accesses = self.effective_tool_accesses(body)
        unsupported = [access.name for access in accesses if isinstance(access, MCPToolAccess) and access.required]
        if unsupported:
            raise AgentSeedRejectedError(
                f"Simple Agent does not support required MCP tool access: {', '.join(unsupported)}"
            )

        direct_accesses = [access for access in accesses if isinstance(access, DirectHTTPToolAccess)]
        if len(direct_accesses) > 1:
            raise AgentSeedRejectedError("Simple Agent supports at most one direct HTTP tool access per session")
        direct_access = direct_accesses[0] if direct_accesses else None
        if direct_access is not None and direct_access.sandbox_sidecar is not None and body.sandbox_access is None:
            raise AgentSeedRejectedError("A tool sidecar grant requires its lent sandbox")
        return SimpleAgentSessionState(
            request=body,
            tool_access=direct_access,
            resources_cookies=dict(direct_access.cookies) if direct_access is not None else None,
        )

    async def export_agent_sessions(
        self, session_keys: list[str], *, checkpoint_id: str
    ) -> dict[str, dict[str, JsonValue]]:
        return {session_key: self._export_agent_session(session_key) for session_key in session_keys}

    def _export_agent_session(self, session_key: str) -> dict[str, JsonValue]:
        if session_key.startswith(_LEGACY_SESSION_PREFIX):
            # A legacy /run keeps everything else it needs in its own boundaries.
            loop = self._legacy_replies.get(session_key)
            if loop is None or loop.completed_reply is None:
                return {}
            return {
                "completed_activation": loop.completed_activation,
                "completed_reply": _dump_reply(loop.completed_reply),
            }
        state = self._session_state(session_key)
        if not isinstance(state, SimpleAgentSessionState):
            raise TypeError(f"no open Simple Agent session {session_key!r}")
        return {
            "request": state.request.model_dump(mode="json"),
            "resources_cookies": state.resources_cookies,
            "observations": state.observations.model_dump(mode="json") if state.observations is not None else None,
            # Activations started so far, so a restored session neither reuses an invocation ID nor renames one.
            "activations": state.activations,
            "completed_activation": state.completed_activation,
            "completed_reply": _dump_reply(state.completed_reply),
        }

    async def restore_agent_sessions(self, sessions: list[RestoredAgentSession]) -> None:
        restored: dict[str, SimpleAgentSessionState] = {}
        legacy: dict[str, _LegacyLoopReply] = {}
        for session in sessions:
            if session.session_key.startswith(_LEGACY_SESSION_PREFIX):
                if session.session.get("completed_reply") is not None:
                    legacy[session.session_key] = _LegacyLoopReply(
                        session.session["completed_activation"], session.session["completed_reply"]
                    )
                continue
            request = AgentSeedSessionRequest.model_validate(
                session.session["request"] | {"episode_id": session.episode_id.model_dump(mode="json")}
            )
            state = self._new_session_state(request)
            cookies = session.session["resources_cookies"]
            state.resources_cookies = dict(cookies) if cookies is not None else None
            observations = session.session.get("observations")
            state.observations = AgentObservationBundle.model_validate(observations) if observations else None
            state.activations = session.session["activations"]
            state.completed_activation = session.session["completed_activation"]
            state.completed_reply = session.session["completed_reply"]
            restored[session.session_key] = state
        for session_key, state in restored.items():
            self._install_restored_session(session_key, state)
        self._legacy_replies.update(legacy)

    async def retire_agent_session(self, session_key: str) -> None:
        self._legacy_replies.pop(session_key, None)
        record = self._session_records.get(session_key)
        state = record.state if record is not None else None
        if isinstance(state, SimpleAgentSessionState) and state.request.sandbox_access is not None:
            # A loop may still run in the borrowed sandbox: the close stops it and releases the client.
            await super().retire_agent_session(session_key)
        self._release_retired_session(session_key)

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        if not isinstance(state, SimpleAgentSessionState):
            raise TypeError("Expected Simple Agent session state")
        step_run, state.step_run = state.step_run, None
        if step_run is not None and not step_run.task.done():
            # A step whose caller went away ends with the session, as it would have ended with its request.
            step_run.task.cancel()
            await asyncio.gather(step_run.task, return_exceptions=True)
        if state.sandbox_loop is not None:
            # Stop the loop if it still runs and release the borrowed sandbox, so its owner can lend it to the
            # verifier; a failed release raises and keeps the session for another close.
            await state.sandbox_loop.close(timeout=self.config.session_close_timeout_seconds)
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=state.observations,
            resources_cookies=state.resources_cookies,
            trajectory=state.trajectory,
        )

    def _seed_restarts(self, body: AgentSeedSessionRequest) -> bool:
        # A checkpoint does not export a continuation session's conversation, so its episode starts over after a
        # restore.
        return body.continuation is not None

    def _agent_continuation_capabilities(self) -> AgentContinuationCapabilities | None:
        if not type(self).__dict__.get("continuation_supported", False):
            return None
        return AgentContinuationCapabilities(observations=["trajectory", "timing"])

    def _continuation_close_timeout(self) -> float:
        return _CONTINUATION_CLOSE_TIMEOUT_SECONDS

    def _validate_agent_activation(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> None:
        if not isinstance(state, SimpleAgentSessionState):
            raise TypeError("Expected Simple Agent session state")
        if not body.input:
            raise HTTPException(422, "A continuation activation requires new input")
        if state.settings is None:
            if state.activations > 0:
                # A session restored from a checkpoint has no conversation; its episode starts over instead.
                raise AgentSessionConflictError("Simple Agent continuation session lost its conversation in a restore")
            return
        # Every activation runs with the first activation's settings, so a changed one would be silently dropped.
        changed = sorted(
            name
            for name in body.model_fields_set - {"input", "metadata"}
            if getattr(body, name) != getattr(state.settings, name)
        )
        if changed:
            raise HTTPException(422, f"Simple Agent continuation cannot change session {', '.join(changed)}")

    async def _activate_agent_session_state(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming, *, activation_id: int
    ) -> NeMoGymResponse:
        """Run the turn loop on the session's conversation plus this activation's new input.

        ``max_steps`` bounds each activation, as it bounds one ``/v1/responses`` call; the Environment Server bounds
        how many activations an episode has.
        """
        if not isinstance(state, SimpleAgentSessionState):
            raise TypeError("Expected Simple Agent session state")
        new_input = [
            _to_json(item)
            for item in (
                [NeMoGymEasyInputMessage(role="user", content=body.input)]
                if isinstance(body.input, str)
                else body.input
            )
        ]
        if state.settings is None:
            state.settings = body.model_copy(update={"input": []})
        conversation = _INPUT_ITEMS_ADAPTER.validate_python([*state.history, *new_input])
        request_body = state.settings.model_copy(update={"input": conversation, "metadata": body.metadata})
        state.activations = activation_id
        invocation_id = "root" if activation_id == 1 else f"activation-{activation_id}"
        started = perf_counter()
        try:
            # Through the session hook, as an activation without continuation does, so a subclass's task context applies.
            (
                model_response,
                trajectory,
                model_server_cookies,
                resources_server_cookies,
            ) = await self._create_session_episode(
                state,
                request_body,
                model_url_path=state.model_url_path,
                model_server_cookies=state.model_server_cookies,
                resources_server_cookies=state.resources_cookies,
                tool_access=state.tool_access,
                in_session=True,
                execute_tools=self.config.execute_tools,
                invocation_id=invocation_id,
                task_id=state.request.task_id.task_id,
                rollout_id=state.request.episode_id.capture_key,
                # The seed confirms the trajectory and timing, so a continuation session always collects them.
                collect_trajectory=True,
            )
        except BaseException as error:
            # Record a failed invocation and a gap. The activation's finished turns and tool calls are not kept.
            failed = AgentInvocation(
                invocation_id=invocation_id,
                activation_id=activation_id,
                in_session=True,
                status="failed" if isinstance(error, Exception) else "incomplete",
                error_type=type(error).__name__,
                duration_ms=(perf_counter() - started) * 1000,
                conversation=_INPUT_ITEMS_ADAPTER.validate_python(new_input),
            )
            gap = ObservationGap(code="agent_activation_interrupted", invocation_id=invocation_id)
            self._record_activation(
                state,
                TrajectoryRecord(
                    task_id=state.request.task_id.task_id,
                    rollout_id=state.request.episode_id.capture_key,
                    invocations=[failed],
                    gaps=[gap],
                ),
            )
            raise
        duration_ms = (perf_counter() - started) * 1000
        output = [_to_json(item) for item in model_response.output]
        if self.config.execute_tools:
            # A reply cut off after a function call stops the turn before its tools run. Without its output the call
            # is not valid input for the next activation, so it is dropped. With execute_tools off, the Environment
            # Server sends the outputs in the next activation, so every call stays.
            answered = {item.get("call_id") for item in output if item.get("type") == "function_call_output"}
            output = [
                item for item in output if item.get("type") != "function_call" or item.get("call_id") in answered
            ]
        state.history = [*state.history, *new_input, *output]
        state.model_server_cookies = _cookie_values(model_server_cookies) or state.model_server_cookies
        if state.tool_access is not None:
            state.resources_cookies = dict(resources_server_cookies or {})
        if trajectory is not None:
            # The session's conversation is its activations' conversations in order, so each invocation keeps only
            # this activation's new input and output. Each turn's question still holds the model-visible prefix, as in
            # a single activation.
            self._record_activation(
                state,
                trajectory.model_copy(
                    update={
                        "invocations": [
                            invocation.model_copy(
                                update={
                                    "activation_id": activation_id,
                                    "duration_ms": duration_ms,
                                    "conversation": _INPUT_ITEMS_ADAPTER.validate_python(
                                        [*new_input, *(_to_json(item) for item in model_response.output)]
                                    ),
                                }
                            )
                            for invocation in trajectory.invocations
                        ],
                        "turns": [
                            turn.model_copy(update={"activation_id": activation_id}) for turn in trajectory.turns
                        ],
                    }
                ),
            )
        return model_response

    @staticmethod
    def _record_activation(state: SimpleAgentSessionState, activation: TrajectoryRecord) -> None:
        """Add one activation's evidence to the session's observations and trajectory."""
        previous = state.observations
        state.observations = AgentObservationBundle(
            source="simple_agent",
            records=[*(previous.records if previous else []), *activation.invocations, *activation.tool_calls],
            gaps=[*(previous.gaps if previous else []), *activation.gaps],
        )
        so_far = state.trajectory or TrajectoryRecord(task_id=activation.task_id, rollout_id=activation.rollout_id)
        state.trajectory = so_far.model_copy(
            update={
                "invocations": [*so_far.invocations, *activation.invocations],
                "turns": [*so_far.turns, *activation.turns],
                "model_calls": [*so_far.model_calls, *activation.model_calls],
                "tool_calls": [*so_far.tool_calls, *activation.tool_calls],
                "gaps": [*so_far.gaps, *activation.gaps],
            }
        )

    # Key under which tool-hook records are attached to the response metrics.
    TOOL_HOOK_METRICS_KEY: ClassVar[str] = "tool_hooks"

    async def _before_tool_call(
        self,
        function_call: NeMoGymResponseFunctionToolCall,
        arguments: Any,
        conversation: list[Any],
        records: list[dict[str, Any]],
    ) -> str | None:
        """Hook before a model-requested tool call executes.

        Return None to execute the call, or a string to skip it and use that string as the model-visible tool output.
        `conversation` is the request input followed by this episode's outputs so far. Append JSON-serializable
        entries to `records` to attach them to the response metrics.
        """
        return None

    async def _after_tool_call(
        self,
        function_call: NeMoGymResponseFunctionToolCall,
        arguments: Any,
        tool_output: str,
        conversation: list[Any],
        records: list[dict[str, Any]],
    ) -> str:
        """Hook after a tool call executed; returns the model-visible tool output (unchanged by default)."""
        return tool_output

    async def _create_episode(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        model_url_path: str,
        model_server_cookies: Any = None,
        resources_server_cookies: Any = None,
        tool_access: DirectHTTPToolAccess | None = None,
        resources_prefix: str = "",
        in_session: bool = False,
        execute_tools: bool = True,
        invocation_id: str = "root",
        task_id: str = "unscoped",
        rollout_id: str = "unscoped",
        collect_trajectory: bool = False,
        traceparent: str | None = None,
        activation: Activation | None = None,
        python_tools: "PythonTools | None" = None,
        # Set only for a caller that drives the session one step per activation (AGENT_EPISODE_STEP_LIMIT_HEADER), so
        # an override that predates them keeps working for every other request: the steps this activation takes in
        # place of the config's max_steps, and whether the caller owns the limit that stops it, which then counts as
        # completed.
        max_steps: int | None = None,
        step_limit_owned_by_caller: bool = False,
    ) -> tuple[NeMoGymResponse, TrajectoryRecord | None, Any, Any]:
        """Run the turn loop. ``python_tools`` are the task's Python tools, which only the sandboxed runner passes."""
        offered = _offered_function_names(body)
        if python_tools is None and (local_tools := self.config.tools.keys() & offered):
            raise HTTPException(422, f"Tools {sorted(local_tools)} require an agent session with a lent sandbox")
        tool_records: list[TrajectoryToolCall] = []
        model_calls: list[ModelCallRef] = []
        turns: list[TrajectoryTurn] = []
        question_outputs: list[int] = []
        trajectory_gaps: list[ObservationGap] = []
        trace_headers = {"traceparent": traceparent} if traceparent else {}
        model_headers = {"x-session-id": invocation_id} if collect_trajectory else {}
        model_headers.update(trace_headers)
        # Records of the tool-call hooks for this episode, attached to the response metrics when non-empty.
        tool_hook_records: list[dict[str, Any]] = []
        body = body.model_copy(deep=True)
        body = self._strip_resource_only_metadata(body)

        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]

        new_outputs = []
        usage = None
        step = 0
        invocation_status = "completed"
        invocation_error_type = None
        step_limit = self.config.max_steps if max_steps is None else max_steps
        # A restored boundary after a model response resumes with that response's tool calls.
        pending_tools = False
        model_response: NeMoGymResponse | None = None

        async def commit_boundary() -> None:
            if activation is None:
                return
            # Pin the loop position now and build the state only if a checkpoint exports it.
            # The lists only grow,
            # so their current lengths pin this boundary even while the loop has moved on to its next policy call.
            frozen = (step, pending_tools, usage, model_response, model_server_cookies, resources_server_cookies)
            lists = (new_outputs, turns, question_outputs, tool_records, model_calls, trajectory_gaps)
            lengths = tuple(len(items) for items in lists)

            def snapshot() -> dict[str, Any]:
                at_step, tools_pending, at_usage, response, model_cookies, resources_cookies = frozen
                outputs, at_turns, at_questions, at_tools, at_calls, at_gaps = (
                    items[:n] for items, n in zip(lists, lengths)
                )
                # The fields of SimpleAgentLoopState, built as JSON directly: a restore validates them.
                return {
                    "step": at_step,
                    "pending_tools": tools_pending,
                    "new_outputs": [_to_json(item) for item in outputs],
                    "usage": _to_json(at_usage) if at_usage is not None else None,
                    "last_model_response": response.model_dump(mode="json") if response is not None else None,
                    "model_server_cookies": _cookie_values(model_cookies),
                    "resources_server_cookies": _cookie_values(resources_cookies),
                    "turns": [turn.model_dump(mode="json", exclude={"question"}) for turn in at_turns],
                    "question_outputs": at_questions,
                    "tool_records": [record.model_dump(mode="json") for record in at_tools],
                    "model_calls": [call.model_dump(mode="json") for call in at_calls],
                    "gaps": [gap.model_dump(mode="json") for gap in at_gaps],
                }

            await activation.boundary(snapshot)

        if activation is not None and activation.continuation is not None:
            restored = SimpleAgentLoopState.model_validate(activation.continuation)
            step = restored.step
            pending_tools = restored.pending_tools
            new_outputs = _INPUT_ITEMS_ADAPTER.validate_python(restored.new_outputs)
            usage = NeMoGymResponseUsage.model_validate(restored.usage) if restored.usage is not None else None
            if restored.last_model_response is not None:
                model_response = NeMoGymResponse.model_validate(restored.last_model_response)
            model_server_cookies = restored.model_server_cookies
            resources_server_cookies = restored.resources_server_cookies
            turns = [
                TrajectoryTurn.model_validate(turn | {"question": body.input + new_outputs[:count]})
                for turn, count in zip(restored.turns, restored.question_outputs)
            ]
            question_outputs = list(restored.question_outputs)
            tool_records = [TrajectoryToolCall.model_validate(record) for record in restored.tool_records]
            model_calls = [ModelCallRef.model_validate(call) for call in restored.model_calls]
            trajectory_gaps = [ObservationGap.model_validate(gap) for gap in restored.gaps]
        # The boundary before the first model call, or the restored one:
        # a checkpoint may park the activation before it does anything, and export this boundary meanwhile.
        await commit_boundary()

        while True:
            if not pending_tools:
                step += 1
                new_body = body.model_copy(update={"input": body.input + new_outputs})
                question_length = len(new_outputs)
                if collect_trajectory:
                    turn_timestamp = time()

                async def call_model() -> tuple[Any, Any]:
                    retry = 0
                    while True:
                        response = await self.server_client.post(
                            server_name=self.config.model_server.name,
                            url_path=model_url_path,
                            json=new_body,
                            cookies=model_server_cookies,
                            **({"headers": model_headers} if model_headers else {}),
                        )
                        try:
                            await raise_for_status(response)
                        except ClientResponseError as error:
                            # A report of every attempt timing out is final: the model server spent its own attempts.
                            if (
                                retry == self.config.max_model_retries
                                or not is_retryable_dependency_status(error.status)
                                or _policy_request_timed_out(error)
                                or _selected_model_body_failure(error)
                                or _selected_failure_unknown(error)
                            ):
                                raise
                            LOG.warning(
                                "Retrying model HTTP %s (%s/%s) model_server=%s rollout_id=%s",
                                error.status,
                                retry + 1,
                                self.config.max_model_retries,
                                self.config.model_server.name,
                                rollout_id,
                            )
                            await asyncio.sleep(0.5 * 2 ** min(retry, 4))
                            retry += 1
                            continue
                        return await get_response_json(response), response.cookies

                try:
                    model_response_json, model_server_cookies = await self._call_policy(activation, call_model)
                except ClientResponseError as error:
                    if _selected_model_body_failure(error) or _selected_failure_unknown(error):
                        raise  # The reply's report travels on unchanged; it is not another session chance.
                    failure = policy_timeout_failure(error)
                    if not in_session:
                        if failure is not None:
                            raise failure from error
                        raise
                    # The session reply is checkpointed. Keep its selected cause in that reply, not
                    # only in request-local observations, whose selected ID is deliberately absent.
                    log = RequestFailureLog.current()
                    report = (
                        log.reply_report(failure or error) if log else report_for_current_request(failure or error)
                    )
                    forwarded = FailureHeader.decode(error.headers)
                    if forwarded is not None:
                        report = report.merged(forwarded)
                    reported_kind = failure.failure_kind if failure is not None else MODEL_REQUEST_ERROR
                    # Return the cause and partial work; the Environment Server owns grading and retry policy.
                    content = getattr(error, "response_content", b"")
                    detail = content.decode(errors="replace") if isinstance(content, bytes) else str(content)
                    invocation_status = "failed"
                    invocation_error_type = reported_kind
                    model_response = NeMoGymResponse(
                        id=f"resp_{uuid4().hex}",
                        created_at=time(),
                        model=body.model or self.config.model_server.name,
                        object="response",
                        output=[],
                        status="failed",
                        failure_report=report.model_dump(mode="json"),
                        error={
                            "code": "server_error",
                            "message": f"Model HTTP {error.status}: {detail or error.message}",
                        },
                        tools=body.tools,
                        tool_choice=body.tool_choice,
                        parallel_tool_calls=body.parallel_tool_calls,
                        metadata={
                            **(body.metadata or {}),
                            AGENT_OUTCOME_METADATA_KEY: AgentOutcome(
                                failure_kind=reported_kind,
                                status_code=error.status if reported_kind == MODEL_REQUEST_ERROR else None,
                            ).model_dump_json(),
                        },
                    )
                    # No successful model response means known zero aggregate usage, not invented per-call usage.
                    if step == 1:
                        usage = NeMoGymResponseUsage.sum_from_list([])
                    break
                try:
                    model_response = NeMoGymResponse.model_validate(model_response_json)
                except ValidationError as e:
                    raise RuntimeError(
                        f"Received an invalid response from model server: {json.dumps(model_response_json)}"
                    ) from e

                output = model_response.output
                new_outputs.extend(output)
                if collect_trajectory:
                    turn_model_calls = []
                    if model_response.id:
                        model_call_ref = ModelCallRef(
                            model_ref=self.config.model_server, response_id=model_response.id
                        )
                        model_calls.append(model_call_ref)
                        turn_model_calls.append(model_call_ref)
                    else:
                        trajectory_gaps.append(
                            ObservationGap(
                                code="model_call_reference_unavailable",
                                invocation_id=invocation_id,
                                detail=f"turn:{step}",
                            )
                        )
                    reasoning = [item.model_dump(mode="json") for item in output if item.type == "reasoning"] or None
                    answer = [item for item in output if item.type != "reasoning"]
                    turns.append(
                        TrajectoryTurn(
                            invocation_id=invocation_id,
                            task_id=task_id,
                            rollout_id=rollout_id,
                            turn_no=step,
                            timestamp=turn_timestamp,
                            question=new_body.input,
                            answer=answer,
                            reasoning_content=reasoning,
                            step_count=len(tool_records),
                            model_calls=turn_model_calls,
                        )
                    )
                    question_outputs.append(question_length)

                usage = accumulate_response_usage(usage, model_response.usage)
                model_response.usage = None

                if model_response.incomplete_details:
                    invocation_status = "incomplete"
                    break

                all_fn_calls: list[NeMoGymResponseFunctionToolCall] = [o for o in output if o.type == "function_call"]
                all_output_messages: list[NeMoGymResponseOutputMessage] = [
                    o for o in output if o.type == "message" and o.role == "assistant"
                ]
                if not all_fn_calls:
                    if not all_output_messages:
                        invocation_status = "incomplete"
                        termination_message = mark_missing_assistant_output(model_response)
                        LOG.warning(
                            "%s model_server=%s response_id=%s rollout_id=%s step=%s",
                            termination_message,
                            self.config.model_server.name,
                            model_response.id,
                            rollout_id,
                            step,
                        )
                    break

                if not execute_tools:
                    break

                pending_tools = True
                await commit_boundary()

            all_fn_calls = [o for o in model_response.output if o.type == "function_call"]
            tool_images: list[ToolOutputImage] = []
            # The environment server ends the activation after this step's tool calls (END_ACTIVATION_HEADER).
            ends_activation = False
            for output_function_call in all_fn_calls:
                if collect_trajectory:
                    started_at = time()
                    started_monotonic = perf_counter()
                try:
                    parsed_arguments = json.loads(output_function_call.arguments)
                except (json.JSONDecodeError, TypeError) as e:
                    tool_output = json.dumps({"error": f"Invalid tool call arguments: {e!r}"})
                    if collect_trajectory:
                        error_type = type(e).__name__
                        tool_status = "failed"
                else:
                    conversation = [*body.input, *new_outputs]
                    blocked_output = await self._before_tool_call(
                        output_function_call, parsed_arguments, conversation, tool_hook_records
                    )
                    name = output_function_call.name
                    if blocked_output is not None:
                        # A hook refused the call: it is not executed and the refusal is the model-visible output.
                        tool_output = blocked_output
                        if collect_trajectory:
                            tool_status = "cancelled"
                            error_type = "blocked_by_tool_hook"
                    elif python_tools is not None and name in offered and name in python_tools:
                        tool_output, error_type = await python_tools.call(name, parsed_arguments)
                        tool_status = "failed" if error_type else "completed"
                    elif (python_tools is not None or name in self.config.tools) and (
                        name not in offered or tool_access is None
                    ):
                        tool_output, tool_status, error_type = '{"detail":"Not Found"}', "failed", "unknown_tool"
                    else:
                        # Resource-server errors are valid model-visible tool outputs.
                        if tool_access is not None:
                            api_response = await http_request(
                                method="POST",
                                url=f"{_tools_base_url(tool_access, resources_prefix)}/{output_function_call.name}",
                                json=parsed_arguments,
                                cookies=resources_server_cookies,
                                # The call's ID lets the server join its record to this trajectory and recognize the
                                # client's resend of a call whose connection dropped.
                                headers=dict(tool_access.headers)
                                | trace_headers
                                | {TOOL_CALL_ID_HEADER: output_function_call.call_id},
                                _internal=True,
                            )
                        else:
                            if in_session:
                                # An Environment Server episode reaches Resources only through its grants; the
                                # configured resources_server has no session for this episode.
                                raise RuntimeError(
                                    f"Model called tool {output_function_call.name!r}, but this agent session has no "
                                    "direct HTTP tool access"
                                )
                            if self.config.resources_server is None:
                                raise RuntimeError(
                                    "Simple Agent received a tool call without direct HTTP tool access "
                                    "or a legacy resources_server configuration"
                                )
                            api_response = await self.server_client.post(
                                server_name=self.config.resources_server.name,
                                url_path=f"{resources_prefix}/{output_function_call.name}",
                                json=parsed_arguments,
                                cookies=resources_server_cookies,
                            )
                        tool_output, images = _split_tool_output_images((await api_response.content.read()).decode())
                        tool_images.extend(images)
                        resources_server_cookies = dict(resources_server_cookies or {})
                        resources_server_cookies.update(_cookies(api_response))
                        ends_activation |= api_response.headers.get(END_ACTIVATION_HEADER) == "true"
                        if collect_trajectory:
                            completed = 200 <= api_response.status < 400
                            error_result = api_response.headers.get(TOOL_ERROR_HEADER) == "true"
                            tool_status = "completed" if completed and not error_result else "failed"
                            error_type = (
                                f"http_{api_response.status}"
                                if not completed
                                else "tool_error"
                                if error_result
                                else None
                            )
                        tool_output = await self._after_tool_call(
                            output_function_call, parsed_arguments, tool_output, conversation, tool_hook_records
                        )

                if collect_trajectory:
                    tool_records.append(
                        TrajectoryToolCall(
                            invocation_id=invocation_id,
                            tool_call_id=output_function_call.call_id,
                            tool_name=output_function_call.name,
                            started_at=started_at,
                            completed_at=max(started_at, time()),
                            duration_ms=(perf_counter() - started_monotonic) * 1000,
                            timing_source="executor",
                            status=tool_status,
                            error_type=error_type,
                            output=tool_output,
                        )
                    )

                new_outputs.append(
                    NeMoGymFunctionCallOutput(
                        type="function_call_output",
                        call_id=output_function_call.call_id,
                        output=tool_output,
                    )
                )

            # Images follow all of the turn's tool outputs, one user message each.
            new_outputs.extend(_tool_image_message(image) for image in tool_images)

            if collect_trajectory and all_fn_calls:
                turns[-1].step_count = len(tool_records)
            pending_tools = False

            if ends_activation:
                break
            # Check if max steps is not None and if we have exhausted it.
            if step_limit and step >= step_limit:
                # A caller that drives the session's steps owns the episode's limit (AGENT_EPISODE_STEP_LIMIT_HEADER):
                # this step completed, and the episode goes on with the caller's next activation.
                invocation_status = "completed" if step_limit_owned_by_caller else "incomplete"
                if not step_limit_owned_by_caller:
                    # The reward and the response sent to verification are unchanged; the cap is recorded as a limit
                    # that ended the run, so the rollout is not mistaken for one that finished.
                    observe_scored_despite_failure(
                        boundary=FailureBoundary.AGENT,
                        failure_kind=AGENT_LIMIT,
                        failure_reason=f"The run reached max_steps ({step_limit}) with tool calls still pending",
                        stage="agent",
                    )
                break
            await commit_boundary()

        model_response.output = new_outputs
        model_response.usage = usage
        if tool_hook_records:
            model_response.metrics = {**(model_response.metrics or {}), self.TOOL_HOOK_METRICS_KEY: tool_hook_records}
        trajectory = None
        if collect_trajectory:
            invocation = AgentInvocation(
                invocation_id=invocation_id,
                in_session=in_session,
                status=invocation_status,
                error_type=invocation_error_type,
                model_calls=model_calls,
                conversation=[*body.input, *new_outputs],
            )
            trajectory = TrajectoryRecord(
                task_id=task_id,
                rollout_id=rollout_id,
                invocations=[invocation],
                turns=turns,
                tool_calls=tool_records,
                gaps=trajectory_gaps,
            )
        return model_response, trajectory, model_server_cookies, resources_server_cookies

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        return await self._respond(request, response, body)

    async def _respond(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        share_step: bool = True,
    ) -> NeMoGymResponse:
        """Answer ``/v1/responses``. ``share_step`` lets a caller-driven step without checkpointing run once
        (``_run_step_once``); the step's own run sets it false."""
        path_params = getattr(request, "path_params", None)
        rollout_id = path_params.get("rollout_id") if isinstance(path_params, Mapping) else None
        collect_trajectory = self._model_call_capture_enabled() and isinstance(rollout_id, str)
        agent_session_id = self._agent_session_id_from_request(request)
        state = self._require_agent_session(agent_session_id) if agent_session_id is not None else None
        if state is not None and not isinstance(state, SimpleAgentSessionState):
            raise TypeError("Expected Simple Agent session state")
        if state is not None and state.request.continuation is not None:
            if AGENT_EPISODE_STEP_LIMIT_HEADER in request.headers:
                # Each activation of a continuation session runs a whole turn on new input, so it has no steps to
                # take one at a time: a caller that drives steps seeds its session without continuation.
                raise HTTPException(
                    422,
                    f"Simple Agent continuation sessions take whole turns, not {AGENT_EPISODE_STEP_LIMIT_HEADER} steps",
                )
            # Every activation of the session arrives on the same rollout route.
            state.model_url_path = self.url_path_for_request("/v1/responses", request)
            return await self.activate_agent_session(request, body)
        if state is None and not self.config.execute_tools:
            raise ValueError(
                "Simple Agent execute_tools=false is supported only for agent-session requests; "
                "seed an agent session before calling /v1/responses"
            )
        # A caller that drives the session one step per activation names the step, by the activation's index, and the
        # episode's step limit, which it owns.
        episode_step = _episode_step(request) if state is not None else None
        if episode_step is not None and self.config.tools.keys() & _offered_function_names(body):
            raise HTTPException(422, "Python tool sessions require a single activation. Unset max_episode_steps.")
        participant = self.checkpoint_participant
        target = self._activation_target(state, rollout_id)
        if share_step and episode_step is not None and target is None:
            return await self._run_step_once(state, episode_step.index, request, response, body)
        index = None
        if target is None:
            # Without checkpointing nothing is tracked.
            # With it, a direct call is a restart.
            activation_scope = participant.restart_call(rollout_id) if participant is not None else nullcontext()
        else:
            session_key, episode_id, loop = target
            participant.check_session(session_key, episode_id)
            index = self._activation_index(request)
            while index is not None:
                if index == loop.completed_activation:
                    # The caller's checkpoint precedes the reply this activation already gave: give it again.
                    participant.answered_from_saved_reply(session_key, episode_id)
                    return self._saved_reply(loop, session_key)
                if index != loop.completed_activation + 1:
                    raise ActivationOutOfOrderError(
                        f"activation {index} of agent session {session_key!r} is out of order: "
                        f"activation {loop.completed_activation} is the last one completed"
                    )
                # A caller that sends the activation again while the first request still runs gets its reply.
                if not await participant.wait_activation(session_key, index):
                    break
            activation_scope = participant.activation(session_key, episode_id, index=index)
        async with activation_scope as activation:
            invocation_id = "root"
            episode_step_kwargs: dict[str, Any] = {}
            if state is not None:
                # A session spans several activations, and its observations keep one invocation per activation.
                # The first keeps "root" so single-activation sessions report what they did before.
                # An activation continued from a restored boundary was already counted, so it keeps its ID.
                # A caller-driven step counts as its activation's index, as any activation does with checkpointing,
                # so a step sent again after a dropped connection is not counted as the next one.
                if activation is None or activation.continuation is None:
                    counted = episode_step.index if episode_step is not None else index
                    state.activations = counted if counted is not None else state.activations + 1
                # The steps of a caller-driven session extend one invocation, the episode's, as the agent's own loop
                # does, so they keep "root" (below, where the observations are kept).
                if state.activations > 1 and episode_step is None:
                    invocation_id = f"activation-{state.activations}"
                if episode_step is not None:
                    # One step per activation, whatever max_steps says, continuing the episode's model server session.
                    episode_step_kwargs = {"max_steps": 1, "model_server_cookies": state.model_server_cookies}
                    # The episode's last step stops at the caller's limit, as the agent's own loop stops at its
                    # max_steps; the steps before it completed.
                    if state.activations < episode_step.limit:
                        episode_step_kwargs["step_limit_owned_by_caller"] = True
            observed_invocation = None
            if collect_trajectory:
                observed_invocation = AgentInvocation(invocation_id=invocation_id, in_session=state is not None)
                request.state.nemo_gym_agent_observations = AgentObservationBundle(
                    source="simple_agent", records=[observed_invocation]
                )
            try:
                (
                    model_response,
                    trajectory,
                    model_server_cookies,
                    resources_server_cookies,
                ) = await (self._create_episode if state is None else partial(self._create_session_episode, state))(
                    body,
                    model_url_path=self.url_path_for_request("/v1/responses", request),
                    resources_server_cookies=state.resources_cookies if state is not None else request.cookies,
                    tool_access=state.tool_access if state is not None else None,
                    # With checkpointing on, the Resources Server refuses a tool call that does not name its attempt.
                    # Each call names the attempt of the activation it serves,
                    # which after a restore is the replacement, not the attempt that seeded the session.
                    resources_prefix=rollout_path_prefix(rollout_id) if participant is not None else "",
                    in_session=state is not None,
                    execute_tools=self.config.execute_tools,
                    invocation_id=invocation_id,
                    rollout_id=rollout_id or "unscoped",
                    collect_trajectory=collect_trajectory,
                    activation=activation,
                    **episode_step_kwargs,
                )
            except BaseException as error:
                status = "failed" if isinstance(error, Exception) else "incomplete"
                if observed_invocation is not None:
                    observed_invocation.status = status
                    observed_invocation.error_type = type(error).__name__
                if episode_step is not None and state.observations is not None:
                    # The steps extend the episode's one invocation, which the session returns at close: it ends with
                    # this step's failure, not with the status of the step before.
                    state.observations = _end_episode_invocation(
                        state.observations, invocation_id, status=status, error_type=type(error).__name__
                    )
                raise
            if state is not None:
                # Only a session with a direct tool grant holds the resources cookie jar.
                if state.tool_access is not None:
                    state.resources_cookies = dict(resources_server_cookies or {})
                if episode_step is not None:
                    state.model_server_cookies = _cookie_values(model_server_cookies) or state.model_server_cookies
                if trajectory is not None:
                    # A session returns agent evidence at close, where the Environment Server records it.
                    previous = state.observations
                    records = list(previous.records) if previous else []
                    invocations = list(trajectory.invocations)
                    if episode_step is not None:
                        invocations = _extend_episode_invocation(records, invocations)
                    state.observations = AgentObservationBundle(
                        source="simple_agent",
                        records=[*records, *invocations, *trajectory.tool_calls],
                        gaps=[*(previous.gaps if previous else []), *trajectory.gaps],
                    )

            # Legacy self-dispatch propagates resources cookies for its later verification call.
            if state is None:
                downstream_cookies = (*resources_server_cookies.items(), *model_server_cookies.items())
            else:
                downstream_cookies = (model_server_cookies or {}).items()
            for k, v in downstream_cookies:
                response.set_cookie(k, v)
            # A session caller that sends the activation index takes the session's evidence at close,
            # so its reply carries no trajectory, and neither does the saved reply.
            # Other callers, and a legacy /run, read the trajectory from the reply.
            if trajectory is not None and (state is None or index is None):
                model_response = model_response.model_copy(
                    update={_INTERNAL_TRAJECTORY_KEY: trajectory.model_dump(mode="json")}
                )
            if target is not None:
                loop = target[2]
                # Recorded before the activation ends, so a checkpoint exports the session with its reply.
                if state is not None:
                    loop.completed_activation = state.activations
                else:
                    loop.completed_activation = index if index is not None else loop.completed_activation + 1
                # Only a caller that sends the index can ask for the reply again.
                loop.completed_reply = (
                    {
                        "response": model_response,
                        "cookies": _cookie_values(dict(downstream_cookies)),
                        # The events the activation observed (for example a step limit), replayed with the reply.
                        **with_saved_failure_report({}),
                    }
                    if index is not None
                    else None
                )
        return model_response

    async def _run_step_once(
        self,
        state: SimpleAgentSessionState,
        index: int,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming,
    ) -> NeMoGymResponse:
        """Run a caller-driven step once, without checkpointing. A step sent again while it runs, or after it answered,
        as after a dropped connection, gets the same reply and cookies, and runs neither its model call nor its tool
        calls again: the step is keyed by its session and its activation's index. The step runs apart from the request
        that sent it, so a disconnect that cancels that request does not cut the step short; closing the session
        cancels a step still running. A step older than the session's latest is refused.

        Only these steps need it. With checkpointing, the activation tracking (``_activation_target``) already gives a
        repeated activation its saved reply. Any other activation is the episode's only one, or a continuation
        session's turn on new input, so a resend of it is as before; a step-driven episode makes up to
        ``max_episode_steps`` such calls, each of which the environment server's client sends again after a dropped
        connection."""
        run = state.step_run
        if run is not None and index < run.index:
            raise AgentSessionConflictError(
                f"step {index} of agent session {state.request.agent_session_id!r} is older than its step {run.index}"
            )
        if run is None or run.index != index:
            step_response = Response()
            task = asyncio.create_task(self._respond(request, step_response, body, share_step=False))
            # A step whose every caller went away still ends; its failure is read here, not left unread.
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            run = state.step_run = _StepRun(index=index, task=task, response=step_response)
        model_response = await asyncio.shield(run.task)
        response.raw_headers.extend(header for header in run.response.raw_headers if header[0] == b"set-cookie")
        return model_response

    async def _create_session_episode(
        self, state: SimpleAgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming, **kwargs: Any
    ) -> tuple[NeMoGymResponse, TrajectoryRecord | None, Any, Any]:
        """Create a session activation's episode. A subclass whose task context lives in its session state, such as
        a document to put in the request, overrides this; the agent loop stays ``_create_episode``'s."""
        if state.sandbox_loop is not None:
            return await self._create_sandboxed_episode(state, body, **kwargs)
        if state.request.sandbox_access is not None:
            # No host fallback: a session lent a sandbox runs its loop only there, even one restored without it.
            raise RuntimeError("Simple Agent runs the loop of a session lent a sandbox only in that sandbox")
        return await self._create_episode(body, **kwargs)

    async def _create_sandboxed_episode(
        self,
        state: SimpleAgentSessionState,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        activation: Activation | None = None,
        **kwargs: Any,
    ) -> tuple[NeMoGymResponse, TrajectoryRecord | None, Any, Any]:
        """Run ``_create_episode`` in the session's borrowed sandbox with the same arguments, and return its results.

        ``activation`` stays here: the session's seed restarts, so no checkpoint waits on the sandboxed loop.
        """
        assert state.sandbox_loop is not None and state.model_server_endpoint is not None
        host, port = state.model_server_endpoint
        tool_access = kwargs.get("tool_access")
        cookies = kwargs.get("resources_server_cookies")
        model_cookies = kwargs.get("model_server_cookies")
        if body.metadata:
            body = self._strip_resource_only_metadata(body)
        trace_headers: dict[str, str] = {}
        if is_trace_exporter_active():
            # The sandbox has no tracer. Keep its model and tool calls under the activation's span.
            inject_trace_context(trace_headers)
        http_client = GlobalAIOHTTPAsyncClientConfig.model_validate(maybe_get_global_config_dict() or {})
        payload = {
            # Only the settings the loop reads; the sandbox runs the loop itself, so its copy runs in process there.
            # With defaults, which a subclass's config may change (a one-step agent's max_steps), since the runner
            # validates them as SimpleAgentConfig; without None, which its typed fields (max_steps) take only unset.
            "config": self.config.model_dump(mode="json", exclude_none=True, include=_SANDBOX_LOOP_CONFIG),
            "model_server": {"host": host, "port": port},
            "http_client": http_client.model_dump(),
            "body": body.model_dump(mode="json", exclude_unset=True),
            "loop": kwargs
            | {
                "traceparent": trace_headers.get("traceparent"),
                "tool_access": tool_access.model_dump(mode="json") if tool_access is not None else None,
                "resources_server_cookies": _cookie_values(cookies) if cookies is not None else None,
                "model_server_cookies": _cookie_values(model_cookies) if model_cookies is not None else None,
            },
            "python_tools": {name: spec.model_dump(mode="json") for name, spec in state.python_tool_specs.items()},
        }
        output = await state.sandbox_loop.run(
            payload,
            timeout=self.config.sandbox_runner_timeout_seconds,
            close_timeout=self.config.session_close_timeout_seconds,
        )
        trajectory = output.get("trajectory")
        return (
            NeMoGymResponse.model_validate(output["response"]),
            TrajectoryRecord.model_validate(trajectory) if trajectory is not None else None,
            output["model_server_cookies"],
            output["resources_server_cookies"],
        )

    @staticmethod
    def _saved_reply(loop: SimpleAgentSessionState | _LegacyLoopReply, session_key: str) -> JSONResponse:
        """The saved reply of the session's last completed activation, without running anything again."""
        if loop.completed_reply is None:
            raise ActivationOutOfOrderError(f"agent session {session_key!r} has completed no activation to reply with")
        reply = JSONResponse(content=_to_json(loop.completed_reply["response"]))
        # The activation did not run again, so the events it observed are observed again, each under its own id.
        restore_saved_failure_report(dict(loop.completed_reply))
        for name, value in loop.completed_reply["cookies"].items():
            reply.set_cookie(name, value)
        return reply

    @staticmethod
    async def _call_policy(activation: Activation | None, call: Callable[[], Awaitable[Any]]) -> Any:
        """Issue a policy call from the latest boundary; a checkpoint may hold its reply.

        ``call`` must read the whole reply, body included.
        The model server's checkpoint gate can send a held reply's headers and hold its body until resume,
        so a session that left its boundary on the headers alone would wait on the body and hold up prepare.
        """
        if activation is None:
            return await call()
        async with activation.awaiting_model():
            return await call()

    def _activation_target(
        self, state: SimpleAgentSessionState | None, capture_key: str | None
    ) -> tuple[str, EpisodeId, SimpleAgentSessionState | _LegacyLoopReply] | None:
        """The checkpointed session a request activates, the attempt it runs as, and where its reply is kept.

        ``None`` without checkpointing, and for a direct call, which has neither an agent session nor a legacy /run.
        With checkpointing, an activation of an agent session must name its attempt in its rollout path.
        """
        participant = self.checkpoint_participant
        if participant is None:
            return None
        path_episode = EpisodeId.from_capture_key(capture_key) if capture_key is not None else None
        if state is not None:
            # The session's own episode cannot stand in for a missing rollout path.
            # A restore rewrites it to the replacement attempt,
            # so a late call from the replaced attempt's harness, with only the session's cookie,
            # would pass as the replacement and could get its saved reply or start its next activation.
            if path_episode is None:
                raise RolloutIdRequiredError(
                    f"checkpointing requires the /ng-rollout/<id> prefix on every activation of agent session "
                    f"{state.request.agent_session_id!r}"
                )
            # The rollout path names the caller's attempt, which the session's must match.
            return state.request.agent_session_id, path_episode, state
        if path_episode is None:
            return None
        # Only a legacy /run opens this session.
        session_key = f"{_LEGACY_SESSION_PREFIX}{path_episode.rollout_id}"
        if not participant.has_session(session_key):
            return None
        return session_key, path_episode, self._legacy_replies.setdefault(session_key, _LegacyLoopReply())

    def _model_timeout_row(self, failure: NgFailureEvent, *, elapsed_s: float) -> dict[str, Any]:
        """Translate a recorded timeout and the boundary's policy into existing Collection failure fields."""
        action = failure_outcome_policy(
            failure, config=self.config.outcome_policy, classification=self.config.outcome_policy.classification
        )
        report = report_for_current_request(failure)
        return {
            "_ng_failure_class": AGENT_RUN_ERROR,
            "_ng_failure_terminal": action != OutcomeAction.RETRY,
            "_ng_failure_counts_as_zero": action == OutcomeAction.COUNT_AS_ZERO,
            "failure_kind": failure.failure_kind,
            "failure_reason": failure.failure_reason,
            "_ng_failure_message": failure.failure_reason,
            "timeouts": [
                TimeoutEvent(
                    event_id=failure.event_id,
                    limit="model_request",
                    enforcer=self.config.model_server.name,
                    evidence="internal",
                    elapsed_s=elapsed_s,
                ).model_dump(mode="json", exclude_none=True)
            ],
            **FailureReportRow.fields(report),
        }

    async def run(self, request: Request, body: SimpleAgentRunRequest) -> SimpleAgentVerifyResponse:
        if not self.config.execute_tools:
            raise ValueError(
                "Simple Agent execute_tools=false is supported only for agent-session requests; "
                "the legacy /run route requires execute_tools=true"
            )
        if self.config.resources_server is None:
            raise ValueError("resources_server is required when invoking the legacy Simple Agent /run route")
        participant = self.checkpoint_participant
        capture_key = self.rollout_id_from_run(body)
        if participant is None:
            return await self._run(request, body, legacy_run=None)
        episode_id = EpisodeId.from_capture_key(require_rollout(capture_key))
        session_key = f"{_LEGACY_SESSION_PREFIX}{episode_id.rollout_id}"
        async with participant.legacy_run(session_key, episode_id) as legacy_run:
            try:
                return await self._run(request, body, legacy_run=legacy_run)
            finally:
                # A /run that ends can no longer be continued at its loop step.
                self._legacy_replies.pop(session_key, None)

    async def _run(
        self, request: Request, body: SimpleAgentRunRequest, *, legacy_run: LegacyRun | None
    ) -> SimpleAgentVerifyResponse:
        # Steps: seed → turn loop → verify.
        # With checkpointing, a boundary before each step names the next step and what it needs,
        # so a replacement attempt resumes at that step.
        continuation = (legacy_run.continuation if legacy_run is not None else None) or {}
        stage = continuation.get("next", "seed")
        cookies: Any = continuation.get("cookies", request.cookies)
        # Whether the resources server's /verify may be replayed, as its seed reply reported.
        resources_verify_step_type: StepType = continuation.get("resources_verify_step_type", "wait")
        resources_session_id: str | None = continuation.get("resources_session_id")

        async def boundary(state: dict[str, Any]) -> None:
            if legacy_run is None:
                return
            loop = self._legacy_replies.get(legacy_run.key)
            if state["next"] in ("verify", "return") and loop is not None:
                # From verify on, this boundary holds the loop's reply, so the session no longer exports its own copy.
                # Dropped with no await before the boundary is recorded, so no export sees both or neither.
                # The completed activation stays, so a late duplicate of the loop request is refused, not run again.
                loop.completed_reply = None
            if resources_session_id is not None:
                state = {**state, "resources_session_id": resources_session_id}
            await legacy_run.boundary(state)

        def step(step_type: StepType) -> AbstractAsyncContextManager[None]:
            return legacy_run.step(step_type) if legacy_run is not None else nullcontext()

        if stage == "seed":
            await boundary({"next": "seed"})
            # A seed creates a new session for a new cookie, so running it again after a crash is safe.
            async with step("replay"):
                seed_session_response = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/seed_session",
                    json=body.model_dump(),
                    cookies=cookies,
                )
                await raise_for_status(seed_session_response)
            cookies = _cookie_values(seed_session_response.cookies)
            resources_session_id = seed_resources_session_id(seed_session_response.headers)
            resources_verify_step_type = seed_verify_step_type(seed_session_response.headers)
            if legacy_run is not None and seed_restarts(seed_session_response.headers):
                # The resources server cannot capture its session, so this episode starts over after a crash.
                await legacy_run.mark_restart()
            stage = "loop"

        if stage == "loop":
            await boundary(
                {
                    "next": "loop",
                    "cookies": _cookie_values(cookies),
                    "resources_verify_step_type": resources_verify_step_type,
                }
            )
            # The turn loop parks at its own boundaries and continues from them after a restore.
            # It is the /run's one activation: a restore after its reply invokes it again and gets the same reply.
            # Its activation is tracked by this worker, which holds the episode, so the call comes back here.
            owner = getattr(request.app.state, "nemo_gym_routing_id", None) if legacy_run is not None else None
            headers = {AGENT_ACTIVATION_HEADER: "1"} if legacy_run is not None else {}
            if owner is not None:
                headers[SESSION_OWNER_HEADER] = owner
            loop_started = monotonic()
            try:
                async with step("replay"):
                    response = await self.server_client.post(
                        server_name=self.config.name,
                        url_path=self.url_path_for_run("/v1/responses", body),
                        json=self._strip_resource_only_metadata(body.responses_create_params),
                        cookies=cookies,
                        headers=headers,
                    )
                    await raise_for_status(response)
                    model_response_json = await get_response_json(response)
            except ClientResponseError as error:
                failure = _policy_timeout_failure(error)
                if failure is None:
                    raise
                result = self._model_timeout_row(failure, elapsed_s=monotonic() - loop_started)
                try:
                    result.update(failure_observations(json.loads(getattr(error, "response_content", None))))
                except (TypeError, ValueError):
                    pass
                return JSONResponse(result, status_code=200)
            cookies = _cookie_values(response.cookies)
        elif stage in ("verify", "return"):
            model_response_json = continuation["response"]
            # The loop's events were observed by the request that ran it, so a replacement observes them again.
            restore_saved_failure_report(dict(continuation))

        trajectory = None
        expected_rollout_id = self.rollout_id_from_run(body)
        # The boundaries keep the response with its trajectory,
        # so a /run restored at verify or return still reports it.
        boundary_response_json = model_response_json
        model_response_json = dict(model_response_json)
        raw_trajectory = (
            model_response_json.pop(_INTERNAL_TRAJECTORY_KEY, None) if expected_rollout_id is not None else None
        )
        if isinstance(raw_trajectory, dict):
            trajectory = TrajectoryRecord.model_validate(raw_trajectory)
            extra = body.model_extra or {}
            task_id = next(
                (
                    str(extra[key])
                    for key in ("task_id", "problem_id", "instance_id", "_ng_task_index")
                    if extra.get(key) is not None
                ),
                "unknown",
            )
            rollout_id = expected_rollout_id or trajectory.rollout_id
            trajectory = trajectory.model_copy(
                update={
                    "task_id": task_id,
                    "rollout_id": rollout_id,
                    "turns": [
                        turn.model_copy(update={"task_id": task_id, "rollout_id": rollout_id})
                        for turn in trajectory.turns
                    ],
                }
            )

        if trajectory is not None:
            request.state.nemo_gym_agent_trajectory = trajectory
        verification_skipped: bool | None = None
        if stage == "return":
            # A /run restored at its return step returns the result it recorded, whether or not it verified.
            result = continuation["result"]
        elif self.config.skip_verification:
            verification_skipped = True
            result = body.model_dump() | {
                "response": model_response_json,
                "reward": float(self.config.skip_verification_reward),
                "verification_skipped": True,
            }
            # The same boundary a verified result gets.
            # A checkpoint that closed while the turn loop's reply was on its way back parks the /run here,
            # so the commit still holds the episode, and a restore returns this result without running the loop again.
            await boundary(
                {
                    "next": "return",
                    "response": boundary_response_json,
                    **with_saved_failure_report({}),
                    "result": result,
                    "cookies": _cookie_values(cookies),
                    "resources_verify_step_type": resources_verify_step_type,
                }
            )
        else:
            await boundary(
                {
                    "next": "verify",
                    "response": boundary_response_json,
                    **with_saved_failure_report({}),
                    "cookies": _cookie_values(cookies),
                    "resources_verify_step_type": resources_verify_step_type,
                }
            )
            verification_skipped = False
            if trajectory is not None:
                for invocation in trajectory.invocations:
                    invocation.verification_skipped = False
            verify_payload = body.model_dump() | {"response": model_response_json}
            async with step(resources_verify_step_type):
                verify_response = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/verify",
                    json=verify_payload,
                    cookies=cookies,
                    # A checkpoint does not wait for a replayable verification, so it may keep the boundary before it.
                    # The resources server then keeps the session until the close below, so a restore can verify again.
                    headers=(
                        {CHECKPOINT_CLOSE_FOLLOWS_HEADER: "1"}
                        if self._closes_after_verify(legacy_run, resources_verify_step_type)
                        else {}
                    ),
                )
                await raise_for_status(verify_response)
                result = await get_response_json(verify_response)
            # Record the result so a restore never runs a state-changing verification twice.
            await boundary(
                {
                    "next": "return",
                    "response": boundary_response_json,
                    **with_saved_failure_report({}),
                    "result": result,
                    "cookies": _cookie_values(cookies),
                    "resources_verify_step_type": resources_verify_step_type,
                }
            )
        if self._closes_after_verify(legacy_run, resources_verify_step_type) and not self.config.skip_verification:
            await self._close_legacy_resources_session(body, cookies, resources_session_id=resources_session_id)
        if trajectory is not None:
            for invocation in trajectory.invocations:
                invocation.verification_skipped = verification_skipped
            resolved = result.get("resolved")
            if isinstance(resolved, bool) and trajectory.turns:
                trajectory.turns[-1].resolved = resolved
            else:
                trajectory.gaps.append(ObservationGap(code="resolution_unavailable", invocation_id="root"))
            result["ng_trajectory"] = trajectory.model_dump(mode="json")
        return SimpleAgentVerifyResponse.model_validate(result)

    @staticmethod
    def _closes_after_verify(legacy_run: LegacyRun | None, resources_verify_step_type: StepType) -> bool:
        """Whether a legacy /run closes its resources session after a verification a checkpoint does not wait for."""
        return legacy_run is not None and resources_verify_step_type == "replay"

    async def _close_legacy_resources_session(
        self, body: SimpleAgentRunRequest, cookies: Any, *, resources_session_id: str | None = None
    ) -> None:
        """Close the resources session a legacy /run seeded, keeping the run's verdict if the close fails.

        The seed reply reports the resources session ID bound to the session cookie, and the close names that ID.
        A seed reply or restored boundary without one falls back to the /run's own session key. Session routing
        refuses that close with HTTP 409, so it cannot release the session.
        """
        episode_id = EpisodeId.from_capture_key(require_rollout(self.rollout_id_from_run(body)))
        try:
            close_response = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/close_session",
                json=ResourcesCloseSessionRequest(
                    resources_session_id=resources_session_id or f"{_LEGACY_SESSION_PREFIX}{episode_id.capture_key}",
                    episode_id=episode_id,
                ).model_dump(mode="json"),
                cookies=cookies,
            )
            await raise_for_status(close_response)
        except Exception:
            LOG.warning("could not close the resources session of %s", episode_id.capture_key, exc_info=True)

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Proxy aggregate_metrics to the resources server."""
        if self.config.skip_verification:
            return await super().aggregate_metrics(body)
        if self.config.resources_server is None:
            raise ValueError("resources_server is required to proxy aggregate metrics")

        response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/aggregate_metrics",
            json=body,
        )
        await raise_for_status(response)
        return AggregateMetrics.model_validate(await get_response_json(response))


@dataclass(frozen=True)
class _EpisodeStep:
    """A step of an episode whose steps a caller drives, one per activation (AGENT_EPISODE_STEP_LIMIT_HEADER)."""

    # The activation's index (AGENT_ACTIVATION_HEADER), which numbers the episode's steps from 1.
    index: int
    # The episode's step limit, which the caller owns.
    limit: int


@dataclass
class _StepRun:
    """The run of a caller-driven step without checkpointing (``SimpleAgent._run_step_once``)."""

    # The step's activation index.
    index: int
    # The step's run, which answers with its reply.
    task: "asyncio.Task[NeMoGymResponse]"
    # Where the run sets the reply's cookies, which every caller of the step gets.
    response: Response


def _positive_header(request: Request, name: str) -> int | None:
    """A header that holds a positive integer, or None when the request does not send it."""
    raw = request.headers.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise HTTPException(422, f"{name} must be a positive integer, got {raw!r}")
    return value


def _episode_step(request: Request) -> _EpisodeStep | None:
    """The step a caller that drives the session's steps sends, with the episode's step limit
    (AGENT_EPISODE_STEP_LIMIT_HEADER), or None from any other caller. The step is the activation's index, which such a
    caller sends with every step."""
    limit = _positive_header(request, AGENT_EPISODE_STEP_LIMIT_HEADER)
    if limit is None:
        return None
    index = _positive_header(request, AGENT_ACTIVATION_HEADER)
    if index is None:
        raise HTTPException(
            422, f"{AGENT_EPISODE_STEP_LIMIT_HEADER} needs the step's index in {AGENT_ACTIVATION_HEADER}"
        )
    return _EpisodeStep(index=index, limit=limit)


def _end_episode_invocation(
    observations: AgentObservationBundle, invocation_id: str, *, status: str, error_type: str
) -> AgentObservationBundle:
    """The session's observations with the episode's invocation, the last record with ``invocation_id``, ended with
    ``status`` and ``error_type``, for a caller-driven step that raised."""
    records = list(observations.records)
    for position in range(len(records) - 1, -1, -1):
        record = records[position]
        if isinstance(record, AgentInvocation) and record.invocation_id == invocation_id:
            records[position] = record.model_copy(update={"status": status, "error_type": error_type})
            break
    return observations.model_copy(update={"records": records})


def _extend_episode_invocation(records: list[Any], invocations: list[AgentInvocation]) -> list[AgentInvocation]:
    """Fold a caller-driven step's invocation into the episode's, the session's record with the same ID.

    The caller sends the whole conversation with each step, so the step's conversation already holds every earlier
    one: the record is replaced in place, with every step's model calls, rather than repeated with the history it
    already holds. The evidence then reads as the agent's own loop's. Returns the invocations still to append.
    """
    if not invocations:
        return invocations
    step = invocations[0]
    for position in range(len(records) - 1, -1, -1):
        record = records[position]
        if isinstance(record, AgentInvocation) and record.invocation_id == step.invocation_id:
            records[position] = step.model_copy(update={"model_calls": [*record.model_calls, *step.model_calls]})
            return invocations[1:]
    return invocations


def _cookies(response: Any) -> dict[str, str]:
    return _cookie_values(response.cookies)


_ROLLOUT_PREFIX_SUFFIX = re.compile(rf"/{re.escape(ROLLOUT_PATH_PREFIX)}/[^/]+$")


def _split_tool_output_images(tool_output: str) -> tuple[str, list[ToolOutputImage]]:
    """Move the images out of a JSON tool reply, so the tool output keeps only the rest of the reply."""
    if TOOL_OUTPUT_IMAGES_KEY not in tool_output:
        return tool_output, []
    try:
        payload = json.loads(tool_output)
    except json.JSONDecodeError:
        return tool_output, []
    if not isinstance(payload, dict) or TOOL_OUTPUT_IMAGES_KEY not in payload:
        return tool_output, []
    rest, images = split_tool_output_images(payload)
    # The JSON format FastAPI sends, so the text matches a reply without images and the MCP tool result.
    return json.dumps(rest, ensure_ascii=False, separators=(",", ":")), images


def _tool_image_message(image: ToolOutputImage) -> NeMoGymEasyInputMessage:
    """Show one tool image to the model as a user message, after its label."""
    content = [{"type": "input_text", "text": image.label}] if image.label else []
    content.append({"type": "input_image", "image_url": image.image_url, "detail": "auto"})
    return NeMoGymEasyInputMessage(type="message", role="user", content=content)


def _offered_function_names(body: NeMoGymResponseCreateParamsNonStreaming) -> set[str]:
    return {tool["name"] for tool in body.tools if tool["type"] == "function"}


def _tools_base_url(tool_access: DirectHTTPToolAccess, resources_prefix: str) -> str:
    """The grant's base URL, under ``resources_prefix`` in place of the rollout prefix the grant carries, if any."""
    base_url = str(tool_access.base_url).rstrip("/")
    if not resources_prefix:
        return base_url
    return f"{_ROLLOUT_PREFIX_SUFFIX.sub('', base_url)}{resources_prefix}"


if __name__ == "__main__":
    SimpleAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = SimpleAgent.run_webserver()  # noqa: F401
