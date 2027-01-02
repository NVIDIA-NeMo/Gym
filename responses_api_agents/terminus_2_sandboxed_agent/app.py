# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
import sys
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from time import perf_counter, time
from traceback import format_exc
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from aiohttp import ClientError, ClientResponseError
from fastapi import HTTPException, Request
from harbor.agents.terminus_2 import Terminus2
from harbor.agents.terminus_2.terminus_2 import Command
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.llms.base import BaseLLM, ContextLengthExceededError, LLMResponse
from harbor.models.agent.context import AgentContext
from harbor.models.metric.usage_info import UsageInfo
from harbor.models.trial.paths import EnvironmentPaths
from harbor.utils.logger import logger as harbor_logger
from openai.types.responses.response_error import ResponseError
from pydantic import ConfigDict, Field

from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    AgentCloseSessionResponse,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    SimpleResponsesAPIAgent,
)
from nemo_gym.client import SESSION_ID_KEY, NeMoGymAsyncOpenAI, get_response_json, get_server_url, raise_for_status
from nemo_gym.config import ModelServerRef, ResourcesServerRef, get_global_config_dict
from nemo_gym.core import (
    AGENT_TIMEOUT,
    MODEL_TRANSPORT_ERROR,
    PROVIDER_UNAVAILABLE,
    FailureBoundary,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputItem,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseReasoningItem,
    NeMoGymResponseUsage,
    NeMoGymSummary,
    NgFailureEvent,
    SandboxFailureDetails,
    agent_route_failure,
    failure_report_for,
)
from nemo_gym.core.failure_kinds import CANCELLED
from nemo_gym.data.tasks.harbor import AGENT_TIMEOUT_METADATA_KEY
from nemo_gym.sandbox import AsyncSandbox, DirectSandboxConnection, create_provider, resolve_provider_config
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyRequest, BaseVerifyResponse
from nemo_gym.trajectory import (
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    TrajectoryRecord,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint, is_nemo_gym_fastapi_worker
from nemo_gym.utils.exception_inspection import error_to_http_status, provider_error_reason, sandbox_failure_prefix
from responses_api_agents.terminus_2_sandboxed_agent.observability import TerminusObservations
from responses_api_agents.terminus_2_sandboxed_agent.terminal import (
    ShellExitedError,
    TerminusJSONParser,
    TerminusTmuxSession,
    TerminusXMLParser,
)
from responses_api_agents.terminus_2_sandboxed_agent.terminal_mounts import private_terminal_bootstrap


LOGGER = logging.getLogger(__name__)

# Episode sessions under an environment server are not deprecated; only the flat /run path, which a configured
# resources_server selects, is.
DEPRECATION_WARNING = (
    "DEPRECATED: terminus_2_sandboxed_agent is configured for its legacy /run path (resources_server is set), "
    "which will be removed after the environment-server migration. For Harbor task folders, run it on episode "
    "sessions under the harbor environment server (gym eval run <tasks> --agent terminus_2_sandboxed_agent; for "
    "TB 2.1, gym eval run terminal_bench_2_1 --agent terminus_2_sandboxed_agent); for other benchmarks, use a "
    "session-capable harness such as pi_agent, codex_agent or opencode_agent. "
    "See responses_api_agents/terminus_2_sandboxed_agent/README.md."
)


@cache
def _warn_deprecated_once() -> None:
    # Workers of a multi-worker server rebuild it after the main process has already logged this.
    if not is_nemo_gym_fastapi_worker():
        LOGGER.warning(DEPRECATION_WARNING)


class Terminus2AgentConfig(BaseResponsesAPIAgentConfig):
    # Only the legacy `/run` route seeds and verifies through a resources server. Episode sessions get their
    # sandbox from the environment server that drives them and need none.
    resources_server: ResourcesServerRef | None = None
    model_server: ModelServerRef
    max_turns: int | None
    parser_name: str = "json"
    enable_summarize: bool
    proactive_summarization_threshold: int
    tmux_pane_width: int
    tmux_pane_height: int
    dump_trajectory: bool = False
    debug: bool = False
    model_context_limit: int
    model_output_limit: int | None
    interleaved_thinking: bool
    terminal_hidden_mounts: list[str] = Field(default_factory=list)

    llm_request_timeout: int

    sandbox_provider: str
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    sandbox_timeout: float
    remote_tmux_binary_path: Optional[str]


# Model HTTP statuses that mean the endpoint is down, unauthorized or saturated, not that the model
# produced a bad answer. Anything else (for example a 400 for a malformed prompt) stays a harness error.
_MODEL_INFRASTRUCTURE_STATUSES = frozenset({401, 403, 408, 425, 429})
# Gateway statuses: a proxy or load balancer answering for a backend that is gone. A bare 500 is not one of
# them: the openai_model adapter answers 500 for an upstream 4xx such as a malformed prompt, which stays a
# visible harness failure.
_MODEL_GATEWAY_STATUSES = frozenset({502, 503, 504})

# Bounds on the model client. A Gym-internal client retries refused connections forever and extends its HTTP
# budget on every 429/5xx, so a model outage ran until the task deadline and was verified as the agent's own
# "timeout". With these bounds (0.5 s between tries) an outage surfaces as ModelUnreachableError within about
# ten seconds and the episode is recorded as a masked failure.
MODEL_CONNECTION_RETRIES = 20
MODEL_HTTP_ATTEMPTS = 20


class ModelUnreachableError(RuntimeError):
    """The model endpoint never answered: refused connections, request timeouts or a gateway/auth failure after retries."""


def _is_model_infrastructure_error(exc: BaseException) -> bool:
    if isinstance(exc, ClientResponseError):
        return exc.status in _MODEL_GATEWAY_STATUSES or exc.status in _MODEL_INFRASTRUCTURE_STATUSES
    return isinstance(exc, ClientError)


def _is_context_overflow_error(exc: BaseException) -> bool:
    """Whether the model server refused the prompt as too long for the context window.

    With ``propagate_context_overflow_errors`` the model server answers an overflow with OpenAI's error envelope and
    the code ``context_length_exceeded`` instead of an empty response.
    """
    if not isinstance(exc, ClientResponseError):
        return False
    body = getattr(exc, "response_content", None) or b""
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return False
    return isinstance(error, dict) and error.get("code") == "context_length_exceeded"


@dataclass
class Terminus2SessionState(AgentSessionState):
    """A sandbox borrowed from the environment server for one episode.

    One activation per session: the first Responses POST starts ``task``; an identical retry (the
    client resending a lost reply) joins it, a different body is refused, and close cancels it before
    the sandbox is released. ``metrics`` are the run's harness metrics, whose observations travel with
    the close response.
    """

    sandbox: AsyncSandbox
    activation_request: NeMoGymResponseCreateParamsNonStreaming | None = None
    task: asyncio.Task | None = None
    metrics: Dict[str, Any] | None = None


class Terminus2AgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class Terminus2AgentVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class Terminus2AgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    ng_agent_observations: Optional[AgentObservationBundle] = Field(
        default=None, exclude_if=lambda value: value is None
    )

    ng_trajectory: Optional[TrajectoryRecord] = Field(default=None, exclude_if=lambda value: value is None)

    terminus2_completed: bool
    command_exec_times: List[float]
    model_call_times: List[float]
    average_command_exec_time: float
    average_model_call_time: float
    total_command_exec_time: float
    total_model_call_time: float
    command_exec_time_pct: float
    model_call_time_pct: float
    terminus2_time_taken: float
    model_calls_gt_10min: int
    usages: List[Optional[NeMoGymResponseUsage]]
    num_proactive_compactions: int
    num_compactions: int
    error: Optional[str]


class NeMoGymSandboxEnvironment:
    """The Harbor environment surface used by Terminus 2, backed by AsyncSandbox."""

    def __init__(self, sandbox: AsyncSandbox, logs_dir: Path, session_id: str):
        self._sandbox = sandbox
        self.default_user = None
        self.trial_paths = SimpleNamespace(agent_dir=logs_dir)
        self.session_id = session_id

    async def exec(
        self,
        command: str,
        timeout_sec: float | None = None,
        user: str | int | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        **_: Any,
    ) -> Any:
        result = await self._exec(command, timeout_s=timeout_sec, cwd=cwd, user=user, env=env)

        return SimpleNamespace(
            stdout=result.stdout or "",
            stderr=result.stderr or "",
            return_code=result.return_code,
        )

    async def is_dir(self, path: str, user: str | int | None = None) -> bool:
        result = await self._exec(f"test -d {json.dumps(path)}", user=user)
        return result.return_code == 0

    async def _exec(self, command: str, **kwargs: Any) -> Any:
        # A command that fails inside the sandbox returns a result with its exit code, whatever the code: that is
        # the task's state, not a provider fact. Only a raised provider failure or a structured provider error
        # (OpenSandbox: exit 125 with `error_type="sandbox"`) is reported as a sandbox failure. A command
        # timeout keeps Harbor's own semantics and flows through; cancellation is never caught here.
        try:
            result = await self._sandbox.exec(command, **kwargs)
        except NgFailureEvent:
            # A provider event keeps its id, kind, status and details.
            raise
        except Exception as exc:
            http_status = error_to_http_status(exc)
            raise NgFailureEvent(
                boundary=FailureBoundary.SANDBOX,
                failure_kind=PROVIDER_UNAVAILABLE,
                failure_reason=self._failure_prefix(reason=provider_error_reason(exc), http_status=http_status)
                + f"Sandbox command could not run: {type(exc).__name__}",
                http_status=http_status,
                details=self._failure_details(),
                operation="sandbox.exec",
                stage="agent",
            ) from exc
        error_type = getattr(result, "error_type", None)
        if error_type not in (None, "timeout"):
            raise NgFailureEvent(
                boundary=FailureBoundary.SANDBOX,
                failure_kind=PROVIDER_UNAVAILABLE,
                failure_reason=self._failure_prefix(reason=str(error_type))
                + "Sandbox command did not run to completion",
                details=self._failure_details(provider_status_reason=str(error_type)),
                operation="sandbox.exec",
                stage="agent",
            )
        return result

    def _provider_facts(self) -> tuple[str | None, str | None]:
        handle = getattr(self._sandbox, "_handle", None)
        provider = getattr(handle, "provider_name", None)
        sandbox_id = getattr(handle, "sandbox_id", None)
        return (provider if isinstance(provider, str) else None, sandbox_id if isinstance(sandbox_id, str) else None)

    def _failure_prefix(self, **facts: Any) -> str:
        provider, sandbox_id = self._provider_facts()
        return sandbox_failure_prefix(phase="agent", provider=provider, sandbox_id=sandbox_id, **facts)

    def _failure_details(self, **facts: Any) -> SandboxFailureDetails:
        provider, sandbox_id = self._provider_facts()
        return SandboxFailureDetails(provider=provider, sandbox_id=sandbox_id, **facts)


def _instruction(input_value: Any) -> str:
    if isinstance(input_value, str):
        return input_value
    messages: list[str] = []
    for item in input_value or []:
        value = item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        if not isinstance(value, dict):
            messages.append(str(value))
            continue
        content = value.get("content", "")
        if isinstance(content, str):
            messages.append(content)
        elif isinstance(content, list):
            messages.extend(
                str(part.get("text", "")) for part in content if isinstance(part, dict) and part.get("text")
            )
    return "\n\n".join(messages)


class NeMoGymLLM(BaseLLM):
    """Responses-only Harbor LLM adapter backed by NeMo Gym's aiohttp client."""

    def __init__(
        self,
        client: NeMoGymAsyncOpenAI,
        model_name: str,
        model_context_limit: int,
        model_output_limit: int | None,
        llm_request_timeout: int,
        observations: TerminusObservations | None = None,
        responses_create_params: NeMoGymResponseCreateParamsNonStreaming | None = None,
    ):
        super().__init__()
        self._client = client
        self.observations = observations
        self._model_name = model_name
        # Task-set request fields (temperature, top_p, ...) go on every model call; the agent owns model and input.
        self._request_params = (
            responses_create_params.model_dump(
                mode="json", exclude_unset=True, exclude_none=True, exclude={"input", "model"}
            )
            if responses_create_params is not None
            else {}
        )
        self._model_context_limit = model_context_limit
        self._model_output_limit = model_output_limit
        self._llm_request_timeout = llm_request_timeout
        self.trajectory: list[NeMoGymResponseOutputItem] = []
        self.usages: list[NeMoGymResponseUsage | None] = []
        self._times_spent = []
        self._last_input_items = []
        self._model_calls_gt_10min = 0
        self._num_compactions = 0

        self._is_compacting = False
        self._just_compacted = False

    @staticmethod
    def _input_items(message_history: list[dict[str, Any]], prompt: str) -> list[NeMoGymEasyInputMessage]:
        messages = [*message_history, {"role": "user", "content": prompt}]

        res = []
        for message in messages:
            if message.get("role") in ("user", "system"):
                res.append(
                    NeMoGymEasyInputMessage(role=message.get("role", "user"), content=message.get("content", ""))
                )
            elif message.get("role") == "assistant":
                # Replayed items need well-formed ids: OpenAI-compatible backends reject an empty string.
                if message.get("reasoning_content"):
                    res.append(
                        NeMoGymResponseReasoningItem(
                            id=f"rs_{uuid4().hex}",
                            summary=[NeMoGymSummary(text=message.get("reasoning_content"), type="summary_text")],
                            type="reasoning",
                        )
                    )
                res.append(
                    NeMoGymResponseOutputMessage(
                        id=f"msg_{uuid4().hex}",
                        content=[NeMoGymResponseOutputText(annotations=[], text=message.get("content", ""))],
                    )
                )
            else:
                raise NotImplementedError(f"Found an unknown role in messages: {messages}")

        return res

    @staticmethod
    def _response_text(response: NeMoGymResponse) -> tuple[str, str | None]:
        content: list[str] = []
        reasoning: list[str] = []
        for item in response.output:
            if isinstance(item, NeMoGymResponseOutputMessage):
                content.extend(part.text for part in item.content if isinstance(part, NeMoGymResponseOutputText))
            elif isinstance(item, NeMoGymResponseReasoningItem):
                reasoning.extend(summary.text for summary in item.summary)
        return "".join(content), "\n".join(reasoning) or None

    async def call(self, prompt: str, **kwargs: Any) -> LLMResponse:
        message_history = kwargs.pop("message_history", [])
        kwargs.pop("previous_response_id", None)
        kwargs.pop("logging_path", None)
        if kwargs:
            raise NotImplementedError(f"NeMoGymLLM does not support call options: {sorted(kwargs)}")

        input_items = self._input_items(message_history, prompt)
        request_input = [item.model_dump(mode="json", exclude_none=True) for item in input_items]
        observed_input = deepcopy(request_input) if self.observations is not None else None
        response = None
        start_time = perf_counter()
        max_attempts = 10  # Harbor does 3 by default and Litellm does 3 by default. Hardcode 10 attempts for now.
        for _ in range(max_attempts):
            try:
                async with asyncio.timeout(delay=self._llm_request_timeout):
                    response = NeMoGymResponse.model_validate(
                        await self._client.create_response(
                            **self._request_params,
                            model=self._model_name,
                            input=request_input,
                        )
                    )
                    break
            except TimeoutError:
                self._model_calls_gt_10min += 1
                if self.observations is not None:
                    self.observations.gap("model_attempt_without_response", "TimeoutError")
            except BaseException as exc:
                if self.observations is not None:
                    self.observations.gap("model_attempt_without_response", type(exc).__name__)
                if _is_model_infrastructure_error(exc):
                    # The client has retried up to its bounds; this is the endpoint failing, not the model answering.
                    raise ModelUnreachableError(f"{type(exc).__name__}: {exc}") from exc
                if _is_context_overflow_error(exc):
                    # Harbor compacts the chat only on its own ContextLengthExceededError, as for an empty response.
                    self._num_compactions += 1
                    raise ContextLengthExceededError from exc
                raise

        self._times_spent.append(perf_counter() - start_time)
        if not response:
            raise ModelUnreachableError(
                f"Failed to query model endpoint due to timeouts after {max_attempts} attempts!"
            )

        observed = (
            self.observations.record_response(observed_input, response, time())
            if self.observations is not None
            else None
        )

        if self._is_compacting:
            self.trajectory.extend([input_items[-1], *response.output])
            self._just_compacted = True
        elif self._just_compacted:
            self.trajectory.extend([*input_items, *response.output])
            self._just_compacted = False
        else:
            self.trajectory.extend([input_items[-1], *response.output])

        self.usages.append(response.usage)
        self._last_input_items = input_items.copy()

        usage = response.usage
        usage_info = None
        if usage is not None:
            usage_info = UsageInfo(
                prompt_tokens=usage.input_tokens,
                completion_tokens=usage.output_tokens,
                cache_tokens=usage.input_tokens_details.cached_tokens or 0,
                cost_usd=0.0,
            )
        content, reasoning_content = self._response_text(response)

        # @bxyu-nvidia: Gym will return an empty model response when context length is exceeded
        if not (content or reasoning_content) or response.incomplete_details:
            self._num_compactions += 1
            if self.observations is not None:
                self.observations.gap("model_response_rejected", response.id)
            raise ContextLengthExceededError

        result = LLMResponse(
            content=content,
            reasoning_content=reasoning_content,
            model_name=response.model,
            usage=usage_info,
            response_id=response.id,
        )
        if observed is not None:
            observed.harbor_response = result
        return result

    def get_model_context_limit(self) -> int:
        return self._model_context_limit

    def get_model_output_limit(self) -> int | None:
        return self._model_output_limit


class NeMoGymTerminus2(Terminus2):
    """Terminus 2 with NeMo Gym model calls and optional Harbor file trajectories."""

    def __init__(
        self,
        *args: Any,
        llm: NeMoGymLLM,
        dump_trajectory: bool,
        terminal_hidden_mounts: list[str] | None = None,
        **kwargs: Any,
    ):
        self._nemo_gym_llm = llm
        self._dump_trajectory_enabled = dump_trajectory
        self._terminal_mount_bootstrap = (
            private_terminal_bootstrap(terminal_hidden_mounts) if terminal_hidden_mounts else None
        )
        self._times_spent = []
        self._num_proactive_compactions = 0
        self._completed_command_batches = 0
        self._is_check_proactive_summarization = False
        # Harbor's loop returns on the second consecutive `task_complete` and on step exhaustion alike;
        # these record which one happened so the outcome is not inferred from the step count.
        self._last_turn_claimed_completion = False
        self._completed_by_agent = False
        super().__init__(*args, **kwargs)

    def _init_llm(self, *args: Any, **kwargs: Any) -> BaseLLM:
        return self._nemo_gym_llm

    def _get_parser(self) -> TerminusJSONParser | TerminusXMLParser:
        if self._parser_name == "json":
            return TerminusJSONParser()
        if self._parser_name == "xml":
            return TerminusXMLParser()
        raise ValueError(f"Unknown parser_name: {self._parser_name}. Use 'json' or 'xml'.")

    async def setup(self, environment: NeMoGymSandboxEnvironment) -> None:
        if self._terminal_mount_bootstrap is not None:
            # Starting tmux here makes the session below inherit the private mounts. Direct
            # sandbox execution (including grading) keeps its original view.
            result = await environment.exec(self._terminal_mount_bootstrap, user="root", timeout_sec=25)
            if result.return_code != 0:
                raise RuntimeError(f"Private terminal mount bootstrap failed: {result.stdout}\n{result.stderr}")
        self._session = TerminusTmuxSession(
            session_name=self.name(),
            environment=environment,
            logging_path=EnvironmentPaths.agent_dir / "terminus_2.pane",
            local_asciinema_recording_path=(
                environment.trial_paths.agent_dir / "recording.cast" if self._record_terminal_session else None
            ),
            remote_asciinema_recording_path=(
                EnvironmentPaths.agent_dir / "recording.cast" if self._record_terminal_session else None
            ),
            pane_width=self._tmux_pane_width,
            pane_height=self._tmux_pane_height,
            extra_env=self._extra_env,
            user=environment.default_user,
        )
        setup_succeeded = False
        try:
            await self._session.start()
            setup_succeeded = True
        finally:
            if self._terminal_mount_bootstrap is not None:
                try:
                    result = await environment.exec("tmux kill-session -t gym-internal-mount-bootstrap", user="root")
                    if result.return_code != 0:
                        raise RuntimeError(f"Private terminal mount bootstrap cleanup failed: {result.stderr}")
                except Exception:
                    if setup_succeeded:
                        raise
                    self.logger.warning("Private terminal bootstrap cleanup failed after setup failure", exc_info=True)

    def _dump_trajectory_with_continuation_index(self, continuation_index: int) -> None:
        if self._dump_trajectory_enabled:
            super()._dump_trajectory_with_continuation_index(continuation_index)

    async def _handle_llm_interaction(self, *args, **kwargs):
        self._last_turn_claimed_completion = False
        observations = self._nemo_gym_llm.observations
        if observations is not None:
            observations.begin_decision()
        try:
            result = await super()._handle_llm_interaction(*args, **kwargs)
        finally:
            # Record before terminal commands execute, including when parsing raises.
            if observations is not None:
                observations.finish_decision(self._completed_command_batches)
        # Harbor returns (commands, is_task_complete, feedback, analysis, plan, llm_response).
        self._last_turn_claimed_completion = bool(result[1])
        return result

    async def _query_llm(self, *args, **kwargs):
        response = await super()._query_llm(*args, **kwargs)
        if self._nemo_gym_llm.observations is not None:
            self._nemo_gym_llm.observations.decision_response = response
        return response

    async def _execute_commands(self, commands: list[Command], session: TmuxSession) -> tuple[bool, str]:
        start_time = perf_counter()
        try:
            res = await super()._execute_commands(commands, session)
        except ShellExitedError:
            # If the shell exits, do not retry the current command or execute
            # the remaining commands in the batch. Return partial output and a
            # shell-reset notice so the model can recover before confirming completion.
            self._pending_completion = False
            res = False, self._limit_output_length(await session.recover_shell())
        if commands:
            self._completed_command_batches += 1
        self._times_spent.append(perf_counter() - start_time)
        # Harbor confirms completion when this turn claims it and the previous one already did (its
        # `_pending_completion`); a shell reset above cleared that pending claim, as Harbor would.
        if self._last_turn_claimed_completion and self._pending_completion:
            self._completed_by_agent = True

        return res

    def _count_total_tokens(self, *args, **kwargs):
        if self._is_check_proactive_summarization and self._nemo_gym_llm.usages:
            usage = self._nemo_gym_llm.usages[-1]
            if usage is not None:
                return usage.total_tokens
        return super()._count_total_tokens(*args, **kwargs)

    async def _check_proactive_summarization(self, *args, **kwargs):
        self._is_check_proactive_summarization = True
        try:
            res = await super()._check_proactive_summarization(*args, **kwargs)
        finally:
            self._is_check_proactive_summarization = False
        if res:
            self._num_proactive_compactions += 1
        return res

    async def _summarize(self, *args, **kwargs):
        self._nemo_gym_llm._is_compacting = True
        observations = self._nemo_gym_llm.observations
        if observations is not None:
            observations.gap("compaction_outside_main_turns")
            observations.compaction = ContextCompactionObservation(
                invocation_id=observations.invocation_id, observed_at=time(), trigger="harbor_summarize"
            )
        try:
            res = await super()._summarize(*args, **kwargs)
            if observations is not None:
                observations.compaction.outcome = "completed"
            return res
        except asyncio.CancelledError:
            if observations is not None:
                observations.compaction.outcome = "aborted"
            raise
        except BaseException:
            if observations is not None:
                observations.compaction.outcome = "failed"
            raise
        finally:
            self._nemo_gym_llm._is_compacting = False
            if observations is not None:
                observations.compactions.append(observations.compaction)
                observations.compaction = None


class Terminus2Agent(SimpleResponsesAPIAgent):
    config: Terminus2AgentConfig

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        if self.config.resources_server is not None:
            _warn_deprecated_once()
        self._session_sandboxes: dict[str, AsyncSandbox] = {}
        # Episode sessions are process-local. A deployment without a resources server exists only to serve
        # sessions, so a hand-written config with several workers fails at `gym env start` rather than on
        # every seed; a benchmark composition keeps the legacy /run route, where workers are independent.
        if self.config.resources_server is None and self.config.num_workers not in (None, 1):
            raise ValueError("Process-local Terminus 2 episode sessions require num_workers=1")

        if not self.config.debug:
            harbor_logger.setLevel(logging.WARNING)

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> Terminus2SessionState:
        """Borrow the resources server's sandbox for this episode."""
        required = sorted(access.name for access in self.effective_tool_accesses(body) if access.required)
        if required:
            raise AgentSeedRejectedError(
                "Terminus 2 sessions drive only their terminal and cannot use required tool grants: "
                + ", ".join(required)
            )
        if body.sandbox_access is None:
            raise HTTPException(422, "Terminus 2 needs sandbox_access from the resources server")
        connection = body.sandbox_access.connection
        if not isinstance(connection, DirectSandboxConnection):
            raise HTTPException(422, "Terminus 2 supports only direct sandbox connections")
        provider = create_provider(resolve_provider_config(connection.provider_config_ref, get_global_config_dict()))
        try:
            sandbox = await AsyncSandbox.connect(connection.descriptor, provider=provider)
        except BaseException:
            await provider.aclose()
            raise
        return Terminus2SessionState(request=body, sandbox=sandbox)

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        if not isinstance(state, Terminus2SessionState):
            raise TypeError("Expected a Terminus 2 session state")
        if state.task is not None and not state.task.done():
            # The environment server is giving up on the turn: stop the run before the sandbox is let go.
            state.task.cancel()
            await asyncio.gather(state.task, return_exceptions=True)
        await state.sandbox.disconnect()
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=(state.metrics or {}).get("ng_agent_observations"),
            trajectory=(state.metrics or {}).get("ng_trajectory"),
        )

    async def _connect_sandbox(self, sandbox_id: str) -> AsyncSandbox:
        provider = create_provider(resolve_provider_config(self.config.sandbox_provider, get_global_config_dict()))
        sandbox = await AsyncSandbox.connect({"sandbox_id": sandbox_id}, provider=provider)
        return sandbox

    def _agent_timeout_sec(self, body: NeMoGymResponseCreateParamsNonStreaming) -> float:
        """The run budget: the configured ceiling, bounded by the task's own ``[agent].timeout_sec``."""
        budget = float(self.config.sandbox_timeout)
        raw = (body.metadata or {}).get(AGENT_TIMEOUT_METADATA_KEY)
        task_timeout: float | None = None
        if raw is not None:
            try:
                task_timeout = float(raw)
            except (TypeError, ValueError):
                LOGGER.warning(f"Ignoring non-numeric {AGENT_TIMEOUT_METADATA_KEY}={raw!r} in the request metadata")
        if task_timeout is not None and task_timeout > 0:
            budget = min(budget, task_timeout)
        LOGGER.debug(
            f"Terminus 2 agent timeout: {budget}s (config sandbox_timeout={self.config.sandbox_timeout}, "
            f"task {AGENT_TIMEOUT_METADATA_KEY}={raw!r})"
        )
        return budget

    async def _execute(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming,
        sandbox: AsyncSandbox,
        task_id: str | None = None,
        report_failure: bool = False,
    ) -> Tuple[NeMoGymResponse, Dict[str, Any]]:
        """Run one episode; ``task_id`` is the collector's identity for a session run, whose turn body has none.

        ``report_failure`` makes an infrastructure failure a failed response for the caller's outcome policy to select
        from, instead of a raised route failure (an agent session sets it; the legacy ``/run`` path has no policy).
        """
        start_time = perf_counter()
        timeout_s = self._agent_timeout_sec(body)
        instruction = _instruction(body.input)
        run_body = await request.json()
        rollout_id = self.rollout_id_from_run(run_body)
        model_base_url = (
            self.base_url_for_run(base_url=get_server_url(self.config.model_server.name), body=run_body) + "/v1"
        )
        if rollout_id is None:
            # Environment servers address the agent through `/ng-rollout/<id>/v1/responses`; carry that id
            # onto the model calls so capture correlates them with the episode.
            path_params = getattr(request, "path_params", None) or {}
            if path_params.get("rollout_id") is not None:
                rollout_id = path_params["rollout_id"]
                model_base_url = self.resolve_model_base_url(self.config.model_server.name, rollout_id)
        invocation_id = f"terminus2_{uuid4().hex}" if rollout_id is not None else None
        observations = None
        if invocation_id is not None:
            if task_id is None:
                # The legacy /run body is the dataset row itself: read the identity the collector reads.
                task_id = next(
                    (
                        str(run_body[key])
                        for key in ("task_id", "problem_id", "instance_id")
                        if run_body.get(key) is not None
                    ),
                    str(run_body.get("_ng_task_index", rollout_id)),
                )
            observations = TerminusObservations(invocation_id, task_id, rollout_id, self.config.model_server)

        llm = NeMoGymLLM(
            client=NeMoGymAsyncOpenAI(
                base_url=model_base_url,
                api_key="dummy",
                # Not `internal`: that client retries forever. The bounds surface an outage to this handler.
                internal=False,
                max_connection_retries=MODEL_CONNECTION_RETRIES,
                max_http_attempts=MODEL_HTTP_ATTEMPTS,
                default_headers={"x-session-id": invocation_id} if invocation_id is not None else {},
            ),
            model_name=self.config.model_server.name,
            model_context_limit=self.config.model_context_limit,
            model_output_limit=self.config.model_output_limit,
            llm_request_timeout=self.config.llm_request_timeout,
            observations=observations,
            responses_create_params=body,
        )

        with tempfile.TemporaryDirectory(prefix="nemo-gym-terminus-2-") as log_dir:
            environment = NeMoGymSandboxEnvironment(sandbox, Path(log_dir), request.session[SESSION_ID_KEY])
            context = AgentContext()
            agent = NeMoGymTerminus2(
                logs_dir=Path(log_dir),
                model_name=self.config.model_server.name,
                max_turns=self.config.max_turns,
                parser_name=self.config.parser_name,
                enable_summarize=self.config.enable_summarize,
                proactive_summarization_threshold=self.config.proactive_summarization_threshold,
                tmux_pane_width=self.config.tmux_pane_width,
                tmux_pane_height=self.config.tmux_pane_height,
                record_terminal_session=False,
                llm=llm,
                dump_trajectory=self.config.dump_trajectory,
                interleaved_thinking=self.config.interleaved_thinking,
                terminal_hidden_mounts=self.config.terminal_hidden_mounts,
            )

            await environment.exec("mkdir -p /logs/agent", user="root")
            if self.config.remote_tmux_binary_path:
                # We add the /usr/local/bin path at the end to not supersede and pre-existing orderings.
                tmux_install_result = await sandbox.exec(
                    f"""mkdir -p /usr/local/bin \
&& cp {self.config.remote_tmux_binary_path} /usr/local/bin/tmux \
&& chmod +x /usr/local/bin/tmux \
&& export PATH=$PATH:/usr/local/bin \
&& tmux -V""",
                )
                assert tmux_install_result.return_code == 0, tmux_install_result
            else:
                print(
                    "Downloading and installing tmux in the sandbox. Please consider mounting or uploading the appropriate tmux binary instead!",
                    file=sys.stderr,
                )
            await agent.setup(environment)

            # Outcomes: "completed" and "step_limit" are the agent's own result, "timeout" too (the
            # budget is the task's); all three are verified. An "infrastructure_error" is not the
            # agent's doing: the route fails with the typed event and its owning boundary applies its policy.
            infrastructure_failure: NgFailureEvent | None = None
            try:
                async with asyncio.timeout(timeout_s):
                    await agent.run(instruction, environment, context)
                terminus2_completed = True
                error = None
                invocation_status = "completed"
                error_type = None
                n_episodes = (getattr(context, "metadata", None) or {}).get("n_episodes")
                hit_step_limit = (
                    self.config.max_turns is not None
                    and n_episodes is not None
                    and n_episodes >= self.config.max_turns
                )
                # A confirmed completion on the last allowed turn is a completion, not step exhaustion.
                completed_by_agent = bool(getattr(agent, "_completed_by_agent", False))
                outcome = "step_limit" if hit_step_limit and not completed_by_agent else "completed"
            except TimeoutError:
                terminus2_completed = False
                error = format_exc()
                invocation_status = "incomplete"
                error_type = "TimeoutError"
                outcome = "timeout"
            except (ModelUnreachableError, NgFailureEvent) as exc:
                terminus2_completed = False
                error = format_exc()
                invocation_status = "failed"
                error_type = type(exc).__name__
                outcome = "infrastructure_error"
                if isinstance(exc, NgFailureEvent):
                    infrastructure_failure = exc
                else:
                    infrastructure_failure = NgFailureEvent(
                        boundary=FailureBoundary.MODEL,
                        failure_kind=MODEL_TRANSPORT_ERROR,
                        failure_reason=f"Model endpoint unreachable: {exc}"[:2000],
                        http_status=error_to_http_status(exc.__cause__) if exc.__cause__ is not None else None,
                        operation="model.request",
                        stage="agent",
                    )
                    infrastructure_failure.__cause__ = exc
            except asyncio.CancelledError as exc:
                terminus2_completed = False
                error = format_exc()
                invocation_status = "incomplete"
                error_type = "CancelledError"
                outcome = "infrastructure_error"
                infrastructure_failure = NgFailureEvent(
                    boundary=FailureBoundary.AGENT,
                    failure_kind=CANCELLED,
                    failure_reason="Agent run was cancelled",
                    operation="agent.run",
                    stage="agent",
                )
                infrastructure_failure.__cause__ = exc
            except BaseException as exc:
                terminus2_completed = False
                error = format_exc()
                invocation_status = "failed"
                error_type = type(exc).__name__
                outcome = "failed"
                print(f"Hit exception while running Terminus2: {format_exc()}", file=sys.stderr)

        usage = NeMoGymResponseUsage(
            input_tokens=context.n_input_tokens or 0,
            input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=context.n_cache_tokens),
            output_tokens=context.n_output_tokens or 0,
            output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=0),
            total_tokens=(context.n_input_tokens or 0) + (context.n_output_tokens or 0),
        )
        response = NeMoGymResponse(
            id=f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=self.config.model_server.name,
            object="response",
            output=llm.trajectory,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            usage=usage,
            # The episode path returns only the response, so the outcome rides in its metadata: a
            # harness exception must not look like a model failure in the row.
            metadata={
                "terminus2_outcome": outcome,
                "terminus2_completed": str(terminus2_completed).lower(),
                **({"terminus2_error_type": error_type} if error_type else {}),
                **({"terminus2_error": error[-500:]} if error else {}),
                # The agent's own deadline ended the run: named where the other harnesses name it (``report_outcome``)
                # so a reader of the results, such as recovery's deadline check, finds it, with the budget the run was
                # held to, as they echo it (recovery reads the deadline's faults against it).
                **(
                    {
                        AGENT_OUTCOME_METADATA_KEY: AgentOutcome(failure_kind=AGENT_TIMEOUT).model_dump_json(
                            exclude_none=True
                        ),
                        AGENT_TIMEOUT_METADATA_KEY: str(timeout_s),
                    }
                    if outcome == "timeout"
                    else {}
                ),
            },
            **({"status": "incomplete"} if outcome == "timeout" else {}),
        )

        total_time = perf_counter() - start_time
        total_command_exec_time = sum(agent._times_spent)
        total_model_call_time = sum(llm._times_spent)
        metrics = {
            "terminus2_completed": terminus2_completed,
            "command_exec_times": agent._times_spent,
            "model_call_times": llm._times_spent,
            "average_command_exec_time": total_command_exec_time / max(len(agent._times_spent), 1),
            "average_model_call_time": total_model_call_time / max(len(llm._times_spent), 1),
            "total_command_exec_time": total_command_exec_time,
            "total_model_call_time": total_model_call_time,
            "command_exec_time_pct": 100 * total_command_exec_time / total_time,
            "model_call_time_pct": 100 * total_model_call_time / total_time,
            "terminus2_time_taken": total_time,
            "model_calls_gt_10min": llm._model_calls_gt_10min,
            "num_proactive_compactions": agent._num_proactive_compactions,
            "num_compactions": llm._num_compactions,
            "error": error,
            "usages": llm.usages,
        }
        if observations is not None:
            metrics["ng_trajectory"] = observations.finish()
            metrics["ng_agent_observations"] = AgentObservationBundle(
                source="terminus2",
                records=[
                    AgentInvocation(
                        invocation_id=invocation_id,
                        status=invocation_status,
                        duration_ms=total_time * 1000,
                        error_type=error_type,
                    ),
                    *observations.compactions,
                ],
            )
        if infrastructure_failure is not None and report_failure and infrastructure_failure.failure_kind != CANCELLED:
            # An agent session reports the cause and its partial work in a failed response, as Simple Agent does.
            # The Environment Server selects retry, fail or verify from the failure kind with its configured
            # ``agent_outcome_policy``, never from the HTTP status; the provider event stays in the report.
            print(f"Terminus 2 infrastructure failure ({error_type}): {error}", file=sys.stderr)
            reported = NgFailureEvent(
                boundary=FailureBoundary.AGENT,
                failure_kind=infrastructure_failure.failure_kind,
                failure_reason=infrastructure_failure.failure_reason,
                operation="agent.run",
                stage="agent",
            )
            reported.__cause__ = infrastructure_failure
            response = response.model_copy(
                update={
                    "status": "failed",
                    "error": ResponseError(code="server_error", message=infrastructure_failure.failure_reason),
                    "failure_report": failure_report_for(reported).model_dump(mode="json"),
                    "metadata": {
                        **(response.metadata or {}),
                        AGENT_OUTCOME_METADATA_KEY: AgentOutcome(
                            failure_kind=infrastructure_failure.failure_kind
                        ).model_dump_json(),
                    },
                }
            )
            return response, metrics
        if infrastructure_failure is not None:
            print(f"Terminus 2 infrastructure failure ({error_type}): {error}", file=sys.stderr)
            route_failure = agent_route_failure(infrastructure_failure, operation="agent.run", stage="agent")
            route_failure.__cause__ = infrastructure_failure
            # The harness observations ride along in-process (episode close, the legacy /run path, tests).
            route_failure.metrics = metrics
            raise route_failure
        return response, metrics

    async def responses(self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        agent_session_id = self._agent_session_id_from_request(request)
        if agent_session_id is not None:
            state = self._require_agent_session(agent_session_id)
            if not isinstance(state, Terminus2SessionState):
                raise TypeError("Expected a Terminus 2 session state")
            if state.task is None:
                # No await until the task and its request binding are installed: a retry arriving
                # meanwhile must find them.
                state.activation_request = body.model_copy(deep=True)

                async def activate() -> NeMoGymResponse:
                    try:
                        response, state.metrics = await self._execute(
                            request,
                            body,
                            state.sandbox,
                            task_id=state.request.task_id.task_id,
                            report_failure=True,
                        )
                    except NgFailureEvent as exc:
                        state.metrics = getattr(exc, "metrics", None)
                        raise
                    return response

                state.task = asyncio.create_task(activate())
            elif body != state.activation_request:
                raise AgentSessionConflictError("Terminus 2 sessions support one activation; retry the same request")
            # A disconnected HTTP waiter must not cancel the shared run; close owns cancellation, and
            # identical retries join this task or replay its result or error.
            return (await asyncio.shield(state.task)).model_copy(deep=True)
        session_key = request.session[SESSION_ID_KEY]
        sandbox = self._session_sandboxes[session_key]
        response, _ = await self._execute(request, body, sandbox)
        return response

    async def run(self, request: Request, body: Terminus2AgentRunRequest) -> Terminus2AgentVerifyResponse:
        if self.config.resources_server is None:
            raise HTTPException(422, "The legacy /run path needs a resources_server; use episode sessions instead")
        cookies = request.cookies
        seed_session_response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/seed_session",
            json=body.model_dump(),
            cookies=cookies,
        )
        await raise_for_status(seed_session_response)
        cookies = cookies | seed_session_response.cookies
        seed_session_result = await seed_session_response.json()

        sandbox_id = seed_session_result["sandbox_handle"]

        sandbox = await self._connect_sandbox(sandbox_id)
        session_key = request.session[SESSION_ID_KEY]
        self._session_sandboxes[session_key] = sandbox

        # Any failure before grading (for example terminal setup) must still release the sandbox, because
        # /verify, which normally stops it, never runs. The exception still propagates to the caller.
        try:
            response, metrics = await self._execute(request, body.responses_create_params, sandbox)

            verification = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/verify",
                json=body.model_dump() | {"response": response.model_dump()},
                cookies=cookies,
            )
            await raise_for_status(verification)
        finally:
            self._session_sandboxes.pop(session_key, None)
            try:
                await sandbox.stop()
            except Exception:
                print("Failed to stop sandbox", format_exc(), file=sys.stderr)

        result = await get_response_json(verification)
        result.update(metrics)
        return Terminus2AgentVerifyResponse.model_validate(result)


if __name__ == "__main__":
    Terminus2Agent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = Terminus2Agent.run_webserver()  # noqa: F401
