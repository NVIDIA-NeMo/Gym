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
import asyncio
import json
import logging
import os
import re
import signal
import sys
import tempfile
import threading
from asyncio import Semaphore
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from time import monotonic, time
from typing import Any, Callable, ClassVar, Optional
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.agents import (
    AGENT_TIMEOUT_METADATA_KEY,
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
    NothingCapturedError,
    SandboxNetworkAccess,
    SandboxSession,
    SimpleResponsesAPIAgent,
    assert_model_url_reachable_from_sandbox,
    resolve_agent_timeout,
    restrict_sandbox_network,
)
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import ModelServerRef, ResourcesServerRef, get_global_config_dict
from nemo_gym.core import (
    AGENT_INVALID_OUTPUT,
    AGENT_LIMIT,
    AGENT_RUN_ERROR,
    AGENT_TIMEOUT,
    MODEL_CONTEXT_LIMIT,
    MODEL_OUTPUT_LIMIT,
    MODEL_REQUEST_ERROR,
    MODEL_TRANSPORT_ERROR,
    FailureBoundary,
    MediaFile,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputMessageForTraining,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseReasoningItem,
    NeMoGymResponseUsage,
    NeMoGymSummary,
    NgFailureEvent,
    UnsupportedContentError,
    observe_failure,
)
from nemo_gym.models import ChatCompletionsConverter
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxSpec,
    create_provider,
    resolve_provider_config,
)
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse, MCPToolAccess
from nemo_gym.trajectory import (
    AgentEpisode,
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ModelCallRef,
    ObservationGap,
    ToolCallObservation,
    TrajectoryRecord,
    TrajectoryTurn,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.hermes_agent.observability import normalize_hermes_messages
from responses_api_agents.hermes_agent.runtime import HERMES_SOURCE, builtin_toolsets, bundled_host_source, host_python
from responses_api_agents.hermes_agent.sandbox import (
    HarnessProcessInfo,
    HermesPlatformUnsupportedError,
    HermesSandboxSession,
    parse_runtime_info,
)
from responses_api_agents.hermes_agent.task_context import read_task_context, task_mcp_servers, task_skills_dir


# Legacy /run grades these request rejections and masks other provider failures.
# Agent sessions report the cause; the Environment Server selects verification, retry or failure.
MODEL_REJECTION_STATUSES = frozenset({400, 413, 422})
_HTTP_STATUS = re.compile(r"\b(?:HTTP |Error code: )([45]\d{2})\b")
_TRUNCATION_ERROR = "First response truncated due to output length limit"
# Upstream truncation exits, including the previous pin's three-attempt limit.
_OUTPUT_LIMIT_ERRORS = frozenset(
    {
        _TRUNCATION_ERROR,
        "Response truncated due to output length limit",
        "Response remained truncated after 3 continuation attempts",
        "Response remained truncated after 4 continuation attempts",
        "Model used all output tokens on reasoning with none left for the response. "
        "Try lowering reasoning effort or increasing max_tokens.",
    }
)


# Hermes 0.23.2 stamps every terminal failure with a `failure_reason` (agent/turn_failure_copy.py
# `stamp_failure`) and words its error for a chat user. These two end the turn on a model limit. Context
# overflow also sets `failed`, so without its reason it would read as a provider failure.
_CONTEXT_OVERFLOW_REASON = "context_overflow"
_OUTPUT_TRUNCATED_REASON = "truncated"


def _is_context_overflow(result: Mapping[str, Any]) -> bool:
    """Whether Hermes ended because the conversation no longer fits the model's context window."""
    if result.get("failure_reason") == _CONTEXT_OVERFLOW_REASON:
        # Hermes stamps two other endings the same way: a compression call that timed out and an output cap the
        # endpoint rejected. Those are infrastructure and configuration failures, so require that compression
        # ran out of room or was turned off.
        return bool(result.get("compression_exhausted") or result.get("compaction_disabled")) and (
            result.get("turn_exit_reason") != "context_compression_timeout"
        )
    error = str(result.get("error") or "")
    return bool(result.get("partial")) and (
        error.startswith("Context length exceeded")
        or re.fullmatch(r"Prompt used [0-9]+ of [0-9]+ context tokens; no room to answer", error) is not None
    )


def _is_model_limit_ending(result: Mapping[str, Any]) -> bool:
    """A Hermes ending that `failed` because of a model limit, which the verifier grades."""
    return (
        result.get("error") == _TRUNCATION_ERROR
        or result.get("failure_reason") == _OUTPUT_TRUNCATED_REASON
        or _is_context_overflow(result)
    )


def _is_limit_result(result: Mapping[str, Any]) -> bool:
    """Recognize explicit Hermes budget and output-limit results.

    `partial` alone also covers invalid model output, so require a Hermes limit reason.
    """
    error = str(result.get("error") or "")
    return (
        result.get("stop_reason") in {"wall_time", "max_iterations"}
        or result.get("failure_reason") == _OUTPUT_TRUNCATED_REASON
        or error == _TRUNCATION_ERROR
        or (
            bool(result.get("partial"))
            and (error in _OUTPUT_LIMIT_ERRORS or error.startswith("Request payload too large"))
        )
    )


def _model_rejection_status(error: object) -> int | None:
    """The HTTP status in a Hermes API error text when it is a model rejection, else ``None``."""
    match = _HTTP_STATUS.search(str(error or ""))
    if match is None:
        return None
    status = int(match.group(1))
    return status if status in MODEL_REJECTION_STATUSES else None


# Tolerance for clock skew between the agent host and the sandbox supervisor's deadline.
_DEADLINE_SLACK_SEC = 2.0
# Marks the result of a Hermes process that was killed before it wrote its output; Hermes never writes this key.
_KILLED_RESULT_KEY = "gym_process_killed"
# The ``operation`` of the harness failure reported for a Hermes process that ended without its output.
_RUN_OPERATION = "hermes.run"


def _agent_deadline_passed(result: dict[str, Any], *, elapsed: float, timeout: float) -> bool:
    """Whether a TimeoutError came from the agent's own deadline rather than a provider transport failure.

    Evidence is either the runner's own record that the supervisor stopped it at the deadline
    (``stop_reason == "wall_time"``) or wall-clock time at or past the budget. A bare ``interrupted``
    transcript is not evidence: cleanup after an early provider failure also interrupts the runner, which
    then records ``stop_reason == "cancelled"``.
    """
    if result.get("stop_reason") == "wall_time":
        return True
    return elapsed + _DEADLINE_SLACK_SEC >= timeout


def _usage_from_result(result: dict[str, Any]) -> Optional[NeMoGymResponseUsage]:
    # Hermes' prompt total already includes cache reads/writes, and its completion
    # total includes reasoning. Early returns can omit these native aggregates.
    prompt_tokens = result.get("prompt_tokens")
    completion_tokens = result.get("completion_tokens")
    if prompt_tokens is None or completion_tokens is None:
        return None
    return NeMoGymResponseUsage(
        input_tokens=prompt_tokens,
        input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=result.get("cache_read_tokens")),
        output_tokens=completion_tokens,
        output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=result.get("reasoning_tokens")),
        total_tokens=prompt_tokens + completion_tokens,
    )


def _trajectory_to_output_items(messages, n_input):
    output_items = []
    for item in messages[n_input:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content", "") or ""
        if isinstance(content, list):
            content = "".join(c.get("text", "") if isinstance(c, dict) else getattr(c, "text", "") for c in content)
        if role == "assistant":
            reasoning_text = item.get("reasoning") or ""
            if reasoning_text:
                content = ChatCompletionsConverter._parse_think_tags(content)[1]
                output_items.append(
                    NeMoGymResponseReasoningItem(
                        id=f"rsn-{len(output_items)}",
                        summary=[NeMoGymSummary(type="summary_text", text=reasoning_text)],
                        type="reasoning",
                    )
                )
            output_items.append(
                NeMoGymResponseOutputMessageForTraining(
                    id=f"msg-{len(output_items)}",
                    content=[NeMoGymResponseOutputText(type="output_text", text=content, annotations=[])],
                    role="assistant",
                    status="completed",
                    type="message",
                    prompt_token_ids=item.get("prompt_token_ids") or [],
                    generation_token_ids=item.get("generation_token_ids") or [],
                    generation_log_probs=item.get("generation_log_probs") or [],
                    routed_experts=item.get("routed_experts"),
                )
            )
            for tc in item.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not fn:
                    continue
                output_items.append(
                    NeMoGymResponseFunctionToolCall(
                        arguments=fn.get("arguments", ""),
                        call_id=tc.get("id", ""),
                        name=fn.get("name", ""),
                        type="function_call",
                        id=tc.get("id"),
                        status="completed",
                    )
                )
        elif role == "tool":
            output_items.append(
                NeMoGymFunctionCallOutput(
                    type="function_call_output",
                    call_id=item.get("tool_call_id", ""),
                    output=content,
                    status="completed",
                )
            )
    return output_items


LOG = logging.getLogger(__name__)
_INTERNAL_OBSERVATIONS_KEY = "_ng_agent_observations"


def _hermes_mcp_prefix(server: str) -> str:
    """The prefix Hermes gives the tools of the MCP server ``server``."""
    return "mcp__" + re.sub(r"[^A-Za-z0-9_]", "_", server) + "__"


def _activation_invocation_id(activation_id: int) -> str:
    """The root invocation of a continued session's activation: ``root`` for the first, as for one activation."""
    return "root" if activation_id == 1 else f"activation-{activation_id}"


def _resumable_conversation(messages: object) -> list[dict[str, Any]]:
    """Hermes' conversation as the next activation's history.

    Messages keep Gym's token IDs: Hermes resends them with each assistant message, as it does within one
    activation, so the Model Server continues the sampled tokens rather than a retokenization.
    """
    return [message for message in messages or [] if isinstance(message, dict)]


def _with_root_invocation(observations: AgentObservationBundle, root: AgentInvocation) -> AgentObservationBundle:
    """``observations`` with ``root`` added when they hold no record of that invocation."""
    if any(isinstance(r, AgentInvocation) and r.invocation_id == root.invocation_id for r in observations.records):
        return observations
    return AgentObservationBundle(source="hermes", records=[root, *observations.records], gaps=observations.gaps)


def _merge_observations(
    previous: AgentObservationBundle | None, current: AgentObservationBundle
) -> AgentObservationBundle:
    """Add one activation's observations to those of the session's earlier activations."""
    if previous is None:
        return current
    return AgentObservationBundle(
        source="hermes", records=[*previous.records, *current.records], gaps=[*previous.gaps, *current.gaps]
    )


def _gym_mcp_tool_name(name: str, server_names: list[str]) -> str:
    """Rename Hermes' ``mcp__<server>__<tool>`` to Gym's ``mcp__<granted server>__<tool>``, which Gym strips.

    Hermes replaces every character outside ``[A-Za-z0-9_]`` with "_" in both parts. The server part is matched
    against the granted names, longest first so one name that extends another cannot capture its tools; a tool
    name keeps Hermes' replacement. Hermes shortens a name longer than 64 characters with a hash suffix, and such a
    name stays as Hermes wrote it.
    """
    for server in sorted(server_names, key=len, reverse=True):
        prefix = _hermes_mcp_prefix(server)
        if name.startswith(prefix):
            return f"mcp__{server}__{name[len(prefix) :]}"
    return name


def _indistinguishable_mcp_servers(server_names: Iterable[str]) -> list[list[str]]:
    """Groups of different server names whose tools Hermes names with one prefix, such as ``a-b`` and ``a_b``."""
    by_prefix: dict[str, set[str]] = {}
    for server in server_names:
        by_prefix.setdefault(_hermes_mcp_prefix(server), set()).add(server)
    return sorted(sorted(names) for names in by_prefix.values() if len(names) > 1)


# Entries of ``disabled_toolsets`` that take a task's tools away, as Hermes resolves them. ``all`` and ``*`` name
# every toolset. The skill tools are the ``skills`` toolset, which Hermes also accepts as ``skills_tools``.
_EVERY_TOOLSET = frozenset({"all", "*"})
_SKILL_TOOLSETS = frozenset({"skills", "skills_tools"})


def _withheld_task_toolsets(disabled: Iterable[str], *, server_names: Iterable[str], has_skills: bool) -> list[str]:
    """The entries of ``disabled`` that would hide tools the task declares.

    Hermes subtracts the disabled toolsets after the ones it enables. It registers an MCP server's tools as the
    toolset ``mcp-<server>`` and accepts the bare server name for it.
    """
    servers = set(server_names)
    withheld = []
    for entry in sorted(set(disabled)):
        if entry in _EVERY_TOOLSET:
            hides = bool(servers) or has_skills
        elif entry in _SKILL_TOOLSETS:
            hides = has_skills
        else:
            hides = entry in servers or entry.removeprefix("mcp-") in servers
        if hides:
            withheld.append(entry)
    return withheld


def _model_call_timeout_failures(raw_observations: object) -> list[NgFailureEvent]:
    """The model calls Hermes dropped at its stale timeout, as failures the harness observed.

    Hermes retries a dropped call itself, so a run that then completes would otherwise read as a clean first
    attempt. Each failure keeps the ID the worker gave it: reading one worker output twice reports it once.
    Hermes exposes no request ID for a dropped call, so the operation is numbered within its invocation.
    """
    failures: list[NgFailureEvent] = []
    timeouts = raw_observations.get("model_call_timeouts") if isinstance(raw_observations, dict) else None
    for timeout in timeouts or []:
        try:
            operation_id = f"{timeout['invocation_id']}-model-call-{int(timeout['model_call'])}"
            failures.append(
                NgFailureEvent(
                    boundary=FailureBoundary.HARNESS,
                    failure_kind=MODEL_TRANSPORT_ERROR,
                    failure_reason=(
                        "Hermes dropped a model call at its stale timeout after "
                        f"{float(timeout['elapsed_ms']) / 1000:.0f}s without a response"
                    ),
                    event_id=str(timeout["event_id"]),
                    operation="model_request",
                    operation_id=operation_id,
                    attempt_id=f"{operation_id}-attempt-{int(timeout['attempt'])}",
                    stage="agent",
                    exception_type=str(timeout.get("error_type") or "TimeoutError"),
                )
            )
        except (KeyError, TypeError, ValueError):
            LOG.warning("Ignoring a malformed Hermes model-call timeout observation")
    return failures


# if ray close sys.stderr mid-request, write to the original fd
class _SafeStderrHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            stream = sys.__stderr__
            if stream is None:
                return
            stream.write(msg + "\n")
            stream.flush()
        except Exception:
            pass


if not LOG.handlers:
    LOG.addHandler(_SafeStderrHandler(level=logging.WARNING))


def _hermes_message_content(content: str | list[dict[str, Any] | BaseModel]) -> str | list[dict[str, Any]]:
    """Keep images and text in order using Hermes' Chat Completions content format.

    Image data URIs have already been checked and normalized at the HTTP boundary.
    Text-only content keeps the existing concatenation behavior.
    """
    if isinstance(content, str):
        return content
    parts = [part if isinstance(part, dict) else part.model_dump() for part in content]
    if not any(part.get("type") == "input_image" for part in parts):
        return "".join(part.get("text", "") for part in parts)
    return [
        # Chat has no "original" detail; use its highest supported level.
        {
            "type": "image_url",
            "image_url": {
                "url": part["image_url"],
                "detail": "high" if part.get("detail") == "original" else part.get("detail", "auto"),
            },
        }
        if part.get("type") == "input_image"
        else {"type": "text", "text": part.get("text", "")}
        for part in parts
    ]


def _split_input_to_user_and_history(input_items) -> tuple[str | list[dict[str, Any]], list[dict], Optional[str]]:
    if isinstance(input_items, str):
        return input_items, [], None
    items = list(input_items)
    system_message: Optional[str] = None
    if items:
        first = items[0]
        first_role = getattr(first, "role", None) or (first.get("role") if isinstance(first, dict) else None)
        first_content = getattr(first, "content", None) or (first.get("content") if isinstance(first, dict) else None)
        if first_role == "system":
            if isinstance(first_content, list):
                first_content = "".join(
                    (p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")) for p in first_content
                )
            system_message = first_content or ""
            items = items[1:]

    user_message: str | list[dict[str, Any]] = ""
    history: list[dict] = []
    for idx, item in enumerate(items):
        role = getattr(item, "role", None) or (item.get("role") if isinstance(item, dict) else None)
        content = getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else None)
        content = _hermes_message_content(content or "")
        if idx == len(items) - 1 and role == "user":
            user_message = content
        else:
            history.append({"role": role, "content": content})
    return user_message, history, system_message


class HermesAgentConfig(BaseResponsesAPIAgentConfig):
    gzip_requests_enabled: bool = False
    hermes_version: str | None = None
    hermes_repo: str | None = None
    resources_server: ResourcesServerRef | None = None
    model_server: ModelServerRef
    model: Optional[str] = None
    concurrency: int = 32
    max_turns: int = 90
    max_tokens: Optional[int] = None
    enabled_toolsets: Optional[list[str]] = None
    disabled_toolsets: Optional[list[str]] = None
    temperature: float | None = None
    terminal_backend: str = "local"
    terminal_timeout: int = 180
    sandbox_provider: str | None = None
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    network_access: SandboxNetworkAccess = Field(
        default="inherit",
        description=(
            "Egress of a sandbox Hermes creates: `model_only` allows only the model server's host, `model_and_tools` "
            "also each MCP grant's host. A borrowed task sandbox keeps its owner's network, so a session that "
            "borrows one rejects any other value than `inherit`. The Agent Server builds Hermes's runtime and "
            "uploads it, so a restricted sandbox needs no network for setup."
        ),
    )
    sandbox_install_timeout_seconds: float = Field(default=900, gt=0, allow_inf_nan=False)
    sandbox_runner_timeout_seconds: float = Field(default=21600, gt=0, allow_inf_nan=False)
    session_close_timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)
    system_prompt: Optional[str] = None
    compression_enabled: bool = True
    compression_threshold: float = 0.85
    # Hermes' `compression.threshold_tokens`: compress once a prompt reaches this many tokens, if that is lower
    # than the compression_threshold trigger. Hermes raises compression_threshold to at least 0.75 for windows
    # under 512,000 tokens, so this is the only way to compress earlier in such a window.
    compression_threshold_tokens: Optional[int] = Field(default=None, gt=0)
    # The model's context window, as Hermes' `model.context_length`. Compression triggers at
    # compression_threshold of it. Unset, Hermes probes the endpoint, which the Gym model server does not
    # answer, and falls back to its window for a model name it recognizes, else 256,000 tokens. Hermes refuses
    # windows under 64,000 tokens.
    context_length: Optional[int] = Field(default=None, ge=64_000)
    # Hermes' `providers.custom.stale_timeout_seconds`: how long one model call may run without a response before
    # Hermes drops and retries it; after five drops in a row the call fails. Calls are not streamed, so this bounds
    # the whole call, thinking included. Unset, Hermes decides from the model's name and the Model Server address:
    # 180 to 600 seconds for a name on its reasoning-model list, otherwise no limit at a local or private address
    # and 90 seconds elsewhere. Set, every model gets this limit; at or above Hermes' request timeout (1800
    # seconds) only that timeout is left.
    model_call_stale_timeout_seconds: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    chat_template_kwargs_enabled: bool = True
    retain_inline_tokens_on_tool_id_change: bool = Field(
        default=False,
        description="Keep inline token arrays across tool ID changes when the template omits call and result IDs.",
    )
    api_key: Optional[str] = None
    delegation_max_iterations: int = 50
    checkpoints_enabled: bool = False
    # Sandbox sessions only. Return Hermes' own turns as the trajectory of the session close: one turn per model
    # response Hermes received, each naming the captured model call it came from. An environment can then add its
    # own evidence to that record. A continued session returns it whatever this says. Off, or when one activation's
    # turns are missing or not exact, the close returns none and rollout collection builds the turns from the
    # captured model calls.
    return_session_trajectory: bool = True


class HermesAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class HermesAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    turns_used: int = 0
    finished_naturally: bool = False
    ng_agent_observations: AgentObservationBundle | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


def _ended_without_output(state: HermesSandboxSession, error: BaseException) -> dict[str, Any] | None:
    """The result of a Hermes process the supervisor saw end before it wrote its output, or ``None``.

    Only an output the sandbox confirmed absent counts: a transfer that failed says nothing about the file. Stopped
    at its deadline, the process used its whole budget: a time-limit result with no transcript. Ended otherwise, it
    ran and was killed only when the worker's waiting parent recorded the signal that ended it and the exit status
    is the one a shell reports for that signal (128 plus its number). Both are failed results whose cause the
    environment's outcome policy decides on. Any other exit without output may be a harness that never started,
    and stays an error: the exit status alone does not say, because a process that exits with 137 of its own
    accord and one that SIGKILL ended report the same status.
    """
    cleanup, capture_error = state.session.cleanup, state.session.capture_error
    if not isinstance(capture_error, NothingCapturedError):
        return None
    if error is not capture_error and error.__cause__ is not capture_error:
        return None
    if cleanup is None or not cleanup["cleanup_confirmed"] or cleanup["error"]:
        return None
    if cleanup["timed_out"]:
        return {
            "messages": [],
            "completed": False,
            "interrupted": True,
            "stop_reason": "wall_time",
            "error": "Hermes reached its time limit before it wrote its output",
        }
    killed_by = state.worker_signal
    if killed_by is not None and cleanup["return_code"] == 128 + killed_by:
        return {
            "messages": [],
            "completed": False,
            "failed": True,
            _KILLED_RESULT_KEY: True,
            "error": f"Hermes was killed before it wrote its output (signal {killed_by})",
        }
    return None


class HermesAgent(SimpleResponsesAPIAgent):
    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """Map the Hermes worker's result flags and errors to Gym outcome kinds."""
        if native_result.get(_KILLED_RESULT_KEY):
            return AgentOutcome(failure_kind=AGENT_RUN_ERROR)
        error = str(native_result.get("error") or "")
        if _is_context_overflow(native_result):
            return AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT)
        # The time limit comes before the output-token limit, as in the other adapters: a run stopped at its
        # deadline names the deadline, whatever its last reply looked like.
        if native_result.get("stop_reason") == "wall_time":
            return AgentOutcome(failure_kind=AGENT_TIMEOUT)
        if (
            native_result.get("failure_reason") == _OUTPUT_TRUNCATED_REASON
            or error == _TRUNCATION_ERROR
            or (bool(native_result.get("partial")) and error in _OUTPUT_LIMIT_ERRORS)
        ):
            return AgentOutcome(failure_kind=MODEL_OUTPUT_LIMIT)
        if _is_limit_result(native_result):
            # The step limit, or a request the endpoint refused as too large.
            return AgentOutcome(failure_kind=AGENT_LIMIT)
        if native_result.get("failed"):
            match = _HTTP_STATUS.search(error)
            if match and 400 <= int(match[1]) <= 599:
                return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=int(match[1]))
            if error.startswith(("Connection error", "All connection attempts failed", "Request timed out")):
                return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
            return AgentOutcome(failure_kind="unknown")
        if native_result.get("partial"):
            return AgentOutcome(failure_kind=AGENT_INVALID_OUTPUT)
        return AgentOutcome(failure_kind="unknown")

    config: HermesAgentConfig
    # The harness runs inside the task sandbox and calls the model server from there.
    calls_model_from_sandbox: ClassVar[bool] = True
    sem: Semaphore = None
    # Set of agents currently running run_conversation, plus a flag tracking whether the single
    # shared SIGTERM dispatcher has been installed on the event loop. See _ensure_sigterm_handler.
    active_agents: set = None
    interrupted_agents: set = None
    sigterm_installed: bool = False
    model_config = ConfigDict(arbitrary_types_allowed=True)

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> HermesSandboxSession:
        tool_accesses = self.effective_tool_accesses(body)
        unsupported = [
            access.name for access in tool_accesses if access.required and not isinstance(access, MCPToolAccess)
        ]
        if unsupported:
            raise HTTPException(
                422,
                "Hermes Agent supports only MCP tool grants; required grants it cannot use: "
                + ", ".join(sorted(unsupported)),
            )
        # Hermes exposes each MCP server as a toolset of the same name, so a name must not shadow a built-in one.
        granted = [access.name for access in tool_accesses if isinstance(access, MCPToolAccess)]
        colliding = sorted(set(granted) & await asyncio.to_thread(builtin_toolsets)) if granted else []
        if colliding:
            raise AgentSeedRejectedError(
                "MCP tool grants collide with Hermes toolsets: " + ", ".join(sorted(colliding))
            )
        return await self._initialize_agent_session_state(body.agent_session_id, body)

    def _require_agent_session(self, agent_session_id: str) -> HermesSandboxSession:
        state = super()._require_agent_session(agent_session_id)
        if not isinstance(state, HermesSandboxSession):
            raise TypeError("Expected Hermes agent session state")
        return state

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        if not isinstance(state, HermesSandboxSession):
            raise TypeError("Expected Hermes agent session state")
        await state.close(self.config.session_close_timeout_seconds)
        # Errors/cancellation can bypass response parsing. The common session
        # still captures available output before releasing the sandbox.
        self._record_unreported_activation(state)
        observations = state.observations or AgentObservationBundle(
            source="hermes", gaps=[ObservationGap(code="observation_capture_failed")]
        )
        continuation = state.request.continuation is not None
        trajectory = None
        if state.turns is not None and (continuation or self.config.return_session_trajectory):
            trajectory = TrajectoryRecord(
                task_id=state.request.task_id.task_id,
                rollout_id=state.request.episode_id.capture_key,
                turns=state.turns,
            )
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=observations,
            trajectory=trajectory,
            cleanup_confirmed=state.session.cleanup_confirmed if continuation else None,
        )

    def _record_unreported_activation(self, state: HermesSandboxSession) -> None:
        """Keep the observations of an activation that ended without a response, from what capture saved."""
        continuation = state.request.continuation is not None
        if state.activation_recorded if continuation else state.observations is not None:
            return
        output = state.session.artifacts
        root_invocation_id = _activation_invocation_id(state.activation_id or 1)
        if output is not None or state.session.launch_started:
            # Hermes ran: without its account of the calls it made, the session has no exact trajectory.
            self._record_activation_turns(
                state,
                output.get("observations") if output is not None else None,
                activation_id=state.activation_id if continuation else None,
            )
        if output is not None:
            result = output.get("result")
            observations = self._sandbox_observations(
                result if isinstance(result, dict) else {"failed": True},
                output.get("observations"),
                runtime_info=state.runtime_info,
                root_invocation_id=root_invocation_id,
                activation_id=state.activation_id if continuation else None,
                harness_session_id=state.harness_session_id,
                # The conversation is updated only with a response, so it is still the one this activation resumed.
                resumed_messages=len(state.conversation or []) if (state.activation_id or 1) > 1 else 0,
            )
        elif continuation and state.activation_id is not None:
            observations = AgentObservationBundle(
                source="hermes",
                gaps=[ObservationGap(code="observation_capture_failed", invocation_id=root_invocation_id)],
            )
        else:
            return
        if continuation and state.activation_id is not None:
            # A caller that closes the session at its deadline reads how the activation it cut ended.
            observations = _with_root_invocation(
                observations,
                AgentInvocation(
                    invocation_id=root_invocation_id,
                    activation_id=state.activation_id,
                    harness_session_id=state.harness_session_id,
                    status="incomplete" if state.session.cleanup_confirmed else "unknown",
                    error_type="cancelled" if state.session.cleanup_confirmed else None,
                ),
            )
        state.observations = _merge_observations(state.observations, observations)
        state.activation_recorded = True

    def _record_activation_turns(
        self, state: HermesSandboxSession, raw_observations: object, *, activation_id: int | None
    ) -> None:
        """Add one activation's turns to the session's, or end the session's trajectory when they are not exact.

        A turn is one model response Hermes received from its own model call. The runner records it where the
        response arrives, with the response ID, so a turn names its captured call by that ID: nothing is matched
        by position, time or content. The activation's account is exact when every turn has an answer and a
        response ID no other turn of the session has, and when each invocation's turns are the model responses
        the runner listed for it, less the summary calls its compactions own.
        """
        if state.turns is None:
            return
        state.turns = self._activation_turns(state, raw_observations, activation_id)

    def _activation_turns(
        self, state: HermesSandboxSession, raw_observations: object, activation_id: int | None
    ) -> list[TrajectoryTurn] | None:
        raw_turns = raw_observations.get("turns") if isinstance(raw_observations, dict) else None
        if not isinstance(raw_turns, list):
            return None
        seen = {ref.response_id for turn in state.turns or [] for ref in turn.model_calls}
        turns = list(state.turns or [])
        turn_counts: Counter[str] = Counter()
        step_counts: Counter[str] = Counter()
        received: dict[str, list[str]] = {}
        for raw in raw_turns:
            if not isinstance(raw, dict):
                return None
            invocation_id, response_id = raw.get("invocation_id"), raw.get("response_id")
            answer, timestamp = raw.get("answer"), raw.get("timestamp")
            if (
                not (isinstance(invocation_id, str) and invocation_id)
                or not (isinstance(response_id, str) and response_id)
                or response_id in seen
                or not isinstance(answer, dict)
                or type(timestamp) not in (int, float)
            ):
                return None
            seen.add(response_id)
            received.setdefault(invocation_id, []).append(response_id)
            turn_counts[invocation_id] += 1
            turns.append(
                TrajectoryTurn(
                    invocation_id=invocation_id,
                    activation_id=activation_id,
                    task_id=state.request.task_id.task_id,
                    rollout_id=state.request.episode_id.capture_key,
                    turn_no=turn_counts[invocation_id],
                    timestamp=float(timestamp),
                    answer=answer,
                    reasoning_content=raw.get("reasoning"),
                    # As rollout collection counts it: the tool calls the invocation's earlier turns asked for.
                    step_count=step_counts[invocation_id],
                    model_calls=[ModelCallRef(model_ref=self.config.model_server, response_id=response_id)],
                )
            )
            step_counts[invocation_id] += len(answer.get("tool_calls") or [])
        summaries = {
            ref.get("response_id")
            for compaction in raw_observations.get("compactions") or []
            if isinstance(compaction, dict)
            for ref in compaction.get("model_calls") or []
            if isinstance(ref, dict)
        }
        for invocation in raw_observations.get("invocations") or []:
            if not isinstance(invocation, dict):
                return None
            listed = [value for value in invocation.get("model_response_ids") or [] if value not in summaries]
            if received.pop(invocation.get("invocation_id"), []) != listed:
                return None
        return None if received else turns

    def _agent_continuation_capabilities(self) -> AgentContinuationCapabilities:
        return AgentContinuationCapabilities(observations=["trajectory", "timing", "harness_tool_calls", "compaction"])

    def _continuation_close_timeout(self) -> float:
        return self.config.session_close_timeout_seconds

    def _validate_agent_activation(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> None:
        """Check a delta as one activation's request, then that it keeps the session's first settings."""
        if not isinstance(state, HermesSandboxSession):
            raise TypeError("Expected Hermes agent session state")
        body = self._validate_request(body)
        first = state.activation_request
        if first is None:
            return
        # Hermes holds the conversation, so a later activation sends only what the user says next.
        if any(getattr(item, "role", None) != "user" for item in body.input):
            raise HTTPException(422, "A Hermes continuation activation accepts only new user messages")
        if body.instructions is not None and body.instructions != first.instructions:
            raise HTTPException(422, "Hermes continuation cannot replace session instructions")
        if body.temperature != first.temperature:
            raise HTTPException(422, "Hermes continuation cannot change session temperature")

    async def _activate_agent_session_state(
        self, state: AgentSessionState, body: NeMoGymResponseCreateParamsNonStreaming, *, activation_id: int
    ) -> NeMoGymResponse:
        """Run one activation of a continued session: Hermes resumes the conversation the last activation left.

        ``metadata.agent_timeout_sec`` bounds the activation, including its wait for a concurrency slot and the
        preparation of its directory. An activation whose budget ends before Hermes starts answers ``incomplete``
        with no output, and the session can still be continued. The response carries the activation's own
        observations and the session's ``harness_session_id``.
        """
        if not isinstance(state, HermesSandboxSession):
            raise TypeError("Expected Hermes agent session state")
        body = self._validate_request(body)
        # An earlier activation that raised before its response kept its evidence in capture; keep it before rearming.
        self._record_unreported_activation(state)
        if state.activation_request is None:
            state.activation_request = body.model_copy(deep=True)
        timeout = self._agent_timeout_sec(body)
        started = monotonic()
        deadline = started + timeout
        state.observed_failures = []
        prepared = False
        acquired = False
        try:
            async with asyncio.timeout(timeout):
                await self.sem.acquire()
                acquired = True
                await state.prepare_activation(
                    activation_id, timeout=min(timeout, self.config.session_close_timeout_seconds)
                )
                prepared = True
            episode = await self._run_sandbox_episode(
                body=body,
                agent_session_id=state.request.agent_session_id,
                state=state,
                activation_id=activation_id,
                timeout=max(0.0, deadline - monotonic()),
            )
        except TimeoutError:
            if (prepared and state.session.launch_started) or monotonic() < deadline:
                raise
            episode = self._unstarted_activation(state, body, activation_id=activation_id, started=started)
        finally:
            if acquired:
                self.sem.release()
        state.activation_observations = episode.observations
        state.observations = _merge_observations(state.observations, episode.observations)
        state.activation_recorded = True
        response = episode.response
        response.metadata = {
            **(response.metadata or {}),
            "activation_id": str(activation_id),
            "harness_session_id": state.harness_session_id or "",
        }
        return response.model_copy(update={_INTERNAL_OBSERVATIONS_KEY: episode.observations.model_dump(mode="json")})

    def _unstarted_activation(
        self,
        state: HermesSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        activation_id: int,
        started: float,
    ) -> AgentEpisode:
        """The reply of an activation whose time budget ended before Hermes started.

        The session keeps the conversation it had, with this activation's user message, so the next activation
        answers it.
        """
        timeout = self._agent_timeout_sec(body)
        state.activation_id = activation_id
        params = self._conversation_params(body)
        if activation_id == 1:
            state.system_message = params["system_message"]
        state.conversation = _resumable_conversation(
            [*(state.conversation or []), *params["history"], {"role": "user", "content": params["user_message"]}]
        )
        result = {"completed": False, "interrupted": True, "stop_reason": "wall_time", "messages": []}
        response = NeMoGymResponse(
            id=f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=self._model_name(),
            object="response",
            output=[],
            status="incomplete",
            metadata={
                "interrupted": "true",
                "stop_reason": "wall_time",
                "hermes_error_type": "TimeoutError",
                "harness_execution": "sandbox",
                AGENT_TIMEOUT_METADATA_KEY: str(timeout),
            },
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
        )
        return AgentEpisode(
            response=self.report_outcome(response, result),
            observations=AgentObservationBundle(
                source="hermes",
                records=[
                    AgentInvocation(
                        invocation_id=_activation_invocation_id(activation_id),
                        activation_id=activation_id,
                        harness_session_id=state.harness_session_id,
                        status="incomplete",
                        stop_reason="wall_time",
                        error_type="timeout",
                        duration_ms=(monotonic() - started) * 1000,
                    )
                ],
            ),
        )

    def _ensure_sigterm_handler(self) -> None:
        """Install exactly one SIGTERM handler on the event loop that interrupts *every* in-flight
        agent. Registering a fresh per-call handler is unsafe under concurrency: add_signal_handler
        replaces the previous handler, so concurrent responses() calls clobber each other and the
        first to finish removes the only remaining handler — leaving later SIGTERMs unhandled and
        their trajectories lost. A single dispatcher over `active_agents` avoids that race."""
        if self.sigterm_installed or threading.current_thread() is not threading.main_thread():
            return

        def _dispatch():
            for ag in list(self.active_agents):
                self.interrupted_agents.add(id(ag))
                if ag.returncode is None:
                    ag.terminate()

        try:
            asyncio.get_event_loop().add_signal_handler(signal.SIGTERM, _dispatch)
            self.sigterm_installed = True
        except (NotImplementedError, OSError):
            pass  # not supported on this platform (e.g. Windows, non-main thread)

    def _build_config(
        self, mcp_accesses: list[MCPToolAccess] | None = None, task_context: Mapping[str, Any] | None = None
    ) -> str:
        import yaml

        model: str | dict[str, Any] = self._model_name()
        if self.config.context_length is not None:
            model = {"default": model, "context_length": self.config.context_length}
        config: dict[str, Any] = {
            # No root `provider`: Hermes applies `model.context_length` only to the configured provider's route (the
            # previous "auto" dropped it), and a configured provider would also become the fallback for failed
            # auxiliary calls, sending compression to the trained policy route.
            "model": model,
            # Hermes 0.23.2's own CLI toolset; its tool set differs from the previous pin's (for example `todo_list`).
            "toolsets": ["hermes-cli"],
            "agent": {"max_turns": self.config.max_turns},
            "memory": {
                "memory_enabled": False,
                "user_profile_enabled": False,
            },
            "compression": {
                "enabled": self.config.compression_enabled,
                "threshold": self.config.compression_threshold,
                "threshold_tokens": self.config.compression_threshold_tokens,
            },
            "terminal": {
                "backend": self.config.terminal_backend,
                "timeout": self.config.terminal_timeout,
            },
            "delegation": {
                "max_iterations": self.config.delegation_max_iterations,
            },
            "checkpoints": {
                "enabled": self.config.checkpoints_enabled,
            },
        }
        if self.config.model_call_stale_timeout_seconds is not None:
            # The worker builds every agent with provider "custom", and delegated children on a custom endpoint keep
            # it, so this is the provider Hermes looks the limit up under. A block without a URL only tunes it.
            config["providers"] = {"custom": {"stale_timeout_seconds": self.config.model_call_stale_timeout_seconds}}
        if mcp_accesses:
            # A grant is for tools, so Hermes' resource and prompt helper tools stay off.
            config["mcp_servers"] = {
                access.name: {
                    "url": str(access.connection.url),
                    "headers": access.connection.headers,
                    "tools": {"resources": False, "prompts": False},
                }
                for access in mcp_accesses
            }
        # The task's own servers; one that a grant already names keeps the grant's connection.
        for name, entry in task_mcp_servers(task_context or {}).items():
            config.setdefault("mcp_servers", {}).setdefault(name, entry)
        if (skills_dir := task_skills_dir(task_context or {})) is not None:
            # Hermes lists the skills it finds there beside its own; its skill tools are in the CLI toolset.
            config["skills"] = {"external_dirs": [skills_dir]}
        return yaml.dump(config, default_flow_style=False)

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        self.sem = Semaphore(self.config.concurrency)
        self.active_agents = set()
        self.interrupted_agents = set()

    async def _initialize_agent_session_state(
        self,
        agent_session_id: str,
        body: AgentSeedSessionRequest,
    ) -> HermesSandboxSession:
        owns_sandbox = body.sandbox_access is None
        if owns_sandbox:
            if self.config.sandbox_provider is None:
                raise AgentSeedRejectedError(
                    "Hermes requires sandbox_access or a configured sandbox_provider for an episode session"
                )
            provider_ref = self.config.sandbox_provider
            workdir = self.config.sandbox_config.get("workdir")
        else:
            connection = body.sandbox_access.connection
            if not isinstance(connection, DirectSandboxConnection):
                raise AgentSeedRejectedError("Hermes currently supports only direct sandbox connections")
            if self.config.network_access != "inherit":
                raise AgentSeedRejectedError(
                    "Hermes network_access applies only to a sandbox it creates, not a borrowed one"
                )
            provider_ref = connection.provider_config_ref
            workdir = body.sandbox_access.workdir

        provider_config = resolve_provider_config(provider_ref, get_global_config_dict())
        # The runner inside the sandbox calls the Model Server itself, so a loopback URL (the default
        # without use_absolute_ip) would make every model call fail and the episode score 0 unmasked.
        model_base_url = self.resolve_model_base_url(self.config.model_server.name, body.episode_id.capture_key)
        try:
            assert_model_url_reachable_from_sandbox(model_base_url, provider_name=next(iter(provider_config), None))
        except ValueError as error:
            # A model URL the sandbox cannot reach fails the same way on every attempt: refuse the seed.
            raise AgentSeedRejectedError(str(error)) from error
        provider = create_provider(provider_config)
        try:
            if owns_sandbox:
                sandbox_config = self.config.sandbox_config.copy()
                # Provider TTLs outlive this server; reserve ten minutes for setup/cleanup overhead.
                sandbox_config.setdefault(
                    "ttl_s",
                    self.config.sandbox_install_timeout_seconds + self.config.sandbox_runner_timeout_seconds + 600,
                )
                spec = restrict_sandbox_network(
                    SandboxSpec(**sandbox_config),
                    network_access=self.config.network_access,
                    provider=provider,
                    model_base_url=model_base_url,
                    tool_urls=[
                        str(access.connection.url)
                        for access in self.effective_tool_accesses(body)
                        if isinstance(access, MCPToolAccess)
                    ],
                    # model_only blocks these hosts, so a required grant is refused before the sandbox exists.
                    required_tool_urls=[
                        str(access.connection.url)
                        for access in self.effective_tool_accesses(body)
                        if isinstance(access, MCPToolAccess) and access.required
                    ],
                )
                sandbox = AsyncSandbox(provider)
                await sandbox.start(spec)
            else:
                sandbox = await AsyncSandbox.connect(connection.descriptor, provider=provider)
        except BaseException:
            await provider.aclose()
            raise

        session_dir = f"/tmp/nemo-gym-hermes-sessions/{uuid4().hex}"
        state = HermesSandboxSession(
            request=body,
            session=SandboxSession(
                sandbox=sandbox,
                workdir=workdir,
                session_dir=session_dir,
                owns_sandbox=owns_sandbox,
                harness="Hermes",
            ),
            # Each activation is a new Hermes process; all of them run under this one Hermes session ID.
            harness_session_id=uuid4().hex if body.continuation is not None else None,
        )
        try:
            await state.install_runtime(install_timeout=self.config.sandbox_install_timeout_seconds)
            if not owns_sandbox:
                state.task_context = await read_task_context(sandbox)
                await self._check_task_tools(body, state.task_context)
        except BaseException as error:
            try:
                await state.close(self.config.session_close_timeout_seconds)
            except BaseException:
                LOG.exception("Could not clean failed Hermes setup %s; retaining session for close", agent_session_id)
                raise AgentSessionSetupError(state, error=error) from error
            if isinstance(error, HermesPlatformUnsupportedError):
                # A rerun gets a sandbox from the same image: refuse the seed rather than fail with a retryable 500.
                raise AgentSeedRejectedError(str(error)) from error
            raise
        return state

    def supports_task_tool_context(self) -> bool:
        """Hermes gets the task's own MCP servers and skills directory through its configuration."""
        return True

    async def _check_task_tools(self, body: AgentSeedSessionRequest, task_context: Mapping[str, Any]) -> None:
        """Refuse at seed a declaration Hermes cannot be given, not at the first activation."""
        servers = task_mcp_servers(task_context)
        skills_dir = task_skills_dir(task_context)
        granted = {access.name for access in self.effective_tool_accesses(body) if isinstance(access, MCPToolAccess)}
        # Hermes exposes each MCP server as a toolset of the same name, so a name must not shadow a built-in one.
        own = set(servers) - granted
        colliding = sorted(own & await asyncio.to_thread(builtin_toolsets)) if own else []
        if colliding:
            raise AgentSeedRejectedError(
                "The task's MCP servers collide with Hermes toolsets: " + ", ".join(colliding)
            )
        # One name used by a grant and the task is one server; two names with one prefix are two servers whose
        # calls the response could not tell apart.
        indistinguishable = _indistinguishable_mcp_servers(granted | set(servers))
        if indistinguishable:
            raise AgentSeedRejectedError(
                "Hermes gives the tools of these MCP servers the same name prefix: "
                + "; ".join(" and ".join(names) for names in indistinguishable)
            )
        # The worker passes disabled_toolsets on, and Hermes applies it after the toolsets it enables.
        withheld = _withheld_task_toolsets(
            self.config.disabled_toolsets or [], server_names=servers, has_skills=skills_dir is not None
        )
        if withheld:
            raise AgentSeedRejectedError(
                "disabled_toolsets withholds toolsets the task declares: " + ", ".join(withheld)
            )

    def _model_name(self) -> str:
        return self.config.model or str(self.config.model_server.name)

    def _sandbox_observations(
        self,
        result: dict[str, Any],
        raw_observations: Any,
        *,
        runtime_info: HarnessProcessInfo | None,
        root_invocation_id: str = "root",
        activation_id: int | None = None,
        duration_ms: float | None = None,
        resumed_messages: int = 0,
        harness_session_id: str | None = None,
    ) -> AgentObservationBundle:
        """Validate the runner's observations. In a continued session they are one activation's, tagged with it.

        The root invocation's conversation leaves out the ``resumed_messages`` it started from, which earlier
        activations' invocations already hold, so the session's record holds each turn once.
        """
        context_limited = self.classify_outcome(result).failure_kind == MODEL_CONTEXT_LIMIT
        gaps = [] if runtime_info is not None else [ObservationGap(code="runtime_info_unavailable")]
        if isinstance(raw_observations, dict):
            try:
                records: list[AgentInvocation | ToolCallObservation | ContextCompactionObservation] = []
                for raw_invocation in raw_observations.get("invocations") or []:
                    response_ids = raw_invocation.get("model_response_ids") or []
                    invocation_id = str(raw_invocation["invocation_id"])
                    root_context_limit = context_limited and raw_invocation.get("parent_invocation_id") is None
                    records.append(
                        AgentInvocation(
                            invocation_id=invocation_id,
                            activation_id=activation_id,
                            harness_session_id=harness_session_id if invocation_id == root_invocation_id else None,
                            duration_ms=duration_ms if invocation_id == root_invocation_id else None,
                            parent_invocation_id=raw_invocation.get("parent_invocation_id"),
                            spawned_by_tool_call_id=raw_invocation.get("spawned_by_tool_call_id"),
                            status="incomplete" if root_context_limit else raw_invocation.get("status", "unknown"),
                            stop_reason="context_limit" if root_context_limit else raw_invocation.get("stop_reason"),
                            # Every call goes to the configured Model Server, so a response ID identifies the call.
                            model_calls=[
                                ModelCallRef(model_ref=self.config.model_server, response_id=response_id)
                                for response_id in response_ids
                                if isinstance(response_id, str) and response_id
                            ],
                            conversation=normalize_hermes_messages(
                                (raw_invocation.get("messages") or [])[
                                    resumed_messages if invocation_id == root_invocation_id else 0 :
                                ],
                                id_prefix=invocation_id,
                            ),
                        )
                    )
                records.extend(
                    ToolCallObservation.model_validate(tool) for tool in raw_observations.get("tools") or []
                )
                records.extend(
                    ContextCompactionObservation.model_validate(
                        {
                            **compaction,
                            "model_calls": [
                                {**ref, "model_ref": self.config.model_server}
                                for ref in compaction.get("model_calls", [])
                            ],
                        }
                    )
                    for compaction in raw_observations.get("compactions") or []
                )
                return AgentObservationBundle(
                    source="hermes",
                    records=records,
                    gaps=[*gaps, *(ObservationGap.model_validate(gap) for gap in raw_observations.get("gaps") or [])],
                )
            except Exception as error:
                LOG.exception("failed to validate sandbox Hermes observations")
                return AgentObservationBundle(
                    source="hermes",
                    gaps=[
                        *gaps,
                        ObservationGap(
                            code="observation_capture_failed",
                            detail=type(error).__name__,
                        ),
                    ],
                )

        messages = (result.get("messages") or [])[resumed_messages:]
        invocation_status = (
            "failed"
            if result.get("error") or result.get("failed")
            else ("completed" if result.get("completed", True) else "incomplete")
        )
        # A run stopped at its time limit did not finish, also when it left no transcript and carries an error.
        time_limited = result.get("stop_reason") == "wall_time"
        records: list[AgentInvocation | ToolCallObservation] = [
            AgentInvocation(
                invocation_id=root_invocation_id,
                activation_id=activation_id,
                harness_session_id=harness_session_id,
                duration_ms=duration_ms,
                status="incomplete" if context_limited or time_limited else invocation_status,
                stop_reason="context_limit" if context_limited else result.get("stop_reason"),
                conversation=normalize_hermes_messages(messages),
            )
        ]
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            for tool_call in message.get("tool_calls") or []:
                function = tool_call.get("function") if isinstance(tool_call, dict) else None
                if not isinstance(function, dict):
                    continue
                records.append(
                    ToolCallObservation(
                        invocation_id=root_invocation_id,
                        tool_call_id=str(tool_call.get("id") or ""),
                        tool_name=str(function.get("name") or ""),
                        timing_source="harness",
                        status="completed",
                    )
                )
        return AgentObservationBundle(source="hermes", records=records, gaps=gaps)

    def _worker_payload(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        agent_session_id: str,
        rollout_id: str | None,
        mcp_accesses: list[MCPToolAccess],
        task_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        params = self._conversation_params(body)
        granted = [access.name for access in mcp_accesses]
        # The task's own servers are required, as the task declares them for its tools.
        task_servers = list(task_mcp_servers(task_context or {}))
        server_names = [*granted, *(name for name in task_servers if name not in granted)]
        required = [access.name for access in mcp_accesses if access.required]
        required += [name for name in task_servers if name not in required]
        enabled_toolsets = self.config.enabled_toolsets
        if enabled_toolsets is not None:
            # A restricted tool list would otherwise hide the tools this episode was granted or the task brings.
            enabled_toolsets = [*enabled_toolsets, *server_names]
            if task_skills_dir(task_context or {}) is not None and "skills" not in enabled_toolsets:
                enabled_toolsets.append("skills")
        return {
            "gzip_requests_enabled": self.config.gzip_requests_enabled,
            "agent_session_id": agent_session_id,
            "chat_template_kwargs_enabled": self.config.chat_template_kwargs_enabled,
            "retain_inline_tokens_on_tool_id_change": self.config.retain_inline_tokens_on_tool_id_change,
            "config_yaml": self._build_config(mcp_accesses, task_context),
            "disabled_toolsets": self.config.disabled_toolsets,
            "enabled_toolsets": enabled_toolsets,
            "mcp_servers": server_names,
            "required_mcp_servers": required,
            **params,
            "max_turns": self.config.max_turns,
            "model": self._model_name(),
            # The sandbox reaches the Model Server directly; the rollout prefix keeps its calls correlated.
            "model_base_url": self.resolve_model_base_url(self.config.model_server.name, rollout_id),
            # Compression keeps its own sampling; the configured capture/selection policy determines whether its
            # generated summary is trained.
            "compression_model_base_url": self.resolve_model_base_url(
                self.config.model_server.name, rollout_id, trained=False
            ),
            "terminal_timeout": self.config.terminal_timeout,
        }

    async def _run_sandbox_episode(
        self,
        *,
        body: NeMoGymResponseCreateParamsNonStreaming,
        agent_session_id: str,
        state: HermesSandboxSession,
        activation_id: int | None = None,
        timeout: float | None = None,
    ) -> AgentEpisode:
        """Run one Hermes process in the session's sandbox.

        With ``activation_id`` (a continued session) Hermes starts from the conversation the previous activation
        left, with the first activation's system message, and the response holds only this activation's output.
        """
        mcp_accesses = [
            access for access in self.effective_tool_accesses(state.request) if isinstance(access, MCPToolAccess)
        ]
        payload = self._worker_payload(
            body,
            agent_session_id=agent_session_id,
            rollout_id=state.request.episode_id.capture_key,
            mcp_accesses=mcp_accesses,
            task_context=state.task_context,
        )
        root_invocation_id = "root"
        resumed_messages = 0
        if activation_id is not None:
            root_invocation_id = _activation_invocation_id(activation_id)
            payload["invocation_id"] = root_invocation_id
            payload["harness_session_id"] = state.harness_session_id
            payload["hermes_home"] = f"{state.session.root_dir}/hermes-home"
            if activation_id == 1:
                state.system_message = payload["system_message"]
            elif state.conversation is None:
                # Running without the earlier turns would answer a different conversation than the user's.
                raise AgentSessionConflictError("The previous Hermes activation left no conversation to continue")
            else:
                resumed_messages = len(state.conversation)
                payload["history"] = [*state.conversation, *payload["history"]]
                payload["system_message"] = state.system_message
        if timeout is None:
            timeout = self._agent_timeout_sec(body)
        timed_out = False
        ended_failure: NgFailureEvent | None = None
        started = monotonic()
        try:
            output = await state.execute(
                payload,
                timeout=timeout,
                close_timeout=self.config.session_close_timeout_seconds,
            )
        except TimeoutError:
            # The in-sandbox supervisor normally stops Hermes at the deadline and the runner writes its
            # wall_time transcript. If even the supervisor overran, a captured transcript is still a
            # scored timeout outcome, but only with evidence that the agent deadline passed: providers
            # raise TimeoutError for transport failures too, and an early one with a saved transcript is
            # an infrastructure failure, not a wall-time result. An overrun that left nothing behind
            # stays an infrastructure failure as well.
            artifacts = state.session.artifacts
            if not isinstance(artifacts, dict) or not isinstance(artifacts.get("result"), dict):
                raise
            elapsed = monotonic() - started
            if not _agent_deadline_passed(artifacts["result"], elapsed=elapsed, timeout=timeout):
                LOG.warning(
                    "Hermes session %s hit a provider timeout after %.0fs of a %ss budget; keeping the failure",
                    agent_session_id,
                    elapsed,
                    timeout,
                )
                raise
            LOG.warning(
                "Hermes session %s exceeded its %ss budget; returning the partial transcript",
                agent_session_id,
                timeout,
            )
            timed_out = True
            output = artifacts
        except Exception as error:
            # A Hermes process that ran and ended without its output is returned with its cause, not raised.
            ended = _ended_without_output(state, error)
            if ended is None:
                raise
            LOG.warning("Hermes session %s ended without output: %s", agent_session_id, error)
            output = {"result": ended}
            # The response carries the cause for the outcome policy; this keeps the failed run itself on record
            # when that policy goes on to grade it.
            ended_failure = NgFailureEvent(
                boundary=FailureBoundary.HARNESS,
                failure_kind=self.classify_outcome(ended).failure_kind,
                failure_reason=ended["error"],
                operation=_RUN_OPERATION,
                stage="agent",
            )
        result = output.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("Hermes sandbox runner returned an invalid output")
        state.observed_failures = [
            *([ended_failure] if ended_failure is not None else []),
            *_model_call_timeout_failures(output.get("observations")),
        ]
        if timed_out:
            result = {**result, "completed": False, "interrupted": True, "stop_reason": "wall_time"}
        if activation_id is not None:
            # A timed-out runner saved only its exported messages, which hold the same turns uncompacted. A process
            # that ended without output left neither: the session keeps what it resumed, with this activation's input.
            state.conversation = _resumable_conversation(
                output.get("conversation")
                or result.get("messages")
                or [*payload["history"], {"role": "user", "content": payload["user_message"]}]
            )
        runtime = state.runtime_info
        response = self._response_from_result(
            body=body,
            result=result,
            model_name=self._model_name(),
            n_input=len(payload["history"]) + 1,
            retain_provider_failure=True,
        )
        response = self.report_outcome(response, result)
        # A run that its context window or its time limit ended is incomplete, not failed, also when Hermes
        # recorded an error while it was stopping: the work it kept is graded. ``hermes_error`` keeps the text.
        if self.classify_outcome(result).failure_kind in (MODEL_CONTEXT_LIMIT, AGENT_TIMEOUT):
            response = response.model_copy(update={"status": "incomplete", "error": None})
        # Verifiers see Gym's MCP naming; the model's own names stay in the captured model calls.
        server_names = payload["mcp_servers"]
        for item in response.output:
            if getattr(item, "type", None) == "function_call":
                item.name = _gym_mcp_tool_name(item.name, server_names)
        response.metadata = {
            **(response.metadata or {}),
            "harness_execution": "sandbox",
            AGENT_TIMEOUT_METADATA_KEY: str(timeout),
        }
        if timed_out or response.metadata.get("stop_reason") == "wall_time":
            response.metadata["hermes_error_type"] = "TimeoutError"
        if runtime is not None:
            response.metadata.update(
                harness_hostname=runtime.hostname,
                harness_pid=str(runtime.pid),
                harness_python=runtime.python or "",
            )
        observations = self._sandbox_observations(
            result,
            output.get("observations"),
            runtime_info=runtime,
            root_invocation_id=root_invocation_id,
            activation_id=activation_id,
            duration_ms=(monotonic() - started) * 1000 if activation_id is not None else None,
            resumed_messages=resumed_messages,
            harness_session_id=state.harness_session_id if activation_id is not None else None,
        )
        # Last, so an activation that fails above is recorded once, by the close.
        self._record_activation_turns(state, output.get("observations"), activation_id=activation_id)
        return AgentEpisode(response=response, observations=observations)

    def _validate_request(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
    ) -> NeMoGymResponseCreateParamsNonStreaming:
        """Validate once at the HTTP boundary, identically for host and sandbox execution."""
        if body.model is not None and body.model != self._model_name():
            raise HTTPException(422, "Hermes request model must match the configured model")
        if body.max_output_tokens is not None:
            raise HTTPException(
                422,
                "Hermes does not support the total max_output_tokens budget; "
                "configure max_tokens for a per-model-call limit instead",
            )
        supported = {"input", "instructions", "temperature", "model"}
        # Fail closed for new schema fields instead of silently accepting unimplemented controls.
        for name, field in type(body).model_fields.items():
            if name in supported:
                continue
            value = getattr(body, name)
            if name in ("stream", "background") and value is False:
                continue  # Explicit synchronous, non-streaming execution is supported.
            if name == "metadata" and value and set(value) <= {AGENT_TIMEOUT_METADATA_KEY}:
                continue  # Task rows carry the agent's wall-clock budget; the activation honours it.
            if value != field.get_default(call_default_factory=True):
                raise HTTPException(422, f"Hermes does not support request field {name}")
        body = body.model_copy(deep=True)
        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]
        roles = [getattr(item, "role", None) for item in body.input]
        conversation_roles = roles[1:] if roles and roles[0] == "system" else roles
        if (
            not conversation_roles
            or conversation_roles[-1] != "user"
            or any(role not in ("user", "assistant") for role in conversation_roles)
        ):
            raise HTTPException(422, "Hermes accepts user/assistant history ending with a user message")
        for item in body.input:
            if isinstance(item.content, str):
                continue
            for part in item.content:
                part_type = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
                if part_type in ("input_text", "output_text"):
                    continue
                if part_type != "input_image":
                    raise HTTPException(422, f"Hermes does not support content part {part_type!r}")
                if item.role != "user":
                    raise HTTPException(422, "Hermes accepts images only in user messages")
                uri = part.get("image_url") if isinstance(part, dict) else getattr(part, "image_url", None)
                if not isinstance(uri, str):
                    raise HTTPException(422, "Hermes input_image must hold a base64 data URI")
                try:
                    uri = MediaFile.from_data_uri(uri).to_data_uri()
                except UnsupportedContentError as error:
                    raise HTTPException(422, f"Hermes: {error}") from error
                # Normalize the MIME label to the image bytes without mutating the caller's request.
                if isinstance(part, dict):
                    part["image_url"] = uri
                else:
                    part.image_url = uri
        return body

    def _agent_timeout_sec(self, body: NeMoGymResponseCreateParamsNonStreaming) -> float:
        """This episode's wall-clock budget: the task's agent timeout, capped by the server's ceiling."""
        return resolve_agent_timeout(body.metadata, ceiling=self.config.sandbox_runner_timeout_seconds)

    def _conversation_params(self, body: NeMoGymResponseCreateParamsNonStreaming) -> dict[str, Any]:
        user_message, history, input_system = _split_input_to_user_and_history(body.input)
        return {
            "user_message": user_message,
            "history": history,
            "system_message": "\n\n".join(
                part for part in (self.config.system_prompt, body.instructions, input_system) if part
            )
            or None,
            "temperature": body.temperature if body.temperature is not None else self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

    def _response_from_result(
        self,
        *,
        body: NeMoGymResponseCreateParamsNonStreaming,
        result: dict[str, Any],
        model_name: str,
        hermes_source: str = HERMES_SOURCE,
        interrupted_by_dispatch: bool = False,
        n_input: int = 0,
        retain_provider_failure: bool = False,
    ) -> NeMoGymResponse:
        # The pinned Hermes marks provider/API failures with `failed`, but model-limit and
        # invalid-tool outcomes with `partial`. Keep those partial patches gradable. Its model-caused
        # `failed` outcomes are context overflow and output truncation (by `failure_reason`) and a terminal
        # rejection of the request by the model endpoint (HTTP 400, 413, 422): all reach the verifier unmasked.
        failed = bool(result.get("failed")) and not _is_model_limit_ending(result)
        rejection_status = _model_rejection_status(result.get("error")) if failed else None
        provider_failed = failed and rejection_status is None
        if provider_failed and not retain_provider_failure:
            raise RuntimeError(f"Hermes agent failed: {result.get('error') or 'unknown provider/API failure'}")

        messages = result.get("messages") or []
        output_items = _trajectory_to_output_items(messages, n_input)
        has_assistant_message = any(
            getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant"
            for item in output_items
        )
        if not has_assistant_message:
            LOG.warning(
                "Hermes agent ended without an assistant message. Padding empty assistant message: error=%r",
                result.get("error"),
            )
            last_valid = next(
                (
                    message
                    for message in reversed(messages)
                    if isinstance(message, dict)
                    and message.get("role") == "assistant"
                    and message.get("generation_token_ids")
                ),
                None,
            )
            output_items.append(
                NeMoGymResponseOutputMessageForTraining(
                    id=f"msg_{uuid4().hex}",
                    content=[NeMoGymResponseOutputText(text=result.get("error") or "", annotations=[])],
                    role="assistant",
                    status="completed",
                    type="message",
                    prompt_token_ids=last_valid["prompt_token_ids"] if last_valid else [],
                    generation_token_ids=last_valid["generation_token_ids"] if last_valid else [],
                    generation_log_probs=(last_valid.get("generation_log_probs") if last_valid else None) or [],
                    routed_experts=last_valid.get("routed_experts") if last_valid else None,
                )
            )

        agent_completed = bool(result.get("completed", True))
        was_interrupted = bool(result.get("interrupted")) or interrupted_by_dispatch
        harness_error = result.get("error")
        agent_failed = bool(harness_error) or bool(result.get("failed"))
        metadata: dict[str, str] = {
            "interrupted": "true" if was_interrupted else "false",
            "failed": "true" if result.get("failed") else "false",
            "partial": "true" if result.get("partial") else "false",
        }
        revision = hermes_source.rsplit("@", 1)[-1]
        if re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            metadata["hermes_commit"] = revision.lower()
        if isinstance(result.get("api_calls"), int):
            metadata["turns"] = str(result["api_calls"])
        if result.get("stop_reason"):
            metadata["stop_reason"] = str(result["stop_reason"])
        if harness_error:
            metadata["hermes_error"] = str(harness_error)[:2000]

        if provider_failed:
            metadata["provider_failed"] = "true"
            harness_error = harness_error or "unknown provider/API failure"
        if rejection_status is not None:
            metadata["model_rejected"] = str(rejection_status)
        response_error = None
        if harness_error:
            from openai.types.responses import ResponseError  # pyright: ignore[reportMissingImports]

            response_error = ResponseError(code="server_error", message=str(harness_error)[:2000])

        terminal_response_id = result.get("terminal_response_id")
        if not isinstance(terminal_response_id, str) or not terminal_response_id.strip():
            terminal_response_id = None
        return NeMoGymResponse(
            id=terminal_response_id or f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=model_name,
            object="response",
            output=output_items,
            status="failed" if agent_failed else ("completed" if agent_completed else "incomplete"),
            error=response_error,
            metadata=metadata,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            usage=_usage_from_result(result),
        )

    async def _create_response(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        rollout_id: Optional[str] = None,
        observation_collector: Optional[Callable[[AgentObservationBundle], None]] = None,
    ) -> NeMoGymResponse:
        if self.config.gzip_requests_enabled:
            raise HTTPException(
                422, "Hermes requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
            )
        if (body.metadata or {}).get(AGENT_TIMEOUT_METADATA_KEY) is not None:
            LOG.warning("Hermes host execution does not bound the run by %s", AGENT_TIMEOUT_METADATA_KEY)
        payload = self._worker_payload(body, agent_session_id=uuid4().hex, rollout_id=rollout_id, mcp_accesses=[])
        payload["terminal_backend"] = self.config.terminal_backend
        payload["api_key"] = self.config.api_key or os.environ.get("OPENAI_API_KEY", "gym")  # pragma: allowlist secret
        worker, interrupted = await self._run_host_worker(payload)
        result = worker["result"]
        for failure in _model_call_timeout_failures(worker.get("observations")):
            observe_failure(failure)
        if observation_collector is not None:
            try:
                observations = self._sandbox_observations(
                    result,
                    worker.get("observations"),
                    runtime_info=parse_runtime_info(worker.get("runtime")),
                )
            except Exception:
                LOG.exception("Unable to project Hermes worker observations")
                observations = AgentObservationBundle(
                    source="hermes", gaps=[ObservationGap(code="observation_capture_failed")]
                )
            try:
                observation_collector(observations)
            except Exception:
                LOG.exception("Unable to return Hermes observations")
        return self._response_from_result(
            body=body,
            result=result,
            model_name=self._model_name(),
            hermes_source=bundled_host_source() or HERMES_SOURCE,
            interrupted_by_dispatch=interrupted,
            n_input=len(payload["history"]) + 1,
            retain_provider_failure=True,
        )

    async def _run_host_worker(self, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        python = await asyncio.to_thread(host_python)
        runner = Path(__file__).with_name("sandbox_runner.py")
        self._ensure_sigterm_handler()
        with tempfile.TemporaryDirectory(prefix="gym-hermes-") as directory:
            # The model's terminal tools must not be able to overwrite the training result file.
            # Use an inherited private pipe for the host response. Sandbox sessions use their file-exchange API.
            process = await asyncio.create_subprocess_exec(
                str(python),
                "-E",
                "-s",
                str(runner),
                "--host",
                directory,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            self.active_agents.add(process)
            try:
                output, _ = await process.communicate(json.dumps(payload).encode())
            finally:
                self.active_agents.discard(process)
                interrupted = id(process) in self.interrupted_agents
                self.interrupted_agents.discard(id(process))
                if process.returncode is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await process.wait()
            if not output:
                raise RuntimeError(f"Hermes worker exited with status {process.returncode} without a response")
            worker = json.loads(output)
            if process.returncode:
                raise RuntimeError(f"Hermes worker failed ({worker.get('error_type')}): {worker.get('error')}")
        return worker, interrupted

    async def responses(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        agent_session_id = self._agent_session_id_from_request(request)
        if (
            isinstance(agent_session_id, str)
            and self._require_agent_session(agent_session_id).request.continuation is not None
        ):
            continued = self._require_agent_session(agent_session_id)
            # The base validates the delta, binds its activation index and replays a retried one.
            try:
                return await self.activate_agent_session(request, body)
            finally:
                # Every request that waited for the activation, the first and each replay, reports what it observed.
                for failure in continued.observed_failures:
                    observe_failure(failure)
        body = self._validate_request(body)
        path_params = getattr(request, "path_params", None)
        rollout_id = path_params.get("rollout_id") if isinstance(path_params, Mapping) else None
        if isinstance(agent_session_id, str):
            if not isinstance(rollout_id, str):
                raise AgentSessionConflictError("Agent sessions require an attempt-qualified rollout path")
            state = self._require_agent_session(agent_session_id)
            if state.request.episode_id.capture_key != rollout_id:
                raise AgentSessionConflictError("Agent-session episode_id does not match the rollout route")
            if state.task is None:
                # No await until the task and its immutable request binding are installed.
                state.activation_request = body.model_copy(deep=True)

                async def activate() -> NeMoGymResponse:
                    async with self.sem:
                        episode = await self._run_sandbox_episode(
                            body=body,
                            agent_session_id=agent_session_id,
                            state=state,
                        )
                        state.observations = episode.observations
                        return episode.response

                state.task = asyncio.create_task(activate())
            elif body != state.activation_request:
                raise AgentSessionConflictError(
                    "Hermes sandbox sessions support one activation; retry the same request"
                )
            assert state.task is not None
            # A disconnected HTTP waiter must not cancel the shared activation. Session close
            # owns cancellation; identical retries join this task or replay its result/error.
            try:
                return (await asyncio.shield(state.task)).model_copy(deep=True)
            finally:
                # Every request that waited for the activation, the first and each replay, reports what it observed.
                for failure in state.observed_failures:
                    observe_failure(failure)
        if not isinstance(rollout_id, str):
            return await self._create_response(body)
        episode = await self._create_episode(body, rollout_id=rollout_id)
        return episode.response.model_copy(
            update={_INTERNAL_OBSERVATIONS_KEY: episode.observations.model_dump(mode="json")}
        )

    async def _create_episode(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        rollout_id: str,
    ) -> AgentEpisode:
        observations: Optional[AgentObservationBundle] = None

        def collect(bundle: AgentObservationBundle) -> None:
            nonlocal observations
            observations = bundle

        response = await self._create_response(
            body,
            rollout_id=rollout_id,
            observation_collector=collect,
        )
        if observations is None:
            observations = AgentObservationBundle(
                source="hermes",
                gaps=[ObservationGap(code="observation_capture_failed")],
            )
        observations.gaps.append(
            ObservationGap(
                code=(
                    "no_sandbox_runtime"
                    if self.config.terminal_backend == "local"
                    else "sandbox_observation_unavailable"
                ),
                detail=(
                    None
                    if self.config.terminal_backend == "local"
                    else f"terminal_backend={self.config.terminal_backend}"
                ),
            )
        )
        return AgentEpisode(response=response, observations=observations)

    async def run(self, request: Request, body: HermesAgentRunRequest) -> HermesAgentVerifyResponse:
        if self._agent_session_id_from_request(request) is not None:
            raise AgentSessionConflictError("Use the agent session responses and close routes")
        if self.config.gzip_requests_enabled:
            raise HTTPException(
                422, "Hermes requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
            )
        if self.config.resources_server is None:
            raise HTTPException(422, "Hermes /run requires resources_server; use Environment Server /run for sessions")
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
            raw_observations = (
                agent_resp_json.pop(_INTERNAL_OBSERVATIONS_KEY, None) if rollout_id is not None else None
            )
            observations = (
                AgentObservationBundle.model_validate(raw_observations) if isinstance(raw_observations, dict) else None
            )

            verify_resp = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path="/verify",
                json=body.model_dump() | {"response": agent_resp_json},
                cookies=cookies,
            )
            await raise_for_status(verify_resp)
            verify_json = await get_response_json(verify_resp)

            gym_resp = NeMoGymResponse.model_validate(agent_resp_json)
            turns = sum(
                1
                for item in gym_resp.output
                if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant"
            )
            last = gym_resp.output[-1] if gym_resp.output else None
            naturally = getattr(last, "type", None) == "message" and getattr(last, "role", None) == "assistant"

            result = verify_json | {"turns_used": turns, "finished_naturally": naturally}
            if (gym_resp.metadata or {}).get("provider_failed") == "true":
                # Keep the verifier result and evidence without admitting an
                # infrastructure failure into benchmark or training scores.
                result.update(
                    mask_sample=True,
                    failure_kind="agent_request_failed",
                    failure_reason=gym_resp.error.message if gym_resp.error else "Hermes provider failure",
                    finished_naturally=False,
                )
            if observations is not None:
                result["ng_agent_observations"] = observations.model_dump(mode="json")
            return HermesAgentVerifyResponse.model_validate(result)


if __name__ == "__main__":
    HermesAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = HermesAgent.run_webserver()  # noqa: F401
