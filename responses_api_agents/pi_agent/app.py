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
import copy
import json
import logging
import os
import re
import shlex
import shutil
from asyncio import Semaphore
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from time import monotonic, time
from typing import Any, ClassVar, Literal, Optional
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from nemo_gym.agents import (
    AGENT_TIMEOUT_METADATA_KEY,
    HARNESS_COMMAND_NOT_STARTED,
    HARNESS_RUNNER_FAILED,
    HARNESS_RUNNER_FILE,
    HARNESS_RUNNER_SCRIPT,
    REQUEST_GZIP_SCRIPT,
    AgentCloseSessionResponse,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    Body,
    SandboxLogsDir,
    SandboxNetworkAccess,
    SandboxSession,
    SimpleResponsesAPIAgent,
    resolve_agent_timeout,
    restrict_sandbox_network,
)
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import ModelServerRef, ResourcesServerRef, get_global_config_dict
from nemo_gym.core import (
    AGENT_TIMEOUT,
    MODEL_CONTEXT_LIMIT,
    MODEL_OUTPUT_LIMIT,
    MODEL_REQUEST_ERROR,
    MODEL_TRANSPORT_ERROR,
    MediaFile,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseReasoningItem,
    NeMoGymResponseUsage,
    UnsupportedContentError,
    current_model_call_reasoning_effort,
    current_model_call_sampling,
    split_text_and_media,
)
from nemo_gym.models import CaptureStore, ChatCompletionsConverter
from nemo_gym.rollouts import (
    await_model_call_capture_quiescence,
    model_call_capture_dirs_from_config,
    read_available_model_call_records,
)
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxSpec,
    SandboxStatus,
    create_provider,
    media_path,
    resolve_provider_config,
)
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse, MCPToolAccess, ToolAccess
from nemo_gym.trajectory import (
    AgentEpisode,
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ModelCallRecord,
    ModelCallRef,
    ObservationGap,
    ToolCallObservation,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.pi_agent.sandbox import PiSandboxSession
from responses_api_agents.pi_agent.setup_pi import ensure_pi, read_pi_version


LOG = logging.getLogger(__name__)
MCP_SETUP_ERROR_EXIT_CODE = 78  # Must match gym_mcp.mjs (EX_CONFIG).
# gym_mcp.mjs names each tool `<grant>_<tool>` and allows at most 64 of these characters.
_MCP_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]{1,62}")
_INTERNAL_OBSERVATIONS_KEY = "_ng_agent_observations"
# Provider compat flags for a generated Gym provider; provider_compat overrides them.
_DEFAULT_PROVIDER_COMPAT = {"supportsDeveloperRole": False, "supportsReasoningEffort": False}
# Environment the sandbox adapter sets itself; sandbox_env may not replace it.
_MANAGED_SANDBOX_ENV = frozenset({"PI_CODING_AGENT_DIR"})
# Transient model-endpoint failures in Pi's report of its last model call's error (after Pi's own retries), as
# Pi's retry classifier names them: such a run is retried, never graded. Matched against the provider's message
# only, never against the adapter's own process-exit text.
_MODEL_ENDPOINT_ERROR = re.compile(
    r"\b(429|500|502|503|504|524)\b|overloaded|rate.?limit|too many requests|service.?unavailable|"
    r"server.?error|internal.?error|provider.?returned.?error|network.?error|connection.?(error|refused|"
    r"lost|reset)|other side closed|fetch failed|upstream.?connect|reset before headers|socket hang up|"
    r"socket connection was closed|timed? ?out|terminated|ended without",
    re.IGNORECASE,
)
_LIVENESS_TIMEOUT_S = 60.0


def _reported_model_error(assistant: Mapping[str, Any], cleanup: Mapping[str, Any], *, will_retry: bool) -> bool:
    """Recognize the pinned Pi's final agent_end error report without hiding worker or cleanup failures."""
    return (
        cleanup["return_code"] == 0
        and not cleanup["timed_out"]
        and not cleanup["error"]
        and assistant.get("stopReason") == "error"
        and not will_retry
    )


def _ends_on_finish_tool(messages: list[Any]) -> bool:
    """True when the run's last assistant turn stopped for tool use and called only finish tools that succeeded.

    gym_mcp.mjs marks those results terminal. Pi ends a run after a tool batch only when every result in it
    is terminal, so no assistant message follows them.
    """
    results = []
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            return (
                message.get("stopReason") == "toolUse"
                and bool(results)
                and all(
                    isinstance(result.get("details"), dict)
                    and result["details"].get("terminal") is True
                    and not result.get("isError")
                    for result in results
                )
            )
        if message.get("role") == "toolResult":
            results.append(message)
    return False


def _was_still_working(events: list[tuple[float, dict[str, Any]]]) -> bool:
    """True when the run had not ended and had submitted nothing, so a stop at its deadline is a timeout.

    A finish tool call that succeeded is a submission; gym_mcp.mjs marks only those results terminal. Pi reports each
    call's result when the call ends, but the turn's tool results only after all of the turn's calls end, so a finish
    call batched with a slower tool shows only in the former. A run whose last reply stopped (`stop` or `length`)
    without a tool call has ended, and the deadline then cut only Pi's compaction call after the run, unless Pi
    compacts to retry the `length` reply, as it may for a reply it counts as a context overflow or one cut below the
    output cap.
    """
    if any(
        event.get("type") == "tool_execution_end"
        and isinstance(event.get("result"), dict)
        and isinstance(event["result"].get("details"), dict)
        and event["result"]["details"].get("terminal") is True
        for _, event in events
    ):
        return False
    replies = [
        index
        for index, (_, event) in enumerate(events)
        if event.get("type") == "message_end"
        and isinstance(event.get("message"), dict)
        and event["message"].get("role") == "assistant"
    ]
    if not replies:
        return True
    last = events[replies[-1]][1]["message"]
    # Pi keeps a provider's `stop` for a reply with tool calls, and then runs them.
    called_tools = any(isinstance(part, dict) and part.get("type") == "toolCall" for part in last.get("content") or [])
    # Pi recovers a `length` reply it counts as a context overflow, or one cut below the output cap, by compacting
    # (reason `overflow`) and retrying it. Pi never retries a `stop` reply, so its compaction for an overflow after
    # one runs after the run has ended.
    recovering = last.get("stopReason") == "length" and any(
        event.get("type") == "compaction_start" and event.get("reason") == "overflow"
        for _, event in events[replies[-1] + 1 :]
    )
    return called_tools or recovering or last.get("stopReason") not in ("stop", "length")


def _gym_mcp_tool_name(name: str, server_names: list[str]) -> str:
    """Rename gym_mcp.mjs' ``<server>_<tool>`` to Gym's ``mcp__<server>__<tool>``, which Gym strips before verify.

    `server_names` must not hold a name that starts with another one and ``_`` (`_mcp_grant_problems` leaves such
    grants out), so at most one name matches.
    """
    for server in server_names:
        if name.startswith(f"{server}_"):
            return f"mcp__{server}__{name[len(server) + 1 :]}"
    return name


def _mcp_grant_problems(accesses: list[ToolAccess]) -> dict[str, str]:
    """Return a dict of grant name to reason for each of the episode's MCP grants that Pi cannot use.

    gym_mcp.mjs names each tool `<grant>_<tool>`, so the tools of two grants whose names differ by a `_<suffix>`
    could not be told apart. Of such a pair, an optional grant is always listed, and a required one only when the
    other is required too. Seeding refuses the required grants listed here; activation leaves out the optional ones.
    """
    grants = [access for access in accesses if isinstance(access, MCPToolAccess)]
    problems = {
        grant.name: "its name is not 1 to 62 letters, digits, '-' and '_'"
        for grant in grants
        if not _MCP_SERVER_NAME.fullmatch(grant.name)
    }
    named = [grant for grant in grants if grant.name not in problems]
    for grant in named:
        for other in named:
            overlap = grant.name.startswith(f"{other.name}_") or other.name.startswith(f"{grant.name}_")
            if overlap and (not grant.required or other.required):
                problems[grant.name] = f"its tools could not be told apart from those of grant {other.name}"
    return problems


def _gym_mcp_gaps(events: list[tuple[float, dict[str, Any]]]) -> list[ObservationGap]:
    """Observation gaps for the Gym MCP servers gym_mcp.mjs skipped or could not set up."""
    gaps = []
    for _, event in events:
        if event.get("type") == "ng_gym_mcp_server_skipped":
            gaps.append(
                ObservationGap(code="mcp_server_skipped", detail=f"{event.get('server')}: {event.get('error')}")
            )
        elif event.get("type") == "ng_gym_mcp_setup_failed":
            gaps.append(ObservationGap(code="mcp_setup_failed", detail=str(event.get("error") or "")))
    return gaps


def _merge_settings(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge Pi settings.json entries; override wins."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _merge_settings(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _pi_thinking(effort: str) -> str:
    return "off" if effort == "none" else effort


def _require_pi_max_effort(version: str) -> None:
    # Pi is an npm package: build metadata has no precedence and prereleases precede the matching release.
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)(-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?", version)
    if match:
        release = tuple(int(part) for part in match.group(1, 2, 3))
        if release > (0, 80, 6) or (release == (0, 80, 6) and match[4] is None):
            return
    raise HTTPException(422, f"A row requesting max reasoning effort requires Pi 0.80.6 or later. Got: {version}")


def _sandbox_prepare_command(directory: str, extra_directories: tuple[str, ...] = ()) -> str:
    # Keep the bootstrap POSIX sh: Bash must exist before its installer can run.
    bootstrap = """set -eu
set --
command -v bash >/dev/null 2>&1 || set -- "$@" bash
if [ "$#" -gt 0 ]; then
    [ "$(id -u)" = 0 ] || { echo "Pi in the task sandbox requires $*: preinstall these tools or use a root image." >&2; exit 1; }
    if command -v apk >/dev/null 2>&1; then
        apk add --no-cache "$@"
    elif command -v apt-get >/dev/null 2>&1; then
        apt-get update
        DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
    else
        echo "Pi in the task sandbox requires $*: preinstall these tools (automatic installation requires apt-get or apk)." >&2
        exit 1
    fi
fi
"""
    paths = " ".join(shlex.quote(path) for path in (directory + "/home/.pi/agent", *extra_directories))
    return bootstrap + f"mkdir -p {paths}"


def _compaction_usage(event: Mapping[str, Any]) -> dict[str, int]:
    """The usage Pi reports for the summary call of a compaction that ran, as non-negative integers.

    A compaction that an extension supplied, that failed, or that was aborted reports none, which counts as zero. A
    summary call the backend served without cache details reports a zero ``cacheRead``, which leaves the cached
    tokens of the run's other calls as they are.
    """
    result = event.get("result")
    usage = result.get("usage") if isinstance(result, Mapping) else None
    usage = usage if isinstance(usage, Mapping) else {}
    return {
        key: value if type(value := usage.get(key)) is int and value > 0 else 0
        for key in ("input", "output", "cacheRead")
    }


def parse_pi_events(stdout: str | bytes) -> tuple[list[Any], dict[str, int | None]]:
    if isinstance(stdout, bytes):
        stdout = stdout.decode(errors="replace")
    output_items: list[Any] = []
    input_tokens = 0
    output_tokens = 0
    # Unknown until every assistant message reports a positive cacheRead; see the loop below.
    cached_tokens: int | None = None
    cache_measured = True

    for line in stdout.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "compaction_end":
            # Pi makes a compaction's summary call outside any assistant message and reports its usage here.
            usage = _compaction_usage(event)
            input_tokens += usage["input"] + usage["cacheRead"]
            output_tokens += usage["output"]
            if cache_measured and usage["cacheRead"]:
                cached_tokens = (cached_tokens or 0) + usage["cacheRead"]
            continue
        if event.get("type") != "message_end":
            continue
        message = event.get("message") or {}
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, list):
            continue

        if role == "assistant":
            usage = message.get("usage") or {}
            if not isinstance(usage, dict):
                usage = {}
            cache_read = usage.get("cacheRead")
            input_tokens += int(usage.get("input") or 0)
            if type(cache_read) is int and cache_read >= 0:
                input_tokens += cache_read
            # Pi also emits zero when backend cache details are absent; zero has no measured provenance.
            if type(cache_read) is not int or cache_read <= 0:
                cache_measured = False
            elif cache_measured:
                cached_tokens = (cached_tokens or 0) + cache_read
            output_tokens += int(usage.get("output") or 0)
            texts = [b["text"] for b in content if isinstance(b, dict) and (b.get("text") or "").strip()]
            if texts:
                # Match the other adapters: reasoning belongs in reasoning items,
                # not in the final text consumed by benchmark verifiers.
                output_items.extend(
                    ChatCompletionsConverter(return_token_id_information=False).postprocess_assistant_message_dict(
                        {"role": "assistant", "content": "\n".join(texts)}
                    )
                )
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "toolCall":
                    continue
                args = block.get("arguments")
                arguments = json.dumps(args) if isinstance(args, (dict, list)) else str(args or "")
                call_id = block.get("id") or f"call-{uuid4().hex[:8]}"
                output_items.append(
                    NeMoGymResponseFunctionToolCall(
                        arguments=arguments,
                        call_id=call_id,
                        name=block.get("name", ""),
                        type="function_call",
                        id=call_id,
                        status="completed",
                    )
                )

        elif role == "toolResult":
            call_id = message.get("toolCallId", "")
            result_text = "".join(
                b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
            )
            output_items.append(
                NeMoGymFunctionCallOutput(
                    type="function_call_output",
                    call_id=call_id,
                    output=result_text,
                    status="completed",
                )
            )

    return output_items, {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens if cache_measured else None,
    }


def _parse_recorded_events(raw: str) -> list[tuple[float, dict[str, Any]]]:
    """Read the runner's ``[seen_at, event]`` lines, skipping any it kept that are not valid records."""
    events = []
    # JSONL: split on "\n" only; str.splitlines() would also split inside strings on U+2028/U+0085.
    for line in raw.split("\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            record = None
        if (
            isinstance(record, list)
            and len(record) == 2
            and type(record[0]) in (int, float)
            and isinstance(record[1], dict)
        ):
            events.append((float(record[0]), record[1]))
        else:
            LOG.warning("Skipping malformed Pi event record")
    return events


async def _read_pi_stdout(stream: asyncio.StreamReader) -> tuple[str, list[tuple[float, dict[str, Any]]]]:
    lines: list[str] = []
    events: list[tuple[float, dict[str, Any]]] = []

    def consume(line: bytes) -> None:
        observed_at = time()
        text = line.decode(errors="replace")
        lines.append(text)
        try:
            event = json.loads(text)
        except (json.JSONDecodeError, RecursionError):
            return
        if isinstance(event, dict):
            events.append((observed_at, event))

    pending = bytearray()
    while chunk := await stream.read(64 * 1024):
        pending.extend(chunk)
        while (newline := pending.find(b"\n")) >= 0:
            consume(bytes(pending[: newline + 1]))
            del pending[: newline + 1]
    if pending:
        consume(bytes(pending))
    return "".join(lines), events


def _served_terminal_response_id(events: Sequence[tuple[float, Mapping[str, Any]]]) -> str | None:
    """The served response ID of Pi's last reply that produced output, or ``None`` when that reply names none.

    Pi reports each model call's ``responseId`` on the assistant message's ``message_end`` event. A reply produced
    output when ``parse_pi_events`` makes an item of it (text, reasoning split from ``<think>`` text, or a tool call),
    failed and aborted replies included, or when it has a thinking part. The sandbox path keeps that part as
    reasoning; the local path drops it but still names the call, such as one cut off by ``length``. A reply with none
    of these, such as a failed attempt that received nothing or an empty reply, is skipped. Pi's compaction summary
    call emits no assistant message, so it is never named.
    """
    for _, event in reversed(events):
        message = event.get("message")
        if (
            event.get("type") == "message_end"
            and isinstance(message, Mapping)
            and message.get("role") == "assistant"
            and (
                parse_pi_events(json.dumps(event))[0]
                or any(
                    isinstance(part, Mapping) and part.get("type") == "thinking" and part.get("thinking")
                    for part in message.get("content") or []
                )
            )
        ):
            response_id = message.get("responseId")
            return response_id if isinstance(response_id, str) and response_id else None
    return None


def _build_pi_observations(
    events: list[tuple[float, dict[str, Any]]],
    invocation_id: str,
    model_ref: Optional[ModelServerRef],
    conversation: list[Any],
    *,
    transcript_available: bool = True,
    capture_correlated: bool = False,
) -> AgentObservationBundle:
    def gap(code: str, detail: Optional[str] = None) -> ObservationGap:
        return ObservationGap(code=code, invocation_id=invocation_id, detail=detail)

    gaps = [gap("subagent_hierarchy_unavailable")]
    if not transcript_available:
        gaps.append(gap("agent_transcript_unavailable"))
    model_calls: list[ModelCallRef] = []
    model_call_join_missing = False
    starts: dict[str, tuple[float, Optional[str]]] = {}
    tools: dict[str, ToolCallObservation] = {}
    compaction_start: Optional[tuple[float, Optional[str], Optional[ModelCallRef]]] = None
    compactions: list[ContextCompactionObservation] = []
    compactions_waiting_for_call: list[ContextCompactionObservation] = []
    last_model_call: Optional[ModelCallRef] = None
    invocation_status = "unknown"

    for observed_at, event in events:
        event_type = event.get("type")
        message = event.get("message")
        call_id = event.get("toolCallId")
        tool_name = event.get("toolName")
        tool_name = tool_name if isinstance(tool_name, str) and tool_name else None

        if event_type == "message_end" and isinstance(message, dict) and message.get("role") == "assistant":
            response_id = message.get("responseId")
            if model_ref is not None and isinstance(response_id, str) and response_id:
                last_model_call = ModelCallRef(model_ref=model_ref, response_id=response_id)
                model_calls.append(last_model_call)
            else:
                last_model_call = None
                model_call_join_missing = True
            for compaction in compactions_waiting_for_call:
                compaction.after_model_call = last_model_call
                if last_model_call is None:
                    gaps.append(gap("compaction_after_model_call_unavailable"))
            compactions_waiting_for_call.clear()
        elif event_type == "_ng_process_exit":
            # Appended by the adapter after draining stdout, so a partial
            # assistant answer cannot hide a CLI failure or enclosing timeout.
            if event.get("timed_out"):
                invocation_status = "incomplete"
            elif event.get("return_code") not in (0, None):
                invocation_status = "failed"
        elif event_type == "agent_end":
            terminal_messages = event.get("messages")
            if isinstance(terminal_messages, list):
                stop_reason = next(
                    (
                        item.get("stopReason")
                        for item in reversed(terminal_messages)
                        if isinstance(item, dict) and item.get("role") == "assistant"
                    ),
                    None,
                )
                invocation_status = {
                    "stop": "completed",
                    "error": "failed",
                    "aborted": "incomplete",
                    "length": "incomplete",
                }.get(stop_reason, "unknown")
                if _ends_on_finish_tool(terminal_messages):
                    invocation_status = "completed"
        elif event_type == "tool_execution_start" and isinstance(call_id, str):
            starts[call_id] = (observed_at, tool_name)
        elif event_type == "tool_execution_end" and isinstance(call_id, str):
            completed_at = observed_at
            started_at, started_name = starts.pop(call_id, (None, None))
            valid_interval = started_at is not None and completed_at >= started_at
            duration_ms = (completed_at - started_at) * 1000 if started_at is not None and valid_interval else None
            tools[call_id] = ToolCallObservation(
                invocation_id=invocation_id,
                tool_call_id=call_id,
                tool_name=tool_name or started_name,
                started_at=started_at if valid_interval else None,
                completed_at=completed_at,
                duration_ms=duration_ms,
                timing_source="harness",
                status=(
                    "failed"
                    if event.get("isError") is True
                    else "completed"
                    if event.get("isError") is False
                    else "unknown"
                ),
            )
            if not valid_interval:
                gaps.append(gap("tool_timing_unavailable", call_id))
            if not isinstance(event.get("isError"), bool):
                gaps.append(gap("tool_outcome_unavailable", call_id))
        elif event_type == "compaction_start":
            reason = event.get("reason")
            compaction_start = (observed_at, reason if isinstance(reason, str) else None, last_model_call)
        elif event_type == "compaction_end":
            reason = event.get("reason")
            started_at, started_reason, before_model_call = compaction_start or (observed_at, None, None)
            reason = reason if isinstance(reason, str) else started_reason
            raw_result = event.get("result")
            result: dict[str, Any] = raw_result if isinstance(raw_result, dict) else {}
            before = result.get("tokensBefore")
            after = result.get("estimatedTokensAfter")
            summary = result.get("summary")
            first_kept_item_id = result.get("firstKeptEntryId")
            outcome = (
                "aborted"
                if event.get("aborted") is True
                else "completed"
                if result
                else "failed"
                if isinstance(event.get("errorMessage"), str)
                else "unknown"
            )
            compaction = ContextCompactionObservation(
                invocation_id=invocation_id,
                observed_at=started_at,
                trigger="automatic"
                if (reason or started_reason) in {"overflow", "threshold"}
                else reason or started_reason,
                tokens_before=before if type(before) is int and before >= 0 else None,
                tokens_after=after if type(after) is int and after >= 0 else None,
                outcome=outcome,
                summary=summary if isinstance(summary, str) else None,
                first_kept_item_id=first_kept_item_id if isinstance(first_kept_item_id, str) else None,
                before_model_call=before_model_call,
            )
            compactions.append(compaction)
            compactions_waiting_for_call.append(compaction)
            if compaction_start is None:
                gaps.append(gap("compaction_start_unavailable"))
            if not result:
                gaps.append(gap("compaction_result_unavailable"))
            else:
                if type(before) is not int or before < 0:
                    gaps.append(gap("compaction_tokens_before_unavailable"))
                if not isinstance(summary, str):
                    gaps.append(gap("compaction_summary_unavailable"))
                if not isinstance(first_kept_item_id, str):
                    gaps.append(gap("compaction_boundary_unavailable"))
                if type(after) is not int or after < 0:
                    gaps.append(gap("compaction_tokens_after_unavailable"))
            if outcome == "unknown":
                gaps.append(gap("compaction_outcome_unavailable"))
            compaction_start = None
    if not capture_correlated and (not model_calls or model_call_join_missing):
        gaps.append(gap("model_call_ownership_unavailable"))
    if invocation_status == "unknown":
        gaps.append(gap("invocation_outcome_unavailable"))

    for call_id, (started_at, tool_name) in starts.items():
        tools[call_id] = ToolCallObservation(
            invocation_id=invocation_id,
            tool_call_id=call_id,
            tool_name=tool_name,
            started_at=started_at,
            timing_source="harness",
            status="incomplete",
        )
        gaps.append(gap("tool_timing_unavailable", call_id))
    if compaction_start is not None:
        started_at, reason, before_model_call = compaction_start
        compactions.append(
            ContextCompactionObservation(
                invocation_id=invocation_id,
                observed_at=started_at,
                trigger=reason,
                before_model_call=before_model_call,
            )
        )
        gaps.append(gap("compaction_result_unavailable"))
        gaps.append(gap("compaction_outcome_unavailable"))
    for _ in compactions_waiting_for_call:
        gaps.append(gap("compaction_after_model_call_unavailable"))

    def field(item: Any, name: str) -> Any:
        return item.get(name) if isinstance(item, dict) else getattr(item, name, None)

    result_ids = {
        field(item, "call_id")
        for item in conversation
        if field(item, "type") == "function_call_output" and isinstance(field(item, "call_id"), str)
    }
    for item in conversation:
        if field(item, "type") != "function_call":
            continue
        call_id = field(item, "call_id")
        if not isinstance(call_id, str) or not call_id or call_id in tools:
            continue
        tools[call_id] = ToolCallObservation(
            invocation_id=invocation_id,
            tool_call_id=call_id,
            tool_name=field(item, "name"),
            status="unknown" if call_id in result_ids else "incomplete",
        )
        gaps.append(gap("tool_timing_unavailable", call_id))

    return AgentObservationBundle(
        source="pi",
        records=[
            AgentInvocation(
                invocation_id=invocation_id,
                status=invocation_status,
                model_calls=model_calls,
                conversation=conversation,
            ),
            *tools.values(),
            *compactions,
        ],
        gaps=gaps,
    )


def _extract_instruction(body_input) -> tuple[str, Optional[str]]:
    """Return (user_message, system_message) from a responses body input list."""
    items = list(body_input)
    system_message: Optional[str] = None

    if items:
        first = items[0]
        role = getattr(first, "role", None) or (first.get("role") if isinstance(first, dict) else None)
        if role == "system":
            content = getattr(first, "content", None) or (first.get("content") if isinstance(first, dict) else None)
            if isinstance(content, list):
                content = "".join(
                    (p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")) for p in content
                )
            system_message = content or ""
            items = items[1:]

    user_message = ""
    for item in reversed(items):
        role = getattr(item, "role", None) or (item.get("role") if isinstance(item, dict) else None)
        if role == "user":
            content = getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else None)
            if isinstance(content, list):
                content = "".join(
                    (p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")) for p in content
                )
            user_message = content or ""
            break

    return user_message, system_message


class PiMCPServerConfig(BaseModel):
    """Gym's authenticated, stateless JSON MCP endpoint (timeout in milliseconds)."""

    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    timeout: int = Field(default=60000, gt=0)


def _associate_pi_compaction_calls(bundle: AgentObservationBundle, calls: list[ModelCallRecord]) -> None:
    """Join a persisted summary to its unique captured call in the same session."""
    owners = {record.invocation_id for record in bundle.records if isinstance(record, AgentInvocation)}
    calls = [call for call in calls if call.client_session_id in owners]
    # Native message_end references identify policy replies, never summary helpers.
    policy_responses = {
        (record.invocation_id, ref.response_id)
        for record in bundle.records
        if isinstance(record, AgentInvocation)
        for ref in record.model_calls
        if ref.response_id
    }
    for event in bundle.records:
        if not isinstance(event, ContextCompactionObservation) or event.outcome != "completed":
            continue
        matches = []
        for call in calls:
            choices = (call.response or {}).get("choices") or []
            text = (choices[0].get("message") or {}).get("content") if len(choices) == 1 else None
            if (
                call.client_session_id == event.invocation_id
                and (call.client_session_id, call.response_id) not in policy_responses
                and call.status_code == 200
                and not (call.request or {}).get("tools")
                and isinstance(text, str)
                and text.strip()
                and event.summary
                and (event.summary == text.strip() or event.summary.endswith("\n\n" + text.strip()))
            ):
                matches.append(call)
        if len(matches) == 1:
            call = matches[0]
            event.model_calls = [
                ModelCallRef(model_call_id=call.model_call_id, model_ref=call.model_ref, response_id=call.response_id)
            ]
        else:
            bundle.gaps.append(
                ObservationGap(code="compaction_model_call_reference_unavailable", invocation_id=event.invocation_id)
            )
    if any(call.tokens_in is None or call.tokens_out is None for call in calls):
        bundle.gaps.append(ObservationGap(code="model_call_usage_unavailable"))


class PiAgentConfig(BaseResponsesAPIAgentConfig):
    gzip_requests_enabled: bool = False
    # Only the direct /run compatibility path calls Resources. Sandbox sessions
    # receive SandboxAccess from EnvironmentServer instead.
    resources_server: Optional[ResourcesServerRef] = None
    model_server: Optional[ModelServerRef] = None
    concurrency: int = 8
    command: str = "pi"
    model: str = "nvinf/nvidia/qwen/qwen3-next-80b-a3b-instruct"
    env: dict[str, str] = Field(default_factory=dict)
    workspace_root: str = "outputs/pi_agent/workspaces"
    thinking: Optional[str] = None
    system_prompt: Optional[str] = None
    system_prompt_mode: Literal["append", "replace"] = "append"
    enable_tools: bool = True
    plain_system_prompt: bool = Field(
        default=False,
        description=(
            "Leave out of Pi's system prompt the part that points at Pi's documentation, whose paths name the "
            "runtime's folder (a <docs> section in Pi 1.5.2), and the line with the machine's date that Pi 0.80 adds "
            "before the working directory at the end of its prompt, for tasks whose prompt sets their own time. Pi "
            "1.5.2, the version configs/pi_agent.yaml pins, adds no date line, so there the option leaves out the "
            "documentation part only. The rest of the prompt stays, the task's own instructions and any date line of "
            "theirs included; a prompt without either part, as under system_prompt_mode replace on Pi 1.5.2, goes to "
            "the model as Pi builds it."
        ),
    )
    timeout: int = Field(default=900, gt=0)
    bash_timeout: Optional[int] = Field(default=None, gt=0)
    extra_args: list[str] = []
    models_config: dict[str, Any] = Field(default_factory=dict)
    context_window: int = 262144
    max_output_tokens: int = 131072
    output_token_policy: Literal["fixed", "remaining_context"] = "fixed"
    auto_compaction: bool = True
    image_input: bool = Field(
        default=False,
        description=(
            "Declare image input on the Gym model in sandbox sessions even when the prompt has no images, so that Pi "
            "sends the model images its tools return, such as task files it reads. A prompt with images always "
            "declares it."
        ),
    )
    pi_version: Optional[str] = None
    mcp_servers: dict[str, PiMCPServerConfig] = Field(default_factory=dict)
    sandbox_provider: str | None = None
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    network_access: SandboxNetworkAccess = Field(
        default="inherit",
        description=(
            "Egress of a sandbox Pi creates: `model_only` allows only the model server's host, `model_and_tools` "
            "also each MCP grant's host. A borrowed task sandbox keeps its owner's network, so a session that "
            "borrows one rejects any other value than `inherit`."
        ),
    )
    sandbox_runtime_dir: Optional[str] = Field(
        default=None,
        pattern=r"^/",
        description=(
            "Directory inside the sandbox that already holds `node/` and `pi/` as `install_pi_runtime.sh` lays them "
            "out, for sandboxes that cannot download the runtime. Setup checks that it runs `pi_version` instead of "
            "installing one."
        ),
    )
    sandbox_install_timeout_seconds: float = Field(default=600, gt=0, allow_inf_nan=False)
    sandbox_bash_timeout_seconds: int = Field(default=900, gt=0)
    sandbox_mcp_timeout_seconds: float = Field(
        default=300,
        ge=0.001,
        # Node timers overflow above 2**31 - 1 ms.
        le=2_147_483,
        allow_inf_nan=False,
        description=(
            "Timeout of each call to a granted MCP tool in sandbox sessions. The call keeps running on the server "
            "after the timeout, and the run as a whole stays bounded by `timeout`."
        ),
    )
    sandbox_mcp_discovery_timeout_seconds: float = Field(
        default=30,
        ge=0.001,
        # Node timers overflow above 2**31 - 1 ms.
        le=2_147_483,
        allow_inf_nan=False,
        description=(
            "Timeout of each request that sets up a sandbox session's MCP tools (initialize, tools/list), at most "
            "`sandbox_mcp_timeout_seconds`. A required grant whose server does not answer in time stops Pi before its "
            "first model call; raise it for a server that may be busy for longer with other sessions."
        ),
    )
    finish_tool_names: list[str] = Field(
        default_factory=list,
        description=(
            "Granted MCP tools, by their name on the server, whose successful call ends a sandbox session's run "
            "when every tool call of that turn is one of them. Only one required grant may offer each; an optional "
            "grant that also offers one is left out."
        ),
    )
    # Pi's thinkingLevelMap for the generated model, e.g. {"max": "max"} so that `thinking: max`
    # sends reasoning_effort "max" (with provider_compat supportsReasoningEffort: true).
    thinking_level_map: dict[str, Optional[str]] = Field(default_factory=dict)
    # Pi model compat flags merged over the generated provider's defaults
    # ({supportsDeveloperRole: false, supportsReasoningEffort: false}).
    provider_compat: dict[str, Any] = Field(default_factory=dict)
    # Extra settings.json entries, merged recursively over Gym's (e.g. {retry: {maxRetries: 10}}).
    settings: dict[str, Any] = Field(default_factory=dict)
    # Sandbox sessions: further environment for Pi and its tools, e.g. {PI_OFFLINE: "1"}.
    sandbox_env: dict[str, str] = Field(default_factory=dict)
    # Sandbox sessions: Gym's runtime guards (a cap on every bash call, sandbox_bash_timeout_seconds,
    # and a note in the system prompt). False runs Pi's own tools and system prompt unchanged.
    sandbox_runtime_guards: bool = True
    # Sandbox sessions: send one prompt_cache_key per session with every model call, so a gateway
    # that routes on it keeps the session on one replica.
    session_prompt_cache_key: bool = False
    # Sandbox sessions: a sandbox directory for Pi's logs (Harbor's agents use /logs/agent): Pi's JSON
    # events without the streaming deltas (pi.txt), its stderr (pi_stderr.txt) and, with log_requests,
    # every model request without its conversation (pi-requests.jsonl, the first one in full in
    # pi-requests.first.json). None keeps them in the private session directory, removed at close.
    sandbox_logs_dir: SandboxLogsDir | None = None
    log_requests: bool = False
    # Sandbox sessions: raise the oom_score_adj of Pi and everything it starts to 1000 (0 when the
    # sandbox starts it below zero), so a memory-cgroup OOM kill picks agent work rather than the
    # sandbox's exec daemon or the supervisor.
    raise_oom_score_adj: bool = False
    # Sandbox sessions: return a failed run (nonzero or signalled exit, a terminal error, no terminal
    # assistant result) as a gradable `failed` response, as Harbor grades after any agent exit, when
    # the supervisor confirmed cleanup, the runner started Pi, any granted Gym MCP tools loaded, Pi
    # ended at least one assistant turn, Pi's error for its last model call (if any) is not a transient
    # model-endpoint failure, and the sandbox still runs and answers a command. A model error Pi reported
    # itself keeps its classified cause for the outcome policy instead. Anything else stays an execution error.
    verify_after_agent_error: bool = False

    @field_validator("sandbox_env", mode="before")
    @classmethod
    def _stringify_numbers(cls, value: Any) -> Any:
        # YAML and Hydra overrides turn PI_OFFLINE=1 into an int.
        if isinstance(value, Mapping):
            return {
                key: str(item) if isinstance(item, int) and not isinstance(item, bool) else item
                for key, item in value.items()
            }
        return value

    @field_validator("sandbox_env")
    @classmethod
    def _reject_managed_env(cls, value: dict[str, str]) -> dict[str, str]:
        managed = sorted(key for key in value if key in _MANAGED_SANDBOX_ENV or key.startswith("NEMO_GYM_"))
        if managed:
            raise ValueError(f"sandbox_env cannot set {', '.join(managed)}")
        return value

    @model_validator(mode="after")
    def _request_log_needs_logs_dir(self) -> "PiAgentConfig":
        if self.log_requests and self.sandbox_logs_dir is None:
            raise ValueError("log_requests requires sandbox_logs_dir")
        return self

    @property
    def command_parts(self) -> list[str]:
        return shlex.split(self.command)


class PiAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class PiAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    turns_used: int = 0
    finished_naturally: bool = False
    ng_agent_observations: Optional[AgentObservationBundle] = Field(
        default=None, exclude_if=lambda value: value is None
    )


def _set_mcp_environment(env: dict[str, str], path: str) -> None:
    env["NEMO_GYM_PI_MCP_CONFIG"] = path
    # The Model Server can lower the cap after Pi's extensions have seen the request.
    sampling = current_model_call_sampling()
    if sampling is not None and sampling.max_output_tokens is not None:
        env["NEMO_GYM_PI_ROLLOUT_CAP"] = str(sampling.max_output_tokens)
    else:
        env.pop("NEMO_GYM_PI_ROLLOUT_CAP", None)


class PiAgent(SimpleResponsesAPIAgent):
    """Runs the pi CLI (pi --print --mode json --no-session)"""

    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """Read the pinned Pi's terminal assistant error, such as `400: {...}`, `HTTP 503: ...` or `Connection error.`.

        A run that ended on a limit names the limit: the agent's own deadline (``timed_out``, which the caller adds,
        since a run stopped at its deadline has no terminal assistant message), or a last reply the model stopped
        at its token limit (``length``). Under ``remaining_context``, Pi leaves the output cap to the Model Server.
        Under ``fixed``, the smaller of Pi's and the rollout's caps applies. If the reply is shorter than
        that cap the context window ran out first.

        tests/test_outcome.py and the pinned-Pi tests in test_sandbox.py check these against the pinned Pi.
        """
        if native_result.get("timed_out"):
            return AgentOutcome(failure_kind=AGENT_TIMEOUT)
        if native_result.get("stopReason") == "length":
            usage = native_result.get("usage")
            output = usage.get("output") if isinstance(usage, Mapping) else None
            sampling = current_model_call_sampling()
            cap = sampling.max_output_tokens if sampling is not None else None
            if self.config.output_token_policy == "fixed":
                cap = min(cap, self.config.max_output_tokens) if cap is not None else self.config.max_output_tokens
            at_output_cap = cap is not None and type(output) is int and output >= cap
            return AgentOutcome(failure_kind=MODEL_OUTPUT_LIMIT if at_output_cap else MODEL_CONTEXT_LIMIT)
        if native_result.get("stopReason") != "error":
            return AgentOutcome(failure_kind="unknown")
        message = str(native_result.get("errorMessage") or "")
        match = re.match(r"^(?:HTTP )?([45]\d{2})(?::|\s|$)", message)
        if match:
            return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=int(match[1]))
        # Pi appends the underlying cause, as in `Connection error.: connect ECONNREFUSED 127.0.0.1:8000`.
        if re.match(r"(?:Connection error\.?|fetch failed|Request timed out\.)(?::\s|$)", message):
            return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
        return AgentOutcome(failure_kind="unknown")

    config: PiAgentConfig
    # Sandbox sessions run the CLI inside the task sandbox, which calls the model server from there.
    calls_model_from_sandbox: ClassVar[bool] = True
    supports_row_reasoning_effort: ClassVar[bool] = True
    sem: Semaphore = None
    model_config = ConfigDict(arbitrary_types_allowed=True)
    _local_setup_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _local_pi_version: str | None = PrivateAttr(default=None)
    _local_max_effort_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> PiSandboxSession:
        # Match Hermes: session initialization owns the sandbox runtime setup,
        # with the same AgentSeedSessionRequest/SandboxAccess wire contracts.
        owns_sandbox = body.sandbox_access is None
        if owns_sandbox:
            if not self.config.sandbox_provider:
                raise HTTPException(422, "Pi requires sandbox_access or a configured sandbox_provider")
            spec = SandboxSpec(**{"workdir": "/app", **self.config.sandbox_config})
            workdir = spec.workdir
            provider_ref = self.config.sandbox_provider
        else:
            if not isinstance(body.sandbox_access.connection, DirectSandboxConnection):
                raise HTTPException(422, "Pi requires direct SandboxAccess")
            if self.config.network_access != "inherit":
                raise AgentSeedRejectedError(
                    "Pi network_access applies only to a sandbox it creates, not a borrowed one"
                )
            workdir = body.sandbox_access.workdir
            provider_ref = body.sandbox_access.connection.provider_config_ref
        if not isinstance(workdir, str) or not workdir.startswith("/"):
            raise HTTPException(422, "Pi sandbox workdir must be absolute")
        tool_accesses = self.effective_tool_accesses(body)
        unsupported = sorted(
            access.name for access in tool_accesses if access.required and not isinstance(access, MCPToolAccess)
        )
        if unsupported:
            raise HTTPException(
                422, "Pi supports only MCP tool grants; required grants it cannot use: " + ", ".join(unsupported)
            )
        problems = _mcp_grant_problems(tool_accesses)
        refused = sorted(
            f"{access.name} ({problems[access.name]})"
            for access in tool_accesses
            if isinstance(access, MCPToolAccess) and access.required and access.name in problems
        )
        if refused:
            raise HTTPException(422, "Pi cannot use these required MCP grants: " + "; ".join(refused))
        if self.config.model_server is None:
            raise HTTPException(422, "Pi requires a sandbox-reachable Gym model_server")
        if not self.config.pi_version or not re.fullmatch(r"\d+\.\d+\.\d+", self.config.pi_version):
            raise HTTPException(422, "Pi requires an exact pi_version, for example 1.5.2")
        if self.config.command != "pi" or self.config.extra_args or self.config.env:
            raise HTTPException(422, "Pi does not support command, extra_args, or env overrides")

        provider = create_provider(resolve_provider_config(provider_ref, get_global_config_dict()))
        if owns_sandbox:
            try:
                spec = restrict_sandbox_network(
                    spec,
                    network_access=self.config.network_access,
                    provider=provider,
                    model_base_url=self.resolve_model_base_url(self.config.model_server.name, trace_context=False),
                    # Only the grants Pi keeps; activation leaves out the optional ones listed in `problems`.
                    tool_urls=[
                        str(access.connection.url)
                        for access in tool_accesses
                        if isinstance(access, MCPToolAccess) and access.name not in problems
                    ],
                    # A required grant Pi cannot use was refused above, so every one left here is kept.
                    required_tool_urls=[
                        str(access.connection.url)
                        for access in tool_accesses
                        if isinstance(access, MCPToolAccess) and access.required
                    ],
                )
            except BaseException:
                await provider.aclose()
                raise
            sandbox = AsyncSandbox(provider)
        else:
            try:
                sandbox = await AsyncSandbox.connect(body.sandbox_access.connection.descriptor, provider=provider)
            except BaseException:
                await provider.aclose()
                raise
        directory = f"/tmp/nemo-gym-pi-sessions/{uuid4().hex}"
        runtime = self.config.sandbox_runtime_dir or f"/tmp/nemo-gym-pi-node-22.19.0-{self.config.pi_version}"
        state = PiSandboxSession(
            request=body,
            session=SandboxSession(
                sandbox=sandbox, session_dir=directory, workdir=workdir, owns_sandbox=owns_sandbox, harness="Pi"
            ),
            runtime=runtime,
        )
        try:
            if owns_sandbox:
                await sandbox.start(spec)
                # Providers need not create SandboxSpec.workdir. Never prepare a borrowed task here.
                workspace = await sandbox.exec(f"mkdir -p -- {shlex.quote(workdir)}", cwd="/", timeout_s=30)
                if workspace.return_code != 0 or workspace.error_type:
                    raise RuntimeError(
                        f"Cannot create Pi sandbox workdir {workdir}: {workspace.stderr or workspace.stdout}"
                    )
            logs = (self.config.sandbox_logs_dir,) if self.config.sandbox_logs_dir else ()
            prepared = await sandbox.exec(
                _sandbox_prepare_command(directory, logs), timeout_s=self.config.sandbox_install_timeout_seconds
            )
            if prepared.return_code != 0 or prepared.error_type:
                details = "\n".join(part for part in (prepared.stderr, prepared.stdout) if part)
                raise RuntimeError(
                    f"Cannot prepare Pi session (exit {prepared.return_code}, "
                    f"error_type={prepared.error_type}): {details[-16000:]}"
                )
            if self.config.sandbox_runtime_dir:
                # Pi's entry script enables Node's compile cache, which would leave files in the task's /tmp.
                checked = await sandbox.exec(
                    f"NODE_DISABLE_COMPILE_CACHE=1 {shlex.quote(runtime + '/node/bin/node')} "
                    f"{shlex.quote(runtime + '/pi/node_modules/.bin/pi')} --version",
                    cwd=workdir,
                    timeout_s=self.config.sandbox_install_timeout_seconds,
                )
                reported = (checked.stdout or "").strip()
                details = "\n".join(part for part in (checked.stderr, checked.stdout) if part)
                if checked.error_type:
                    # A transport failure or timeout may pass on another attempt.
                    raise RuntimeError(
                        f"Pi could not check the runtime in {runtime} (error_type={checked.error_type}): "
                        f"{details[-16000:]}"
                    )
                if checked.return_code != 0 or reported != self.config.pi_version:
                    # A missing runtime or another version fails the same way every time: refuse the seed.
                    raise AgentSeedRejectedError(
                        f"Pi runtime in {runtime} does not run pi_version {self.config.pi_version} "
                        f"(exit {checked.return_code}): {details[-16000:]}"
                    )
            else:
                # Install only the agent runtime in the existing task sandbox.
                # Resources has already prepared the task repository and its dependencies.
                installer = "install_pi_runtime.sh"
                await sandbox.upload(Path(__file__).with_name(installer), f"{directory}/{installer}")
                installed = await sandbox.exec(
                    f"bash {shlex.quote(directory + '/' + installer)} {shlex.quote(runtime)} "
                    f"{shlex.quote(self.config.pi_version)}",
                    cwd=workdir,
                    timeout_s=self.config.sandbox_install_timeout_seconds,
                )
                if installed.return_code != 0 or installed.error_type:
                    # Background execution puts the installer log in stdout and may
                    # leave only a generic "exit status 1" in stderr. Preserve both.
                    details = "\n".join(part for part in (installed.stderr, installed.stdout) if part)
                    raise RuntimeError(
                        f"Pi sandbox installation failed (exit {installed.return_code}, "
                        f"error_type={installed.error_type}): {details[-16000:]}"
                    )
            await sandbox.upload(HARNESS_RUNNER_SCRIPT, f"{directory}/{HARNESS_RUNNER_FILE}")
        except BaseException as error:
            try:
                await state.close(self.config.session_close_timeout_seconds)
            except BaseException:
                LOG.exception("Pi seed cleanup failed; retaining session %s", body.agent_session_id)
                raise AgentSessionSetupError(state, error=error) from error
            raise
        return state

    def _rollout_sandbox_session(self, state: AgentSessionState) -> SandboxSession | None:
        return state.session if isinstance(state, PiSandboxSession) else None

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        """Stop Pi-owned work before verification, retaining the borrowed sandbox."""
        assert isinstance(state, PiSandboxSession)
        await state.close(self.config.session_close_timeout_seconds)
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=state.observations
            or AgentObservationBundle(source="pi", gaps=[ObservationGap(code="observation_capture_failed")]),
        )

    def _validate_request(
        self, body: NeMoGymResponseCreateParamsNonStreaming
    ) -> tuple[NeMoGymResponseCreateParamsNonStreaming, list[MediaFile]]:
        """Validate the supported controls for a sandbox session activation.

        Returns a copy of the request with ``input`` as a list, and the user prompt's decoded media in order.
        """
        if current_model_call_reasoning_effort() == "max":
            # Session seeding installs the exact pin or verifies the preinstalled Pi against it.
            _require_pi_max_effort(self.config.pi_version or "")
        if body.model is not None and body.model != self.config.model:
            raise HTTPException(422, "Pi model must match the configured model")
        if body.max_output_tokens is not None:
            raise HTTPException(
                422,
                "Pi does not support the total max_output_tokens budget; "
                "configure the agent's max_output_tokens for a per-model-call limit instead",
            )
        supported = {"input", "instructions", "model"}
        for name, field in type(body).model_fields.items():
            if name in supported:
                continue
            value = getattr(body, name)
            if name in ("stream", "background") and value is False:
                continue
            if name == "metadata" and value and set(value) <= {AGENT_TIMEOUT_METADATA_KEY}:
                continue
            if value != field.get_default(call_default_factory=True):
                raise HTTPException(422, f"Pi does not support request field {name}")
        if not 0 < self.config.max_output_tokens <= 2**53 - 1:
            raise HTTPException(422, "Pi max_output_tokens must be a positive JavaScript-safe integer")
        items = (
            [NeMoGymEasyInputMessage(role="user", content=body.input)] if isinstance(body.input, str) else body.input
        )
        roles = [getattr(item, "role", None) for item in items]
        if roles not in (["user"], ["system", "user"]):
            raise HTTPException(422, "Pi accepts one user prompt with an optional system message")
        for item in items:
            try:
                _, media = split_text_and_media(item.content)
            except UnsupportedContentError as error:
                raise HTTPException(422, f"Pi: {error}") from error
            if media and item.role != "user":
                raise HTTPException(422, "Pi accepts media only in the user prompt")
        # The loop ends on the user prompt, so `media` holds its media.
        return body.model_copy(update={"input": items}).model_copy(deep=True), media

    def _conversation_input(self, body: NeMoGymResponseCreateParamsNonStreaming) -> tuple[str, str]:
        """Build identical instructions for local and sandbox Pi."""
        prompt, input_system = _extract_instruction(body.input)
        system = "\n\n".join(part for part in (self.config.system_prompt, body.instructions, input_system) if part)
        return prompt, system

    def _session_mcp_servers(
        self, request: AgentSeedSessionRequest
    ) -> tuple[dict[str, dict[str, Any]], list[ObservationGap]]:
        """gym_mcp.mjs configuration for the episode's MCP tool grants, and gaps for the grants Pi cannot use.

        Seeding refused the required grants Pi cannot use, so the gaps are for optional ones left out.
        """
        accesses = self.effective_tool_accesses(request)
        problems = _mcp_grant_problems(accesses)
        servers = {
            access.name: {
                "url": str(access.connection.url),
                "headers": access.connection.headers,
                "timeout": round(self.config.sandbox_mcp_timeout_seconds * 1000),
                "discovery_timeout": round(self.config.sandbox_mcp_discovery_timeout_seconds * 1000),
                "required": access.required,
                "terminal_tools": list(self.config.finish_tool_names),
            }
            for access in accesses
            if isinstance(access, MCPToolAccess) and access.name not in problems
        }
        gaps = [
            ObservationGap(code="mcp_server_skipped", detail=f"{name}: {problem}")
            for name, problem in problems.items()
        ]
        return servers, gaps

    def _sandbox_extensions(self, *, mcp: bool = False) -> list[str]:
        """Adapter extensions for a sandbox session, in load order (the request log sees the final payload).

        ``mcp`` adds gym_mcp.mjs, which serves the episode's MCP tool grants.
        """
        # As on the local path, `remaining_context` drops each request's output cap so the server sizes it.
        extensions = [
            "remaining-context.mjs" if self.config.output_token_policy == "remaining_context" else "output-limit.mjs"
        ]
        # Before the runtime guards, which add to the system prompt: plain-prompt.mjs finds Pi 0.80's date line by its
        # place at the end of the prompt Pi built.
        if self.config.plain_system_prompt:
            extensions.append("plain-prompt.mjs")
        if self.config.enable_tools and self.config.sandbox_runtime_guards:
            extensions.append("runtime-guards.mjs")
        extensions.append("outcome.mjs")
        if mcp:
            extensions.append("gym_mcp.mjs")
        if self.config.session_prompt_cache_key:
            extensions.append("prompt-cache-key.mjs")
        if self.config.log_requests:
            extensions.append("request-log.mjs")
        if self.config.gzip_requests_enabled:
            extensions.append("request_gzip_extension.mjs")
        return extensions

    def _sandbox_payload(
        self, state: PiSandboxSession, *, prompt: str, system: str, extensions: list[str]
    ) -> dict[str, Any]:
        """The activation: Pi's argv (the prompt goes on stdin, never in argv), environment and log paths."""
        directory = state.session.session_dir
        command = [
            f"{state.runtime}/node/bin/node",
            f"{state.runtime}/pi/node_modules/.bin/pi",
            "--print",
            "--mode",
            "json",
            "--no-session",
            "--provider",
            "nemo",
            "--model",
            self.config.model,
            "--no-extensions",
        ]
        for extension in extensions:
            command += ["--extension", f"{directory}/{extension}"]
        command += ["--no-skills", "--no-prompt-templates", "--no-themes"]
        if not self.config.enable_tools:
            command.append("--no-builtin-tools")
        row_effort = current_model_call_reasoning_effort()
        thinking = _pi_thinking(row_effort) if row_effort else self.config.thinking
        if thinking:
            command += ["--thinking", thinking]
        if system:
            flag = "--system-prompt" if self.config.system_prompt_mode == "replace" else "--append-system-prompt"
            command += [flag, system]
        env = dict(self.config.sandbox_env)
        env |= {
            "PI_CODING_AGENT_DIR": f"{directory}/home/.pi/agent",
            "PI_SKIP_VERSION_CHECK": "1",
            "PI_TELEMETRY": "0",
            # Pi's entry script enables Node's compile cache, which would leave files in the task's /tmp.
            "NODE_DISABLE_COMPILE_CACHE": "1",
            "NEMO_GYM_PI_BASH_TIMEOUT": str(self.config.sandbox_bash_timeout_seconds),
        }
        if "gym_mcp.mjs" in extensions:
            _set_mcp_environment(env, f"{directory}/mcp-servers.json")
        if self.config.session_prompt_cache_key:
            # Unique per session (attempt), and the same for every model call of the session.
            env["NEMO_GYM_PI_PROMPT_CACHE_KEY"] = "pi-" + PurePosixPath(directory).name
        logs = self.config.sandbox_logs_dir
        if self.config.log_requests:
            env["NEMO_GYM_PI_REQUEST_LOG"] = f"{logs}/pi-requests.jsonl"
        return {
            "command": command,
            "prompt": prompt,
            "env": env,
            "raise_oom_score_adj": self.config.raise_oom_score_adj,
            "transcript": f"{logs}/pi.txt" if logs else None,
            "stderr": f"{logs}/pi_stderr.txt" if logs else None,
        }

    async def _gradable_agent_error(
        self,
        state: PiSandboxSession,
        error: str,
        *,
        cleanup: Any,
        mcp_failed: bool,
        answered: bool,
        provider_error: Optional[str],
    ) -> Optional[str]:
        """Describe a failed Pi run that Resources can still grade, or return None.

        The supervisor's confirmed cleanup means Pi ended and nothing it started still runs. A setup
        failure (the runner did not start Pi, Gym's MCP tools did not load, or Pi ended before its first
        assistant turn, ``answered``, short of its time limit), a transient model-endpoint failure in
        ``provider_error`` (Pi's message for its last model call's error, even when a process exit replaced it
        in ``error``), or a sandbox that no longer runs or answers keeps the run an execution error, so the
        episode is retried rather than graded.
        """
        if cleanup is None or cleanup["error"]:
            return None
        return_code = cleanup["return_code"]
        detail = f"exit {return_code}: {error}"
        if (
            mcp_failed
            or (not answered and not cleanup["timed_out"])
            or return_code == HARNESS_RUNNER_FAILED
            or return_code in HARNESS_COMMAND_NOT_STARTED
        ):
            LOG.warning("Pi failed in setup; not grading it: %s", detail)
            return None
        if provider_error and _MODEL_ENDPOINT_ERROR.search(provider_error):
            LOG.warning("Pi failed on a model endpoint error; not grading it: %s", detail)
            return None
        sandbox = state.session.sandbox
        try:
            async with asyncio.timeout(_LIVENESS_TIMEOUT_S):
                sandbox_status = await sandbox.status()
                if sandbox_status != SandboxStatus.RUNNING:
                    LOG.warning("Sandbox is %s after Pi failed; not grading it: %s", sandbox_status, detail)
                    return None
                probe = await sandbox.exec("true", timeout_s=_LIVENESS_TIMEOUT_S)
        except Exception as probe_error:
            LOG.warning("Sandbox did not answer after Pi failed (%r); not grading it: %s", probe_error, detail)
            return None
        if probe.return_code or probe.error_type:
            LOG.warning("Sandbox failed a liveness probe after Pi failed; not grading it: %s", detail)
            return None
        LOG.warning("Pi failed while its sandbox still runs; grading it as a nonzero agent exit: %s", detail)
        return detail

    async def _sandbox_response(
        self,
        state: PiSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        prompt: str,
        system: str,
        media: Sequence[MediaFile] = (),
    ) -> NeMoGymResponse:
        # Sandbox sessions use only Gym's provider; do not copy credentials for
        # unrelated direct providers from the host configuration into the sandbox.
        models = {
            "providers": {"nemo": self._build_models_config(state.request.episode_id.capture_key)["providers"]["nemo"]}
        }
        # Without image input on the model, Pi leaves images out of model requests, including images its read tool
        # returns, which it replaces with an "omitted" note. A text-only deployment rejects requests that carry an
        # image, so image input is declared only for a prompt with images or when the configuration asks for it.
        if media or self.config.image_input:
            for model in models["providers"]["nemo"]["models"]:
                model["input"] = ["text", "image"]
        # Staged inside the session's execute, so that close cancels the uploads before it releases the sandbox.
        files: dict[str, str | Path] = {
            "home/.pi/agent/models.json": json.dumps(models),
            # Pi otherwise resizes large images, from @file arguments and its read tool alike, so the model would
            # get different pixels than the environment sent.
            "home/.pi/agent/settings.json": json.dumps(
                {**self._build_settings_config(), "images": {"autoResize": False}}
            ),
        }
        mcp_servers, unusable_grant_gaps = self._session_mcp_servers(state.request)
        if mcp_servers:
            # The headers carry this episode's tool session token.
            files["mcp-servers.json"] = json.dumps(mcp_servers)
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)
        extensions = self._sandbox_extensions(mcp=bool(mcp_servers))
        for extension in extensions:
            files[extension] = Path(__file__).with_name(extension)
        if self.config.gzip_requests_enabled:
            files["request_gzip.mjs"] = REQUEST_GZIP_SCRIPT
        payload = self._sandbox_payload(state, prompt=prompt, system=system, extensions=extensions)
        # Pi attaches `@file` arguments, media included, to the prompt it reads from stdin.
        # The paths depend only on the content, so the same task gives Pi the same prompt in every sandbox.
        payload["command"] += [f"@{media_path(file)}" for file in media]
        try:
            async with self.sem:
                try:
                    # Staging spends the activation's budget; Pi runs for what remains.
                    raw = await state.execute(
                        **payload,
                        media=media,
                        timeout=timeout,
                        close_timeout=self.config.session_close_timeout_seconds,
                        files=files,
                        deadline=monotonic() + timeout,
                    )
                except TimeoutError:
                    # The supervisor stops Pi at the deadline, and execute returns. If the provider's exec limit
                    # expired as well, the run is still a timeout, as Stirrup counts it, when the supervisor
                    # confirmed the deadline and the events were captured.
                    cleanup, raw = state.session.cleanup, state.session.artifacts
                    if not (cleanup and cleanup["timed_out"] and raw is not None):
                        raise
                    LOG.warning("The sandbox provider stopped waiting for Pi's supervisor after Pi's deadline")
        except BaseException as failure:
            # Common finalization captures before close removes the session directory.
            raw = state.session.artifacts if state.session.artifacts is not None else ""
            events, output = _parse_recorded_events(raw), []
            for _, event in events:
                try:
                    parsed, _ = parse_pi_events(json.dumps(event))
                    output.extend(parsed)
                except (ValueError, TypeError, AttributeError):
                    LOG.warning("Skipping malformed partial Pi event")
            conversation = [NeMoGymEasyInputMessage(role="system", content=system)] if system else []
            conversation.append(NeMoGymEasyInputMessage(role="user", content=prompt))
            try:
                state.observations = _build_pi_observations(
                    events,
                    state.request.episode_id.capture_key,
                    self.config.model_server,
                    [*conversation, *output],
                    transcript_available=bool(output),
                    capture_correlated=True,
                )
            except Exception:
                LOG.exception("failed to build interrupted Pi observations")
                state.observations = AgentObservationBundle(
                    source="pi", gaps=[ObservationGap(code="observation_parse_failed")]
                )
            state.observations.gaps.append(
                ObservationGap(code="agent_activation_interrupted", detail=type(failure).__name__)
            )
            state.observations.gaps.extend([*unusable_grant_gaps, *_gym_mcp_gaps(events)])
            if state.runtime_info is None:
                state.observations.gaps.append(ObservationGap(code="runtime_info_unavailable"))
            for record in state.observations.records:
                if isinstance(record, AgentInvocation):
                    record.status = "incomplete"
            raise
        events = _parse_recorded_events(raw)
        output = []
        usage = {"input_tokens": 0, "output_tokens": 0}
        cached_tokens: int | None = 0
        terminal_error = None
        context_overflow = False
        compaction_started = False
        recovery_error = None
        stop_reasons = []
        mcp_setup_failure = None
        messages = []
        for _, event in events:
            if event.get("type") == "ng_pi_outcome":
                context_overflow = event.get("context_overflow") is True
            elif event.get("type") == "ng_gym_mcp_setup_failed":
                mcp_setup_failure = str(event.get("error") or "")
            elif event.get("type") == "compaction_start":
                compaction_started = True
            elif event.get("type") == "compaction_end":
                # Pi recovers from an overflow by compacting, then retrying. A compaction that started and failed (a 503,
                # a dropped connection), after Pi's own retries of the compaction call, ends the run without retrying
                # the overflowed call. Pi's verdict that the retry overflowed again comes with no start.
                failure = event.get("errorMessage")
                if compaction_started and event.get("reason") == "overflow" and isinstance(failure, str):
                    recovery_error = failure
                compaction_started = False
                # The summary call's cached input; parse_pi_events below counts its input and output.
                if cached_tokens is not None:
                    cached_tokens += _compaction_usage(event)["cacheRead"]
            message = event.get("message") or {}
            if event.get("type") == "message_end":
                messages.append(message)
            if event.get("type") == "message_end" and message.get("role") == "assistant":
                for part in message.get("content") or []:
                    if part.get("type") == "thinking" and part.get("thinking"):
                        output.append(
                            NeMoGymResponseReasoningItem(
                                id=f"reasoning-{len(output)}",
                                summary=[{"type": "summary_text", "text": part["thinking"]}],
                            )
                        )
                cache_read = (message.get("usage") or {}).get("cacheRead")
                # Pi also emits zero when backend cache details are absent; zero has no measured provenance.
                if type(cache_read) is not int or cache_read <= 0:
                    cached_tokens = None
                elif cached_tokens is not None:
                    cached_tokens += cache_read
                stop_reasons.append(message.get("stopReason"))
                # Pi emits failed attempts before retrying; only the terminal assistant decides the outcome.
                terminal_error = (
                    message.get("errorMessage") or message["stopReason"]
                    if message.get("stopReason") in ("error", "aborted")
                    else None
                )
            parsed, tokens = parse_pi_events(json.dumps(event))
            for item in parsed:
                if isinstance(item, NeMoGymResponseOutputMessage):
                    item.id = f"msg-{len(output)}"
                output.append(item)
            for key in usage:
                usage[key] += tokens[key]
        cleanup = state.session.cleanup
        runtime = state.runtime_info
        assert cleanup is not None
        model_limit = bool(stop_reasons and stop_reasons[-1] == "error" and context_overflow)
        compaction_failure = None
        if recovery_error and stop_reasons and stop_reasons[-1] in ("error", "length"):
            # Pi's overflow recovery failed on its compaction call, so the failed call was never retried, even when
            # Gym does not count its error as an overflow. Pi also recovers a `length` reply cut below the output cap
            # this way, so that reply is not the run's result either. Pi wraps the compaction call's error in its own
            # message, which classify_outcome leaves unknown: retryable by default, even if that call hit the context
            # limit.
            model_limit, terminal_error = False, recovery_error
            compaction_failure = {"stopReason": "error", "errorMessage": recovery_error}
        # Pi's report of how its last model call failed, kept apart from the process exit that may take its place in
        # the error below (Pi exiting nonzero before its retry of a 503): the endpoint check reads this report only.
        provider_error = terminal_error if stop_reasons and stop_reasons[-1] == "error" and not model_limit else None
        terminal = next((event for _, event in reversed(events) if event.get("type") == "agent_end"), {})
        retrying = terminal.get("willRetry") is True
        if model_limit or (stop_reasons and stop_reasons[-1] == "aborted") or (cleanup["timed_out"] and retrying):
            # Expected model limits/interruptions, including a deadline before Pi's retry of an error, do not
            # invalidate partial work. They must not erase an independently confirmed worker or cleanup failure.
            terminal_error = None
        execution_error = cleanup["error"]
        mcp_failed = bool(mcp_servers) and cleanup["return_code"] == MCP_SETUP_ERROR_EXIT_CODE
        if mcp_failed:
            cause = f": {mcp_setup_failure}" if mcp_setup_failure else ""
            execution_error = execution_error or f"Required Gym MCP tools could not be initialized{cause}"
        ended_on_finish_tool = _ends_on_finish_tool(messages)
        if cleanup["return_code"] not in (None, 0) and not cleanup["timed_out"] and not model_limit:
            execution_error = execution_error or f"Pi exited with code {cleanup['return_code']}"
        if not stop_reasons:
            cached_tokens = None
            execution_error = execution_error or "Pi produced no assistant result"
        elif (
            stop_reasons[-1] not in ("stop", "length", "error", "aborted")
            and not cleanup["timed_out"]
            and not ended_on_finish_tool
        ):
            execution_error = execution_error or "Pi ended without a terminal assistant result"
        incomplete = (
            cleanup["timed_out"] or model_limit or (stop_reasons and stop_reasons[-1] in ("length", "aborted"))
        )
        if cleanup["timed_out"] and not stop_reasons and cleanup["error"] is None:
            execution_error = None
        error = execution_error or terminal_error
        # Classify a failed compaction call, not the overflow or cut-off reply it was recovering from.
        assistant = compaction_failure or next(
            (m for m in reversed(terminal.get("messages") or []) if m.get("role") == "assistant"), {}
        )
        reported_error = (
            bool(error) and not execution_error and _reported_model_error(assistant, cleanup, will_retry=retrying)
        )
        graded_error = None
        # A failure Pi reported from the model endpoint is classified below, not graded here.
        if error and not reported_error and self.config.verify_after_agent_error:
            graded_error = await self._gradable_agent_error(
                state,
                error,
                cleanup=cleanup,
                mcp_failed=mcp_failed,
                answered=bool(stop_reasons),
                provider_error=provider_error,
            )
            if graded_error is not None:
                error = None
        if graded_error is not None:
            # A run that also hit its time limit is graded as a timeout.
            status = "incomplete" if cleanup["timed_out"] else "failed"
        else:
            status = "failed" if error else "incomplete" if incomplete else "completed"
        # Under capture, name the response by Pi's last served call, so terminal attribution can match it.
        terminal_response_id = _served_terminal_response_id(events) if self._token_id_capture_enabled() else None
        response = NeMoGymResponse(
            id=terminal_response_id or f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=self.config.model,
            object="response",
            # Verifiers see Gym's MCP naming; the model's own names stay in the observations and model calls.
            output=[
                item.model_copy(update={"name": _gym_mcp_tool_name(item.name, list(mcp_servers))})
                if getattr(item, "type", None) == "function_call"
                else item
                for item in output
            ],
            status=status,
            error={"code": "server_error", "message": error} if error else None,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            usage=NeMoGymResponseUsage(
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                total_tokens=usage["input_tokens"] + usage["output_tokens"],
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=cached_tokens),
                output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=None),
            ),
            metadata={
                "harness_execution": "sandbox",
                **({"harness_hostname": runtime.hostname, "harness_pid": str(runtime.pid)} if runtime else {}),
                "pi_version": self.config.pi_version,
                AGENT_TIMEOUT_METADATA_KEY: str(timeout),
                **({"graded_agent_error": graded_error[:500]} if graded_error is not None else {}),
                # Stirrup's timeout report: the deadline stopped a run that had neither ended nor submitted. A run
                # a rollout stop ended (POST /rollouts/{rollout_id}/stop) says so in ng_rollout_stop instead.
                **(
                    {"stop_reason": "wall_time"}
                    if cleanup["timed_out"] and not state.session.expired and _was_still_working(events)
                    else {}
                ),
            },
        )
        conversation_input = [NeMoGymEasyInputMessage(role="system", content=system)] if system else []
        conversation_input.append(NeMoGymEasyInputMessage(role="user", content=prompt))
        try:
            state.observations = _build_pi_observations(
                events,
                state.request.episode_id.capture_key,
                self.config.model_server,
                [*conversation_input, *output],
                transcript_available=bool(output),
                capture_correlated=True,
            )
        except Exception:
            # Observation parsing must not turn a valid response/patch into a
            # failed episode (the existing local Pi path has the same policy).
            LOG.exception("failed to build sandbox Pi observations")
            state.observations = AgentObservationBundle(
                source="pi", gaps=[ObservationGap(code="observation_parse_failed")]
            )
        # The invocation record takes the response's status where Pi's last stop reason does not decide it: a graded
        # agent error, a failed recovery of an overflowed or cut-off reply (Pi's events still end on that reply), and
        # a limit stop.
        if graded_error is not None or compaction_failure is not None or (incomplete and not error):
            for record in state.observations.records:
                if isinstance(record, AgentInvocation):
                    record.status = status
        if runtime is None:
            state.observations.gaps.append(ObservationGap(code="runtime_info_unavailable"))
        if cleanup["return_code"] is None:
            state.observations.gaps.append(ObservationGap(code="worker_exit_code_unavailable"))
        state.observations.gaps.append(ObservationGap(code="reasoning_token_usage_unavailable"))
        state.observations.gaps.extend([*unusable_grant_gaps, *_gym_mcp_gaps(events)])
        if cached_tokens is None:
            state.observations.gaps.append(
                ObservationGap(
                    code="cached_token_usage_unavailable",
                    detail="Pi cache counters are absent, invalid, or defaulted to zero",
                )
            )
        if self.config.model_server is not None:
            try:
                capture_dirs = model_call_capture_dirs_from_config(self.server_client.global_config_dict)
                if capture_dirs:
                    rollout_id = state.request.episode_id.capture_key
                    await await_model_call_capture_quiescence(rollout_id, capture_dirs)
                    calls, _ = await asyncio.to_thread(
                        read_available_model_call_records, CaptureStore(capture_dirs[0], create=False), rollout_id
                    )
                    _associate_pi_compaction_calls(
                        state.observations, [call for call in calls if call.model_ref == self.config.model_server]
                    )
            except Exception:
                LOG.warning("Could not reconcile Pi captured calls", exc_info=True)
                state.observations.gaps.append(ObservationGap(code="model_call_reconciliation_failed"))
        if error:
            if reported_error:
                return self.report_outcome(response, assistant)
            raise RuntimeError(f"Pi agent failed: {error}")
        if status == "incomplete" and graded_error is None:
            # The limit that ended the run: the deadline while Pi was still working (not a rollout stop, which is no
            # limit of the agent's), the context window, or the per-call output cap.
            deadline = cleanup["timed_out"] and not state.session.expired and _was_still_working(events)
            limit = self.classify_outcome({**assistant, "timed_out": deadline})
            if model_limit or limit.failure_kind == MODEL_CONTEXT_LIMIT:
                response = self.report_context_limit(response)
            else:
                response = self.report_outcome(response, {**assistant, "timed_out": deadline})
        return self.report_rollout_stop(response, state.session)

    def model_post_init(self, __context: Any) -> None:
        self.sem = Semaphore(self.config.concurrency)

    def _workspace_root(self) -> Path:
        root = Path(self.config.workspace_root).expanduser() / f"pi_{uuid4().hex[:8]}"
        if not root.is_absolute():
            root = Path.cwd() / root
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _env(self, home: Path) -> dict[str, str]:
        env = {**os.environ, "HOME": str(home), "PI_SKIP_VERSION_CHECK": "1", "PI_TELEMETRY": "0"}
        env.update({k: v for k, v in self.config.env.items() if v})
        return env

    def _resolve_model_base_url(self, rollout_id: Optional[str] = None) -> str:
        if self.config.model_server is None:
            return ""
        return self.resolve_model_base_url(self.config.model_server.name, rollout_id)

    def _effective_model(self) -> str:
        return f"nemo/{self.config.model}" if self.config.model_server else self.config.model

    def _build_settings_config(self) -> dict[str, Any]:
        # Gym buffers completions before replaying SSE. Pi's default five-minute
        # HTTP idle limit can otherwise retry a model call still generating.
        timeout_ms = self.config.timeout * 1000
        settings = {
            "compaction": {"enabled": self.config.auto_compaction},
            "httpIdleTimeoutMs": timeout_ms,
            "retry": {"provider": {"timeoutMs": timeout_ms}},
        }
        return _merge_settings(settings, self.config.settings)

    def _build_models_config(self, rollout_id: Optional[str] = None) -> dict[str, Any]:
        config = copy.deepcopy(self.config.models_config)
        if self.config.model_server is None:
            return config
        providers = config.setdefault("providers", {})
        model: dict[str, Any] = {
            "id": self.config.model,
            "reasoning": True,
            "input": ["text"],
            "contextWindow": self.config.context_window,
            "maxTokens": self.config.max_output_tokens,
        }
        compat = {**_DEFAULT_PROVIDER_COMPAT, **self.config.provider_compat}
        level_map = dict(self.config.thinking_level_map)
        sampling = current_model_call_sampling()
        if sampling and sampling.max_output_tokens is not None:
            # Pi uses maxTokens to decide whether a length stop warrants compaction and retry,
            # even when remaining-context.mjs strips the limit from the outgoing request.
            cap = sampling.max_output_tokens
            model["maxTokens"] = (
                min(self.config.max_output_tokens, cap) if self.config.output_token_policy == "fixed" else cap
            )
        row_effort = sampling.reasoning_effort if sampling else None
        if row_effort:
            # Pi downgrades unsupported levels (including max) before constructing the model call.
            level_map[_pi_thinking(row_effort)] = row_effort
            compat["supportsReasoningEffort"] = True
        if level_map:
            model["thinkingLevelMap"] = level_map
        providers["nemo"] = {
            "baseUrl": self._resolve_model_base_url(rollout_id),
            "api": "openai-completions",
            "apiKey": "EMPTY",  # pragma: allowlist secret
            "compat": compat,
            "models": [model],
        }
        if rollout_id is not None:
            # Response IDs do not exist for HTTP errors; correlate every retry
            # with the same invocation used by _build_pi_observations.
            providers["nemo"]["headers"] = {"x-session-id": rollout_id}
        return config

    def _pi_extra_args(self) -> list[str]:
        args = list(self.config.extra_args)
        effort = current_model_call_reasoning_effort()
        if effort is not None:
            # Pi uses the last --thinking option before the positional separator.
            end = args.index("--") if "--" in args else len(args)
            args[end:end] = ["--thinking", _pi_thinking(effort)]
        return args

    async def _run_pi(
        self,
        instruction: str,
        system_prompt: Optional[str],
        *,
        rollout_id: Optional[str] = None,
        collect_observations: bool = True,
        timeout: float | None = None,
    ) -> tuple[list[Any], dict[str, int], str, list[tuple[float, dict[str, Any]]]]:
        timeout = self.config.timeout if timeout is None else timeout
        # Local callers still get automatic installation. Sandbox sessions never
        # enter this path, so their host does not need Pi, Node, or npm.
        row_effort = current_model_call_reasoning_effort()
        max_row = row_effort == "max"
        exact_version = self.config.pi_version and re.fullmatch(r"\d+\.\d+\.\d+", self.config.pi_version)
        if max_row and exact_version:
            _require_pi_max_effort(self.config.pi_version)
        if self._local_setup_task is None:
            # The version check runs the launcher and environment overrides that the run below uses.
            overrides = {key: value for key, value in self.config.env.items() if value}
            self._local_setup_task = asyncio.create_task(
                asyncio.to_thread(ensure_pi, self.config.pi_version, command=self.config.command_parts, env=overrides)
            )
        setup_task = self._local_setup_task
        try:
            # Share one installation across concurrent local calls. Cancelling
            # a caller must not release another caller to start a second install.
            await asyncio.shield(setup_task)
        except Exception:
            if self._local_setup_task is setup_task:
                self._local_setup_task = None
            raise
        if max_row and not exact_version:
            # One version probe for concurrent max rows. Ordinary requests and exact pins need no extra CLI process.
            async with self._local_max_effort_lock:
                if self._local_pi_version is None:
                    env = {**os.environ, **{key: value for key, value in self.config.env.items() if value}}
                    try:
                        self._local_pi_version = await asyncio.to_thread(
                            read_pi_version, self.config.command_parts, env
                        )
                    except RuntimeError as error:
                        raise HTTPException(
                            422, f"Could not verify Pi 0.80.6 or later for max reasoning effort: {error}"
                        ) from error
                _require_pi_max_effort(self._local_pi_version)
        effective_model = self._effective_model()
        provider, _, model_id = effective_model.partition("/")
        work_dir = self._workspace_root()
        home = work_dir / ".pi-home"
        (home / ".pi" / "agent").mkdir(parents=True, exist_ok=True)
        models_config = self._build_models_config(rollout_id)
        if models_config:
            (home / ".pi" / "agent" / "models.json").write_text(json.dumps(models_config, indent=2))
        (home / ".pi" / "agent" / "settings.json").write_text(json.dumps(self._build_settings_config()))
        env = self._env(home)

        cmd = [*self.config.command_parts, "--print", "--mode", "json", "--no-session"]
        if self.config.enable_tools and self.config.bash_timeout is not None:
            env["NEMO_GYM_PI_BASH_TIMEOUT"] = str(self.config.bash_timeout)
            cmd += ["--extension", str(Path(__file__).with_name("bash-timeout.mjs"))]
        if self.config.output_token_policy == "remaining_context":
            cmd += ["--extension", str(Path(__file__).with_name("remaining-context.mjs"))]
        if self.config.plain_system_prompt:
            cmd += ["--extension", str(Path(__file__).with_name("plain-prompt.mjs"))]
        if self.config.mcp_servers:
            mcp_path = home / "mcp-servers.json"
            with open(mcp_path, "w", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                json.dump({name: server.model_dump() for name, server in self.config.mcp_servers.items()}, stream)
            _set_mcp_environment(env, str(mcp_path))
            cmd += ["--extension", str(Path(__file__).with_name("gym_mcp.mjs"))]
        if provider:
            cmd += ["--provider", provider, "--model", model_id]
        else:
            cmd += ["--model", self.config.model]
        if not self.config.enable_tools:
            cmd.append("--no-builtin-tools")
        if self.config.thinking and row_effort is None:
            cmd += ["--thinking", self.config.thinking]
        if system_prompt:
            flag = "--system-prompt" if self.config.system_prompt_mode == "replace" else "--append-system-prompt"
            cmd += [flag, system_prompt]
        cmd += self._pi_extra_args()
        cmd.append(instruction)

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(work_dir),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            assert proc.stdout is not None and proc.stderr is not None
            # Read stdout as it streams, also when no observations are collected: a cancelled communicate() drops
            # what it had read, so a run stopped at its deadline would lose the transcript it printed.
            stdout_task = asyncio.create_task(_read_pi_stdout(proc.stdout))
            stderr_task = asyncio.create_task(proc.stderr.read())
            output_task = asyncio.gather(stdout_task, stderr_task, proc.wait())
            try:
                (stdout, events), stderr, _ = await asyncio.wait_for(asyncio.shield(output_task), timeout=timeout)
            except asyncio.TimeoutError:
                if proc.returncode is None:
                    proc.kill()
                (stdout, events), _, _ = await output_task
                events.append((time(), {"type": "_ng_process_exit", "timed_out": True}))
                LOG.warning("pi timed out after %ss", timeout)
                return (*parse_pi_events(stdout), self.config.model, events if collect_observations else [])
            if not collect_observations:
                events = []

            if proc.returncode == MCP_SETUP_ERROR_EXIT_CODE and self.config.mcp_servers:
                raise RuntimeError("Required Gym MCP tools could not be initialized")
            if proc.returncode not in (0, None):
                LOG.warning("pi exited %d: %s", proc.returncode, stderr.decode(errors="replace")[:500])
                events.append((time(), {"type": "_ng_process_exit", "return_code": proc.returncode}))
            output_items, usage = parse_pi_events(stdout)
            return output_items, usage, self.config.model, events
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    async def _create_episode(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        rollout_id: Optional[str] = None,
        collect_observations: bool = True,
    ) -> AgentEpisode:
        if self.config.gzip_requests_enabled:
            raise HTTPException(
                422, "Pi requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
            )
        body = body.model_copy(deep=True)
        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]

        user_message, system_prompt = self._conversation_input(body)
        system_prompt = system_prompt or None
        conversation_input = (
            [NeMoGymEasyInputMessage(role="system", content=system_prompt)] if system_prompt is not None else []
        )
        conversation_input.append(NeMoGymEasyInputMessage(role="user", content=user_message))
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)

        output_items, usage, model_name, events = await self._run_pi(
            user_message,
            system_prompt,
            rollout_id=rollout_id,
            collect_observations=collect_observations,
            timeout=timeout,
        )
        observed_output_items = list(output_items)
        if not observed_output_items and events:
            observed_output_items, _ = parse_pi_events("\n".join(json.dumps(event) for _, event in events))

        if not any(
            getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant"
            for item in output_items
        ):
            LOG.warning("pi produced no assistant message; padding empty output")
            output_items.append(
                NeMoGymResponseOutputMessage(
                    id=f"msg_{uuid4().hex}",
                    content=[NeMoGymResponseOutputText(text="", annotations=[])],
                    role="assistant",
                    status="completed",
                    type="message",
                )
            )

        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        # Under capture, name the response by Pi's last served call, so terminal attribution can match it.
        terminal_response_id = (
            _served_terminal_response_id(events)
            if rollout_id is not None and self._token_id_capture_enabled()
            else None
        )

        response = NeMoGymResponse(
            id=terminal_response_id or f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=model_name,
            object="response",
            output=output_items,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            usage=NeMoGymResponseUsage(
                input_tokens=input_tokens,
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=usage.get("cached_tokens")),
                output_tokens=output_tokens,
                output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=0),
                total_tokens=input_tokens + output_tokens,
            ),
            metadata={AGENT_TIMEOUT_METADATA_KEY: str(timeout)},
        )
        observations = AgentObservationBundle(source="pi")
        if collect_observations:
            invocation_id = rollout_id or response.id
            try:
                observations = _build_pi_observations(
                    events,
                    invocation_id,
                    self.config.model_server,
                    [*conversation_input, *observed_output_items],
                    transcript_available=bool(observed_output_items),
                    capture_correlated=rollout_id is not None and self.config.model_server is not None,
                )
            except Exception:
                LOG.exception("failed to build Pi observations")
                observations = AgentObservationBundle(
                    source="pi", gaps=[ObservationGap(code="observation_parse_failed")]
                )
            observations.gaps.append(ObservationGap(code="no_sandbox_runtime"))
        return AgentEpisode(response=response, observations=observations)

    async def responses(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        session_id = self._agent_session_id_from_request(request)
        if session_id is not None:
            state = self._require_agent_session(session_id)
            assert isinstance(state, PiSandboxSession)
            rollout_id = request.path_params.get("rollout_id")
            if state.request.episode_id.capture_key != rollout_id:
                raise AgentSessionConflictError("Pi activation does not match the seeded session and rollout route")
            if state.session.closing:
                raise AgentSessionConflictError("Pi session is closing")
            if state.task is None:
                # Validate and decode only for a new activation: a retry is compared with the stored request, so
                # its media are never decoded again. Bind the request before the first await so retries join one
                # invocation.
                validated, media = self._validate_request(body)
                prompt, system = self._conversation_input(validated)
                state.activation_request = body.model_copy(deep=True)
                state.task = asyncio.create_task(
                    self._sandbox_response(state, validated, prompt=prompt, system=system, media=media)
                )
            elif body != state.activation_request:
                raise AgentSessionConflictError("Pi sandbox sessions support one activation; retry the same request")
            # Session close owns cancellation. Losing an HTTP waiter must not stop the harness.
            return (await asyncio.shield(state.task)).model_copy(deep=True)
        # AnySWE, AnyTerminal and HarnessAgent pass generic Responses fields here.
        # Preserve their local CLI contract; only agent sessions enforce the new
        # request boundary. Legacy model selection and caps remain config-owned.
        path_params = getattr(request, "path_params", None)
        rollout_id = path_params.get("rollout_id") if isinstance(path_params, Mapping) else None
        episode = await self._create_episode(
            body,
            rollout_id=rollout_id,
            collect_observations=isinstance(rollout_id, str),
        )
        if not isinstance(rollout_id, str):
            return episode.response
        return episode.response.model_copy(
            update={_INTERNAL_OBSERVATIONS_KEY: episode.observations.model_dump(mode="json")}
        )

    async def run(self, request: Request, body: PiAgentRunRequest) -> PiAgentVerifyResponse:
        if self._agent_session_id_from_request(request) is not None:
            raise AgentSessionConflictError("Pi sessions require EnvironmentServer /run")
        if self.config.gzip_requests_enabled:
            raise HTTPException(
                422, "Pi requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
            )
        if self.config.resources_server is None:
            raise HTTPException(
                422, "Pi /run requires resources_server; use EnvironmentServer /run for sandbox sessions"
            )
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

            return PiAgentVerifyResponse.model_validate(
                verify_json
                | {"turns_used": turns, "finished_naturally": naturally}
                | ({"ng_agent_observations": observations} if observations is not None else {})
            )


if __name__ == "__main__":
    PiAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = PiAgent.run_webserver()  # noqa: F401
