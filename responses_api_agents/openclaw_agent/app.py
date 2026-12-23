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
import contextlib
import copy
import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import tempfile
from asyncio import Semaphore
from collections.abc import Mapping
from pathlib import Path
from time import time
from typing import Any, Callable, ClassVar, Optional
from urllib.parse import urlsplit
from uuid import uuid4

import psutil
from fastapi import HTTPException, Request
from pydantic import ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    AGENT_TIMEOUT_METADATA_KEY,
    HARNESS_RUNNER_FILE,
    HARNESS_RUNNER_SCRIPT,
    OUTPUT_LOG_FILE,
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
    SandboxNetworkAccess,
    SandboxSession,
    SimpleResponsesAPIAgent,
    reported_agent_outcome,
    resolve_agent_timeout,
    restrict_sandbox_network,
    shell_assignments,
)
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import ModelServerRef, ResourcesServerRef, get_global_config_dict
from nemo_gym.core import (
    AGENT_INVALID_OUTPUT,
    AGENT_LIMIT,
    AGENT_ROUTE_FAILED,
    AGENT_RUN_ERROR,
    AGENT_RUNTIME_UNSUPPORTED,
    AGENT_TIMEOUT,
    MODEL_CONTEXT_LIMIT,
    MODEL_OUTPUT_LIMIT,
    MODEL_REQUEST_ERROR,
    MODEL_TRANSPORT_ERROR,
    FailureHeader,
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
    NeMoGymSummary,
    NgFailureEvent,
    UnsupportedContentError,
    failure_report_for,
    observe_failure,
    split_text_and_media,
)
from nemo_gym.models import CaptureStore
from nemo_gym.rollouts import (
    await_model_call_capture_quiescence,
    model_call_capture_dirs_from_config,
    read_available_model_call_records,
)
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxExecResult,
    SandboxSpec,
    create_provider,
    read_text,
    resolve_provider_config,
    upload_text,
)
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse, MCPStreamableHTTPConnection, MCPToolAccess
from nemo_gym.trajectory import (
    AgentEpisode,
    AgentObservationBundle,
    ObservationGap,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.openclaw_agent.observability import (
    OPENCLAW_OBSERVATION_SOURCE,
    OpenClawSessionTree,
    build_openclaw_observation_tree,
    build_openclaw_observations,
    discover_openclaw_session_tree,
    has_conversation_branches,
    openclaw_dropped_call_name,
    openclaw_model_call_messages,
    openclaw_own_events,
    openclaw_subagent_session_id,
    parse_openclaw_session_events,
    reconcile_openclaw_calls,
)
from responses_api_agents.openclaw_agent.sandbox import (
    _SANDBOX_PATH_CHECK,
    GATEWAY_TURN_SCRIPT,
    PROVIDER_REPLAY_READY,
    PROVIDER_REPLAY_RECEIPT,
    OpenClawSandboxSession,
)
from responses_api_agents.openclaw_agent.sandbox_runtime import (
    EXEC_TOOL_UNAVAILABLE,
    ExecToolUnavailableError,
    upload_openclaw_runtime,
    uploaded_runtime_dir,
)
from responses_api_agents.openclaw_agent.setup_openclaw import (
    DEFAULT_NODE_VERSION,
    ensure_openclaw,
    node_satisfies_range,
)
from responses_api_agents.openclaw_agent.task_context import (
    read_task_context,
    task_mcp_servers,
    task_skill_names,
    task_skills_dir,
)


LOG = logging.getLogger(__name__)
_INTERNAL_OBSERVATIONS_KEY = "_ng_agent_observations"
_SANDBOX_SESSION_KEY = "nemo_gym_openclaw_sandbox_session"


def _decode_last_json_dict_suffix(raw: str) -> Optional[dict[str, Any]]:
    text = raw.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for start in range(len(text) - 1, -1, -1):
        if text[start] != "{":
            continue
        try:
            obj, consumed = decoder.raw_decode(text[start:])
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and not text[start + consumed :].strip():
            return obj
    return None


def _text_from_openclaw_payloads(envelope: dict[str, Any]) -> str:
    payloads = envelope.get("payloads")
    if not isinstance(payloads, list):
        payloads = []
    parts = [p["text"].strip() for p in payloads if isinstance(p, dict) and (p.get("text") or "").strip()]
    if parts:
        return "\n\n".join(parts)
    final = (envelope.get("meta") or {}).get("finalAssistantVisibleText")
    return final.strip() if isinstance(final, str) else ""


def _openclaw_output_items(envelope: dict[str, Any]) -> list[Any]:
    """Read envelope text independently of optional numeric usage metadata."""
    text = _text_from_openclaw_payloads(envelope)
    output_items: list[Any] = []
    if text:
        output_items.append(
            NeMoGymResponseOutputMessage(
                id="msg-0",
                content=[NeMoGymResponseOutputText(type="output_text", text=text, annotations=[])],
                role="assistant",
                status="completed",
                type="message",
            )
        )
    return output_items


def parse_openclaw_output(stdout: str) -> tuple[list[Any], dict[str, int | None]]:
    """Parse the ``openclaw agent --json`` envelope at the end of *stdout*.

    Returns the envelope's assistant text as output items and its aggregate usage: ``input_tokens`` (cache reads
    included), ``output_tokens``, ``cached_tokens`` (None unless a positive cache read was reported) and
    ``reasoning_tokens``, always None here: OpenClaw's envelope total counts a call without a reasoning count as zero
    and omits a zero total, so only per-call transcript counts can establish it. Without an envelope it returns no
    items and zero input and output counts.
    """
    envelope = _decode_last_json_dict_suffix(stdout)
    if not envelope:
        return [], {"input_tokens": 0, "output_tokens": 0, "cached_tokens": None, "reasoning_tokens": None}
    output_items = _openclaw_output_items(envelope)

    meta = envelope.get("meta") if isinstance(envelope.get("meta"), dict) else {}
    agent_meta = meta.get("agentMeta") if isinstance(meta.get("agentMeta"), dict) else {}
    usage = agent_meta.get("usage") if isinstance(agent_meta.get("usage"), dict) else {}
    cache_read = int(usage.get("cacheRead") or 0)
    input_tokens = int(usage.get("input") or 0) + cache_read
    output_tokens = int(usage.get("output") or 0)
    return output_items, {
        "reasoning_tokens": None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        # The pinned provider defaults unavailable backend cache details to zero, so only a positive
        # count is a measurement.
        "cached_tokens": cache_read if cache_read > 0 else None,
    }


def _unique_usage_messages(
    assistants: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[ObservationGap]]:
    # OpenClaw rewrites transcript branches by appending the original messages
    # again. Entry IDs change, but the provider response ID and message do not.
    identified: dict[str, dict[str, Any]] = {}
    ambiguous: set[str] = set()
    unidentified = []
    gaps = []
    for message in assistants:
        response_id = message.get("responseId")
        if not isinstance(response_id, str) or not response_id.strip():
            unidentified.append(message)
            gaps.append(
                ObservationGap(
                    code="model_call_usage_identity_unavailable",
                    detail="Usage counted per transcript record; missing response ID prevents rewrite deduplication",
                )
            )
        elif response_id not in identified:
            identified[response_id] = message
        elif message != identified[response_id]:
            ambiguous.add(response_id)
    for response_id in sorted(ambiguous):
        gaps.append(
            ObservationGap(
                code="model_call_usage_identity_ambiguous",
                detail=f"Conflicting transcript messages for response ID {response_id}; usage excluded from totals",
            )
        )
    return [message for key, message in identified.items() if key not in ambiguous] + unidentified, gaps


def _retained_model_response_id(
    events: list[dict[str, Any]], output: list[Any], *, session_id: str, include_reasoning: bool
) -> str | None:
    """Identify the retained terminal model reply without attributing rewritten or synthetic output."""
    if any(event.get("type") == "session" and event.get("id") not in (None, session_id) for event in events):
        return None
    messages = [event for event in events if event.get("type") == "message" and isinstance(event.get("message"), dict)]
    last_native_index = next(
        (i for i in reversed(range(len(messages))) if messages[i]["message"].get("api") != "cli"), None
    )
    if last_native_index is None or has_conversation_branches(events):
        return None
    last_event = messages[last_native_index]
    last = last_event["message"]
    response_id = last.get("responseId")
    if (
        last.get("role") != "assistant"
        or last.get("api") != "openai-completions"
        or last.get("stopReason") != "stop"
        or not isinstance(response_id, str)
        or not response_id.strip()
        or any(
            event["message"] != last
            for event in messages
            if event["message"].get("api") != "cli" and event["message"].get("responseId") == response_id
        )
    ):
        return None
    expected = parse_openclaw_session_items([last_event], include_input=include_reasoning)
    if (
        not expected
        or len(expected) > len(output)
        or not any(getattr(item, "type", None) == "message" for item in expected)
        or any(getattr(item, "type", None) not in {"message", "reasoning"} for item in expected)
    ):
        return None

    def content(items: list[Any]) -> list[dict[str, Any]] | None:
        normalized = []
        for item in items:
            if isinstance(item, dict):
                normalized.append({name: value for name, value in item.items() if name != "id" and value is not None})
            elif callable(getattr(item, "model_dump", None)):
                normalized.append(item.model_dump(mode="json", exclude={"id"}, exclude_none=True))
            else:
                return None
        return normalized

    # Some CLI versions append a text-only mirror after the provider's reasoning and answer.
    # It must reproduce the native answer before it can count as part of the retained suffix.
    mirrors = messages[last_native_index + 1 :]
    for event in mirrors:
        mirror = parse_openclaw_session_items([event], include_input=include_reasoning)
        if event["message"].get("api") != "cli" or event["message"].get("stopReason") != "stop":
            return None
        if content(mirror) != content(expected[-1:]):
            return None
        expected.extend(mirror)
    if len(expected) > len(output) or content(expected) != content(output[-len(expected) :]):
        return None
    return response_id


def _reasoning_tokens(usage_messages: list[dict[str, Any]]) -> int | None:
    """Sum the per-call reasoning token counts, or return None unless every call reported one."""
    counts = [
        message["usage"].get("reasoningTokens") if isinstance(message.get("usage"), dict) else None
        for message in usage_messages
    ]
    if counts and all(type(count) is int and count >= 0 for count in counts):
        return sum(counts)
    return None


def parse_openclaw_session_items(events: list[dict[str, Any]], *, include_input: bool = False) -> list[Any]:
    """Convert OpenClaw session events into Gym conversation items.

    OpenClaw drops a call to a tool it does not know from the assistant message it saves, but saves the
    error result for it (see ``openclaw_dropped_call_name``). Such a result gets its call back, named by the
    result's ``toolName`` and with empty arguments (the session does not keep them). The call goes at the
    end of the assistant turn it belongs to, before that turn's first result, so the calls of one turn stay
    together whatever the order of their results.
    """
    output_items: list[Any] = []
    call_ids: set[str] = set()
    turn_end: int | None = None
    for event in events:
        event_id = event.get("id")
        if event.get("type") != "message":
            continue
        message = event.get("message") or {}
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")

        if include_input and role in {"user", "system", "developer"}:
            text = content if isinstance(content, str) else ""
            if isinstance(content, list):
                text = "\n".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and isinstance(block.get("text"), str) and block["text"]
                )
            if (
                role == "user"
                and isinstance(content, list)
                and any(isinstance(block, dict) and block.get("type") == "image" for block in content)
            ):
                parts = [
                    {
                        "type": "input_image",
                        "image_url": f"data:{block['mimeType']};base64,{block['data']}",
                        "detail": "auto",
                    }
                    if block.get("type") == "image"
                    else {"type": "input_text", "text": block["text"]}
                    for block in content
                    if isinstance(block, dict) and (block.get("type") == "image" or isinstance(block.get("text"), str))
                ]
                output_items.append(NeMoGymEasyInputMessage(role=role, content=parts))
            elif text:
                output_items.append(NeMoGymEasyInputMessage(role=role, content=text))
            continue
        if not include_input and not isinstance(content, list):
            continue

        if role == "assistant":
            reasoning = []
            for key in ("reasoning_content", "reasoning_text", "thinking"):
                value = message.get(key)
                if isinstance(value, str) and value:
                    reasoning.append(value)
            message_reasoning = message.get("reasoning")
            if isinstance(message_reasoning, str) and message_reasoning:
                reasoning.append(message_reasoning)
            elif isinstance(message_reasoning, dict):
                for key in ("content", "text", "summary"):
                    value = message_reasoning.get(key)
                    if isinstance(value, str) and value:
                        reasoning.append(value)
            if isinstance(content, list):
                reasoning.extend(
                    text
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") in {"thinking", "reasoning"}
                    and isinstance((text := block.get("thinking") or block.get("text") or block.get("reasoning")), str)
                    and text
                )
            if include_input and reasoning:
                output_items.append(
                    NeMoGymResponseReasoningItem(
                        id=f"rs_{event_id or len(output_items)}",
                        summary=[NeMoGymSummary(text="\n".join(reasoning), type="summary_text")],
                    )
                )

            texts = [content] if include_input and isinstance(content, str) and content else []
            if isinstance(content, list):
                texts = [
                    block["text"] for block in content if isinstance(block, dict) and (block.get("text") or "").strip()
                ]
                if include_input:
                    texts = [
                        block["text"]
                        for block in content
                        if isinstance(block, dict)
                        and block.get("type") not in {"thinking", "reasoning", "toolCall"}
                        and isinstance(block.get("text"), str)
                        and block["text"].strip()
                    ]
            if texts:
                output_items.append(
                    NeMoGymResponseOutputMessage(
                        id=f"msg-{len(output_items)}",
                        content=[NeMoGymResponseOutputText(type="output_text", text="\n".join(texts), annotations=[])],
                        role="assistant",
                        status="completed",
                        type="message",
                    )
                )
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict) or block.get("type") != "toolCall":
                    continue
                args = block.get("arguments")
                if include_input and args is None:
                    args = block.get("partialArgs")
                arguments = json.dumps(args) if isinstance(args, (dict, list)) else str(args or "")
                call_id = block.get("id") or f"call-{uuid4().hex[:8]}"
                call_ids.add(call_id)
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
            turn_end = len(output_items)

        elif role == "toolResult":
            call_id = message.get("toolCallId") or (message.get("tool_call_id") if include_input else "") or ""
            result_text = content if include_input and isinstance(content, str) else ""
            if isinstance(content, list):
                result_text = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            if include_input and not result_text and message.get("details") is not None:
                result_text = json.dumps(message["details"], ensure_ascii=False)
            tool_name = openclaw_dropped_call_name(message)
            if call_id and call_id not in call_ids and tool_name is not None:
                call_ids.add(call_id)
                position = len(output_items) if turn_end is None else turn_end
                output_items.insert(
                    position,
                    NeMoGymResponseFunctionToolCall(
                        arguments="",
                        call_id=call_id,
                        name=tool_name,
                        type="function_call",
                        id=call_id,
                        status="completed",
                    ),
                )
                turn_end = position + 1
            output_items.append(
                NeMoGymFunctionCallOutput(
                    type="function_call_output",
                    call_id=call_id,
                    output=result_text,
                    status="completed",
                )
            )

    return output_items


def openclaw_session_conversation(
    events: list[dict[str, Any]],
    *,
    input_items: list[Any] | None = None,
    fallback_output: list[Any] | None = None,
) -> list[Any]:
    """Prefer retained transcript items and fill only evidence missing from the artifact."""
    conversation = parse_openclaw_session_items(events, include_input=True)
    inputs = input_items or []
    fallback = fallback_output or []
    if not conversation:
        return [*inputs, *fallback]
    retained_roles = {
        role for item in conversation if (role := getattr(item, "role", None)) in {"user", "system", "developer"}
    }
    missing_inputs = (
        [item for item in inputs if getattr(item, "role", None) not in retained_roles] if retained_roles else inputs
    )
    if missing_inputs:
        conversation = [*missing_inputs, *conversation]
    if fallback and not any(
        getattr(item, "role", None) == "assistant"
        or getattr(item, "type", None) in {"reasoning", "function_call", "function_call_output"}
        for item in conversation
    ):
        conversation.extend(fallback)
    return conversation


def _local_session_output_items(events: list[dict[str, Any]]) -> list[Any]:
    # Input events do not contribute to local output item IDs, and input media may be absent from an export.
    output_events = [
        event
        for event in events
        if isinstance(message := event.get("message"), dict) and message.get("role") in {"assistant", "toolResult"}
    ]
    return parse_openclaw_session_items(output_events, include_input=True)


def parse_openclaw_session(session_text: str) -> list[Any]:
    """Convert an OpenClaw session .jsonl into Gym output items, including tool calls."""
    return _local_session_output_items(parse_openclaw_session_events(session_text))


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


def _sandbox_prepare_command(workdir: str, directory: str, runtime: str) -> str:
    # Bootstrap with POSIX sh; the runtime installer and harness runner require Bash.
    bootstrap = """set -eu
set --
command -v bash >/dev/null 2>&1 || set -- "$@" bash
if [ "$#" -gt 0 ]; then
    [ "$(id -u)" = 0 ] || { echo "OpenClaw sandbox execution requires $*: preinstall these tools or use a root image." >&2; exit 1; }
    if command -v apk >/dev/null 2>&1; then
        apk add --no-cache "$@"
    elif command -v apt-get >/dev/null 2>&1; then
        apt-get update
        DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
    else
        echo "OpenClaw sandbox execution requires $*: preinstall these tools (automatic installation requires apt-get or apk)." >&2
        exit 1
    fi
fi
"""
    check_paths = f"(set -- {shlex.join([workdir, str(Path(directory).parent), runtime])}{_SANDBOX_PATH_CHECK})"
    # Create the directories that activation uploads into as the sandbox user: an upload creates missing parents
    # as root on Docker, and OpenClaw must still create its SQLite store and sessions beside the uploaded files.
    state = directory + "/home/.openclaw"
    owned = shlex.join([state + "/media", state + "/agents/main/agent", directory + "/provider_plugin"])
    return bootstrap + f"{check_paths} && mkdir -p {owned}"


# One ``openclaw mcp probe`` per MCP grant: CLI startup, connection and tool listing.
_MCP_PROBE_TIMEOUT_SECONDS = 120


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_HTTP_STATUS = re.compile(r"\bHTTP (\d{3})\b")
_CONTEXT_WINDOW_EXCEEDED = re.compile(r"Context window exceeded: estimated input .+ leaves only .+")
_PROBE_LIMIT = re.compile(r"probe exceeded [0-9.]+ s")
# Bootstrap failures before OpenClaw starts, as the runner or interpreter reports them in output.log.
_BOOTSTRAP = (
    ("FileNotFoundError", "executable not found"),
    ("No such file or directory", "executable not found"),
    ("PermissionError", "permission denied"),
    ("Permission denied", "permission denied"),
)


def _url_origin(url: str | None) -> str | None:
    """scheme://host[:port] of a configured server URL, without path, query or userinfo."""
    try:
        parts = urlsplit(url or "")
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return None
    return f"{parts.scheme}://{parts.hostname}{port}" if parts.scheme and parts.hostname else None


def _mcp_probe_problem(name: str, result: SandboxExecResult, *, url: str | None = None) -> str | None:
    """Why ``openclaw mcp probe <name> --json`` did not prove a connection, or None if it did.

    The answer goes into a 502 or a gap, so it holds only classifications: the error kind, an HTTP status, a
    bootstrap class and the configured server's origin. Probe output itself is untrusted (it can echo server bodies
    or credentials) and stays in the probe's own files.
    """
    output = (result.stdout or "") + (result.stderr or "")
    origin = _url_origin(url)
    where = f" ({origin})" if origin else ""
    status = _HTTP_STATUS.search(output)
    if result.error_type == "timeout":
        limit = _PROBE_LIMIT.fullmatch((result.stderr or "").strip())
        return f"timeout: {limit.group(0)}" if limit else "timeout"
    if result.return_code != 0 or result.error_type is not None:
        kind = result.error_type or f"exit {result.return_code}"
        detail = next((label for marker, label in _BOOTSTRAP if marker in output), None)
        if status:
            detail = f"HTTP {status.group(1)}{where}"
        return f"{kind}: {detail}" if detail else kind
    start = (result.stdout or "").find("{")
    try:
        report, _ = json.JSONDecoder().raw_decode((result.stdout or "")[start:]) if start >= 0 else (None, 0)
    except ValueError:
        report = None
    if not isinstance(report, dict) or not isinstance(report.get("servers"), dict):
        return "unreadable probe output"
    diagnostics = [
        str(item.get("message"))
        for item in report.get("diagnostics") or []
        if isinstance(item, dict) and item.get("serverName") == name
    ]
    if diagnostics:
        status = _HTTP_STATUS.search(" ".join(diagnostics))
        return f"{f'HTTP {status.group(1)}' if status else 'connection failed'}{where}"
    if name not in report["servers"]:
        return "not connected"
    return None


def _same_mcp_endpoint(task_server: Mapping[str, Any], grant: MCPToolAccess) -> bool:
    """Whether a task's MCP server entry and a grant reach one endpoint over streamable HTTP, a grant's transport."""
    if task_server.get("transport") != "streamable-http":
        return False
    try:
        return MCPStreamableHTTPConnection(url=task_server.get("url")).url == grant.connection.url
    except ValidationError:
        return False


# The version fast path can succeed on a Node release the agent refuses at activation.
_RUNTIME_VERSION_REPORT = (
    "const pkg = require(process.argv[1]);"
    "process.stdout.write([pkg.version, process.versions.node, pkg.engines.node].join('\\n'))"
)


# OpenClaw 2026.11.5 runs exec-tool commands through its compiled process helper (@openclaw/proc-safe), whose glibc
# build needs glibc 2.33 or newer. Exits 4 when the helper does not load; releases without the helper pass.
# install_openclaw_runtime.sh runs the same check.
_EXEC_HELPER_CHECK = (
    'const r=require("module").createRequire(process.argv[1]); let p; '
    'try { p=r.resolve("@openclaw/proc-safe/reaper") } catch { process.exit(0) } '
    'import(require("url").pathToFileURL(p).href).then((m)=>process.exit(m.isSupported()?0:4))'
)


def _exec_tool_refusal(openclaw_version: str, detail: str) -> AgentSeedRejectedError:
    """The seed refusal for a task image that cannot load the exec tool's process helper.

    The refusal fails the episode once. The harness failure it is raised from names the kind. FastAPI answers the
    refusal inside the route, where no middleware sees it raised, so the refusal carries the failure report itself,
    with that failure selected: the caller's client rebuilds the same event as the cause of the 422.
    """
    failure = NgFailureEvent(
        boundary="harness",
        failure_kind=AGENT_RUNTIME_UNSUPPORTED,
        failure_reason=(
            f"OpenClaw {openclaw_version} {EXEC_TOOL_UNAVAILABLE}: its compiled process helper does not load "
            "(it needs glibc 2.33 or newer, or musl)."
        ),
        operation="openclaw.setup",
        stage="seed",
    )
    observe_failure(failure)
    refusal = AgentSeedRejectedError(detail)
    refusal.headers = FailureHeader.encode(failure_report_for(failure))
    refusal.__cause__ = failure
    return refusal


def _required_mcp_failure(operation: str, detail: str, cause: BaseException | None = None) -> HTTPException:
    """The 502 for a required MCP server that did not connect, naming the harness operation that failed.

    FastAPI answers it inside the route, so the reply carries the failure report itself, with the harness failure
    selected. A reader of the reply, or of the failure events saved from it, can then tell this activation from
    another gateway error. ``cause`` is a failure from below the operation, such as the sandbox provider's.
    """
    failure = NgFailureEvent(
        boundary="harness",
        failure_kind=AGENT_ROUTE_FAILED,
        failure_reason=detail,
        operation=operation,
        stage="agent",
    )
    failure.__cause__ = cause
    error = HTTPException(502, detail, headers=FailureHeader.encode(failure_report_for(failure)))
    error.__cause__ = failure
    return error


# Gym's model server already retries upstream rate limits and errors, so sandbox sessions keep the two same-model
# retries 2026.6.11 made. 2026.11.5 reads them from the agent's session settings and otherwise retries a rate limit up
# to 15 times; releases without the setting ignore it.
_SESSION_SETTINGS = {"retry": {"provider": {"maxRetries": 2}}}


def _envelope_error(envelope: dict[str, Any]) -> dict[str, Any] | None:
    """Return the error from either form of the 2026.11.5 stdout envelope.

    A rejected model request prints ``{"ok": false, "error": {...}}``; a run that ends on a model idle timeout or a
    context overflow prints its result envelope with ``meta.error``. Both exit 1.
    """
    error = envelope.get("error")
    if envelope.get("ok") is False and isinstance(error, dict):
        return error
    meta = envelope.get("meta")
    error = meta.get("error") if isinstance(meta, dict) else None
    return error if isinstance(error, dict) else None


# OpenClaw ends a turn when the model keeps making one tool call that fails the same way three times in a row. The
# assistant message that ends the turn has this error code, and its error message is one fixed sentence that names
# the tool and why the call failed. Two of the reasons are decided before the tool runs: the arguments do not pass
# the tool's validation, or no such tool exists. A call that failed inside the tool is left out: that failure can
# be the tool's own.
_REPEATED_TOOL_ERROR_CODE = "openclaw_repeated_tool_error"
_REPEATED_UNUSABLE_TOOL_CALL = re.compile(
    r"OpenClaw stopped this turn: the same [A-Za-z0-9_.-]{1,64} call failed 3 times "
    r"\((?:invalid arguments|unknown tool)\)\. Check the tool inputs or service, then use a changed request\."
)
# The error OpenClaw gives a model reply whose tool call it cannot use: the call names no tool it has or its
# arguments are not valid JSON. OpenClaw rejects the call before any tool runs, asks the model again, and ends the
# turn with this message when every reply is the same.
_UNUSABLE_TOOL_CALL_REPLY = "Provider returned an incomplete or malformed tool call"
# OpenClaw's session watchdog stops a turn that made no progress for its fixed allowance: no finished tool call and no
# reply with an answer or a tool call. A model call that is still open extends the allowance to that call's timeout.
_REPLY_STALLED = "Reply operation stalled"
# The Gateway's error for a turn that its own last step could no longer settle, and the CLI's log line that says why
# a session's turn had no answer. Together with a last reply cut at the output limit they name that limit as the
# ending.
_TURN_SETTLEMENT_CLOSED = "session placement turn settlement is closed"
_INCOMPLETE_TURN_LOGGED = re.compile(r"incomplete turn detected: [^\n]*")
# The error of a model request whose response stream opened and delivered no event before OpenClaw's first-event
# timeout. The provider, API and model names and a hint follow the sentence.
_FIRST_EVENT_TIMEOUT = re.compile(
    r"(?:[a-z]+ )?HTTP stream opened but did not deliver a first SSE event within \d+ms after streaming headers "
    r"\(first-event timeout\)\."
)


def _runtime_matches(report: str, version: str) -> bool:
    try:
        package, node, engines = report.splitlines()
        return package == version and bool(engines) and node_satisfies_range(node, engines)
    except ValueError:
        return False


# `openclaw agent` options that choose the session; when extra_args sets one, the adapter adds no --session-id.
_SESSION_SELECTOR_ARGS = frozenset({"--session-id", "--session-key", "--to", "-t"})
# A session id that can name an exported transcript file without reaching outside the export directory.
_SESSION_ID_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")


def _version_tuple(openclaw_version: str) -> tuple[int, ...]:
    """The numeric parts of an exact OpenClaw version, without its build suffix: 2026.11.5-1 is (2026, 11, 5)."""
    return tuple(map(int, openclaw_version.split("-")[0].split(".")))


def _artifact_session_tree(
    artifacts: Mapping[str, str], root_session_id: str
) -> tuple[OpenClawSessionTree, list[ObservationGap]]:
    """Resolve the session lineage from a sandbox activation's collected session index and transcripts.

    The root session is the tree's first, under the session ID its model calls carry; sub-agents keep their
    session key. This writes and parses every transcript: call it off the event loop.
    """
    store = "home/.openclaw/agents/main/sessions/"
    with tempfile.TemporaryDirectory() as directory:
        sessions = Path(directory, "main", "sessions")
        sessions.mkdir(parents=True)
        for name, text in artifacts.items():
            if name.startswith(store):
                (sessions / Path(name).name).write_text(text)
        tree, gaps = discover_openclaw_session_tree(Path(directory), root_session_id)
    root_key = tree[0][0] if tree else None
    return [
        (root_session_id if key == root_key else key, root_session_id if parent == root_key else parent, events)
        for key, parent, events in tree
    ], gaps


def _explicit_session_id(args: list[str]) -> Optional[str]:
    """The session id that ``extra_args`` pass with ``--session-id``, when they pass exactly one usable id."""
    ids = [value for flag, value in zip(args, args[1:]) if flag == "--session-id"]
    ids += [arg.split("=", 1)[1] for arg in args if arg.startswith("--session-id=")]
    return ids[0] if len(ids) == 1 and _SESSION_ID_PATTERN.fullmatch(ids[0]) else None


def _export_launch(command_parts: list[str], *, cwd: Path, path: Optional[str]) -> Optional[tuple[str, str]]:
    """The interpreter and OpenClaw entrypoint that run the transcript exporter like the configured command.

    The exporter resolves the OpenClaw SDK from the entrypoint. A one-word command is the launcher itself and runs
    under ``node`` from ``PATH``. A longer command must give the entrypoint as a path after its interpreter, as in
    ``/opt/node/bin/node /opt/openclaw/node_modules/openclaw/openclaw.mjs``. A package runner such as ``npx openclaw``
    selects the package by its own rules, so it has no entrypoint here and the export is skipped.
    """
    if len(command_parts) == 1:
        interpreter, entrypoint = shutil.which("node", path=path), shutil.which(command_parts[0], path=path)
    else:
        interpreter = shutil.which(command_parts[0], path=path)
        scripts = [cwd / part for part in command_parts[1:] if "/" in part and (cwd / part).is_file()]
        entrypoint = str(scripts[-1]) if scripts else None
    return (interpreter, entrypoint) if interpreter and entrypoint else None


# OpenClaw moved agents.defaults.memorySearch to memory.search in 2026.8.1: its doctor migration
# "memorySearch->memory.search" first ships in that tag, and 2026.11.5 rejects the old key.
_MEMORY_SEARCH_MOVED_IN = (2026, 8, 1)
# The first release whose Gateway was checked to run sub-agents for a sandbox session (see run_gateway_turn.mjs).
_SUBAGENTS_SINCE = (2026, 11, 5)
# The provider entry a sub-agent runs the configured model through: a copy of the root's with its own session ID.
_SUBAGENT_PROVIDER = "nemo-subagents"


class OpenClawAgentConfig(BaseResponsesAPIAgentConfig):
    resources_server: Optional[ResourcesServerRef] = None
    model_server: Optional[ModelServerRef] = None
    concurrency: int = 32
    command: str = "openclaw"
    model: str = "nvinf/nvidia/meta/llama-3.3-70b-instruct"
    node_bin_dir: Optional[str] = None
    # extra env vars for the subprocess e.g. API keys
    env: dict[str, str] = Field(default_factory=dict)
    workspace_root: str = "outputs/openclaw_agent/workspaces"
    openclaw_agent_id: str = "main"
    thinking: str = "off"
    system_prompt: Optional[str] = None
    setup_timeout: int = 900
    timeout: int = Field(default=900, gt=0)
    model_timeout_seconds: int = Field(default=600, gt=0)
    # OpenClaw's `agents.defaults.compaction.timeoutSeconds`: how long one context summarization call may run
    # before OpenClaw cancels it. Unset, the key is not written and OpenClaw's own default applies.
    compaction_timeout_seconds: int | None = Field(default=None, gt=0)
    extra_args: list[str] = []
    openclaw_config: dict[str, Any] = Field(default_factory=dict)
    context_window: Optional[int] = None
    max_output_tokens: Optional[int] = None
    model_compat: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Flags merged into the `compat` block of the generated model entry "
            "(OpenClaw's `models.providers.<id>.models[].compat`), for what the Gym model server's endpoint needs: "
            "for example `requiresReasoningContentOnAssistantMessages: true`, which makes OpenClaw return a "
            "reply's `reasoning_content` on its later requests."
        ),
    )
    image_input: bool = Field(
        default=False,
        description="Declare image input in sandbox sessions even without prompt images, for images read by tools.",
    )
    # required: every config must pin an explicit version so runs are reproducible and cannot silently drift
    openclaw_version: str
    sandbox_provider: str | None = None
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    network_access: SandboxNetworkAccess = Field(
        default="inherit",
        description=(
            "Egress of a sandbox OpenClaw creates: `model_only` allows only the model server's host, "
            "`model_and_tools` also each MCP grant's host. A borrowed task sandbox keeps its owner's network, so a "
            "session that borrows one rejects any other value than `inherit`."
        ),
    )
    sandbox_runtime_dir: Optional[str] = Field(
        default=None,
        pattern=r"^/",
        description=(
            "Directory inside the sandbox that already holds `node/` and `openclaw/` as "
            "`install_openclaw_runtime.sh` lays them out, for sandboxes that cannot download the runtime. Setup "
            "checks that it holds `openclaw_version` instead of installing one."
        ),
    )
    sandbox_runtime_upload: bool = Field(
        default=False,
        description=(
            "Prepare the runtime on the agent server host for the sandbox's platform and upload it, instead of "
            "downloading it inside the sandbox. Installing then needs only `bash`, `tar` and `gzip` in the sandbox: "
            "no network, no root and no package manager. The image must hold the shared libraries the official "
            "Node.js build links to, such as `libstdc++.so.6`. Cannot be combined with `sandbox_runtime_dir`."
        ),
    )
    sandbox_install_timeout_seconds: float = Field(default=600, gt=0, allow_inf_nan=False)
    # Per-request timeout of a sandbox session's MCP tool grants, written as OpenClaw's
    # mcp.servers.<name>.requestTimeoutMs (2026.6.11 and later read it; 2026.11.5 refuses the retired `timeout`).
    mcp_tool_timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    subagents: bool = Field(
        default=False,
        description=(
            "Offer OpenClaw's sub-agent tools (`sessions_spawn`, `sessions_yield`, `subagents`) in sandbox sessions. "
            "Each activation then runs through an OpenClaw Gateway started in the sandbox for that activation, "
            "because `openclaw agent --local` cannot run sub-agents, and ends when the session and its sub-agents "
            "have no work left. The Gateway needs about 2.5 GB of memory in the sandbox. Requires "
            "`openclaw_version` 2026.11.5 or later."
        ),
    )

    @model_validator(mode="after")
    def _one_sandbox_runtime_source(self) -> "OpenClawAgentConfig":
        if self.sandbox_runtime_upload and self.sandbox_runtime_dir:
            raise ValueError(
                "sandbox_runtime_upload uploads a runtime and sandbox_runtime_dir names one already in the sandbox; "
                "set only one of them"
            )
        return self

    @property
    def command_parts(self) -> list[str]:
        return shlex.split(self.command)


class OpenClawAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class OpenClawAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    turns_used: int = 0
    finished_naturally: bool = False
    ng_agent_observations: AgentObservationBundle | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


class OpenClawAgent(SimpleResponsesAPIAgent):
    """Runs the OpenClaw CLI (openclaw agent --local --json)"""

    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """Read pinned assistant errors or the CLI's typed context-overflow envelope; tested on 2026.11.5."""
        if native_result.get("timed_out"):
            return AgentOutcome(failure_kind=AGENT_TIMEOUT)
        if native_result.get("stopReason") == "length":
            return AgentOutcome(failure_kind=MODEL_OUTPUT_LIMIT)
        if native_result.get("stalled_after_reply"):
            # The session watchdog, a limit of the harness, stopped the turn after a completed reply.
            return AgentOutcome(failure_kind=AGENT_LIMIT)
        context_overflow = native_result.get("kind") == "context_overflow"
        message = str(native_result.get("message" if context_overflow else "errorMessage") or "")
        match = re.match(r"^(?:HTTP )?([45]\d{2})(?::|\s|$)", message)
        if context_overflow or (
            native_result.get("stopReason") == "error" and _CONTEXT_WINDOW_EXCEEDED.fullmatch(message)
        ):
            return AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT)
        if native_result.get("stopReason") in {"error", "aborted"}:
            if (
                message in {"Connection error.", "terminated"}
                or re.fullmatch(r"LLM idle timeout \(\d+(?:\.\d+)?s\): no response from model", message)
                or _FIRST_EVENT_TIMEOUT.match(message)
            ):
                return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
        if native_result.get("stopReason") == "error":
            # A transcript that keeps the message's error code must name this stop; the sentence is checked either
            # way, because only the sentence says why the call failed.
            if native_result.get("errorCode") in {None, _REPEATED_TOOL_ERROR_CODE} and (
                _REPEATED_UNUSABLE_TOOL_CALL.fullmatch(message)
            ):
                return AgentOutcome(failure_kind=AGENT_INVALID_OUTPUT)
            if message == _UNUSABLE_TOOL_CALL_REPLY:
                return AgentOutcome(failure_kind=AGENT_INVALID_OUTPUT)
            if match:
                return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=int(match[1]))
        return AgentOutcome(failure_kind="unknown")

    config: OpenClawAgentConfig
    # Sandbox sessions run the CLI inside the task sandbox, which calls the model server from there.
    calls_model_from_sandbox: ClassVar[bool] = True
    sem: Semaphore = None
    sigterm_events: set = Field(default_factory=set)
    sigterm_handler_installed: bool = False
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # deny the interactive "message" channel so the headless agent finishes
    _HEADLESS_TOOL_DENY: ClassVar[tuple[str, ...]] = ("message",)

    _local_setup_task: asyncio.Task[None] | None = PrivateAttr(default=None)

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> OpenClawSandboxSession:
        """Install a pinned runtime in the borrowed or agent-owned session sandbox."""
        owns_sandbox = body.sandbox_access is None
        if owns_sandbox:
            if not self.config.sandbox_provider:
                raise HTTPException(422, "OpenClaw requires sandbox_access or a configured sandbox_provider")
            spec = SandboxSpec(**{"workdir": "/app", **self.config.sandbox_config})
            workdir = spec.workdir
            provider_ref = self.config.sandbox_provider
        else:
            if not isinstance(body.sandbox_access.connection, DirectSandboxConnection):
                raise HTTPException(422, "OpenClaw requires direct SandboxAccess")
            if self.config.network_access != "inherit":
                raise AgentSeedRejectedError(
                    "OpenClaw network_access applies only to a sandbox it creates, not a borrowed one"
                )
            workdir = body.sandbox_access.workdir
            provider_ref = body.sandbox_access.connection.provider_config_ref
        if not isinstance(workdir, str) or not workdir.startswith("/") or workdir in ("/", "/tmp"):
            raise HTTPException(422, "OpenClaw workdir must be absolute and separate from /tmp runtime storage")
        unsupported = [
            access.name
            for access in self.effective_tool_accesses(body)
            if access.required and not isinstance(access, MCPToolAccess)
        ]
        if unsupported:
            raise HTTPException(
                422,
                "OpenClaw in the task sandbox supports only MCP tool grants; required grants it cannot use: "
                + ", ".join(sorted(unsupported)),
            )
        if self.config.model_server is None:
            raise HTTPException(422, "OpenClaw sandbox execution requires a sandbox-reachable Gym model_server")
        if not self.config.openclaw_version or not re.fullmatch(
            r"\d+\.\d+\.\d+(?:-\d+)?", self.config.openclaw_version
        ):
            raise HTTPException(
                422, "OpenClaw sandbox execution requires an exact openclaw_version, for example 2026.11.5"
            )
        if self.config.openclaw_config or self.config.node_bin_dir:
            raise HTTPException(
                422, "OpenClaw sandbox execution does not support openclaw_config or node_bin_dir overrides"
            )
        if self.config.max_output_tokens is not None and (
            self.config.max_output_tokens <= 0
            or (self.config.context_window is not None and self.config.max_output_tokens > self.config.context_window)
        ):
            raise HTTPException(
                422, "OpenClaw sandbox max_output_tokens must be positive and not exceed context_window"
            )
        if self.config.openclaw_agent_id != "main":
            raise HTTPException(422, "OpenClaw sandbox execution currently requires openclaw_agent_id=main")
        if self.config.subagents and _version_tuple(self.config.openclaw_version) < _SUBAGENTS_SINCE:
            raise HTTPException(422, "OpenClaw subagents requires openclaw_version 2026.11.5 or later")
        if self.config.command != "openclaw" or self.config.extra_args or self.config.env:
            raise HTTPException(
                422, "OpenClaw sandbox execution does not support command, extra_args, or env overrides"
            )

        provider = create_provider(resolve_provider_config(provider_ref, get_global_config_dict()))
        if owns_sandbox:
            try:
                spec = restrict_sandbox_network(
                    spec,
                    network_access=self.config.network_access,
                    provider=provider,
                    model_base_url=self.resolve_model_base_url(self.config.model_server.name, trace_context=False),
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
        directory = f"/tmp/nemo-gym-openclaw-sessions/{uuid4().hex}"
        if self.config.sandbox_runtime_dir:
            runtime = self.config.sandbox_runtime_dir
        elif self.config.sandbox_runtime_upload:
            runtime = uploaded_runtime_dir(self.config.openclaw_version)
        else:
            runtime = f"/tmp/nemo-gym-openclaw-node-{DEFAULT_NODE_VERSION}-{self.config.openclaw_version}"
        state = OpenClawSandboxSession(
            request=body,
            session=SandboxSession(
                sandbox=sandbox, session_dir=directory, workdir=workdir, harness="OpenClaw", owns_sandbox=owns_sandbox
            ),
            runtime=runtime,
            subagents=self.config.subagents,
        )
        prepared_directory = False
        try:
            if owns_sandbox:
                await sandbox.start(spec)
                # Providers need not create SandboxSpec.workdir. Never prepare a borrowed task here.
                workspace = await sandbox.exec(f"mkdir -p -- {shlex.quote(workdir)}", cwd="/", timeout_s=30)
                if workspace.return_code != 0 or workspace.error_type:
                    raise RuntimeError(
                        f"Cannot create OpenClaw sandbox workdir {workdir}: {workspace.stderr or workspace.stdout}"
                    )
            prepared = await sandbox.exec(
                _sandbox_prepare_command(workdir, directory, runtime),
                timeout_s=self.config.sandbox_install_timeout_seconds,
            )
            if prepared.return_code != 0 or prepared.error_type:
                raise RuntimeError(
                    f"OpenClaw sandbox preparation failed (exit {prepared.return_code}, error={prepared.error_type}): "
                    f"stderr={(prepared.stderr or '')[-16000:]}; stdout={(prepared.stdout or '')[-16000:]}"
                )
            prepared_directory = True
            if self.config.sandbox_runtime_upload:
                # Needs no network, root or package manager in the sandbox; a runtime already there is kept.
                try:
                    await upload_openclaw_runtime(
                        sandbox,
                        runtime_dir=runtime,
                        openclaw_version=self.config.openclaw_version,
                        timeout_s=self.config.sandbox_install_timeout_seconds,
                    )
                except ExecToolUnavailableError as error:
                    # The installer found the same as the check below does for a published runtime.
                    raise _exec_tool_refusal(
                        self.config.openclaw_version,
                        f"OpenClaw {self.config.openclaw_version} cannot run in this task image: {error}",
                    )
            if self.config.sandbox_runtime_dir or self.config.sandbox_runtime_upload:
                # Probe the CLI with a private home, then verify the package version, its Node engine range and that
                # the exec tool's compiled process helper loads.
                node = shlex.quote(runtime + "/node/bin/node")
                package = shlex.quote(runtime + "/openclaw/node_modules/openclaw/package.json")
                version_home = f"{directory}/openclaw-version-home"
                unavailable = shlex.quote(
                    f"OpenClaw {self.config.openclaw_version} {EXEC_TOOL_UNAVAILABLE}: its compiled process helper "
                    "does not load (it needs glibc 2.33 or newer, or musl)."
                )
                checked = await sandbox.exec(
                    f"mkdir -p {shlex.quote(version_home)} && "
                    f"HOME={shlex.quote(version_home)} XDG_CACHE_HOME={shlex.quote(version_home + '/cache')} "
                    f"XDG_CONFIG_HOME={shlex.quote(version_home + '/config')} "
                    f"{node} {shlex.quote(runtime + '/openclaw/node_modules/openclaw/openclaw.mjs')} --version "
                    f">/dev/null && {node} -e {shlex.quote(_RUNTIME_VERSION_REPORT)} {package} && "
                    f"{{ {node} -e {shlex.quote(_EXEC_HELPER_CHECK)} {package} || "
                    f"{{ echo {unavailable} >&2; exit 4; }}; }}",
                    cwd=workdir,
                    timeout_s=self.config.sandbox_install_timeout_seconds,
                )
                details = f"stderr={(checked.stderr or '')[-16000:]}; stdout={(checked.stdout or '')[-16000:]}"
                if checked.error_type:
                    # A transport failure or timeout may pass on another attempt.
                    raise RuntimeError(
                        f"OpenClaw could not check the runtime in {runtime} (error={checked.error_type}): {details}"
                    )
                if checked.return_code != 0 or not _runtime_matches(
                    checked.stdout or "", self.config.openclaw_version
                ):
                    # A missing or incomplete runtime, another version or an old Node fails the same way every time.
                    detail = (
                        f"OpenClaw runtime in {runtime} does not run openclaw_version {self.config.openclaw_version} "
                        f"(exit {checked.return_code}): {details}"
                    )
                    if checked.return_code == 4 and EXEC_TOOL_UNAVAILABLE in (checked.stderr or ""):
                        raise _exec_tool_refusal(self.config.openclaw_version, detail)
                    raise AgentSeedRejectedError(detail)
            else:
                # Install only the agent runtime in the existing task sandbox.
                # Resources has already prepared the task repository and its dependencies.
                installer = "install_openclaw_runtime.sh"
                await sandbox.upload(Path(__file__).with_name(installer), f"{directory}/{installer}")
                installed = await sandbox.exec(
                    f"bash {shlex.quote(directory + '/' + installer)} {shlex.quote(runtime)} "
                    f"{shlex.quote(self.config.openclaw_version)}",
                    cwd=workdir,
                    timeout_s=self.config.sandbox_install_timeout_seconds,
                )
                unavailable = EXEC_TOOL_UNAVAILABLE in (installed.stderr or "")
                if installed.return_code == 3 and not installed.error_type and unavailable:
                    # The image cannot load OpenClaw's compiled process helper; every attempt fails the same way.
                    raise _exec_tool_refusal(
                        self.config.openclaw_version,
                        f"OpenClaw {self.config.openclaw_version} cannot run in this task image: "
                        f"{(installed.stderr or '').strip()[-2000:]}",
                    )
                if installed.return_code != 0 or installed.error_type:
                    raise RuntimeError(
                        f"OpenClaw runtime setup failed (exit {installed.return_code}, error={installed.error_type}): "
                        f"bash {directory}/{installer} {runtime} {self.config.openclaw_version}\n"
                        f"stderr={(installed.stderr or '')[-16000:]}; stdout={(installed.stdout or '')[-16000:]}"
                    )
            for name in ("index.mjs", "openclaw.plugin.json"):
                await sandbox.upload(
                    Path(__file__).with_name("provider_plugin") / name, f"{directory}/provider_plugin/{name}"
                )
            await sandbox.upload(HARNESS_RUNNER_SCRIPT, f"{directory}/{HARNESS_RUNNER_FILE}")
            if not owns_sandbox:
                # A borrowed sandbox is a task's: read what the task itself declares for its agent.
                state.task_context = await read_task_context(sandbox)
                self._check_task_tools(body, state.task_context)
                if (skills_dir := task_skills_dir(state.task_context)) is not None:
                    state.task_skills = await task_skill_names(sandbox, skills_dir)
        except BaseException as error:
            try:
                if prepared_directory or owns_sandbox:
                    await state.close(self.config.session_close_timeout_seconds)
                else:
                    # The path check may have rejected overlap with task-owned storage.
                    await sandbox.disconnect()
            except BaseException:
                LOG.exception("OpenClaw seed cleanup failed; retaining session %s", body.agent_session_id)
                raise AgentSessionSetupError(state, error=error) from error
            raise
        return state

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        """Confirm teardown and return observations without destroying the borrowed sandbox."""
        assert isinstance(state, OpenClawSandboxSession)
        await state.close(self.config.session_close_timeout_seconds)
        observations = state.observations or AgentObservationBundle(
            source="openclaw", gaps=[ObservationGap(code="agent_activation_interrupted")]
        )
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id, agent_observations=observations
        )

    def _prompt_input(self, body: NeMoGymResponseCreateParamsNonStreaming) -> tuple[str, str]:
        """Normalize prompts identically for local and borrowed-sandbox execution."""
        items = (
            [NeMoGymEasyInputMessage(role="user", content=body.input)] if isinstance(body.input, str) else body.input
        )
        prompt, input_system = _extract_instruction(items)
        system = "\n\n".join(part for part in (self.config.system_prompt, body.instructions, input_system) if part)
        return prompt, system

    def _sandbox_input(self, body: NeMoGymResponseCreateParamsNonStreaming) -> tuple[str, str, list[MediaFile]]:
        """Validate and normalize input before consuming the session's activation."""
        if body.model is not None and body.model != self.config.model:
            raise HTTPException(422, "OpenClaw sandbox execution model must match the configured model")
        extras = set(body.model_extra or {})
        if extras:
            raise HTTPException(
                422, f"OpenClaw sandbox execution does not support extra request fields: {sorted(extras)}"
            )
        if "chat_template_kwargs" in (body.metadata or {}):
            raise HTTPException(422, "Configure chat_template_kwargs on the Gym model server for OpenClaw")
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
                raise HTTPException(422, f"OpenClaw sandbox execution does not support request field {name}")
        items = (
            [NeMoGymEasyInputMessage(role="user", content=body.input)] if isinstance(body.input, str) else body.input
        )
        roles = [getattr(item, "role", None) for item in items]
        if roles not in (["user"], ["system", "user"]):
            raise HTTPException(
                422, "OpenClaw sandbox execution accepts one user prompt with an optional system message"
            )
        for item in items:
            try:
                _, media = split_text_and_media(item.content)
            except UnsupportedContentError as error:
                raise HTTPException(422, f"OpenClaw sandbox execution: {error}") from error
            if media and item.role != "user":
                raise HTTPException(422, "OpenClaw accepts images only in the user prompt")
        prompt, system = self._prompt_input(body)
        if not prompt.strip() and not media:
            raise HTTPException(422, "OpenClaw sandbox execution requires a nonempty user prompt or an image")
        return prompt, system, media

    async def _sandbox_response(
        self,
        state: OpenClawSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        prompt: str,
        system: str,
        media: list[MediaFile] | None = None,
    ) -> NeMoGymResponse:
        # The pinned CLI reads configuration directly; onboarding would create
        # workspace bootstrap files and unrelated provider/channel state.
        session_config = self._build_openclaw_config({}, state.request.episode_id.capture_key)
        session_id = state.session.session_dir.rsplit("/", 1)[-1]
        provider = session_config["models"]["providers"]["nemo"]
        model = provider["models"][0]
        if media or self.config.image_input:
            model["input"] = ["text", "image"]
        # Capture rejected attempts too: they have no responseId in the transcript.
        provider["headers"] = {"x-session-id": session_id}
        # Collect reasoning the model emits even when the CLI requested no thinking effort.
        model["compat"].setdefault("requiresReasoningContentOnAssistantMessages", True)
        session_config.update(
            {
                "agents": {
                    "defaults": {
                        # What _build_openclaw_config set: the summarization timeout, when one is configured.
                        **session_config.get("agents", {}).get("defaults", {}),
                        "workspace": state.session.workdir,
                        "skipBootstrap": True,
                        "skills": [],
                        "model": {"primary": self._effective_model()},
                        "sandbox": {"mode": "off"},
                        # Disable the configurable 1200 px resize for image-capable sessions.
                        **({"imageMaxDimensionPx": 2**31 - 1} if media or self.config.image_input else {}),
                    }
                },
                "tools": {
                    "allow": ["read", "write", "edit", "exec", "process"],
                    "exec": {"host": "gateway", "security": "full", "ask": "off"},
                    # Keep MCP grant tools directly callable (see _build_openclaw_config).
                    "toolSearch": False,
                },
                "plugins": {
                    "enabled": True,
                    "allow": ["nemo-gym"],
                    "load": {"paths": [f"{state.session.session_dir}/provider_plugin"]},
                    "entries": {"nemo-gym": {"enabled": True}},
                },
            }
        )
        if _version_tuple(self.config.openclaw_version) < _MEMORY_SEARCH_MOVED_IN:
            session_config["agents"]["defaults"]["memorySearch"] = {"enabled": False}
        else:
            session_config.setdefault("memory", {})["search"] = {"enabled": False}
        # OpenClaw's memory upkeep is not part of the task, and both parts are on by default. The scheduled
        # "dreaming" turn starts a session of its own at a fixed hour of the day, whatever the task is doing. The
        # flush before a compaction asks the model to write memory/<date>.md into the workspace.
        session_config["plugins"]["entries"]["memory-core"] = {"config": {"dreaming": {"enabled": False}}}
        session_config["agents"]["defaults"].setdefault("compaction", {})["memoryFlush"] = {"enabled": False}
        mcp_servers, required_grants = self._granted_mcp_servers(state.request)
        # The task declares its own MCP servers for its tools: each must connect, as a required grant must.
        task_servers = task_mcp_servers(state.task_context)
        for name, entry in task_servers.items():
            # A grant of the same name reaches the same endpoint (checked at seed): its entry, with the grant's
            # headers and timeout, is the one server OpenClaw is given.
            mcp_servers.setdefault(name, entry)
        required_grants |= set(task_servers)
        if (skills_dir := task_skills_dir(state.task_context)) is not None:
            # OpenClaw loads the task's skills from their directory and shows the agent only those: the allow list
            # stays empty of OpenClaw's bundled skills.
            session_config["skills"] = {"load": {"extraDirs": [skills_dir], "watch": False}}
            session_config["agents"]["defaults"]["skills"] = list(state.task_skills)
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)
        launcher = f"{state.runtime}/openclaw/node_modules/openclaw/openclaw.mjs"
        launch = [launcher, "agent", "--local", "--json"]
        if self.config.subagents:
            session_config["tools"]["allow"].extend(["sessions_spawn", "sessions_yield", "subagents"])
            # A sub-agent runs the configured model through a provider entry of its own, whose calls carry the
            # sub-agents' session ID: a call no sub-agent's transcript names is then not taken for the root's.
            providers = session_config["models"]["providers"]
            providers[_SUBAGENT_PROVIDER] = {
                **copy.deepcopy(providers["nemo"]),
                "headers": {"x-session-id": openclaw_subagent_session_id(session_id)},
            }
            subagent_model = f"{_SUBAGENT_PROVIDER}/{self.config.model}"
            session_config["agents"]["defaults"]["subagents"] = {"model": subagent_model}
            # `sessions_spawn` takes a `model` argument: only the configured model may run a sub-agent. One that
            # names the root's provider entry sends its calls with the root's session ID.
            session_config["agents"]["defaults"]["modelPolicy"] = {"allow": [self._effective_model(), subagent_model]}
            # run_gateway_turn.mjs chooses the port and the token and passes both through the environment.
            session_config["gateway"] = {"mode": "local", "bind": "loopback", "auth": {"mode": "token"}}
            # `agent --local` cannot run sub-agents; the script sends the same turn through a Gateway of its own.
            launch = [f"{state.session.session_dir}/{GATEWAY_TURN_SCRIPT.name}", launcher]
        command = [
            f"{state.runtime}/node/bin/node",
            *launch,
            "--agent",
            "main",
            "--session-id",
            session_id,
            "--thinking",
            self.config.thinking,
            "--model",
            self._effective_model(),
            "--message-file",
            f"{state.session.session_dir}/prompt.txt",
            "--timeout",
            # OpenClaw accepts integer seconds; the supervisor enforces the exact task budget.
            str(math.ceil(timeout)),
        ]
        payload = {
            "config": session_config,
            "settings": _SESSION_SETTINGS,
            "command": command,
            "prompt": f"{system}\n\n{prompt}" if system else prompt,
            "cwd": state.session.workdir,
            "env": {
                "OPENCLAW_STATE_DIR": f"{state.session.session_dir}/home/.openclaw",
                "OPENCLAW_CONFIG_PATH": f"{state.session.session_dir}/home/.openclaw/openclaw.json",
                "NEMO_GYM_OPENCLAW_REPLAY_RECEIPT": f"{state.session.session_dir}/{PROVIDER_REPLAY_RECEIPT}",
                "OPENCLAW_TELEMETRY": "0",
                "CLAWHUB_DISABLE_TELEMETRY": "1",
                "OPENCLAW_EXEC_SHELL_SNAPSHOT": "0",
                # The supervisor must retain the CLI in its process group.
                "OPENCLAW_NO_RESPAWN": "1",
            },
        }
        mcp_gaps = []
        if mcp_servers:
            mcp_gaps = await self._probe_mcp_grants(
                state, payload, mcp_servers, required_grants, timeout=min(timeout, _MCP_PROBE_TIMEOUT_SECONDS)
            )
            if mcp_servers:
                session_config["mcp"] = {"servers": mcp_servers}
                # The model sees each grant's tools as <grant>__<tool>; the allow list must name them.
                session_config["tools"]["allow"].append("bundle-mcp")
        try:
            async with self.sem:
                await state.execute(
                    payload,
                    media=media or (),
                    timeout=timeout,
                    close_timeout=self.config.session_close_timeout_seconds,
                )
        except BaseException:
            # Cancellation/cleanup failure still leaves useful transcript evidence
            # for the subsequent close. Never convert uncertain cleanup to success.
            try:
                await self._collect_sandbox_response(
                    state, body, prompt=prompt, system=system, capture_correlated=True
                )
                state.observations.gaps.extend(mcp_gaps)
            except Exception:
                LOG.exception("Could not salvage interrupted OpenClaw observations")
            raise
        response = await self._collect_sandbox_response(
            state, body, prompt=prompt, system=system, capture_correlated=True
        )
        if media and (
            response.status == "completed"
            or (response.status == "incomplete" and not (state.session.cleanup or {}).get("timed_out"))
        ):
            transcript = (state.session.artifacts or {}).get(
                f"home/.openclaw/agents/main/sessions/{session_id}.jsonl", ""
            )
            recorded = parse_openclaw_session_events(transcript)
            messages = parse_openclaw_session_items(recorded, include_input=True)
            # The CLI's own precheck can end a run at the context window before it records the prompt. Such a run
            # did no work with the prompt, so there are no retained images to count. A context-limit stop that
            # reports token usage, or whose transcript holds the prompt, a model reply (a failed one included) or a
            # tool result, is checked like every other gradable response.
            stopped_before_the_prompt = (
                reported_agent_outcome(response) == AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT)
                and not (response.usage and response.usage.total_tokens)
            ) and not any(
                isinstance(event.get("message"), dict)
                and event["message"].get("role") in {"user", "assistant", "toolResult"}
                for event in recorded
            )
            image_count = max(
                (
                    sum(
                        (part.get("type") if isinstance(part, dict) else getattr(part, "type", None)) == "input_image"
                        for part in item.content
                    )
                    for item in messages
                    if getattr(item, "role", None) == "user" and isinstance(item.content, list)
                ),
                default=0,
            )
            if image_count < len(media) and not stopped_before_the_prompt:
                if state.observations is not None and state.observations.records:
                    state.observations.records[0].status = "failed"
                raise RuntimeError("OpenClaw retained fewer prompt images than supplied")
        # A grant can pass the probe and still fail at agent startup: OpenClaw 2026.6.11 and 2026.11.5 then log
        # `bundle-mcp: failed to start server "<name>"`, run on without its tools and exit 0.
        stderr = _ANSI.sub("", (state.session.artifacts or {}).get("stderr.log", ""))
        lost = sorted(name for name in mcp_servers if f'failed to start server "{name}"' in stderr)
        mcp_gaps += [
            ObservationGap(code="mcp_server_skipped", detail=f"{name}: did not connect in the agent run")
            for name in lost
            if name not in required_grants
        ]
        if state.observations is not None:
            state.observations.gaps.extend(mcp_gaps)
        artifacts = state.session.artifacts or {}
        policy_receipt = artifacts.get(PROVIDER_REPLAY_RECEIPT)
        if policy_receipt != PROVIDER_REPLAY_READY:
            transcript = artifacts.get(f"home/.openclaw/agents/main/sessions/{session_id}.jsonl", "")
            model_or_tool_activity = any(
                isinstance(event.get("message"), dict) and event["message"].get("role") in {"assistant", "toolResult"}
                for event in parse_openclaw_session_events(transcript)
            )
            # Startup counts toward the task budget. A supervisor timeout before
            # any model/tool activity needs no replay policy and remains gradable.
            startup_timeout = (
                policy_receipt is None
                and (state.session.cleanup or {}).get("timed_out")
                and response.status == "incomplete"
                and not response.output
                and response.usage.total_tokens == 0
                and not model_or_tool_activity
            )
            if not startup_timeout:
                for record in state.observations.records:
                    if record.kind == "agent_invocation":
                        record.status = "failed"
                # The receipt is the harness's own evidence that it replays model turns under the policy the adapter
                # configured. A run that ended without it contradicts that configuration: a harness failure, not a
                # sandbox fault, unconfirmed termination or a model outcome. Like any agent 5xx, it is ungraded and
                # retryable. Keep the worker's own failure, such as a startup crash, in the reason.
                cause = f": {response.error.message}" if response.error is not None else ""
                raise NgFailureEvent(
                    boundary="harness",
                    failure_kind=AGENT_ROUTE_FAILED,
                    operation="openclaw.replay_policy",
                    stage="agent",
                    failure_reason=(
                        "OpenClaw did not activate the Gym provider replay policy; tool-call identity is unconfirmed"
                        + cause
                    )[:2000],
                )
        if response.error is not None and AGENT_OUTCOME_METADATA_KEY not in (response.metadata or {}):
            # Runtime and cleanup failures must not become gradable model outcomes.
            raise HTTPException(502, response.error.message)
        if lost_required := [name for name in lost if name in required_grants]:
            raise _required_mcp_failure(
                "openclaw.mcp_startup",
                "Required Gym MCP tools did not connect in the agent run: " + ", ".join(lost_required),
            )
        response.metadata = {**(response.metadata or {}), AGENT_TIMEOUT_METADATA_KEY: str(timeout)}
        return response

    def supports_task_tool_context(self) -> bool:
        """OpenClaw gets the task's own MCP servers and skills directory through its configuration."""
        return True

    def _check_task_tools(self, body: AgentSeedSessionRequest, task_context: Mapping[str, Any]) -> None:
        """Refuse at seed a declaration OpenClaw cannot be given, not at the first activation."""
        servers = task_mcp_servers(task_context)
        task_skills_dir(task_context)
        # An environment server may also grant a server the task declares, under the same name. The two are one
        # server when they reach the same streamable HTTP endpoint; any other pair of definitions is ambiguous.
        conflicting = sorted(
            access.name
            for access in self.effective_tool_accesses(body)
            if isinstance(access, MCPToolAccess)
            and access.name in servers
            and not _same_mcp_endpoint(servers[access.name], access)
        )
        if conflicting:
            raise AgentSeedRejectedError(
                "The task's MCP servers have the names of MCP tool grants for another endpoint: "
                + ", ".join(conflicting)
            )

    def _granted_mcp_servers(self, request: AgentSeedSessionRequest) -> tuple[dict[str, Any], set[str]]:
        """OpenClaw ``mcp.servers`` entries for a session's MCP tool grants, and the required grant names."""
        servers = {}
        required = set()
        for access in self.effective_tool_accesses(request):
            if not isinstance(access, MCPToolAccess):
                continue
            entry: dict[str, Any] = {"url": str(access.connection.url), "transport": "streamable-http"}
            if access.connection.headers:
                entry["headers"] = dict(access.connection.headers)
            if self.config.mcp_tool_timeout_seconds is not None:
                entry["requestTimeoutMs"] = round(self.config.mcp_tool_timeout_seconds * 1000)
            servers[access.name] = entry
            if access.required:
                required.add(access.name)
        return servers, required

    async def _probe_mcp_grants(
        self,
        state: OpenClawSandboxSession,
        payload: dict[str, Any],
        servers: dict[str, Any],
        required: set[str],
        *,
        timeout: float,
    ) -> list[ObservationGap]:
        """Connect to each grant with ``openclaw mcp probe <name> --json`` before the agent runs.

        OpenClaw leaves a server that fails to connect out of the tool list and keeps running. A required grant that
        does not connect fails the activation before any model call; an optional one is removed from ``servers`` and
        reported as a gap. ``probe --json`` exits 0 when the connection fails on 2026.6.11 (it prints the catalog
        without the check ``doctor --probe`` makes) and exits 1 on 2026.11.5, so a grant counts as connected only
        when the probe exits 0 and its JSON lists the grant under ``servers`` with no diagnostic for it.
        """
        await state.upload_json(
            "home/.openclaw/openclaw.json", {"mcp": {"servers": servers}, "plugins": {"enabled": False}}
        )
        gaps = []
        missing = []
        cause: Exception | None = None
        for index, name in enumerate(list(servers)):
            result, error = await self._run_mcp_probe(state, payload, name, index=index, timeout=timeout)
            problem = _mcp_probe_problem(name, result, url=servers[name].get("url"))
            if problem is None:
                continue
            detail = f"{name}: {problem}"
            if name in required:
                missing.append(detail)
                if cause is None and error is not None and failure_report_for(error).failure_id is not None:
                    # A Gym failure below the probe, such as the sandbox provider's, stays the reported cause.
                    cause = error
            else:
                del servers[name]
                gaps.append(ObservationGap(code="mcp_server_skipped", detail=detail))
        if missing:
            # The activation ends before the agent runs; close reports these instead of only the interruption.
            state.observations = AgentObservationBundle(
                source=OPENCLAW_OBSERVATION_SOURCE, gaps=[ObservationGap(code="agent_activation_interrupted"), *gaps]
            )
            raise _required_mcp_failure(
                "openclaw.mcp_probe", "Required Gym MCP tools could not be initialized: " + "; ".join(missing), cause
            )
        return gaps

    async def _run_mcp_probe(
        self, state: OpenClawSandboxSession, payload: dict[str, Any], name: str, *, index: int, timeout: float
    ) -> tuple[SandboxExecResult, Exception | None]:
        """Run one ``openclaw mcp probe`` under its own supervisor and receipt, beside the agent run's.

        A provider timeout may stop only the local client (Docker does), so the supervisor bounds the probe inside
        the sandbox and stops it on timeout, cancellation and close. The probe's result counts only once its
        termination is confirmed; until then ``state.probe`` keeps it for close to stop. Returned with the result is
        the error that kept the probe from running to its end, if one did.
        """
        probe = SandboxSession(
            sandbox=state.session.sandbox,
            session_dir=f"{state.session.session_dir}/mcp-probe-{index}",
            workdir=state.session.workdir,
            harness="OpenClaw MCP probe",
        )
        params = {
            "cwd": state.session.workdir,
            # OpenClaw itself, not the activation's command: with sub-agents that is the Gateway script.
            "command": [
                f"{state.runtime}/node/bin/node",
                f"{state.runtime}/openclaw/node_modules/openclaw/openclaw.mjs",
                *("mcp", "probe", name, "--json"),
            ],
            "env": payload["env"],
            "stdin": "/dev/null",
            "stdout": f"{probe.session_dir}/stdout.log",
            "stderr": f"{probe.session_dir}/stderr.log",
        }

        async def stage() -> SandboxCommand:
            # Create the directory as the session user: a provider's upload may create missing parents as root,
            # and the supervisor, running as the session user, must write its claim and receipt there.
            made = await probe.sandbox.exec(f"mkdir -p -- {shlex.quote(probe.session_dir)}", cwd="/", timeout_s=30)
            if made.return_code != 0 or made.error_type:
                raise RuntimeError(f"Cannot create {probe.session_dir}: {made.stderr or made.stdout}")
            await upload_text(probe.sandbox, path=f"{probe.session_dir}/params.sh", text=shell_assignments(params))
            runner = f"{state.session.session_dir}/{HARNESS_RUNNER_FILE}"
            return SandboxCommand(argv=["bash", runner, f"{probe.session_dir}/params.sh"])

        async def collect() -> dict[str, str]:
            output = {}
            # output.log holds supervisor and runner errors from before OpenClaw starts.
            for file in ("stdout.log", "stderr.log", OUTPUT_LOG_FILE):
                try:
                    output[file] = await read_text(probe.sandbox, path=f"{probe.session_dir}/{file}")
                except Exception:
                    LOG.warning("OpenClaw MCP probe %s unavailable for %s", file, name, exc_info=True)
            return output

        state.probe = probe
        error: Exception | None = None
        try:
            output = await probe.execute(
                stage_activation=stage,
                collect=collect,
                timeout=timeout,
                close_timeout=self.config.session_close_timeout_seconds,
            )
        except Exception as exc:  # A timeout or runner failure; termination is checked below either way.
            output, error = probe.artifacts or {}, exc
        if not probe.cleanup_confirmed:
            raise RuntimeError(f"OpenClaw MCP probe for {name} did not confirm termination") from error
        state.probe = None
        receipt = probe.cleanup or {}
        if receipt.get("timed_out") or isinstance(error, TimeoutError):
            timed_out = SandboxExecResult(
                stdout=None, stderr=f"probe exceeded {timeout:g} s", return_code=-1, error_type="timeout"
            )
            return timed_out, error
        if error is not None:
            return SandboxExecResult(stdout=None, stderr=str(error), return_code=-1, error_type="sandbox"), error
        return_code = receipt.get("return_code")
        completed = SandboxExecResult(
            stdout=output.get("stdout.log"),
            stderr=output.get("stderr.log") or output.get(OUTPUT_LOG_FILE),
            return_code=return_code if type(return_code) is int else -1,
            error_type=None,
        )
        return completed, None

    async def _collect_sandbox_response(
        self,
        state: OpenClawSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        prompt: str,
        system: str,
        capture_correlated: bool = False,
    ) -> NeMoGymResponse:
        gaps = []
        artifacts = state.session.artifacts or {}
        # Record this on interrupted activations too, before close releases the sandbox.
        if artifacts.get(PROVIDER_REPLAY_RECEIPT) != PROVIDER_REPLAY_READY:
            gaps.append(ObservationGap(code="provider_replay_policy_unconfirmed"))
        stdout = artifacts.get("stdout.log", "")
        if "stdout.log" not in artifacts:
            gaps.append(ObservationGap(code="agent_stdout_unavailable"))
        session_id = state.session.session_dir.rsplit("/", 1)[-1]
        transcript_name = f"home/.openclaw/agents/main/sessions/{session_id}.jsonl"
        # With sub-agents, the root session and the sessions it led to; the root's events are the tree's first.
        tree: OpenClawSessionTree = []
        if state.subagents:
            tree, tree_gaps = await asyncio.to_thread(_artifact_session_tree, artifacts, session_id)
            gaps.extend(tree_gaps)
        events = tree[0][2] if tree else parse_openclaw_session_events(artifacts.get(transcript_name, ""))
        if transcript_name not in artifacts:
            gaps.append(ObservationGap(code="agent_transcript_unavailable"))
        # include_input=True preserves reasoning fields; only remove the input
        # messages when projecting the transcript into Responses output.
        output = [
            item
            for item in parse_openclaw_session_items(events, include_input=True)
            if getattr(item, "role", None) not in {"user", "system", "developer"}
        ]
        try:
            envelope = _decode_last_json_dict_suffix(stdout) or {}
            if state.subagents and isinstance(envelope.get("result"), dict):
                # The Gateway prints {runId, status, summary, result}; `--local` prints the result alone.
                envelope = envelope["result"]
            fallback = _openclaw_output_items(envelope)
        except (TypeError, ValueError, AttributeError):
            fallback = []
            envelope = {}
            gaps.append(ObservationGap(code="agent_stdout_unparseable"))
        meta = envelope.get("meta")
        agent_meta = meta.get("agentMeta") if isinstance(meta, dict) else None
        raw_usage = agent_meta.get("usage") if isinstance(agent_meta, dict) else None
        raw_usage = raw_usage if isinstance(raw_usage, dict) else {}
        if any(
            value is not None and (type(value) is not int or value < 0)
            for value in (raw_usage.get(name) for name in ("input", "output", "cacheRead"))
        ):
            gaps.append(ObservationGap(code="agent_stdout_unparseable"))
        if not output:
            output = fallback
        assistants = openclaw_model_call_messages(events)
        # Usage counts the sub-agents' own model calls too; the outcome below is the root session's.
        usage_messages, identity_gaps = _unique_usage_messages(
            assistants
            + [call for _, _, child in tree[1:] for call in openclaw_model_call_messages(openclaw_own_events(child))]
        )
        gaps.extend(identity_gaps)
        # Auxiliary summarization can consume tokens and then abort before a
        # compaction event is written, so absent events do not prove coverage.
        gaps.append(
            ObservationGap(
                code="auxiliary_model_usage_unavailable",
                detail="Transcript has no auxiliary-call usage counters; totals cover observed assistant calls only",
            )
        )
        input_tokens = output_tokens = 0
        cached_tokens: int | None = 0 if usage_messages else None
        for message in usage_messages:
            usage = message.get("usage")
            if not isinstance(usage, dict):
                gaps.append(ObservationGap(code="model_call_usage_unavailable"))
                gaps.append(ObservationGap(code="cached_token_usage_unavailable"))
                cached_tokens = None
                continue
            if any(type(usage.get(key)) is not int or usage[key] < 0 for key in ("input", "output")):
                gaps.append(ObservationGap(code="model_call_usage_unavailable", detail="Incomplete usage counters"))
            if not any(usage.get(key, 0) for key in ("input", "output", "cacheRead", "cacheWrite")):
                gaps.append(
                    ObservationGap(code="model_call_usage_unavailable", detail="Harness reported only zero counters")
                )
            cache_read = usage.get("cacheRead")
            # The pinned provider defaults unavailable backend cache details to
            # zero, so only positive counts retain measurement provenance.
            if type(cache_read) is not int or cache_read <= 0:
                gaps.append(ObservationGap(code="cached_token_usage_unavailable"))
                cached_tokens = None
            elif cached_tokens is not None:
                cached_tokens += cache_read

            def count(name: str) -> int:
                value = usage.get(name)
                return value if type(value) is int and value >= 0 else 0

            # OpenClaw/Pi input excludes cache reads and writes. Count distinct
            # observed calls, including failed calls, without adding CLI aggregate mirrors.
            input_tokens += count("input") + count("cacheRead") + count("cacheWrite")
            output_tokens += count("output")
        if not assistants:
            # The legacy envelope parser defaults missing counters to zero.
            # Harness totals retain valid subtotals without coercing malformed cache values.
            cache_read = raw_usage.get("cacheRead")
            cached_tokens = cache_read if type(cache_read) is int and cache_read > 0 else None
            input_count, output_count = raw_usage.get("input"), raw_usage.get("output")
            input_tokens = input_count if type(input_count) is int and input_count >= 0 else 0
            output_tokens = output_count if type(output_count) is int and output_count >= 0 else 0
            input_tokens += cached_tokens or 0
            if cached_tokens is None:
                gaps.append(ObservationGap(code="cached_token_usage_unavailable"))
            gaps.append(
                ObservationGap(code="model_call_usage_unavailable", detail="Only CLI envelope totals available")
            )
        # The envelope total counts a call without a reasoning count as zero, so it never stands in for them.
        reasoning_tokens = _reasoning_tokens(usage_messages)
        if reasoning_tokens is None:
            gaps.append(ObservationGap(code="reasoning_token_usage_unavailable"))
        result = state.session.cleanup
        runtime = state.runtime_info
        if runtime is None:
            gaps.append(ObservationGap(code="runtime_info_unavailable"))
        if result is not None and result["return_code"] is None:
            gaps.append(ObservationGap(code="worker_exit_code_unavailable"))
        error = result["error"] if result else "OpenClaw activation ended without a cleanup receipt"
        last = assistants[-1] if assistants else {}
        envelope_error = _envelope_error(envelope)
        context_error = (
            envelope_error
            if isinstance(envelope_error, dict)
            and envelope_error.get("kind") == "context_overflow"
            and result
            and not result["error"]
            and not result["timed_out"]
            else None
        )
        terminal_result = context_error if context_error is not None else last
        exited_with_envelope_error = bool(
            result
            and result["return_code"] == 1
            and not result["timed_out"]
            and not result["error"]
            and isinstance(envelope_error, dict)
        )
        envelope_message = str(envelope_error.get("message") or "") if isinstance(envelope_error, dict) else ""
        # The session watchdog stopped the turn after a reply that had completed: the model call that was open then is
        # not one of the session's own, for example a slow summary of the conversation. OpenClaw starts such a summary
        # when its own check finds the context full, and first ends the session's reply with a context-window error,
        # so that error is then the transcript's last reply. The watchdog is a limit of the harness, so the response
        # is incomplete and the work done so far is graded. A model call that never answered ends in an aborted reply
        # instead, and still fails.
        stalled_after_reply = (
            exited_with_envelope_error
            and envelope_message.startswith(_REPLY_STALLED)
            and (
                last.get("stopReason") in {"stop", "toolUse"}
                or self.classify_outcome(last).failure_kind == MODEL_CONTEXT_LIMIT
            )
        )
        if context_error is not None:
            error = error or str(context_error.get("message") or "OpenClaw context overflow")
        elif (
            isinstance(envelope_error, dict)
            and not stalled_after_reply
            and (
                self.classify_outcome(last).failure_kind == MODEL_CONTEXT_LIMIT
                or last.get("errorMessage") == _UNUSABLE_TOOL_CALL_REPLY
            )
        ):
            # The CLI can recover from an overflow, or ask again after an unusable tool call, and fail later.
            # Its final structured error wins when it reports a different cause.
            final_message = envelope_error.get("message")
            if isinstance(final_message, str) and final_message and final_message != last.get("errorMessage"):
                terminal_result = envelope_error
                error = error or final_message
        if not stalled_after_reply and (
            last.get("stopReason") == "error"
            or (last.get("stopReason") == "aborted" and not (result and result["timed_out"]))
        ):
            error = error or last.get("errorMessage") or f"OpenClaw model call {last['stopReason']}"
        # OpenClaw 2026.11.5 exits 1 after a last reply that was cut at its output-token limit and holds only
        # reasoning. Its envelope reports the turn as incomplete, or, when the reply took longer than the session
        # watchdog allows without progress, "Reply operation stalled". After a tool call the CLI first asks the model
        # once more for an answer; when the watchdog cancels that request, the Gateway's envelope says only that the
        # turn's settlement is closed, and the CLI's log names the cut reply. The cut reply is in the transcript, so
        # this is the output limit's ending and not a CLI failure. Another CLI error and an exit without the CLI's
        # envelope still raise.
        # Sub-agents write to the same log, so only the root session's lines count.
        incomplete_turns_logged = [
            fields
            for fields in map(
                str.split, _INCOMPLETE_TURN_LOGGED.findall(_ANSI.sub("", artifacts.get("stderr.log", "")))
            )
            if f"sessionId={session_id}" in fields
        ]
        ended_at_output_limit = (
            exited_with_envelope_error
            and last.get("stopReason") == "length"
            and (
                envelope_error.get("kind") == "incomplete_turn"
                or envelope_message.startswith(_REPLY_STALLED)
                or (
                    envelope_message.startswith(_TURN_SETTLEMENT_CLOSED)
                    and bool(incomplete_turns_logged)
                    and "stopReason=length" in incomplete_turns_logged[-1]
                )
            )
        )
        if (ended_at_output_limit or stalled_after_reply) and output is fallback:
            # The envelope holds the CLI's diagnostic, not generated assistant text.
            output = []
        if (
            result
            and result["return_code"]
            and not result["timed_out"]
            and not ended_at_output_limit
            and not stalled_after_reply
        ):
            stderr = artifacts.get("stderr.log", "stderr unavailable")[-4000:]
            error = error or f"OpenClaw exited {result['return_code']}: {stderr}"
        if error and (
            self.classify_outcome(terminal_result).failure_kind == MODEL_CONTEXT_LIMIT
            or (terminal_result is last and last.get("errorMessage") == _UNUSABLE_TOOL_CALL_REPLY)
        ):
            # An error payload in the CLI envelope is a diagnostic, not generated
            # assistant text. Only transcript content can survive this outcome.
            if output is fallback:
                output = []
        # 2026.6.11 can surface model errors by throwing FailoverError and
        # exiting 1; 2026.11.5 exits 1 after an envelope that reports the error.
        # Require that terminal diagnostic as well as the assistant error; an
        # unrelated worker exit must still raise. The environment
        # owns verify/retry/fail policy for the preserved model response.
        # An idle watchdog abort is a model failure; the supervisor's whole-run
        # deadline and unrelated aborts must not be classified as transport errors.
        reported_model_error = bool(
            result
            and (
                result["return_code"] == 0
                or (
                    result["return_code"] == 1
                    and (
                        artifacts.get("stderr.log", "").strip().rsplit("\n", 1)[-1].startswith("FailoverError: ")
                        or envelope_error is not None
                    )
                )
            )
            and not result["timed_out"]
            and not result["error"]
            and not stalled_after_reply
            and (
                last.get("stopReason") == "error"
                or (
                    last.get("stopReason") == "aborted"
                    and self.classify_outcome(last).failure_kind == MODEL_TRANSPORT_ERROR
                )
            )
        )
        # The model's context window ended the run. Like the whole-run deadline and a reply cut at its output-token
        # limit, it is a limit of the run and not an error: the response is incomplete and its partial work is graded.
        context_limited = (context_error is not None or reported_model_error) and (
            self.classify_outcome(terminal_result).failure_kind == MODEL_CONTEXT_LIMIT
        )
        # The whole-run deadline ended a run whose last model call had failed at the context window. The deadline is
        # the ending, as for any other run it cuts: the response is incomplete and names the time limit.
        deadline_after_context_limit = bool(
            result
            and result["timed_out"]
            and not result["error"]
            and (
                self.classify_outcome({**terminal_result, "timed_out": False}).failure_kind == MODEL_CONTEXT_LIMIT
                or (isinstance(envelope_error, dict) and envelope_error.get("kind") == "context_overflow")
            )
        )
        if context_limited or deadline_after_context_limit:
            error = None
        incomplete = (
            context_limited
            or bool(result and result["timed_out"])
            or last.get("stopReason") == "length"
            or (stalled_after_reply and not error)
        )
        if not incomplete and not error and last.get("stopReason") != "stop":
            error = "OpenClaw produced no terminal assistant result"
        status = "failed" if error else "incomplete" if incomplete else "completed"
        response = NeMoGymResponse(
            id=(
                _retained_model_response_id(events, output, session_id=session_id, include_reasoning=True)
                if status == "completed"
                else None
            )
            or f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=self.config.model,
            object="response",
            output=output,
            status=status,
            error={"code": "server_error", "message": error} if error else None,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            usage=NeMoGymResponseUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=cached_tokens),
                output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=reasoning_tokens),
            ),
            metadata={
                "harness_execution": "sandbox",
                **({"harness_hostname": runtime.hostname, "harness_pid": str(runtime.pid)} if runtime else {}),
                "openclaw_version": self.config.openclaw_version,
            },
        )
        input_items = [NeMoGymEasyInputMessage(role="system", content=system)] if system else []
        input_items.append(NeMoGymEasyInputMessage(role="user", content=prompt))
        try:
            conversation = openclaw_session_conversation(events, input_items=input_items, fallback_output=output)
            if tree:
                state.observations = build_openclaw_observation_tree(
                    [
                        (key, parent, conversation if parent is None else openclaw_session_conversation(child), child)
                        for key, parent, child in tree
                    ],
                    model_ref=self.config.model_server,
                    runtime_log=artifacts.get("stderr.log", ""),
                    capture_correlated=capture_correlated,
                )
                for record in state.observations.records:
                    if getattr(record, "parent_invocation_id", None) and record.status == "failed":
                        # Observed for the activation: the root session's response stays its own.
                        observe_failure(
                            NgFailureEvent(
                                boundary="harness",
                                failure_kind=AGENT_RUN_ERROR,
                                failure_reason=f"OpenClaw sub-agent {record.invocation_id} failed",
                                operation="openclaw.subagent",
                                operation_id=record.invocation_id[:128],
                                stage="agent",
                            )
                        )
            else:
                state.observations = build_openclaw_observations(
                    session_id,
                    conversation,
                    events,
                    transcript_available=bool(events),
                    prefer_openclaw_session_id=False,
                    capture_correlated=capture_correlated,
                    model_ref=self.config.model_server,
                    runtime_log=artifacts.get("stderr.log", ""),
                )
                # Sandbox sessions disable child agents, so there is exactly one invocation.
                state.observations.gaps = [
                    gap for gap in state.observations.gaps if gap.code != "subagent_hierarchy_unavailable"
                ]
            state.observations.records[0].status = status
            state.observations.gaps.extend(gaps)
        except Exception:
            LOG.exception("Could not build OpenClaw observations")
            state.observations = AgentObservationBundle(
                source=OPENCLAW_OBSERVATION_SOURCE,
                gaps=[ObservationGap(code="observation_capture_failed"), *gaps],
            )
        if capture_correlated and self.config.model_server is not None:
            try:
                capture_dirs = model_call_capture_dirs_from_config(self.server_client.global_config_dict)
                if capture_dirs:
                    rollout_id = state.request.episode_id.capture_key
                    await await_model_call_capture_quiescence(rollout_id, capture_dirs)
                    calls, _ = await asyncio.to_thread(
                        read_available_model_call_records, CaptureStore(capture_dirs[0], create=False), rollout_id
                    )
                    calls = [call for call in calls if call.model_ref == self.config.model_server]
                    state.observations, usage = reconcile_openclaw_calls(state.observations, calls)
                    if usage is not None:
                        response.usage = usage
            except Exception:
                LOG.warning("Could not reconcile OpenClaw captured calls", exc_info=True)
                state.observations.gaps.append(ObservationGap(code="model_call_reconciliation_failed"))
        if context_limited:
            return self.report_context_limit(response)
        if reported_model_error:
            return self.report_outcome(response, terminal_result)
        if status == "incomplete":
            if stalled_after_reply:
                return self.report_outcome(response, {"stalled_after_reply": True})
            # The limit that ended the run: the whole-run deadline, or a reply that stopped at its output-token limit.
            return self.report_outcome(response, {**last, "timed_out": bool(result and result["timed_out"])})
        return response

    def model_post_init(self, __context: Any) -> None:
        self.sem = Semaphore(self.config.concurrency)

    @staticmethod
    def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                OpenClawAgent._deep_merge(base[key], value)
            else:
                base[key] = value
        return base

    def _merge_headless_tool_denies(self, cfg: dict[str, Any]) -> None:
        tools = cfg.setdefault("tools", {})
        deny = tools.get("deny")
        if not isinstance(deny, list):
            deny = []
        merged = list(dict.fromkeys([item for item in deny if isinstance(item, str)] + list(self._HEADLESS_TOOL_DENY)))
        tools["deny"] = merged

    def _build_openclaw_config(self, base: dict[str, Any], rollout_id: Optional[str] = None) -> dict[str, Any]:
        cfg = copy.deepcopy(base)
        # OpenClaw 2026.11.5 enables tool search by default: it hides MCP and other non-coding tools behind
        # tool_search/tool_describe/dispatch_action. Keep the tool list 2026.6.11 exposed; 2026.6.11 accepts the key.
        cfg.setdefault("tools", {})["toolSearch"] = False
        self._deep_merge(cfg, copy.deepcopy(self.config.openclaw_config))
        if self.config.compaction_timeout_seconds is not None:
            # The provider `timeoutSeconds` below does not cover a summarization call: OpenClaw bounds it with this
            # setting. Gym hands OpenClaw a reply only once it is complete, so a summarization that takes longer
            # is cancelled. An explicit setting in `openclaw_config` is kept.
            defaults = cfg.setdefault("agents", {}).setdefault("defaults", {})
            defaults.setdefault("compaction", {}).setdefault("timeoutSeconds", self.config.compaction_timeout_seconds)
        if self.config.model_server:
            providers = cfg.setdefault("models", {}).setdefault("providers", {})
            nemo = providers.setdefault("nemo", {})
            model_entry = {
                "id": self.config.model,
                "name": self.config.model,
                "api": "openai-completions",
                "reasoning": True,
                "input": ["text"],
                # Gym returns usage in the final SSE chunk for custom provider URLs.
                "compat": {"supportsUsageInStreaming": True, **self.config.model_compat},
            }
            if self.config.context_window is not None:
                model_entry["contextWindow"] = self.config.context_window
            if self.config.max_output_tokens is not None:
                model_entry["maxTokens"] = self.config.max_output_tokens
            nemo.update(
                {
                    "api": "openai-completions",
                    "baseUrl": self._resolve_model_base_url(rollout_id),
                    "apiKey": "EMPTY",  # pragma: allowlist secret
                    "models": [model_entry],
                }
            )
            # OpenClaw uses this provider request deadline for its stream-idle
            # watchdog too. Gym may buffer a long reasoning call before SSE delivery.
            # Preserve explicit provider settings on the legacy local CLI path.
            nemo.setdefault("timeoutSeconds", self.config.model_timeout_seconds)
        self._merge_headless_tool_denies(cfg)
        return cfg

    def _resolve_model_base_url(self, rollout_id: Optional[str] = None) -> str:
        if self.config.model_server is None:
            return ""
        return self.resolve_model_base_url(self.config.model_server.name, rollout_id)

    def _effective_model(self) -> str:
        return f"nemo/{self.config.model}" if self.config.model_server else self.config.model

    def _workspace_root(self) -> Path:
        root = Path(self.config.workspace_root).expanduser() / f"openclaw_{uuid4().hex[:8]}"
        if not root.is_absolute():
            root = Path.cwd() / root
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _env(self, home: Path) -> dict[str, str]:
        env = {
            **os.environ,
            "HOME": str(home),
            "OPENCLAW_TELEMETRY": "0",
            "CLAWHUB_DISABLE_TELEMETRY": "1",
        }
        if self.config.node_bin_dir:
            env["PATH"] = f"{self.config.node_bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env.update({k: v for k, v in self.config.env.items() if v})
        return env

    async def _export_sessions(
        self, state_dir: Path, destination: Path, *, cwd: Path, env: dict[str, str], timeout: float
    ) -> None:
        """Export the CLI's SQLite session history as JSONL under *destination* with the installed OpenClaw SDK.

        The run has already finished, so a failed export only loses the transcript: the caller then answers from
        the CLI envelope and never turns the failure into an empty, scored response. A failed export may leave a
        partial file, so its destination is removed rather than read.
        """
        launch = _export_launch(self.config.command_parts, cwd=cwd, path=env.get("PATH"))
        if launch is None:
            LOG.warning(
                "OpenClaw transcript export skipped: no interpreter and OpenClaw entrypoint found for command %r",
                self.config.command,
            )
            return
        interpreter, entrypoint = launch
        script = str(Path(__file__).with_name("export_sessions.mjs"))
        try:
            code, _, diagnostic = await self._run_exec(
                [interpreter, script, entrypoint, str(state_dir), str(destination)],
                cwd=str(cwd),
                env=env,
                timeout=timeout,
            )
        except (TimeoutError, OSError) as error:
            code, diagnostic = None, error
        if code != 0:
            LOG.warning("OpenClaw transcript export failed: %s", diagnostic)
            shutil.rmtree(destination, ignore_errors=True)

    async def _run_exec(
        self, args: list[str], *, cwd: Optional[str], env: dict[str, str], timeout: float
    ) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            self._kill_process_tree(proc.pid)
            await proc.communicate()
            raise TimeoutError(f"Timed out after {timeout}s: {shlex.join(args)}") from None
        except asyncio.CancelledError:
            # Cancellation (e.g. SIGTERM salvage) only stops us from awaiting the process; it does
            # not stop the process itself. Kill it here so we never leak an orphaned process tree.
            self._kill_process_tree(proc.pid)
            with contextlib.suppress(Exception):
                await proc.communicate()
            raise
        return proc.returncode or 0, stdout.decode(errors="replace"), stderr.decode(errors="replace")

    @staticmethod
    def _kill_process_tree(pid: int) -> None:
        """Kill a subprocess and every descendant it has already started."""
        try:
            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
        except psutil.NoSuchProcess:
            return
        for child in reversed(children):
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()
        with contextlib.suppress(psutil.NoSuchProcess):
            parent.kill()

    @staticmethod
    def _session_file(envelope: Optional[dict[str, Any]]) -> Optional[Path]:
        meta = (envelope or {}).get("meta") if isinstance(envelope, dict) else None
        agent_meta = meta.get("agentMeta") if isinstance(meta, dict) else None
        session_file = agent_meta.get("sessionFile") if isinstance(agent_meta, dict) else None
        return Path(session_file) if isinstance(session_file, str) and session_file else None

    @staticmethod
    def _find_partial_session(home: Path) -> Optional[Path]:
        """Locate OpenClaw's session file on disk when there is no completion envelope to point at
        it, i.e. the run was cut short by a timeout. OpenClaw writes the session incrementally, so
        the transcript up to the last completed turn is already on disk; return the most recently
        written .jsonl under the OpenClaw home that parses to at least one message."""
        try:
            candidates = sorted(
                (p for p in home.rglob("*.jsonl") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            return None
        for path in candidates:
            try:
                if parse_openclaw_session(path.read_text(errors="replace")):
                    return path
            except OSError:
                continue
        return None

    def _install_sigterm_handler(self) -> None:
        """Install one process-level wrapper that fans SIGTERM out to active runs.

        Keep the event loop's existing handler registered so uvicorn still receives the signal
        through Python's wakeup fd and performs its normal graceful shutdown.
        """
        if self.sigterm_handler_installed:
            return
        previous = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(signum, frame) -> None:
            for event in self.sigterm_events:
                event.set()
            if callable(previous):
                previous(signum, frame)

        try:
            signal.signal(signal.SIGTERM, _on_sigterm)
            self.sigterm_handler_installed = True
        except ValueError:
            pass  # signal handlers need the main thread; fall back to timeout-only salvage

    def _clear_failed_local_setup(self, task: asyncio.Task[None]) -> None:
        # All shielded waiters may have gone away before the installer fails.
        failed = task.cancelled() or task.exception() is not None
        if failed and self._local_setup_task is task:
            self._local_setup_task = None

    async def _run_openclaw(
        self,
        instruction: str,
        system_prompt: Optional[str],
        rollout_id: Optional[str] = None,
        observation_collector: Optional[
            Callable[[str, list[dict[str, Any]], OpenClawSessionTree, list[ObservationGap]], None]
        ] = None,
        *,
        terminal_id_collector: Optional[Callable[[str], None]] = None,
        timeout: float | None = None,
    ) -> tuple[list[Any], dict[str, int], str]:
        """setup and run agent. returns (output_items, usage, model_name)."""
        timeout = self.config.timeout if timeout is None else timeout
        # Local callers still get automatic installation. Sandbox sessions never
        # enter this path, so their host does not need OpenClaw, Node, or npm.
        if self._local_setup_task is None:
            self._local_setup_task = asyncio.create_task(
                asyncio.to_thread(ensure_openclaw, self.config.openclaw_version, node_bin_dir=self.config.node_bin_dir)
            )
            self._local_setup_task.add_done_callback(self._clear_failed_local_setup)
        setup_task = self._local_setup_task
        try:
            # Share one installation across concurrent local calls. Cancelling
            # a caller must not release another caller to start a second install.
            await asyncio.shield(setup_task)
        except Exception:
            if self._local_setup_task is setup_task:
                self._local_setup_task = None
            raise
        prompt = instruction if not system_prompt else f"{system_prompt}\n\n{instruction}"
        work_dir = self._workspace_root()
        home = work_dir / ".openclaw-home"
        home.mkdir(parents=True, exist_ok=True)
        env = self._env(home)

        try:
            code, _, stderr = await self._run_exec(
                [*self.config.command_parts, "onboard", "--non-interactive", "--accept-risk", "--skip-health"],
                cwd=str(work_dir),
                env=env,
                timeout=self.config.setup_timeout,
            )
            if code:
                raise RuntimeError(f"openclaw onboard exited {code}: {stderr}")

            config_path = home / ".openclaw" / "openclaw.json"
            if not config_path.is_file():
                raise RuntimeError(f"openclaw onboard did not produce a config at {config_path}: {stderr}")
            base_cfg = json.loads(config_path.read_text())
            config_path.write_text(json.dumps(self._build_openclaw_config(base_cfg, rollout_id), indent=2) + "\n")

            # A known session id lets the SQLite export find a stopped run's history without an envelope.
            local_session_id = _explicit_session_id(self.config.extra_args) or uuid4().hex
            selects_session = any(arg.split("=", 1)[0] in _SESSION_SELECTOR_ARGS for arg in self.config.extra_args)
            cmd = [
                *self.config.command_parts,
                "agent",
                "--local",
                "--json",
                "--agent",
                self.config.openclaw_agent_id,
                *([] if selects_session else ["--session-id", local_session_id]),
                "--thinking",
                self.config.thinking,
                "--model",
                self._effective_model(),
                "--message",
                prompt,
                *self.config.extra_args,
            ]
            # Run OpenClaw, salvaging a partial transcript if the run is cut short. It can be cut
            # short two ways: our own self.config.timeout (raises TimeoutError), or an outer
            # harness/sandbox timeout that SIGTERMs this whole process during its grace window before
            # SIGKILL. In the SIGTERM case a plain `finally` would not run in time and the workdir
            # would be lost, so we stop waiting on the signal, read OpenClaw's incrementally-written
            # session off disk, and return it. Returning quickly lets the harness still write the
            # response before the SIGKILL, so no harness change is needed.
            code, stdout, stderr = None, "", ""
            self._install_sigterm_handler()
            sigterm_hit = asyncio.Event()
            self.sigterm_events.add(sigterm_hit)
            run_task = asyncio.ensure_future(self._run_exec(cmd, cwd=str(work_dir), env=env, timeout=timeout))
            try:
                term_task = asyncio.ensure_future(sigterm_hit.wait())
                done, _ = await asyncio.wait({run_task, term_task}, return_when=asyncio.FIRST_COMPLETED)
                term_task.cancel()
                if run_task in done:
                    code, stdout, stderr = run_task.result()
                else:
                    LOG.warning("openclaw received SIGTERM; salvaging partial session")
                    run_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await run_task
            except TimeoutError:
                LOG.warning("openclaw timed out after %ss; salvaging partial session", timeout)
            finally:
                self.sigterm_events.discard(sigterm_hit)

            if code:
                LOG.warning("openclaw exited %d: %s", code, stderr)
            if stdout:
                LOG.debug("openclaw stdout (%d chars): %s", len(stdout), stdout[:2000])

            fallback_items, usage = parse_openclaw_output(stdout)
            envelope = _decode_last_json_dict_suffix(stdout)

            # On a normal finish the envelope points at the session file; on a cut-short run there is
            # no envelope, so fall back to locating the partial session that OpenClaw wrote to disk.
            output_items: list[Any] = []
            state_dir = home / ".openclaw"
            agents_root = state_dir / "agents"
            known_root = True
            if (agents_root / self.config.openclaw_agent_id / "agent/openclaw-agent.sqlite").is_file():
                agents_root = work_dir / f"transcripts-{uuid4().hex}"
                # After a SIGTERM the response must still be written before the SIGKILL.
                await self._export_sessions(
                    state_dir, agents_root, cwd=work_dir, env=env, timeout=10 if sigterm_hit.is_set() else 30
                )
                sessions = agents_root / self.config.openclaw_agent_id / "sessions"
                meta = (envelope or {}).get("meta") or {}
                reported_id = (meta.get("agentMeta") or {}).get("sessionId")
                if isinstance(reported_id, str) and _SESSION_ID_PATTERN.fullmatch(reported_id):
                    local_session_id = reported_id
                session_path = sessions / f"{local_session_id}.jsonl"
                if selects_session and not session_path.is_file():
                    known_root = False
                    session_path = self._find_partial_session(sessions)
            else:
                session_path = self._session_file(envelope)
                if session_path is None:
                    known_root = False
                    session_path = self._find_partial_session(home)
            if session_path and session_path.is_file():
                session_events = parse_openclaw_session_events(session_path.read_text(errors="replace"))
                output_items = _local_session_output_items(session_events)
                if envelope:
                    # The envelope total counts a call without a reasoning count as zero; use per-call counts.
                    usage_messages, _ = _unique_usage_messages(openclaw_model_call_messages(session_events))
                    usage["reasoning_tokens"] = _reasoning_tokens(usage_messages)
                if (
                    terminal_id_collector
                    and known_root
                    and code == 0
                    and not sigterm_hit.is_set()
                    and _envelope_error(envelope or {}) is None
                ):
                    terminal_id = _retained_model_response_id(
                        session_events, output_items, session_id=session_path.stem, include_reasoning=False
                    )
                    if terminal_id is not None:
                        terminal_id_collector(terminal_id)
                if observation_collector is not None:
                    try:
                        openclaw_session_id = next(
                            (
                                event.get("id")
                                for event in session_events
                                if event.get("type") == "session" and isinstance(event.get("id"), str)
                            ),
                            session_path.stem,
                        )
                        session_tree, tree_gaps = discover_openclaw_session_tree(
                            agents_root,
                            openclaw_session_id,
                        )
                        observation_collector(openclaw_session_id, session_events, session_tree, tree_gaps)
                    except Exception:
                        LOG.exception("failed to record OpenClaw session artifact")
            if fallback_items and all(item.type == "reasoning" for item in output_items):
                output_items.extend(fallback_items)
            return output_items, usage, self.config.model
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    async def _create_response(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        rollout_id: Optional[str] = None,
        observation_collector: Optional[
            Callable[[str, list[dict[str, Any]], OpenClawSessionTree, list[ObservationGap]], None]
        ] = None,
        output_collector: Optional[Callable[[list[Any]], None]] = None,
    ) -> NeMoGymResponse:
        body = body.model_copy(deep=True)
        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]

        if any(
            isinstance(getattr(item, "content", None), list)
            and any(
                (part.get("type") if isinstance(part, dict) else getattr(part, "type", None)) == "input_image"
                for part in item.content
            )
            for item in body.input
        ):
            raise HTTPException(422, "OpenClaw prompt images require an agent session")
        user_message, system_prompt = self._prompt_input(body)
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)
        terminal_ids: list[str] = []
        try:
            output_items, usage, model_name = await self._run_openclaw(
                user_message,
                system_prompt,
                rollout_id=rollout_id,
                observation_collector=observation_collector,
                terminal_id_collector=terminal_ids.append,
                timeout=timeout,
            )
        except TimeoutError:
            LOG.warning("OpenClaw timed out, padding empty output so the rollout scores instead of erroring")
            output_items, usage, model_name = [], {"input_tokens": 0, "output_tokens": 0}, self.config.model

        if output_collector is not None:
            output_collector(list(output_items))
        if not output_items:
            LOG.warning("OpenClaw produced no assistant message. Padding empty output")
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
        cached_tokens = usage.get("cached_tokens")

        return NeMoGymResponse(
            id=terminal_ids[0] if terminal_ids else f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=model_name,
            object="response",
            output=output_items,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            usage=NeMoGymResponseUsage(
                input_tokens=input_tokens,
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=cached_tokens),
                output_tokens=output_tokens,
                output_tokens_details=NeMoGymResponseOutputTokensDetails(
                    reasoning_tokens=usage.get("reasoning_tokens")
                ),
                total_tokens=input_tokens + output_tokens,
            ),
            metadata={AGENT_TIMEOUT_METADATA_KEY: str(timeout)},
        )

    async def responses(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        session_id = self._agent_session_id_from_request(request)
        try:
            legacy_marker = _SANDBOX_SESSION_KEY in request.session
        except (AssertionError, AttributeError):
            legacy_marker = False
        if legacy_marker:
            raise AgentSessionConflictError("Obsolete OpenClaw session cookie; seed a new agent session")
        if session_id is not None:
            state = self._require_agent_session(session_id)
            assert isinstance(state, OpenClawSandboxSession)
            if state.request.episode_id.capture_key != request.path_params.get("rollout_id"):
                raise AgentSessionConflictError(
                    "OpenClaw activation does not match the seeded session and rollout route"
                )
            if state.task is None:
                prompt, system, media = self._sandbox_input(body)
                # Bind the immutable request before yielding, so identical retries
                # share one invocation and different requests cannot replace it.
                state.activation_request = body.model_copy(deep=True)
                state.task = asyncio.create_task(
                    self._sandbox_response(state, state.activation_request, prompt=prompt, system=system, media=media)
                )
            elif body != state.activation_request:
                raise AgentSessionConflictError(
                    "OpenClaw sandbox sessions support one activation; retry the same request"
                )
            # Session close owns cancellation, not an individual HTTP waiter.
            return (await asyncio.shield(state.task)).model_copy(deep=True)
        path_params = getattr(request, "path_params", None)
        rollout_id = path_params.get("rollout_id") if isinstance(path_params, Mapping) else None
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
        session_id: Optional[str] = None
        session_events: list[dict[str, Any]] = []
        session_tree: OpenClawSessionTree = []
        tree_gaps: list[ObservationGap] = []
        input_items: list[Any] = (
            [NeMoGymEasyInputMessage(role="user", content=body.input)]
            if isinstance(body.input, str)
            else list(body.input)
        )
        observed_output: list[Any] = []

        def collect(
            value: str,
            events: list[dict[str, Any]],
            tree: OpenClawSessionTree,
            gaps: list[ObservationGap],
        ) -> None:
            nonlocal session_id, session_events, session_tree, tree_gaps
            session_id = value
            session_events = events
            session_tree = tree
            tree_gaps = gaps

        def collect_output(value: list[Any]) -> None:
            observed_output.extend(value)

        response = await self._create_response(
            body,
            rollout_id=rollout_id,
            observation_collector=collect,
            output_collector=collect_output,
        )
        try:
            if session_tree:
                tree_inputs = []
                for invocation_id, parent_id, events in session_tree:
                    conversation = openclaw_session_conversation(
                        events,
                        input_items=input_items if parent_id is None else None,
                        fallback_output=observed_output if parent_id is None else None,
                    )
                    tree_inputs.append((invocation_id, parent_id, conversation, events))
                observations = build_openclaw_observation_tree(
                    tree_inputs,
                    model_ref=self.config.model_server,
                )
                observations.gaps.extend(tree_gaps)
            else:
                transcript_available = any(event.get("type") == "message" for event in session_events)
                observations = build_openclaw_observations(
                    session_id or response.id,
                    openclaw_session_conversation(
                        session_events,
                        input_items=input_items,
                        fallback_output=observed_output,
                    ),
                    session_events,
                    transcript_available=transcript_available,
                    model_ref=self.config.model_server,
                )
                if any(gap.code == "subagent_hierarchy_unavailable" for gap in tree_gaps):
                    observations.gaps = [
                        gap for gap in observations.gaps if gap.code != "subagent_hierarchy_unavailable"
                    ]
                observations.gaps.extend(tree_gaps)
        except Exception:
            LOG.exception("failed to build OpenClaw observations")
            observations = AgentObservationBundle(
                source=OPENCLAW_OBSERVATION_SOURCE,
                gaps=[ObservationGap(code="observation_capture_failed")],
            )
        return AgentEpisode(response=response, observations=observations)

    async def run(self, request: Request, body: OpenClawAgentRunRequest) -> OpenClawAgentVerifyResponse:
        if self._agent_session_id_from_request(request) is not None:
            raise AgentSessionConflictError("OpenClaw sandbox sessions must use EnvironmentServer /run")
        try:
            if isinstance(request.session, Mapping) and _SANDBOX_SESSION_KEY in request.session:
                raise AgentSessionConflictError("OpenClaw sandbox sessions must use EnvironmentServer /run")
        except (AssertionError, AttributeError):
            pass
        if self.config.resources_server is None:
            raise HTTPException(
                422, "Direct OpenClaw /run requires resources_server; use EnvironmentServer /run for sandbox sessions"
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

            result = verify_json | {"turns_used": turns, "finished_naturally": naturally}
            if observations is not None:
                result["ng_agent_observations"] = observations.model_dump(mode="json")
            return OpenClawAgentVerifyResponse.model_validate(result)


if __name__ == "__main__":
    OpenClawAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = OpenClawAgent.run_webserver()  # noqa: F401
