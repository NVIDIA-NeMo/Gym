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
import shlex
import shutil
import signal
import tempfile
from asyncio import Semaphore
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from copy import deepcopy
from pathlib import Path, PurePosixPath
from time import monotonic, time
from typing import Any, ClassVar, Literal, Mapping, Optional
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import ConfigDict, Field, JsonValue, PrivateAttr, model_validator

from nemo_gym.agents import (
    AGENT_TIMEOUT_METADATA_KEY,
    HARNESS_RUNNER_FILE,
    HARNESS_RUNNER_SCRIPT,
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
    check_sandbox_access_env,
    harness_kill_evidence,
    resolve_agent_timeout,
    restrict_sandbox_network,
    stage_skills,
)
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import (
    SKILLS_REF_KEY_NAME,
    ModelServerRef,
    ResourcesServerRef,
    get_first_server_config_dict,
    get_global_config_dict,
)
from nemo_gym.core import (
    MODEL_CONTEXT_LIMIT,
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
    split_text_and_media,
)
from nemo_gym.models.token_capture import CONTEXT_LENGTH_EXCEEDED_ERROR_CODE
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxSpec,
    SandboxStatus,
    create_provider,
    media_path,
    resolve_provider_config,
)
from nemo_gym.server_runtime import NEMO_GYM_MCP_METADATA_KEY, BaseRunRequest, BaseVerifyResponse, MCPToolAccess
from nemo_gym.trajectory import AgentInvocation, AgentObservationBundle, ObservationGap, ToolCallObservation
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.codex_agent.observability import (
    TESTED_CODEX_VERSION,
    CodexOutputUnavailable,
    associate_codex_compaction_calls,
    parse_codex_observations,
    parse_codex_output,
    parse_codex_usage,
    read_codex_observations,
)
from responses_api_agents.codex_agent.sandbox import LAUNCHER_FILE, CodexSandboxSession
from responses_api_agents.codex_agent.setup_codex import ensure_codex
from responses_api_agents.codex_agent.tool_host import (
    codex_config_overrides,
    environments_toml,
    setup_failure_hint,
    tool_host_paths,
    tool_host_setup_command,
)
from responses_api_agents.codex_agent.transport import rate_limit_proxy, served_terminal_response_id


LOG = logging.getLogger(__name__)
_SANDBOX_SESSION_KEY = "nemo_gym_codex_sandbox_session"
# The variable the Gym provider reads its placeholder key from in sandbox sessions. Codex's shell tools inherit
# Codex's environment, so a Gym name, unlike OPENAI_API_KEY, leaves a task's own OPENAI_API_KEY to its commands.
# The provider keeps a key variable: without one, Codex 0.144.4 sends CODEX_API_KEY from the inherited environment.
MODEL_API_KEY_ENV = "NEMO_GYM_CODEX_API_KEY"
_MODEL_CALL_JOIN_GAP = "model_call_join_key_unavailable"
_EXECUTED_FORM_GAP = "tool_calls_in_executed_form"
_CLI_RESULT_GAP = "tool_results_from_cli_events"
_UNKNOWN_RECORDS_GAP = "unknown_session_records_skipped"
_PROVIDER_ERROR = "provider_error"
_CONTEXT_LIMIT = "context_limit"
# Codex's final error when a model response ends at its output-token limit (the output cap), a gradable outcome.
# Codex 0.144.4 and 0.154.0 retry such a response as a stream disconnect and report the first text; Codex 0.163.0
# does not retry it and reports the second. An error is the output cap only if it equals one of them in full, so
# a stream disconnect with another cause after the prefix, such as a transport failure, is never taken for it.
_OUTPUT_LIMIT_ERRORS = (
    "stream disconnected before completion: Incomplete response returned, reason: max_output_tokens",
    "Incomplete response returned, reason: max_output_tokens",
)
# Codex's final error for a model request that does not fit the model's context window. Codex 0.144.4 and 0.172.0
# report it when the model server refuses the request with the error code `context_length_exceeded` in a
# `response.failed` event. Codex 0.172.0 also reports it when that code arrives with the HTTP status 400.
_CONTEXT_LIMIT_ERROR = (
    "Codex ran out of room in the model's context window. Start a new thread or clear earlier history before retrying."
)
# Characters of Codex stderr kept in the error of an activation that never started a turn.
_STDERR_TAIL_CHARS = 2000
# Codex 0.144.4 rejects MCP server names with other characters.
_CODEX_MCP_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]+")
# An exact Codex version names one release; a tag or a range such as `latest` does not.
_EXACT_CODEX_VERSION = re.compile(r"\d+\.\d+\.\d+")
# Codex 0.144.4 stops on the `enabled` key of the [agents] table with a configuration error
# ("expected struct AgentRoleToml in `agents`"), and Codex 0.163.0 accepts the key. No version
# between the two is verified. CodexAgentConfig refuses agents_enabled for 0.144.4 and for every
# older version, which is assumed not to know a key that a later version rejects.
_AGENTS_ENABLED_REJECTED_UP_TO = "0.144.4"
_AGENTS_ENABLED_VERIFIED_WITH = "0.163.0"
_COMPACTION_ADVISORY = (
    "Heads up: Long threads and multiple compactions can cause the model to be less accurate. "
    "Start a new thread when possible to keep threads small and targeted."
)
# Codex 0.168.0 to 0.172.0 print this notice for the `multi_agent` key of the [features] table, which the default
# `features` setting writes. The notice states that the key keeps its effect, so it is a warning. The comparison
# is with the whole text: a notice with another text, such as one for an ignored key, stays an error.
_MULTI_AGENT_DEPRECATION = (
    "`[features].multi_agent` is deprecated. It still controls the V1 fallback. `[agents].enabled = false` "
    "disables subagent tools even when the model selects a subagent version, unless `[features].multi_agent_v2` "
    "is enabled."
)
_ENDPOINT_ERROR_STATUSES = (429, 500, 502, 503, 504)
# Transport and service failures of the model endpoint in Codex's explicit error events, matched
# lowercased. A failed run whose terminal failure names one of these is retried instead of graded
# (see _model_endpoint_error).
_MODEL_ENDPOINT_ERRORS = (
    "failed to connect",
    "could not connect",
    "couldn't connect",
    "connection refused",
    "connection reset",
    "connection timed out",
    "empty reply from server",
    "curl: (7)",
    "curl: (28)",
    "curl: (52)",
    "curl: (56)",
    *(f"{prefix} {code}" for prefix in ("returned error:", "status code") for code in _ENDPOINT_ERROR_STATUSES),
    # Codex 0.154.0, in top-level error events (and turn.failed once its retries are spent).
    *(
        f"{prefix} {code}"
        for prefix in ("unexpected status", "exceeded retry limit, last status:")
        for code in _ENDPOINT_ERROR_STATUSES
    ),
    "currently experiencing high demand",  # Codex's message for an HTTP 500
    "selected model is at capacity",  # Codex's message for an HTTP 503
    "request timed out",  # Codex's message for a timed-out model request
    "reconnecting... waiting for network",
    # Not every stream disconnect: "...: Incomplete response returned, reason: max_output_tokens" is the
    # output cap, a gradable outcome.
    *(
        f"stream disconnected before completion: {cause}"
        for cause in (
            "transport error",
            "stream closed before response.completed",
            "error sending request",
            "idle timeout waiting for sse",
        )
    ),
)
_LIVENESS_TIMEOUT_S = 60.0


def _terminal_model_error(
    events: list[tuple[float, dict]],
    cleanup: dict | None,
    failure: BaseException | None,
    errors: list[str],
) -> str | None:
    """Recognize a reported provider failure. Tested on Codex 0.144.4.

    Codex reports an unrecovered HTTP error with turn.failed and exit code 1.
    Require clean supervision; a separate worker, cleanup or CLI error must not be mistaken for that provider outcome.
    """
    if (
        failure is not None
        or cleanup is None
        or cleanup["return_code"] != 1
        or cleanup["error"]
        or cleanup["timed_out"]
    ):
        return None
    terminal = next(
        (event for _, event in reversed(events) if event.get("type") in ("turn.completed", "turn.failed")),
        {},
    )
    message = (terminal.get("error") or {}).get("message")
    if (
        terminal.get("type") != "turn.failed"
        or not isinstance(message, str)
        or not message.strip()
        or any(error != message for error in errors)
    ):
        return None
    return message


def _error_body_code(message: str) -> object:
    """Return ``error.code`` of an error body in OpenAI's form that Codex reports as its final error, else None.

    Codex 0.144.4 reports the body of a model request refused with the HTTP status 400 as its final error.
    """
    try:
        body = json.loads(message)
    except (ValueError, RecursionError):
        return None
    error = body.get("error") if isinstance(body, dict) else None
    return error.get("code") if isinstance(error, dict) else None


def _sandbox_prepare_command(workdir: str, directory: str, runtime: str) -> str:
    # Keep the bootstrap POSIX sh: Bash must exist before its installer can run.
    bootstrap = """set -eu
set --
command -v bash >/dev/null 2>&1 || set -- "$@" bash
if [ "$#" -gt 0 ]; then
    [ "$(id -u)" = 0 ] || { echo "Codex in the task sandbox requires $*: preinstall these tools or use a root image." >&2; exit 1; }
    if command -v apk >/dev/null 2>&1; then
        apk add --no-cache "$@"
    elif command -v apt-get >/dev/null 2>&1; then
        apt-get update
        DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
    else
        echo "Codex in the task sandbox requires $*: preinstall these tools (automatic installation requires apt-get or apk)." >&2
        exit 1
    fi
fi
"""
    # Positional parameters WORKDIR SESSION_DIR RUNTIME. Resolve symlinks on the sandbox filesystem, not the
    # agent server's; an adapter path that does not exist yet resolves through its nearest existing ancestor.
    validate = """
[ -d "$1" ] || { echo "Codex workdir must be an existing directory: $1" >&2; exit 1; }
workdir=$(cd "$1" && pwd -P) || exit 1
# Both paths drop a trailing slash, so the root is empty.
workdir=${workdir%/}
shift
for owned in "$@"; do
    path=$owned rest=
    until [ -d "${path:-/}" ]; do rest=/${path##*/}$rest path=${path%/*}; done
    owned=$(cd "${path:-/}" && pwd -P) || exit 1
    owned=${owned%/}$rest
    overlap=
    # The root holds every path: a task image without WORKDIR runs there, as Harbor starts it.
    if [ -n "$workdir" ]; then case "$owned/" in "$workdir/"*) overlap=1 ;; esac; fi
    case "$workdir/" in "$owned/"*) overlap=1 ;; esac
    [ -z "$overlap" ] || { echo "Codex task workdir and adapter paths must be disjoint after resolving symlinks" >&2; exit 1; }
done
"""
    check_paths = f"(set -- {shlex.join([workdir, directory, runtime])}{validate})"
    return bootstrap + f"{check_paths} && mkdir -p {shlex.quote(directory + '/home/.codex')}"


def _redact(text: str, values: list[str]) -> str:
    """Replace each copy of each value in ``text``, as written or JSON-escaped, including cut copies.

    Codex cuts long error bodies, which can end an echoed value early. A copy cut after its first 8 characters is
    replaced through its last matching character and the rest of that word, so no part of a multiword value stays
    visible. All copies are found in the original text and replaced once, so one value cannot hide another.
    """
    forms = {
        form
        for value in values
        for form in (value, json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1])
    }
    spans: list[tuple[int, int]] = []
    for form in forms:
        if len(form) < 8:
            spans += [match.span() for match in re.finditer(rf"(?<!\w){re.escape(form)}(?!\w)", text)]
            continue
        # Copies can overlap, so every start is checked.
        for match in re.finditer(f"(?={re.escape(form[:8])})", text):
            start = stop = match.start()
            while stop - start < len(form) and text[stop : stop + 1] == form[stop - start]:
                stop += 1
            if stop - start < len(form):
                stop = re.compile(r"[^\s'\"]*").match(text, stop).end()
            spans.append((start, stop))
    merged: list[list[int]] = []
    for start, stop in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    parts, end = [], 0
    for start, stop in merged:
        parts += [text[end:start], "[redacted]"]
        end = stop
    return "".join(parts) + text[end:]


def _codex_mcp_server_name(name: str) -> bool:
    """Whether Codex accepts ``name`` as an MCP server name."""
    return _CODEX_MCP_SERVER_NAME.fullmatch(name) is not None


def _version_numbers(version: str) -> tuple[int, ...]:
    """Split an exact Codex version such as 0.144.4 into its numbers, which compare in release order."""
    return tuple(int(part) for part in version.split("."))


def _toml_key(key: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    return json.dumps(key)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        # JSON string escaping is a valid TOML basic string.
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def toml_dumps(data: dict[str, Any], _prefix: str = "") -> str:
    """Serialize a nested dict of scalars/lists/dicts to TOML (the subset Codex config uses)."""
    lines: list[str] = []
    tables: list[tuple[str, dict]] = []
    for key, value in data.items():
        if isinstance(value, dict):
            tables.append((key, value))
        else:
            lines.append(f"{_toml_key(key)} = {_toml_value(value)}")
    chunks = ["\n".join(lines)] if lines else []
    for key, value in tables:
        full_key = f"{_prefix}.{_toml_key(key)}" if _prefix else _toml_key(key)
        body = toml_dumps(value, full_key)
        chunks.append(f"[{full_key}]" + (f"\n{body}" if body else ""))
    return "\n\n".join(chunks)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _mcp_result_text(item: dict[str, Any]) -> str:
    error = item.get("error")
    if error:
        # The CLI reports a failed call's error as an object with a message (McpToolCallItemError in Codex 0.144.4,
        # 0.154.0 and 0.155.1). An error of any other shape is shown as it is.
        message = error.get("message") if isinstance(error, dict) else None
        return f"error: {message if isinstance(message, str) else error}"
    result = item.get("result")
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            if any(texts):
                return "".join(texts)
        return json.dumps(result)
    return "" if result is None else str(result)


def parse_exec_jsonl(
    stdout: str,
    *,
    structured_reasoning: bool = False,
    include_partial: bool = False,
) -> tuple[list[Any], dict]:
    """Convert ``codex exec --json`` JSONL stdout into (output_items, metadata).

    Codex emits ``item.completed`` events for each unit of work (assistant messages, reasoning,
    shell commands, MCP tool calls, file changes, ...) and a terminal ``turn.completed`` carrying
    its available aggregate token usage; failed stream attempts can be omitted even after a
    successful retry. Tool-shaped items are mapped to a
    ``function_call`` + ``function_call_output`` pair so verifiers see one uniform trajectory
    shape across agent harnesses; reasoning is buffered and prepended to the next assistant
    message inside ``<think>`` tags (mirroring the Claude Code agent). The pinned CLI defaults absent
    backend cache/reasoning counters to zero, so only positive integers establish measured details;
    otherwise ``cached_input_tokens`` and ``reasoning_tokens`` are None.

    The tool items show each tool as the command Codex executed, not as the model called it. A sandbox session builds
    its output from Codex's session record instead (``parse_codex_output``) and uses this one for the usage, the
    errors, and the output only when that record cannot stand in.
    """
    output_items: list[Any] = []
    buffered_think: Optional[str] = None
    metadata: dict[str, Any] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_input_tokens": None,
        "reasoning_tokens": None,
    }
    usage_seen = False
    errors: list[str] = []
    unfinished: dict[str, dict[str, Any]] = {}

    def _add_tool_pair(item: dict[str, Any], name: str, arguments: dict[str, Any], output: str) -> None:
        call_id = str(item.get("id") or f"call-{uuid4().hex[:8]}")
        status = "completed" if item.get("status") != "failed" else "incomplete"
        output_items.append(
            NeMoGymResponseFunctionToolCall(
                arguments=json.dumps(arguments),
                call_id=call_id,
                name=name,
                type="function_call",
                id=call_id,
                status=status,
            )
        )
        output_items.append(
            NeMoGymFunctionCallOutput(type="function_call_output", call_id=call_id, output=output, status="completed")
        )

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        etype = event.get("type")

        if etype == "turn.completed":
            usage = event.get("usage") or {}
            metadata["input_tokens"] += int(usage.get("input_tokens") or 0)
            metadata["output_tokens"] += int(usage.get("output_tokens") or 0)
            for source, target in (
                ("cached_input_tokens", "cached_input_tokens"),
                ("reasoning_output_tokens", "reasoning_tokens"),
            ):
                value = usage.get(source)
                # Zero is ambiguous in Codex JSONL, not a known backend measurement.
                if type(value) is not int or value <= 0 or (usage_seen and metadata[target] is None):
                    metadata[target] = None
                else:
                    metadata[target] = (metadata[target] or 0) + value
            usage_seen = True
            continue

        if etype == "turn.failed":
            message = (event.get("error") or {}).get("message") or "turn failed"
            errors.append(message)
            continue

        item = event.get("item")
        if include_partial and isinstance(item, dict) and item.get("id"):
            if etype in ("item.started", "item.updated"):
                unfinished[item["id"]] = unfinished.get(item["id"], {}) | item
            elif etype == "item.completed":
                unfinished.pop(item["id"], None)
        if etype != "item.completed":
            continue

        item = event.get("item")
        if not isinstance(item, dict):
            continue
        itype = item.get("type")

        if itype == "agent_message":
            text = item.get("text") or ""
            if buffered_think:
                text = f"<think>\n{buffered_think}\n</think>\n\n{text}"
                buffered_think = None
            output_items.append(
                NeMoGymResponseOutputMessage(
                    id=str(item.get("id") or f"msg-{len(output_items)}"),
                    content=[NeMoGymResponseOutputText(type="output_text", text=text, annotations=[])],
                    role="assistant",
                    status="completed",
                    type="message",
                )
            )
        elif itype == "reasoning":
            think = item.get("text") or ""
            if think and structured_reasoning:
                output_items.append(
                    NeMoGymResponseReasoningItem(
                        id=str(item.get("id") or f"reasoning-{len(output_items)}"),
                        summary=[{"type": "summary_text", "text": think}],
                    )
                )
            elif think:
                buffered_think = (buffered_think + "\n" + think) if buffered_think else think
        elif itype == "command_execution":
            output = item.get("aggregated_output") or ""
            exit_code = item.get("exit_code")
            if exit_code not in (None, 0):
                output = f"{output}\n[exit code: {exit_code}]"
            _add_tool_pair(item, "exec_command", {"cmd": item.get("command") or ""}, output)
        elif itype == "mcp_tool_call":
            _add_tool_pair(item, str(item.get("tool") or ""), item.get("arguments") or {}, _mcp_result_text(item))
        elif itype == "file_change":
            _add_tool_pair(item, "apply_patch", {"changes": item.get("changes")}, item.get("status") or "completed")
        elif itype == "web_search":
            _add_tool_pair(item, "web_search", {"query": item.get("query") or ""}, "")
        elif itype == "todo_list":
            _add_tool_pair(item, "update_plan", {"items": item.get("items") or []}, "")
        elif itype == "error":
            errors.append(item.get("message") or "unknown error")

    # Native cancellation can leave useful command output in an item.updated event.
    # Only synthesize items that never completed, retaining their latest snapshot by ID.
    for item in unfinished.values():
        partial, _ = parse_exec_jsonl(
            json.dumps({"type": "item.completed", "item": item}), structured_reasoning=structured_reasoning
        )
        output_items.extend(
            entry.model_copy(update={"status": "incomplete"}) if hasattr(entry, "status") else entry
            for entry in partial
        )

    # Some backends route the final answer through the reasoning channel (e.g. a vLLM reasoning
    # parser labeling the closing message as reasoning). If the run ends on buffered reasoning with
    # no assistant message after it, surface it as a think-tagged message rather than dropping it.
    if buffered_think:
        output_items.append(
            NeMoGymResponseOutputMessage(
                id=f"msg-{len(output_items)}",
                content=[
                    NeMoGymResponseOutputText(
                        type="output_text", text=f"<think>\n{buffered_think}\n</think>", annotations=[]
                    )
                ],
                role="assistant",
                status="completed",
                type="message",
            )
        )

    if errors:
        metadata["errors"] = errors
    return output_items, metadata


def _executed_command(item: dict[str, Any]) -> str | None:
    """The command a CLI ``command_execution`` item ran. Codex runs a command as ``<shell> -lc <command>`` (``-c``
    without a login shell) and shows that argv joined with shell quoting; any other form gives None."""
    try:
        argv = shlex.split(item["command"])
    except (KeyError, TypeError, AttributeError, ValueError):
        return None
    return argv[2] if len(argv) == 3 and argv[1] in ("-lc", "-c") else None


def _mcp_callable_name(name: str) -> str:
    """An MCP server or tool name as Codex shows it to the model: each character other than an ASCII letter, digit
    or ``_`` becomes ``_``."""
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _cli_result_key(item: dict[str, Any]) -> tuple[str, ...] | None:
    """What a finished CLI tool item is joined to a model call by: a shell command's text, or an MCP call's
    namespace, tool name and arguments in the form the model called them. None for any other item.

    Codex calls an MCP tool ``<tool>`` in the namespace ``mcp__<server>``, both with :func:`_mcp_callable_name`
    applied (Codex 0.144.4, 0.154.0 and 0.155.1). It names a tool otherwise only to tell two names apart, to fit a
    length limit, or when configured to leave out the prefix; a call under such a name has no key equal to one of
    these, so it is not joined.
    """
    if item.get("type") == "command_execution":
        command = _executed_command(item)
        return None if command is None else ("exec_command", command)
    server, tool = item.get("server"), item.get("tool")
    if item.get("type") != "mcp_tool_call" or not isinstance(server, str) or not isinstance(tool, str):
        return None
    namespace = _mcp_callable_name(server)
    if not namespace.startswith("mcp__"):
        namespace = f"mcp__{namespace}"
    return ("mcp", namespace, _mcp_callable_name(tool), json.dumps(item.get("arguments"), sort_keys=True))


def _call_key(item: Any) -> tuple[str, ...] | None:
    """The :func:`_cli_result_key` of a call the model made: an ``exec_command`` call's ``cmd``, or an MCP call's
    namespace, name and arguments. None for any other item."""
    if getattr(item, "type", None) != "function_call":
        return None
    try:
        arguments = json.loads(item.arguments)
        canonical_arguments = json.dumps(arguments, sort_keys=True)
    except (ValueError, RecursionError):
        return None
    if item.name == "exec_command" and not item.namespace:
        command = arguments.get("cmd") if isinstance(arguments, dict) else None
        return ("exec_command", command) if isinstance(command, str) else None
    if item.namespace and item.namespace.startswith("mcp__"):
        return ("mcp", item.namespace, item.name, canonical_arguments)
    return None


def _with_cli_results(output: list[Any], events: list[tuple[float, dict[str, Any]]]) -> tuple[list[Any], list[Any]]:
    """Add the CLI's result for each shell command or MCP call the session record has a call for but no result,
    where the CLI events show that call finished, or show output of a command still running. Returns the output and
    the results added.

    Codex starts each call while the model's response streams, and runs the calls of a batch at once where the tool
    allows it (a shell command; an MCP tool marked read-only or on a server configured for parallel calls), but it
    writes their results to the record only after the response ends, in call order. The CLI reports each tool when
    it ends. So a run stopped before a result was written can have it in the CLI events and not in the record.
    A CLI item and a call are joined only when their :func:`_cli_result_key` is the same and no other call or CLI
    item, finished or not, has it; display IDs are never matched to calls by position. The result is the CLI's (a
    command's output, and its exit code when not 0; an MCP tool's text or error), not the text Codex would have
    given the model.

    A command the CLI shows still running gets the output of its latest ``item.updated`` snapshot, as a result with
    the status ``incomplete``; one that showed no output gets none. Codex 0.144.4, 0.154.0 and 0.155.1 send no such
    snapshot (their only ``item.updated`` is the plan's), so with them a running command stays without a result.
    They send none for an MCP call either, whose result arrives whole, so only a finished MCP call is joined.

    Other calls stay without a result: the CLI shows an ``apply_patch`` only as the paths it changed, which does not
    identify the call, and an ``update_plan`` without a result.
    """
    answered = {item.call_id for item in output if item.type in ("function_call_output", "custom_tool_call_output")}
    unanswered = [
        item for item in output if item.type in ("function_call", "custom_tool_call") and item.call_id not in answered
    ]
    if not unanswered:
        return output, []
    # Each CLI item by display ID: the item it completed with, or else the latest snapshot of it.
    latest: dict[str | int, tuple[dict[str, Any], bool]] = {}
    for index, (_, event) in enumerate(events):
        kind, item = event.get("type"), event.get("item")
        if kind not in ("item.started", "item.updated", "item.completed") or not isinstance(item, dict):
            continue
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id:
            if kind == "item.completed":
                latest[index] = (item, True)  # A finished item without an ID stands alone.
            continue
        snapshot, finished = latest.get(item_id, ({}, False))
        if not finished:
            latest[item_id] = (item, True) if kind == "item.completed" else (snapshot | item, False)
    cli_items: dict[tuple[str, ...], list[tuple[dict[str, Any], bool]]] = {}
    for item, finished in latest.values():
        key = _cli_result_key(item)
        if key is not None:
            cli_items.setdefault(key, []).append((item, finished))
    calls_per_key = Counter(_call_key(item) for item in output)
    results = []
    for call in unanswered:
        key = _call_key(call)
        if key is None or calls_per_key[key] != 1 or len(cli_items.get(key, ())) != 1:
            continue
        [(item, finished)] = cli_items[key]
        # Only a command shows output before it ends; an MCP call's snapshot has none.
        output_so_far = item.get("aggregated_output")
        if not finished and not (isinstance(output_so_far, str) and output_so_far):
            continue
        cli_output, _ = parse_exec_jsonl(json.dumps({"type": "item.completed", "item": item}))
        update = {"call_id": call.call_id} | ({} if finished else {"status": "incomplete"})
        results.append(cli_output[-1].model_copy(update=update))
    return [*output, *results], results


# The kinds of work compared between the CLI events and the session record (a command and an MCP call under the
# first part of their :func:`_cli_result_key`), and what a gap calls each.
_COUNTED_WORK = {"exec_command": "finished command", "mcp": "finished MCP call", "message": "agent message"}
# Codex's own tools whose calls the CLI shows as neither a command nor an MCP call (Codex 0.144.4, 0.154.0 and
# 0.155.1): a poll is merged into its command's item, a plan is a to-do list, a patch a file change, a web search an
# item of its own, and an image view is not shown.
_TOOLS_SHOWN_AS_NO_COMMAND = frozenset({"write_stdin", "update_plan", "apply_patch", "view_image", "web_search_call"})


def _finished_work_missing_from_record(output: list[Any], events: list[tuple[float, dict[str, Any]]]) -> list[str]:
    """What the CLI events show finished that the session record lacks, as counts such as ``1 finished command``;
    nothing when the record holds as much as the CLI shows.

    Codex hands each record line to a writer task, so a run that is killed can end with lines unwritten for work the
    CLI has already reported. Output built from such a record ends before the run did.

    The CLI and the record do not match item for item: the CLI merges a command's polls into its item, shows a plan
    or a patch in its own form, and keeps no call ID. Three kinds do match. For the run's own thread, Codex 0.144.4,
    0.154.0 and 0.155.1 report at most one ``agent_message`` for each assistant message, one shell-wrapped
    ``command_execution`` for each ``exec_command`` call, with the call's ``cmd`` as its command, and one
    ``mcp_tool_call`` for each MCP call.

    - A finished command is missing when the record has no ``exec_command`` call of its text left for it: each call
      stands for one finished command of the same text. An ``exec_command`` call that the CLI shows as no command
      (a patch sent through it) therefore hides no command, whatever else the record holds. The CLI prints a
      command as its argv joined with shell quoting, which :func:`_executed_command` reverses exactly, so a
      finished command of a complete record always has the text of its call.
    - Messages and MCP calls are counted: the record lacks one when the CLI shows more of the kind than it holds.
      An MCP call is not matched by :func:`_cli_result_key`, since a call under a name Codex changed has no equal
      key. So a missing MCP call goes unnoticed when the record also holds an MCP call the CLI shows as unfinished.

    A command or MCP call that had not ended is not counted; :func:`_with_cli_results` gives its call the output so
    far. Commands and MCP calls are not compared when the record has a call of a tool that is neither of those nor
    one of ``_TOOLS_SHOWN_AS_NO_COMMAND``, such as another shell tool or a tool that runs tools: the CLI can show
    that call's work as commands or MCP calls. A record that holds more than the CLI shows (the CLI's events were
    cut) lacks nothing.
    """
    finished: dict[str | int, dict[str, Any]] = {}
    for index, (_, event) in enumerate(events):
        item = event.get("item")
        if event.get("type") == "item.completed" and isinstance(item, dict):
            item_id = item.get("id")
            # Each display ID once; a finished item without an ID stands alone.
            finished.setdefault(item_id if isinstance(item_id, str) and item_id else index, item)
    shown: Counter[str] = Counter()
    shown_commands: Counter[tuple[str, ...]] = Counter()
    for item in finished.values():
        key = _cli_result_key(item)
        if key is None:
            shown["message"] += item.get("type") == "agent_message"
        elif key[0] == "exec_command":
            shown_commands[key] += 1
        else:
            shown[key[0]] += 1
    held: Counter[str] = Counter()
    held_commands: Counter[tuple[str, ...]] = Counter()
    for item in output:
        if item.type == "message":
            held["message"] += 1
        elif item.type in ("function_call", "custom_tool_call"):
            key = _call_key(item)
            if key is None:
                if item.name not in _TOOLS_SHOWN_AS_NO_COMMAND or getattr(item, "namespace", None):
                    # The CLI can show this call's work as commands or MCP calls, so neither kind can be compared.
                    shown_commands.clear()
                    del shown["mcp"]
            elif key[0] == "exec_command":
                held_commands[key] += 1
            else:
                held[key[0]] += 1
    missing = shown - held
    missing["exec_command"] = (shown_commands - held_commands).total()
    return [
        f"{missing[kind]} {name}{'s' if missing[kind] > 1 else ''}"
        for kind, name in _COUNTED_WORK.items()
        if missing[kind]
    ]


def _is_error_event(event: dict[str, Any]) -> bool:
    """An explicit Codex error event (not a tool's)."""
    event_type = str(event.get("type") or "").lower()
    if "tool" in event_type:
        return False
    return event_type in ("error", "api_error", "provider_error", "model_error", "turn.failed") or (
        event_type.endswith((".error", "_error", ".failed"))
    )


def _is_model_output(event: dict[str, Any]) -> bool:
    """An event showing that a model call succeeded: a completed turn, or an item other than an error."""
    if event.get("type") == "turn.completed":
        return True
    item = event.get("item")
    return (
        event.get("type") in ("item.started", "item.updated", "item.completed")
        and isinstance(item, dict)
        and item.get("type") != "error"
    )


def _model_endpoint_error(events: list[tuple[float, dict[str, Any]]]) -> Optional[str]:
    """Return the model-endpoint failure that ended a Codex run, if any.

    Only the terminal failure counts, after the run's last model output: ``turn.failed`` and the
    last error event before it or, when the run ended without ``turn.failed`` (killed while Codex
    still retried or waited for the network), the run's last event if it is an error event. A
    retry followed by model output was recovered, so a later unrelated failure stays gradable.
    """
    tail = [event for _, event in events]
    last_output = max((index for index, event in enumerate(tail) if _is_model_output(event)), default=-1)
    tail = tail[last_output + 1 :]
    failed_at = max((index for index, event in enumerate(tail) if event.get("type") == "turn.failed"), default=None)
    if failed_at is None:
        terminal = tail[-1:]
    else:
        before = [event for event in tail[:failed_at] if _is_error_event(event)]
        terminal = [*before[-1:], tail[failed_at]]
    for event in terminal:
        if _is_error_event(event):
            text = json.dumps(event).lower()
            for marker in _MODEL_ENDPOINT_ERRORS:
                if marker in text:
                    return marker
    return None


def _kill_process_group(proc: Any) -> None:
    """Kill the codex subprocess and every child in its process group.

    Killing only the direct child leaves the npm shim's vendored-binary child alive, holding the
    stdout pipe open — the post-kill ``communicate()`` would then block until the orphan exits.
    """
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        proc.kill()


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


# The tool-host probe's output kept in a seed failure's message.
_TOOL_HOST_DETAIL_CHARS = 4000


class CodexAgentConfig(BaseResponsesAPIAgentConfig):
    gzip_requests_enabled: bool = False
    resources_server: Optional[ResourcesServerRef] = None
    # When model_server is set, the Codex model provider's base_url is resolved from the Gym model
    # server's URL (every Gym model server speaks the streaming Responses dialect on /v1/responses).
    # When None, openai_base_url is used directly (default: the real OpenAI API).
    model_server: Optional[ModelServerRef] = None
    concurrency: int = 32
    # None -> omit `model` from the generated config and use the Codex CLI's own default. Gym model
    # servers substitute their configured model anyway; set explicitly for direct endpoints.
    model: Optional[str] = None
    model_context_window: Optional[int] = Field(default=None, gt=0, strict=True)
    model_auto_compact_token_limit: Optional[int] = Field(default=None, gt=0, strict=True)
    tool_output_token_limit: int | None = Field(default=None, gt=0, strict=True)
    openai_api_key: str = ""  # pragma: allowlist secret
    openai_base_url: Optional[str] = None
    sandbox_mode: Literal["read-only", "workspace-write", "danger-full-access"] = "danger-full-access"
    timeout: int = Field(default=600, gt=0)
    system_prompt: Optional[str] = None
    reasoning_effort: Optional[str] = None
    # Sandbox sessions reject reasoning_effort because most Gym model servers cannot guarantee
    # it reaches the backend. Set true only when the operator has checked that the configured
    # model server forwards Codex's `reasoning` field unchanged to a backend that honors it, and
    # confirm it in captured model calls.
    model_server_forwards_reasoning_effort: bool = False
    # Sandbox sessions start Codex with only PATH, LANG, LC_ALL, HOME and the XDG directories
    # from the sandbox. Set true to give Codex (and so its shell tools) the sandbox's full
    # environment, as a harness launched directly in the task container sees it, keeping only
    # CODEX_HOME and the Gym provider key (MODEL_API_KEY_ENV) private. Use only when the
    # sandbox environment is the task's own (remote providers), not a local provider that inherits
    # the agent host's environment.
    inherit_sandbox_environment: bool = False
    # Sandbox sessions: return a failed run (nonzero or signalled exit, failed turn, missing
    # turn.completed) as a `failed` response so Resources still grades it, as Harbor grades after
    # any agent exit, when the supervisor confirmed cleanup, no explicit error event names a
    # model-endpoint failure, and the sandbox still runs and answers a command. Anything else (a
    # lost or unresponsive sandbox, an unconfirmed cleanup, an endpoint outage) stays an execution
    # error that bypasses verification, so the episode is retried.
    verify_after_agent_error: bool = False
    # Sandbox sessions: raise the oom_score_adj of Codex and everything it starts to 1000 (0 when
    # the sandbox starts it below zero), so a memory-cgroup OOM kill picks agent work rather than
    # the sandbox's exec daemon or the supervisor. Docker's equivalent daemon runs outside the
    # container's memory cgroup, so there the agent's processes are the only candidates.
    raise_oom_score_adj: bool = False
    # Required: every config pins an explicit npm version so auto-install is reproducible and cannot
    # silently drift as new Codex releases land. Version bumps are then explicit, tested changes.
    codex_version: str
    # Working root handed to `codex exec --cd`. None -> a fresh temp dir per request, removed
    # afterwards, so rollouts cannot see each other's files.
    cwd: Optional[str] = None
    # Provider stream idle timeout. Gym model servers emit the synthesized SSE only once the full
    # response is computed, so the idle budget must cover an entire generation; None -> timeout * 1000.
    stream_idle_timeout_ms: Optional[int] = None
    # The provider's request_max_retries (resends of a request that fails before its stream starts)
    # and stream_max_retries (reconnects after a stream drops). None leaves Codex's own defaults.
    # Unlike extra_config, these also apply to sandbox sessions.
    request_max_retries: Optional[int] = Field(default=None, ge=0, strict=True)
    stream_max_retries: Optional[int] = Field(default=None, ge=0, strict=True)
    # Extra config.toml content deep-merged over the generated base config (mcp_servers, features,
    # tools, model_verbosity, ...). Per-rollout Gym MCP entries take precedence on name collisions.
    extra_config: dict[str, Any] = Field(default_factory=dict)
    # The base config's [features] table. The defaults turn off tool shapes a Gym model server's
    # typed Responses path cannot express (see _build_config). A null entry is left out, so the CLI
    # applies its own default; that is how a launch with no Gym config (such as Harbor's) runs. Unlike
    # extra_config, this also applies to sandbox sessions.
    features: dict[str, Optional[bool]] = Field(default_factory=lambda: {"multi_agent": False, "code_mode": False})
    # The base config's `model_catalog_json`: a model catalog file that replaces Codex's bundled one, so
    # a `model` the bundled catalog does not list gets that file's metadata. The file must exist where
    # Codex runs (in a sandbox session, inside the sandbox); the adapter does not write it. Absolute,
    # because Codex resolves a relative path against the per-run CODEX_HOME. None leaves the key out.
    # Unlike extra_config, this also applies to sandbox sessions.
    model_catalog_json: str | None = Field(default=None, pattern=r"^/")
    # The `enabled` key of the base config's [agents] table; false removes Codex's subagent tools.
    # None leaves the table out, so the CLI applies its own default. Refused for a codex_version up to
    # the newest one known to reject the key (see validate_agents_enabled_version). Unlike extra_config,
    # this also applies to sandbox sessions.
    agents_enabled: bool | None = None
    # Sandbox sessions, which run without --ephemeral: copy Codex's session rollouts (CODEX_HOME/sessions, with
    # per-call token counts and timestamps) into <sandbox_logs_dir>/sessions after Codex stops, before the session
    # directory is removed. Point it at a directory the resources server collects, such as /logs/agent for
    # Harbor-format tasks. The sandbox image must provide timeout(1), which ends the copy at its limit.
    sandbox_logs_dir: SandboxLogsDir | None = None
    # Per-call timeout Codex applies to Gym MCP tools (`tool_timeout_sec`); None leaves the CLI default.
    mcp_tool_timeout_seconds: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    sandbox_provider: str | None = None
    sandbox_config: dict[str, Any] = Field(default_factory=dict)
    network_access: SandboxNetworkAccess = Field(
        default="inherit",
        description=(
            "Egress of a sandbox Codex creates: `model_only` allows only the model server's host, `model_and_tools` "
            "also each MCP grant's host. A borrowed task sandbox keeps its owner's network, so a session that "
            "borrows one rejects any other value than `inherit`."
        ),
    )
    sandbox_runtime_dir: Optional[str] = Field(
        default=None,
        pattern=r"^/",
        description=(
            "Directory inside the sandbox that already holds `node/` and `codex/` as `install_codex_runtime.sh` lays "
            "them out, for sandboxes that cannot download the runtime. Setup checks that it runs `codex_version` "
            "instead of installing one, in a borrowed sandbox as well as one Codex creates."
        ),
    )
    sandbox_install_timeout_seconds: float = Field(default=600, gt=0, allow_inf_nan=False)
    # Agent-host directory where a failed sandboxed activation keeps the session's supervisor and
    # Codex logs (output.log, stderr.log, events.jsonl, ...) before the sandbox is released. None: off.
    failure_artifacts_dir: Optional[str] = None
    # Task-sandbox sessions only (ignored on the local /run path): run Codex's tool commands in a nested pid
    # namespace (bwrap) so they
    # cannot see or signal the supervisor, the runner or the Codex CLI (see tool_host.py). The
    # session fails at seed if the namespace cannot be created.
    tool_pid_namespace: bool = False
    # Agent-host path of the bwrap binary uploaded for that namespace. None: the bwrap sandbox
    # provider's own bwrap_path.
    tool_pid_namespace_bwrap_path: Optional[str] = None

    @model_validator(mode="after")
    def validate_context_budget(self) -> "CodexAgentConfig":
        """Check the explicit config pair against the pinned CLI's 90% compaction threshold."""
        if (
            self.model_context_window is not None
            and self.model_auto_compact_token_limit is not None
            and self.model_auto_compact_token_limit > self.model_context_window * 9 // 10
        ):
            raise ValueError("model_auto_compact_token_limit must not exceed 90% of model_context_window")
        return self

    @model_validator(mode="after")
    def validate_mcp_tool_timeout(self) -> "CodexAgentConfig":
        """A tool call cannot outlast the Codex run that makes it."""
        if self.mcp_tool_timeout_seconds is not None and self.mcp_tool_timeout_seconds > self.timeout:
            raise ValueError("mcp_tool_timeout_seconds must not exceed timeout, which bounds the whole Codex run")
        return self

    @model_validator(mode="after")
    def validate_agents_enabled_version(self) -> "CodexAgentConfig":
        """Refuse agents_enabled for a codex_version up to the newest one known to reject the [agents] `enabled` key.

        An older version is assumed not to know the key. Only an exact codex_version is compared. Any other
        value, such as `latest`, is accepted here.
        """
        if self.agents_enabled is None or not _EXACT_CODEX_VERSION.fullmatch(self.codex_version):
            return self
        if _version_numbers(self.codex_version) <= _version_numbers(_AGENTS_ENABLED_REJECTED_UP_TO):
            raise ValueError(
                f"Codex {self.codex_version} does not support `agents_enabled`. Use a compatible version "
                f"(verified with {_AGENTS_ENABLED_VERIFIED_WITH}) or omit the setting."
            )
        return self


class CodexAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class CodexAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    turns_used: int = 0
    finished_naturally: bool = False
    agent_timed_out: bool = False
    ng_agent_observations: Optional[AgentObservationBundle] = None


class CodexAgent(SimpleResponsesAPIAgent):
    def classify_outcome(self, native_result: Mapping[str, Any]) -> AgentOutcome:
        """Read Codex 0.144.4's turn.failed error; tested on that pinned version.

        A model request above the context window is ``model_context_limit``. Codex 0.144.4 and 0.172.0 state it with
        their own message (``_CONTEXT_LIMIT_ERROR``). For a refusal with the HTTP status 400, Codex 0.144.4 reports
        the refusal's body instead, whose error code names it. This check runs before the forwarder's record is read.

        For every other error, prefer the sandbox forwarder's retained status and body-read failures.
        Without them, errors remain unknown; a provider's arbitrary error.code is not an HTTP status.
        """
        if native_result.get("type") != "turn.failed":
            return AgentOutcome(failure_kind="unknown")
        message = str((native_result.get("error") or {}).get("message") or "")
        if message == _CONTEXT_LIMIT_ERROR or _error_body_code(message) == CONTEXT_LENGTH_EXCEEDED_ERROR_CODE:
            return AgentOutcome(failure_kind=MODEL_CONTEXT_LIMIT)
        if "upstream_attempt" in native_result:
            attempt = native_result["upstream_attempt"]
            if "transport_error" in attempt:
                return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
            status = attempt["status"]
            if status is None:
                return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
            if type(status) is int and 400 <= status <= 599:
                return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=status)
        match = re.search(r"\bunexpected status ([45]\d{2})\b", message)
        if match:
            return AgentOutcome(failure_kind=MODEL_REQUEST_ERROR, status_code=int(match[1]))
        if message.startswith("stream disconnected before completion: error sending request for url"):
            return AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR)
        return AgentOutcome(failure_kind="unknown")

    config: CodexAgentConfig
    # Sandbox sessions run the CLI inside the task sandbox, which calls the model server from there.
    calls_model_from_sandbox: ClassVar[bool] = True
    supports_row_reasoning_effort: ClassVar[bool] = True
    sem: Semaphore = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    _local_setup_task: asyncio.Task[None] | None = PrivateAttr(default=None)

    def _session_marker(self, request: Request) -> Optional[str]:
        marker = self._agent_session_id_from_request(request)
        # Cookies from the previous adapter must never fall back to host execution.
        if marker is None and _SANDBOX_SESSION_KEY in getattr(request, "scope", {}).get("session", {}):
            raise AgentSessionConflictError("Codex session cookie names a session that is no longer available")
        return marker

    def _require_agent_session(self, agent_session_id: str) -> CodexSandboxSession:
        state = super()._require_agent_session(agent_session_id)
        if not isinstance(state, CodexSandboxSession):
            raise AgentSessionConflictError("Invalid Codex session state")
        return state

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        if not isinstance(state, CodexSandboxSession):
            raise AgentSessionConflictError("Invalid Codex session state")
        await state.close(self.config.session_close_timeout_seconds)
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=state.observations
            or AgentObservationBundle(source="codex", gaps=[ObservationGap(code="agent_activation_interrupted")]),
        )

    def _rollout_sandbox_session(self, state: AgentSessionState) -> SandboxSession | None:
        return state.session if isinstance(state, CodexSandboxSession) else None

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> CodexSandboxSession:
        # Match Hermes: session initialization owns the sandbox runtime setup,
        # with the same AgentSeedSessionRequest/SandboxAccess wire contracts.
        owns_sandbox = body.sandbox_access is None
        if owns_sandbox:
            if not self.config.sandbox_provider:
                raise HTTPException(422, "Codex requires sandbox_access or a configured sandbox_provider")
            spec = SandboxSpec(**{"workdir": "/app", **self.config.sandbox_config})
            workdir = spec.workdir
            provider_ref = self.config.sandbox_provider
        else:
            if not isinstance(body.sandbox_access.connection, DirectSandboxConnection):
                raise HTTPException(422, "Codex requires direct SandboxAccess")
            if self.config.network_access != "inherit":
                raise AgentSeedRejectedError(
                    "Codex network_access applies only to a sandbox it creates, not a borrowed one"
                )
            # CODEX_* variables configure Codex itself, and so do some OPENAI_* ones: with OPENAI_FEDERATION_RULE_ID,
            # Codex 0.154.0 and later sign in with workload identity and exit before any model call.
            check_sandbox_access_env(body.sandbox_access, harness="Codex", reserved_prefixes=("CODEX_", "OPENAI_"))
            workdir = body.sandbox_access.workdir
            provider_ref = body.sandbox_access.connection.provider_config_ref
        if not isinstance(workdir, str) or not workdir.startswith("/") or ".." in PurePosixPath(workdir).parts:
            raise HTTPException(422, "Codex sandbox workdir must be absolute")
        normalized_workdir = PurePosixPath(workdir)
        # The runtime and session files live under /tmp. A task image without WORKDIR lends "/", which holds every
        # path; Codex runs there as Harbor starts it. Any other workdir must be disjoint from them.
        if normalized_workdir == PurePosixPath("/tmp") or str(normalized_workdir).startswith("/tmp/nemo-gym-codex"):
            raise HTTPException(422, "Codex runtime/session files must be outside SandboxAccess.workdir")
        tool_accesses = self.effective_tool_accesses(body)
        unsupported = [
            access.name for access in tool_accesses if access.required and not isinstance(access, MCPToolAccess)
        ]
        if unsupported:
            raise HTTPException(
                422,
                "Codex in the task sandbox supports only MCP tool grants; required grants it cannot use: "
                + ", ".join(sorted(unsupported)),
            )
        # Codex cannot start an MCP server whose name has other characters; _granted_mcp_servers skips optional ones.
        invalid = [
            access.name
            for access in tool_accesses
            if isinstance(access, MCPToolAccess) and access.required and not _codex_mcp_server_name(access.name)
        ]
        if invalid:
            raise HTTPException(
                422,
                "Codex MCP server names may contain only letters, digits, '-' and '_': " + ", ".join(sorted(invalid)),
            )
        if self.config.model_server is None:
            raise HTTPException(422, "Codex in the task sandbox requires a sandbox-reachable Gym model_server")
        if not self.config.codex_version or not _EXACT_CODEX_VERSION.fullmatch(self.config.codex_version):
            raise HTTPException(422, "Codex in the task sandbox requires an exact codex_version, for example 0.144.4")
        if self.config.codex_version != TESTED_CODEX_VERSION:
            LOG.warning(
                "Codex %s is untested: error classification and transcript parsing are validated on %s",
                self.config.codex_version,
                TESTED_CODEX_VERSION,
            )
        if self.config.cwd is not None or self.config.extra_config or self.config.openai_base_url is not None:
            raise HTTPException(
                422,
                "Codex in the task sandbox uses its sandbox workdir and Gym routing; cwd, extra_config, and openai_base_url overrides are unsupported",
            )
        if self.config.reasoning_effort is not None and not self.config.model_server_forwards_reasoning_effort:
            raise HTTPException(
                422,
                "Codex in the task sandbox cannot guarantee reasoning_effort for custom Gym models; set "
                "model_server_forwards_reasoning_effort after checking that the model server forwards it",
            )
        if self.config.sandbox_mode != "danger-full-access":
            raise HTTPException(422, "Codex in the task sandbox requires danger-full-access inside the task sandbox")

        provider_config = resolve_provider_config(provider_ref, get_global_config_dict())
        tool_bwrap = self._tool_namespace_bwrap(provider_config) if self.config.tool_pid_namespace else None
        provider = create_provider(provider_config)
        if owns_sandbox:
            try:
                spec = restrict_sandbox_network(
                    spec,
                    network_access=self.config.network_access,
                    provider=provider,
                    model_base_url=self.resolve_model_base_url(self.config.model_server.name, trace_context=False),
                    tool_urls=[
                        # Only the grants Codex writes into config.toml; it leaves out optional ones it cannot name.
                        str(access.connection.url)
                        for access in tool_accesses
                        if isinstance(access, MCPToolAccess) and _codex_mcp_server_name(access.name)
                    ],
                    # model_only blocks these hosts, so a required grant is refused before the sandbox exists.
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
        directory = f"/tmp/nemo-gym-codex-sessions/{uuid4().hex}"
        runtime = self.config.sandbox_runtime_dir or f"/tmp/nemo-gym-codex-node-22.19.0-{self.config.codex_version}"
        state = CodexSandboxSession(
            request=body,
            session=SandboxSession(
                sandbox=sandbox, session_dir=directory, workdir=workdir, owns_sandbox=owns_sandbox, harness="Codex"
            ),
            runtime=runtime,
            logs_dir=self.config.sandbox_logs_dir,
        )
        try:
            if owns_sandbox:
                await sandbox.start(spec)
                # Providers need not create SandboxSpec.workdir. Never prepare a borrowed task here.
                workspace = await sandbox.exec(f"mkdir -p -- {shlex.quote(workdir)}", cwd="/", timeout_s=30)
                if workspace.return_code != 0 or workspace.error_type:
                    raise RuntimeError(
                        f"Cannot create Codex sandbox workdir {workdir}: {workspace.stderr or workspace.stdout}"
                    )
            prepare = _sandbox_prepare_command(workdir, directory, runtime)
            prepared = await sandbox.exec(prepare, timeout_s=self.config.sandbox_install_timeout_seconds)
            if prepared.return_code != 0 or prepared.error_type:
                raise RuntimeError(
                    f"Cannot prepare Codex session: {prepare}; exit={prepared.return_code}, "
                    f"error_type={prepared.error_type}; {prepared.stderr or prepared.stdout}"
                )
            if self.config.sandbox_runtime_dir:
                # Check the preinstalled runtime with its private Node, without requiring task-image Python.
                # CODEX_HOME keeps the check out of the task's HOME, where Codex would otherwise create ~/.codex.
                version_home = f"{directory}/codex-version-home"
                checked = await sandbox.exec(
                    f"mkdir -p {shlex.quote(version_home)} && CODEX_HOME={shlex.quote(version_home)} "
                    f"{shlex.quote(runtime + '/node/bin/node')} "
                    f"{shlex.quote(runtime + '/codex/node_modules/@openai/codex/bin/codex.js')} --version",
                    cwd=workdir,
                    timeout_s=self.config.sandbox_install_timeout_seconds,
                )
                # OpenSandbox may merge stderr warnings into stdout. Match the exact version
                # record without treating those diagnostics as part of the version string.
                reported = [
                    line.strip() for line in (checked.stdout or "").splitlines() if line.startswith("codex-cli ")
                ]
                if checked.error_type:
                    # A transport failure or timeout may pass on another attempt.
                    raise RuntimeError(
                        f"Codex could not check the runtime in {runtime} (error_type={checked.error_type}); "
                        f"stdout={checked.stdout}; stderr={checked.stderr}"
                    )
                if checked.return_code != 0 or reported != [f"codex-cli {self.config.codex_version}"]:
                    # A missing runtime or another version fails the same way every time.
                    raise AgentSeedRejectedError(
                        f"Codex runtime in {runtime} does not run codex_version {self.config.codex_version} "
                        f"(exit {checked.return_code}); stdout={checked.stdout}; stderr={checked.stderr}"
                    )
            else:
                # Install only the agent runtime in the existing task sandbox.
                # Resources has already prepared the task repository and its dependencies.
                installer = "install_codex_runtime.sh"
                await sandbox.upload(Path(__file__).with_name(installer), f"{directory}/{installer}")
                install_command = (
                    f"bash {shlex.quote(directory + '/' + installer)} {shlex.quote(runtime)} "
                    f"{shlex.quote(self.config.codex_version)}"
                )
                installed = await sandbox.exec(
                    install_command,
                    cwd=workdir,
                    timeout_s=self.config.sandbox_install_timeout_seconds,
                )
                if installed.return_code != 0 or installed.error_type:
                    raise RuntimeError(
                        f"Codex installer exited {installed.return_code}, command={install_command}, "
                        f"error_type={installed.error_type}; stdout={installed.stdout}; stderr={installed.stderr}"
                    )
            await sandbox.upload(HARNESS_RUNNER_SCRIPT, f"{directory}/{HARNESS_RUNNER_FILE}")
            await sandbox.upload(Path(__file__).with_name(LAUNCHER_FILE), f"{directory}/{LAUNCHER_FILE}")
            if tool_bwrap is not None:
                await self._prepare_tool_host(sandbox, directory=directory, runtime=runtime, bwrap=tool_bwrap)
        except BaseException as error:
            try:
                await state.close(self.config.session_close_timeout_seconds)
            except BaseException:
                raise AgentSessionSetupError(state, error=error) from error
            raise
        return state

    def _tool_namespace_bwrap(self, provider_config: Any) -> Path:
        """The agent-host bwrap binary to upload for the tool pid namespace."""
        path = self.config.tool_pid_namespace_bwrap_path
        if path is None and isinstance(provider_config, Mapping) and isinstance(provider_config.get("bwrap"), Mapping):
            path = provider_config["bwrap"].get("bwrap_path")
        if not isinstance(path, str) or not os.path.isabs(path):
            raise HTTPException(
                422, "tool_pid_namespace needs tool_pid_namespace_bwrap_path or a bwrap sandbox provider"
            )
        if not os.path.isfile(path) or not os.access(path, os.X_OK):
            raise HTTPException(422, f"tool_pid_namespace: bwrap {path!r} is not an executable file on the agent host")
        return Path(path)

    async def _preserve_failure_artifacts(self, state: CodexSandboxSession, detail: dict[str, Any]) -> None:
        """Keep a failed activation's logs, bounded by the close budget so a slow read never holds the failure."""
        try:
            async with asyncio.timeout(self.config.session_close_timeout_seconds):
                await state.preserve_failure_artifacts(self.config.failure_artifacts_dir, detail)
        except TimeoutError:
            LOG.warning("Codex failure artifacts not preserved within %s s", self.config.session_close_timeout_seconds)

    async def _prepare_tool_host(self, sandbox: AsyncSandbox, *, directory: str, runtime: str, bwrap: Path) -> None:
        """Upload bwrap and prove that it can create the tool namespace before the episode starts."""
        uploaded, _ = tool_host_paths(directory)
        await sandbox.upload(bwrap, uploaded)
        command = tool_host_setup_command(directory, runtime)
        result = await sandbox.exec(command, timeout_s=60)
        if result.return_code != 0 or result.error_type:
            detail = f"{result.stderr or ''}{result.stdout or ''}".strip()
            if len(detail) > _TOOL_HOST_DETAIL_CHARS:
                detail = "..." + detail[-_TOOL_HOST_DETAIL_CHARS:]
            message = (
                f"Cannot create the Codex tool pid namespace (tool_pid_namespace): exit={result.return_code}, "
                f"error_type={result.error_type}; {detail}.{setup_failure_hint(detail)}"
            )
            if "platform Codex binary not found" in detail:
                # The runtime lacks the binary: every fresh sandbox fails the same way, so do not retry.
                raise AgentSeedRejectedError(message)
            # Others (a per-node namespace limit, the 60 s exec timing out) may pass on another attempt.
            raise RuntimeError(message)

    def _sandbox_input(self, body: NeMoGymResponseCreateParamsNonStreaming) -> tuple[str, str, list[MediaFile]]:
        """Validate and normalize input before consuming the session's activation."""
        unsupported = (
            "max_output_tokens",
            "temperature",
            "top_p",
            "reasoning",
            "max_tool_calls",
            "previous_response_id",
            "prompt",
            "text",
            "context_management",
            "conversation",
            "moderation",
            "top_logprobs",
            "truncation",
            "include",
            "service_tier",
            "safety_identifier",
            "user",
            "store",
            "stream_options",
            "prompt_cache_key",
            "prompt_cache_retention",
        )
        values = body.model_dump(mode="json")
        for name in unsupported:
            if values.get(name) is not None:
                raise HTTPException(422, f"Codex in the task sandbox does not support request field {name}")
        if body.model is not None and body.model != self._effective_model():
            raise HTTPException(
                422, "Codex in the task sandbox selects its model by agent and model-server configuration"
            )
        unknown = set(body.model_extra or {})
        if unknown:
            raise HTTPException(
                422, f"Codex in the task sandbox does not support extra request fields: {sorted(unknown)}"
            )
        if body.tools or body.tool_choice != "auto" or not body.parallel_tool_calls or body.background:
            raise HTTPException(422, "Codex owns tool selection and execution policy")
        for name in ("chat_template_kwargs", "extra_body"):
            if name in (body.metadata or {}):
                raise HTTPException(422, f"Configure {name} on the Gym model server for Codex")
        items = (
            [NeMoGymEasyInputMessage(role="user", content=body.input)] if isinstance(body.input, str) else body.input
        )
        roles = [getattr(item, "role", None) for item in items]
        if roles not in (["user"], ["system", "user"], ["developer", "user"]):
            raise HTTPException(
                422, "Codex in the task sandbox accepts one user prompt with an optional system message"
            )
        media: list[MediaFile] = []
        texts: list[str] = []
        for item in items:
            try:
                _, decoded = split_text_and_media(item.content)
            except UnsupportedContentError as error:
                raise HTTPException(422, f"Codex: {error}") from error
            if decoded and item.role != "user":
                raise HTTPException(422, "Codex accepts images only in the user prompt")
            media.extend(decoded)
            # Keep the existing text concatenation; the CLI places all attached images before it.
            texts.append(
                item.content
                if isinstance(item.content, str)
                else "".join(
                    part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
                    for part in item.content
                )
            )
        prompt = texts[-1]
        input_system = texts[0] if len(items) == 2 else None
        system = "\n\n".join(part for part in (self.config.system_prompt, body.instructions, input_system) if part)
        return prompt, system, media

    def model_post_init(self, __context: Any) -> None:
        self.sem = Semaphore(self.config.concurrency)

    async def _ensure_local_runtime(self) -> None:
        if self._local_setup_task is None:
            self._local_setup_task = asyncio.create_task(asyncio.to_thread(ensure_codex, self.config.codex_version))
        setup = self._local_setup_task
        try:
            await asyncio.shield(setup)
        except asyncio.CancelledError:
            raise
        except Exception:
            if self._local_setup_task is setup:
                self._local_setup_task = None
            raise

    async def _sandbox_response(
        self,
        state: CodexSandboxSession,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        prompt: str,
        system: str,
        media: Sequence[MediaFile] = (),
    ) -> NeMoGymResponse:
        mcp_servers, skipped_grants = self._granted_mcp_servers(state.request)
        invocation_id = state.request.episode_id.capture_key
        base_url = self._resolve_call_base_url(invocation_id)
        config = self._build_config(base_url, developer_instructions=system, mcp_servers=mcp_servers or None)
        config["model_providers"]["gym"]["http_headers"] = {"x-session-id": invocation_id}
        config["model_providers"]["gym"]["env_key"] = MODEL_API_KEY_ENV
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)
        if self.config.tool_pid_namespace:
            config = _deep_merge(config, codex_config_overrides())
        # Codex's forced stdin prompt rejects empty text; an explicit empty argument accepts image-only input.
        command = self._build_command("" if media and not prompt.strip() else "-", state.session.workdir)
        image_args = [arg for file in media for arg in ("--image", media_path(file))]
        command[command.index("--") : command.index("--")] = image_args
        command.remove("--ephemeral")
        command[0:1] = [
            f"{state.runtime}/node/bin/node",
            f"{state.runtime}/codex/node_modules/@openai/codex/bin/codex.js",
        ]
        access = state.request.sandbox_access
        payload = {
            "directory": state.session.session_dir,
            "command": command,
            "model_base_url": base_url,
            "gzip_requests_enabled": self.config.gzip_requests_enabled,
            "invocation_id": invocation_id,
            "timeout": timeout,
            "prompt": prompt,
            "cwd": state.session.workdir,
            "env": {
                # SandboxAccess.env, which the seed has checked with check_sandbox_access_env.
                **(access.env if access else {}),
                "CODEX_HOME": f"{state.session.session_dir}/home/.codex",
                # Gym receives the calls; never copy the direct OpenAI credential into this path.
                MODEL_API_KEY_ENV: "gym",  # pragma: allowlist secret
            },
            "inherit_env": self.config.inherit_sandbox_environment,
            "raise_oom_score_adj": self.config.raise_oom_score_adj,
        }
        raw = ""
        failure = None
        try:
            async with self.sem:
                # The configuration can carry the MCP grant headers. Staging it inside the session's execute lets
                # close cancel the upload before it releases the sandbox.
                raw = await state.execute(
                    payload,
                    timeout=timeout,
                    close_timeout=self.config.session_close_timeout_seconds,
                    files={
                        "home/.codex/config.toml": toml_dumps(config),
                        **(
                            {"home/.codex/environments.toml": environments_toml(state.session.session_dir)}
                            if self.config.tool_pid_namespace
                            else {}
                        ),
                    },
                    media=media,
                    deadline=monotonic() + timeout,
                )
        except BaseException as exc:
            failure = exc
            if state.session.artifacts is not None:
                raw = state.session.artifacts
            else:
                LOG.warning("Codex event transcript unavailable after interrupted activation")
        events = []
        # The runner copies event lines verbatim; JSON may hold U+2028 and similar inside a string.
        for line in raw.split("\n"):
            if not line.strip():
                continue
            try:
                observed_at, event = json.loads(line)
                if isinstance(event, dict):
                    events.append((float(observed_at), event))
            except (ValueError, TypeError, RecursionError):
                LOG.warning("Skipping malformed Codex event record")
        cleanup = state.session.cleanup
        runtime = state.runtime_info
        terminal_events = [
            event.get("type") for _, event in events if event.get("type") in ("turn.completed", "turn.failed")
        ]
        parse_events = []
        deprecation_warnings = []
        startup_warnings = []
        compaction_warnings = []
        started = False
        successful_exit = (
            cleanup is not None
            and cleanup["return_code"] in (None, 0)
            and not cleanup["timed_out"]
            and not cleanup["error"]
            and failure is None
            and terminal_events[-1:] == ["turn.completed"]
            and any(event.get("type") == "turn.started" for _, event in events)
        )
        for _, event in events:
            started = started or event.get("type") == "turn.started"
            item = event.get("item") or {}
            message = item.get("message") or ""
            # Codex 0.144.4 serializes these known warnings as error items.
            # Its compaction warning can occur during a successful turn. Keep
            # exact advisories visible without masking other errors or failed exits.
            # Their final classification also permits a gradable output/wall-time limit.
            if event.get("type") == "item.completed" and item.get("type") == "error":
                if message == _COMPACTION_ADVISORY:
                    compaction_warnings.append(message)
                    continue
                if not started and message == _MULTI_AGENT_DEPRECATION:
                    deprecation_warnings.append(message)
                    continue
                if (
                    not started
                    and message.startswith("Model metadata for `")
                    and message.endswith(
                        "` not found. Defaulting to fallback metadata; this can degrade performance and cause issues."
                    )
                ):
                    startup_warnings.append(message)
                    continue
            parse_events.append(event)
        output, usage = parse_exec_jsonl(
            "\n".join(json.dumps(event) for event in parse_events),
            structured_reasoning=True,
            include_partial=True,
        )
        # The CLI's events show each tool as the command Codex executed (a shell-wrapped string, without the model's
        # other arguments, merged results, display IDs). The session record holds what the model called, so the
        # output comes from it, and from the events only when it cannot stand in: it is unusable, or a killed run
        # left it behind the events, so that output built from it would end before the run did.
        # The exported trajectory carries no mark of any of these gaps, so the server log says each next to its gap.
        output_gaps = []
        try:
            session_output = parse_codex_output(state.native_transcript)
            missing = _finished_work_missing_from_record(session_output.items, events)
            if missing:
                raise CodexOutputUnavailable(
                    f"the session record is behind the CLI events: it lacks {', '.join(missing)}"
                )
        except CodexOutputUnavailable as exc:
            if any(getattr(item, "type", None) == "function_call" for item in output):
                output_gaps.append(ObservationGap(code=_EXECUTED_FORM_GAP, detail=str(exc)))
                LOG.warning("Codex tool calls are kept in the executed form the CLI shows: %s", exc)
        else:
            output, cli_results = _with_cli_results(session_output.items, events)
            if cli_results:
                # A partial result holds a running command's output so far, not a result the model received.
                detail = "the session record has no result for " + ", ".join(
                    f"{result.call_id} (partial)" if result.status == "incomplete" else result.call_id
                    for result in cli_results
                )
                output_gaps.append(ObservationGap(code=_CLI_RESULT_GAP, detail=detail))
                LOG.warning("Codex tool results are kept as the CLI events show them: %s", detail)
            if session_output.unknown_records:
                detail = ", ".join(f"{kind} {count}" for kind, count in sorted(session_output.unknown_records.items()))
                output_gaps.append(ObservationGap(code=_UNKNOWN_RECORDS_GAP, detail=detail))
                LOG.warning("Codex session records of unknown kinds are left out of the output: %s", detail)
        error = cleanup["error"] if cleanup else "Codex runner result unavailable"
        errors = usage.get("errors") or []
        output_limited = (
            bool(errors)
            and all(message in _OUTPUT_LIMIT_ERRORS for message in errors)
            and cleanup is not None
            and not cleanup["error"]
            and failure is None
        )
        gradable_limit = (
            cleanup is not None
            and not cleanup["error"]
            and failure is None
            and (output_limited or (cleanup["timed_out"] and not errors))
        )
        terminal_error = None if output_limited else _terminal_model_error(events, cleanup, failure, errors)
        # What classify_outcome reads: Codex's turn.failed event and the forwarder's record of the last model request.
        terminal = next((event for _, event in reversed(events) if event.get("type") == "turn.failed"), {})
        if state.model_attempts:
            terminal = {**terminal, "upstream_attempt": state.model_attempts[-1]}
        outcome = self.classify_outcome(terminal) if terminal_error is not None else None
        # A model request above the context window ends the turn at a limit of the model, like the output cap.
        context_limited = outcome is not None and outcome.failure_kind == MODEL_CONTEXT_LIMIT
        model_limited = output_limited or context_limited
        reported_model_error = terminal_error is not None and not context_limited
        if not ((successful_exit and not errors) or gradable_limit or terminal_error is not None):
            errors = [*deprecation_warnings, *startup_warnings, *compaction_warnings, *errors]
            deprecation_warnings = []
            startup_warnings = []
            compaction_warnings = []
        if errors and not model_limited:
            error = error or "; ".join(errors)
        if cleanup and cleanup["return_code"] not in (None, 0) and not cleanup["timed_out"] and not model_limited:
            error = error or f"Codex exited with code {cleanup['return_code']}"
        completed = any(event.get("type") == "turn.completed" for _, event in events)
        if cleanup and not completed and not cleanup["timed_out"] and not model_limited:
            error = error or "Codex ended without turn.completed"
        # Nobody stopped the harness, yet a harness process died: often a tool command signalled it
        # (pkill -f python, kill -9 -1, ...), but also the OOM killer or a crash. Label it so summaries can
        # count it apart; blame the agent only on positive evidence: stop signals its tools sent the supervisor.
        harness_kill = None
        harness_kill_code = (
            "agent_killed_harness"
            if not self.config.tool_pid_namespace and (cleanup or {}).get("foreign_signals")
            else "harness_killed"
        )
        if failure is None and error:
            harness_kill = harness_kill_evidence(
                harness="Codex",
                cleanup=cleanup,
                cleanup_receipt_missing=state.session.cleanup_receipt_missing,
                launch_return_code=state.session.launch_return_code,
            )
            if harness_kill:
                error = f"{harness_kill_code}: {harness_kill}; {error}"
        foreign_signals = {
            name: count for name, count in (("supervisor", (cleanup or {}).get("foreign_signals", 0)),) if count
        }
        status = "failed" if error else "incomplete" if cleanup["timed_out"] or model_limited else "completed"
        # A reported provider failure keeps its classified outcome, so the Environment Server decides it. A run
        # that never started a turn did no work to grade, and its stderr explains the failure (see below).
        gradable = bool(
            error and failure is None and started and not reported_model_error and self.config.verify_after_agent_error
        )
        response_usage = NeMoGymResponseUsage(
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            total_tokens=usage["input_tokens"] + usage["output_tokens"],
            input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=usage["cached_input_tokens"]),
            output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=usage["reasoning_tokens"]),
        )
        if gradable_limit and not completed and (started or output or state.model_attempts):
            # Codex (0.144.4 and 0.154.0) records no usage for an output-limited (incomplete) response and writes a
            # call's token_count only after its tools finish. A run stopped at its output or wall-time budget can
            # therefore have calls missing from both the CLI total and the session-file total, so its usage is unknown.
            response_usage = None
        # A failed run that may be scored can have done model work after the CLI's last usage total.
        if (terminal_error is not None or gradable) and not completed:
            native_usage = parse_codex_usage(state.native_transcript)
            if native_usage is not None:
                response_usage = native_usage
            elif output or not state.model_attempts or any(a["status"] == 200 for a in state.model_attempts):
                # Prior work without a usage artifact is unknown, not a zero-token run.
                response_usage = None
        # Native transcript items below remain authoritative. Keep supplied images in the fallback evidence too.
        user_content = (
            [
                *({"type": "input_image", "image_url": file.to_data_uri(), "detail": "auto"} for file in media),
                {"type": "input_text", "text": prompt},
            ]
            if media
            else prompt
        )
        conversation = [NeMoGymEasyInputMessage(role="user", content=user_content)]
        if system:
            conversation.insert(0, NeMoGymEasyInputMessage(role="system", content=system))
        gaps = [
            ObservationGap(code="subagent_hierarchy_unavailable"),
            *output_gaps,
            *(ObservationGap(code="config_key_deprecated", detail=warning) for warning in deprecation_warnings),
            *(ObservationGap(code="model_metadata_fallback", detail=warning) for warning in startup_warnings),
            *(ObservationGap(code="compaction_accuracy_advisory", detail=warning) for warning in compaction_warnings),
            *(
                ObservationGap(
                    code="mcp_server_skipped", detail=f"{name}: its name is not letters, digits, '-' and '_'"
                )
                for name in skipped_grants
            ),
        ]
        for count, code in (
            (
                response_usage.input_tokens_details.cached_tokens if response_usage else None,
                "cached_token_usage_unavailable",
            ),
            (
                response_usage.output_tokens_details.reasoning_tokens if response_usage else None,
                "reasoning_token_usage_unavailable",
            ),
        ):
            if count is None:
                gaps.append(ObservationGap(code=code, detail="CLI detail counters are absent or defaulted to zero"))
        stream_errors = [event for _, event in events if event.get("type") == "error"]
        if not completed or stream_errors:
            gaps.append(
                ObservationGap(
                    code="partial_model_usage_unavailable",
                    detail=(
                        "CLI totals may omit model calls interrupted by stream errors, including recovered retries"
                        if stream_errors
                        else "CLI emitted no turn.completed usage"
                    ),
                )
            )
        if runtime is None:
            gaps.append(ObservationGap(code="runtime_info_unavailable"))
        if cleanup is not None and cleanup["return_code"] is None:
            gaps.append(ObservationGap(code="worker_exit_code_unavailable"))
        if state.session.cleanup_receipt_missing:
            gaps.append(
                ObservationGap(
                    code="cleanup_receipt_missing",
                    detail=(
                        f"supervisor exited ({state.session.launch_return_code}) without a cleanup receipt; "
                        "the sandbox provider confirmed that no sandboxed process remains"
                    ),
                )
            )
        if failure is not None:
            gaps.append(ObservationGap(code="agent_activation_interrupted", detail=type(failure).__name__))
        if harness_kill:
            gaps.append(ObservationGap(code=harness_kill_code, detail=harness_kill))
        if foreign_signals:
            gaps.append(
                ObservationGap(
                    code="harness_signals_ignored",
                    detail="stop signals from inside the sandbox, ignored: "
                    + ", ".join(f"{name} {count}" for name, count in foreign_signals.items()),
                )
            )
        if not events:
            gaps.append(ObservationGap(code="agent_transcript_unavailable"))
        invocation_status = "incomplete" if failure else status
        invocation_error = _PROVIDER_ERROR if reported_model_error else _CONTEXT_LIMIT if context_limited else None
        if state.native_transcript is not None:
            state.observations = parse_codex_observations(
                state.native_transcript,
                invocation_id,
                returncode=cleanup["return_code"] if cleanup else None,
                timed_out=bool(cleanup and cleanup["timed_out"]),
                status=invocation_status,
                error_type=invocation_error,
                gaps=gaps,
                # One Codex process writes this session's records on one sandbox clock.
                clock_domain=f"codex-wall:{uuid4().hex}",
                agent_instance=f"codex-agent:{uuid4().hex}",
                observation_schema_version="2.0",
            )
            state.observations = associate_codex_compaction_calls(
                state.observations, state.model_attempts or [], model_ref=self.config.model_server
            )
            if media and status != "failed" and not cleanup["timed_out"]:
                # Codex replaces images it cannot decode with text and continues without them.
                invocation = state.observations.records[0]
                image_count = max(
                    (
                        sum(
                            (part.get("type") if isinstance(part, dict) else getattr(part, "type", None))
                            == "input_image"
                            for part in item.content
                        )
                        for item in invocation.conversation
                        if getattr(item, "role", None) == "user" and isinstance(item.content, list)
                    ),
                    default=0,
                )
                if image_count < len(media):
                    error = f"Codex attached {image_count} of {len(media)} prompt images"
                    invocation.status = "failed"
                    # The invocation failed on the missing image, so it names no limit of the model.
                    invocation.error_type = None
        else:
            gaps.append(ObservationGap(code="compaction_observations_unavailable"))
            gaps.append(ObservationGap(code=_MODEL_CALL_JOIN_GAP, detail="CLI events omit model response IDs"))
            tools = []
            starts = {}
            for observed_at, event in events:
                item = event.get("item") or {}
                if item.get("type") not in (
                    "command_execution",
                    "mcp_tool_call",
                    "file_change",
                    "web_search",
                    "todo_list",
                ):
                    continue
                item_id = item.get("id")
                if not item_id:
                    continue
                if event.get("type") == "item.started":
                    starts[item_id] = observed_at
                if event.get("type") == "item.completed":
                    start = starts.pop(item_id, None)
                    tools.append(
                        ToolCallObservation(
                            invocation_id=state.request.episode_id.capture_key,
                            tool_call_id=item_id,
                            tool_name=(
                                item.get("tool")
                                if item["type"] == "mcp_tool_call"
                                else {"command_execution": "exec_command", "file_change": "apply_patch"}.get(
                                    item["type"], item["type"]
                                )
                            ),
                            started_at=start,
                            completed_at=observed_at,
                            status="failed" if item.get("status") == "failed" else "completed",
                            timing_source="artifact",
                        )
                    )
                    if start is None:
                        gaps.append(ObservationGap(code="tool_start_unavailable", detail=item_id))
            for item_id, start in starts.items():
                tools.append(
                    ToolCallObservation(
                        invocation_id=state.request.episode_id.capture_key,
                        tool_call_id=item_id,
                        started_at=start,
                        status="incomplete",
                        timing_source="artifact",
                    )
                )
            state.observations = AgentObservationBundle(
                source="codex",
                records=[
                    AgentInvocation(
                        invocation_id=state.request.episode_id.capture_key,
                        status=invocation_status,
                        error_type=invocation_error,
                        conversation=[*conversation, *output],
                    ),
                    *tools,
                ],
                gaps=gaps,
            )
        if error and not started and failure is None:
            # Startup failures, such as a required MCP server that did not connect, are reported only on stderr.
            # The bundle is set first, so a close during this read still finds it.
            stderr = await self._startup_stderr_tail(state)
            if stderr:
                error = f"{error}; stderr: {stderr}"
                # Environment Servers keep the observations, not the 502 body, in their failure records.
                state.observations.gaps.append(ObservationGap(code="agent_startup_failed", detail=stderr))
        # Decided before a graded failure clears ``error``: a graded harness kill keeps its logs too.
        artifact_error = error
        graded_error = None
        if gradable:
            # The observations are stored first, so a close during the liveness probe still finds them.
            graded_error = await self._gradable_agent_error(state, error, cleanup=cleanup, events=events)
            if graded_error is not None:
                error = None
                # A run that also hit its time limit is graded as a timeout.
                status = "incomplete" if cleanup["timed_out"] else "failed"
                for record in state.observations.records:
                    if isinstance(record, AgentInvocation) and record.invocation_id == invocation_id:
                        record.status = status
        if (
            failure is not None or artifact_error or state.session.cleanup_receipt_missing
        ) and self.config.failure_artifacts_dir:
            # Before raising: close releases the sandbox and deletes these files.
            await self._preserve_failure_artifacts(
                state,
                {
                    "failure": repr(failure) if failure is not None else None,
                    "error": artifact_error or None,
                    "graded": graded_error is not None,
                    "cleanup": dict(cleanup) if cleanup is not None else None,
                    "cleanup_receipt_missing": state.session.cleanup_receipt_missing,
                    "launch_return_code": state.session.launch_return_code,
                    "capture_error": repr(state.session.capture_error) if state.session.capture_error else None,
                    "events": len(events),
                    "terminal_events": terminal_events,
                    "classification": harness_kill_code if harness_kill else None,
                    "harness_kill": harness_kill,
                    "foreign_signals": foreign_signals,
                },
            )
        if failure is not None:
            raise failure
        if error and not reported_model_error:
            raise HTTPException(502, f"Codex execution failed: {error}")
        # Under capture, name the response by the root thread's last served call, so terminal attribution can match it.
        terminal_response_id = (
            served_terminal_response_id(state.model_attempts or [], invocation_id)
            if self._token_id_capture_enabled()
            else None
        )
        response = NeMoGymResponse(
            id=terminal_response_id or f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=self._effective_model(),
            object="response",
            output=output,
            status=status,
            incomplete_details={"reason": "max_output_tokens"} if output_limited else None,
            error={
                "code": "rate_limit_exceeded" if outcome.status_code == 429 else "server_error",
                "message": terminal_error,
            }
            if reported_model_error
            else None,
            tool_choice=body.tool_choice,
            tools=body.tools,
            parallel_tool_calls=body.parallel_tool_calls,
            usage=response_usage,
            metadata={
                "harness_execution": "sandbox",
                **({"harness_hostname": runtime.hostname, "harness_pid": str(runtime.pid)} if runtime else {}),
                "codex_version": self.config.codex_version,
                AGENT_TIMEOUT_METADATA_KEY: str(timeout),
                **({"graded_agent_error": graded_error[:500]} if graded_error else {}),
            },
        )

        response = self.report_rollout_stop(response, state.session)
        if graded_error:
            # Unclassified, so the Environment Server's outcome policy verifies it, as the setting asks.
            return response
        if context_limited:
            return self.report_context_limit(response)
        return self.report_outcome(response, terminal)

    async def _startup_stderr_tail(self, state: CodexSandboxSession) -> str:
        """The end of Codex's stderr, with the session's MCP grant headers redacted; empty if unreadable.

        Codex can copy an MCP server's error body to stderr, and such a body may echo the request headers.
        """
        try:
            stderr = await asyncio.wait_for(
                state.read_text("stderr.log"), timeout=self.config.session_close_timeout_seconds
            )
        except Exception as exc:
            LOG.warning("Codex stderr unavailable for the startup failure: %s", type(exc).__name__)
            return ""
        values = [
            str(value)
            for access in self.effective_tool_accesses(state.request)
            if isinstance(access, MCPToolAccess)
            for value in access.connection.headers.values()
            if value
        ]
        stderr = _redact(stderr, values)
        # Codex can repeat an error body of several kilobytes on one line; keep the start, which names the server.
        lines = [line if len(line) <= 500 else f"{line[:400]} ... {line[-100:]}" for line in stderr.splitlines()]
        return "\n".join(lines).strip()[-_STDERR_TAIL_CHARS:]

    async def _gradable_agent_error(
        self,
        state: CodexSandboxSession,
        error: str,
        *,
        cleanup: Any,
        events: list[tuple[float, dict[str, Any]]],
    ) -> Optional[str]:
        """Describe a failed Codex run that Resources can still grade, or return None.

        The supervisor's confirmed cleanup means Codex ended and nothing it started still runs. An
        endpoint outage, or a sandbox that no longer runs or answers, keeps the run an execution
        error, so the episode is retried rather than graded.
        """
        if cleanup is None or cleanup["error"]:
            return None
        detail = f"exit {cleanup['return_code']}: {error}"
        marker = _model_endpoint_error(events)
        if marker is not None:
            LOG.warning("Codex failed on a model endpoint error (%r); not grading it: %s", marker, detail)
            return None
        sandbox = state.session.sandbox
        try:
            async with asyncio.timeout(_LIVENESS_TIMEOUT_S):
                sandbox_status = await sandbox.status()
                if sandbox_status != SandboxStatus.RUNNING:
                    LOG.warning("Sandbox is %s after Codex failed; not grading it: %s", sandbox_status, detail)
                    return None
                probe = await sandbox.exec("true", timeout_s=_LIVENESS_TIMEOUT_S)
        except Exception as probe_error:
            LOG.warning("Sandbox did not answer after Codex failed (%r); not grading it: %s", probe_error, detail)
            return None
        if probe.return_code or probe.error_type:
            LOG.warning("Sandbox failed a liveness probe after Codex failed; not grading it: %s", detail)
            return None
        LOG.warning("Codex failed while its sandbox still runs; grading it as a nonzero agent exit: %s", detail)
        return detail

    def _resolve_call_base_url(self, rollout_id: Optional[str]) -> str:
        """Provider base_url for the CLI's model calls (Codex appends ``/responses`` to it).

        A Gym model server gets the per-rollout capture prefix plus the ``/v1`` suffix; a direct
        endpoint (``model_server`` unset) is used verbatim and never prefixed — it has no
        prefix-stripping middleware, so a prefix would 404 every call.
        """
        if self.config.model_server:
            return self.resolve_model_base_url(self.config.model_server.name, rollout_id)
        # Mirrors claude_code_agent's null anthropic_base_url: null means the provider's real API.
        return self.config.openai_base_url or "https://api.openai.com/v1"

    def _effective_model(self) -> Optional[str]:
        """The model name written into the generated config (and reported on the response).

        An explicit (even unknown) model name keeps Codex from applying model-family feature
        gating: for models it recognizes, Codex may switch tools into code-mode carriers that
        models served through a Gym model server cannot drive. Gym model servers substitute their
        own configured model anyway, so a placeholder never reaches the backend. Returns None only
        for a direct endpoint with no configured model, where Codex uses its own default.
        """
        if self.config.model:
            return self.config.model
        if self.config.model_server:
            return "gym-policy-model"
        return None

    def _build_config(
        self,
        base_url: str,
        developer_instructions: Optional[str] = None,
        mcp_servers: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Assemble the per-run CODEX_HOME/config.toml content.

        The base config pins a Gym-owned model provider (bypassing Codex's login flow), disables
        everything that would make a rollout depend on ambient host state or phone home (analytics,
        update checks, on-disk history), and turns off the tools a Gym-served model cannot execute
        (server-side web search, multi-agent). ``extra_config`` is deep-merged on top; the
        per-rollout Gym MCP entries are applied last so they win name collisions.
        """
        # By default multi_agent and code_mode are off: they add tool shapes (namespace fan-out,
        # custom JS-exec tools) that models served through Gym's typed Responses path cannot
        # execute or express. A model server that relays requests unchanged can carry them (``features``).
        features = {name: enabled for name, enabled in self.config.features.items() if enabled is not None}
        config: dict[str, Any] = {
            "model_provider": "gym",
            "approval_policy": "never",
            "sandbox_mode": self.config.sandbox_mode,
            "web_search": "disabled",
            "check_for_update_on_startup": False,
            "analytics": {"enabled": False},
            "history": {"persistence": "none"},
            **({"features": features} if features else {}),
            "model_providers": {
                "gym": {
                    "name": "gym",
                    "base_url": base_url,
                    # A custom provider reads its API key only from the env var named here; the
                    # agent sets it on the codex subprocess from `openai_api_key` (see _run_codex),
                    # so no `codex login` is ever needed. Sandbox sessions name MODEL_API_KEY_ENV.
                    "env_key": "OPENAI_API_KEY",
                    "wire_api": "responses",
                    "stream_idle_timeout_ms": self.config.stream_idle_timeout_ms or self.config.timeout * 1000,
                    **{
                        name: getattr(self.config, name)
                        for name in ("request_max_retries", "stream_max_retries")
                        if getattr(self.config, name) is not None
                    },
                }
            },
        }
        model = self._effective_model()
        if model:
            config["model"] = model
        for name in (
            "model_context_window",
            "model_auto_compact_token_limit",
            "tool_output_token_limit",
            "model_catalog_json",
        ):
            value = getattr(self.config, name)
            if value is not None:
                config[name] = value
        if self.config.agents_enabled is not None:
            config["agents"] = {"enabled": self.config.agents_enabled}
        if self.config.reasoning_effort:
            config["model_reasoning_effort"] = self.config.reasoning_effort
        if developer_instructions:
            config["developer_instructions"] = developer_instructions
        if self.config.extra_config:
            config = _deep_merge(config, deepcopy(self.config.extra_config))
        row_effort = current_model_call_reasoning_effort()
        if row_effort:
            config["model_reasoning_effort"] = row_effort
        if mcp_servers:
            config["mcp_servers"] = {**config.get("mcp_servers", {}), **mcp_servers}
        return config

    def _setup_codex_home(self, config: dict[str, Any], skills_path: Optional[str] = None) -> Path:
        """Create a per-run CODEX_HOME and stage config.toml (and optionally skills) into it.

        The directory lives for the duration of a single ``_run_codex`` call. When ``skills_path``
        is provided, the directory of skills is copied into ``<home>/skills/`` where Codex's native
        skill discovery picks them up. Each request gets its own ephemeral copy, so concurrent
        requests with different skills do not contaminate one another. If setup fails partway
        (e.g. a bad ``skills_path``), the partially-created dir is removed before re-raising.
        """
        codex_home = Path.home() / ".codex_agent" / uuid4().hex
        codex_home.mkdir(parents=True)
        try:
            (codex_home / "config.toml").write_text(toml_dumps(config))
            if skills_path:
                stage_skills(skills_path, codex_home / "skills")
        except Exception:
            shutil.rmtree(codex_home, ignore_errors=True)
            raise
        return codex_home

    def _build_command(self, instruction: str, cwd: str) -> list[str]:
        """Construct the ``codex exec`` argv.

        ``--json`` emits machine-readable JSONL events; ``--ephemeral`` skips session persistence
        unless `_run_codex` needs temporary native evidence for a correlated rollout.
        ``--skip-git-repo-check`` allows running in the per-rollout scratch dir. Sandboxing and
        approvals are pinned in the generated config.toml (``approval_policy = "never"``), not argv.
        The ``--`` separator keeps prompts from being parsed as flags or subcommands.
        """
        return [
            "codex",
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--cd",
            cwd,
            "--",
            instruction,
        ]

    async def _run_codex(
        self,
        instruction: str,
        system_prompt: Optional[str] = None,
        mcp_servers: Optional[dict[str, Any]] = None,
        skills_path: Optional[str] = None,
        rollout_id: Optional[str] = None,
        *,
        timeout: float | None = None,
        model_attempts: list[dict[str, JsonValue]] | None = None,
    ) -> tuple[str, str, Optional[AgentObservationBundle], bool]:
        """Run ``codex exec --json`` and return (stdout, model_name, observations, timed_out).

        When ``rollout_id`` is set and a model server is configured, the per-rollout capture prefix
        is applied to the provider base_url so the CLI's streaming /v1/responses calls correlate to
        this rollout, and ``model_attempts`` receives the forwarder's record of each model call.
        """
        timeout = self.config.timeout if timeout is None else timeout
        await self._ensure_local_runtime()
        base_url = self._resolve_call_base_url(rollout_id)
        # Report the name the config actually pins (so response.model matches what Codex was told);
        # falls back to a sentinel only for a direct endpoint that lets Codex pick its own default.
        model = self._effective_model() or "codex-default"

        config = self._build_config(base_url, developer_instructions=system_prompt, mcp_servers=mcp_servers)

        if rollout_id is not None and self.config.model_server is not None:
            config["model_providers"]["gym"]["http_headers"] = {
                **config["model_providers"]["gym"].get("http_headers", {}),
                "x-session-id": rollout_id,
            }
        codex_home: Optional[Path] = None
        scratch_cwd: Optional[str] = None
        stack = AsyncExitStack()
        try:
            if rollout_id is not None and self.config.model_server is not None:
                config["model_providers"]["gym"]["base_url"] = await stack.enter_async_context(
                    rate_limit_proxy(base_url, rollout_id, attempts=model_attempts)
                )
            # Inside the try so a bad skills_path (raising in stage_skills) still cleans up the
            # partially-created home in the finally rather than leaking it per failing request.
            codex_home = self._setup_codex_home(config, skills_path=skills_path)
            cwd = self.config.cwd
            if cwd is None:
                cwd = scratch_cwd = tempfile.mkdtemp(prefix="nemo_gym_codex_ws_")

            env = {
                **os.environ,
                "CODEX_HOME": str(codex_home),
                # The provider's `env_key` in the generated config.toml; always set from config so
                # a key inherited from the server's environment can never leak into a rollout.
                "OPENAI_API_KEY": self.config.openai_api_key or "local",  # pragma: allowlist secret
            }

            command = self._build_command(instruction, cwd)
            if rollout_id is not None:
                command.remove("--ephemeral")
            proc = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.DEVNULL,  # codex appends piped stdin to the prompt and blocks on it
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                # Own process group: `codex` on PATH is an npm shim whose child (the vendored
                # binary) must die with it, or it keeps the stdout pipe open past the kill below.
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                _kill_process_group(proc)
                stdout, stderr = await proc.communicate()
                timed_out = True
                LOG.warning("codex timed out after %ss", timeout)

            if proc.returncode not in (0, None):
                LOG.warning("codex exited %d: %s", proc.returncode, stderr.decode(errors="replace")[:500])

            LOG.debug("codex stdout (%d chars): %s", len(stdout), stdout[:2000].decode(errors="replace"))
            observations = None
            if rollout_id is not None:
                observations = read_codex_observations(
                    codex_home,
                    rollout_id,
                    returncode=proc.returncode,
                    timed_out=timed_out,
                    # This fresh CODEX_HOME is written by one local Codex process.
                    clock_domain=f"codex-wall:{uuid4().hex}",
                    agent_instance=f"codex-agent:{uuid4().hex}",
                    observation_schema_version="2.0",
                )
            return stdout.decode(errors="replace"), model, observations, timed_out
        finally:
            await stack.aclose()
            if codex_home is not None:
                shutil.rmtree(codex_home, ignore_errors=True)
            if scratch_cwd is not None:
                shutil.rmtree(scratch_cwd, ignore_errors=True)

    def _resources_server_base_url(self) -> str:
        cfg = get_first_server_config_dict(
            self.server_client.global_config_dict,
            self.config.resources_server.name,
        )
        return self.server_client._build_server_base_url(cfg)

    def _rollout_mcp_servers(self, seed_response_json: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Per-rollout ``mcp_servers`` config.toml entries from /seed_session MCP metadata.

        Codex reaches Gym MCP tools over streamable HTTP; the per-rollout session token rides on a
        custom header via ``http_headers``.
        """
        metadata = seed_response_json.get(NEMO_GYM_MCP_METADATA_KEY)
        if not isinstance(metadata, dict):
            return None

        server_name = str(metadata.get("server_name") or self.config.resources_server.name)
        url_path = str(metadata.get("url_path") or "/mcp")
        headers = metadata.get("headers")
        if not (isinstance(headers, dict) and headers):
            headers = None
            LOG.warning(
                "MCP seed metadata for %r has no headers; the tool endpoint will be called without a "
                "session token and will reject the calls.",
                server_name,
            )
        url = f"{self._resources_server_base_url().rstrip('/')}/{url_path.lstrip('/')}"
        return {server_name: self._mcp_server_entry(url, headers)}

    def _granted_mcp_servers(self, request: AgentSeedSessionRequest) -> tuple[dict[str, Any], list[str]]:
        """``mcp_servers`` config.toml entries for a session's MCP tool grants, and the optional grants left out.

        Codex connects when the activation starts. A required server that does not connect fails the
        activation before the first model call; an optional one is left out of the tool list.
        Codex runs no other tool while an MCP call is in flight, and a call that times out keeps running on the
        server, so ``mcp_tool_timeout_seconds`` should exceed the slowest call the server can make.
        """
        servers = {}
        skipped = []
        for access in self.effective_tool_accesses(request):
            if not isinstance(access, MCPToolAccess):
                continue
            if not _codex_mcp_server_name(access.name):
                # Seeding rejects such a name when the grant is required.
                skipped.append(access.name)
                continue
            servers[access.name] = self._mcp_server_entry(
                str(access.connection.url), access.connection.headers, required=access.required
            )
        return servers, skipped

    def _mcp_server_entry(
        self, url: str, headers: Optional[Mapping[str, Any]], *, required: bool = False
    ) -> dict[str, Any]:
        """One streamable HTTP ``mcp_servers`` entry; the session token rides on ``http_headers``."""
        entry: dict[str, Any] = {"url": url}
        if headers:
            entry["http_headers"] = {str(key): str(value) for key, value in headers.items()}
        if required:
            entry["required"] = True
        if self.config.mcp_tool_timeout_seconds is not None:
            entry["tool_timeout_sec"] = float(self.config.mcp_tool_timeout_seconds)
        return entry

    async def _create_response(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        mcp_servers: Optional[dict[str, Any]] = None,
        skills_path: Optional[str] = None,
        rollout_id: Optional[str] = None,
    ) -> NeMoGymResponse:
        if self.config.gzip_requests_enabled:
            raise HTTPException(
                422, "Codex requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
            )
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
            raise HTTPException(422, "Codex prompt images require an agent session")
        user_message, input_system = _extract_instruction(body.input)
        system_parts = [p for p in [self.config.system_prompt, input_system] if p]
        system_prompt = "\n\n".join(system_parts) if system_parts else None
        timeout = resolve_agent_timeout(body.metadata, ceiling=self.config.timeout)

        model_attempts: list[dict[str, JsonValue]] = []
        stdout, model_name, observations, timed_out = await self._run_codex(
            user_message,
            system_prompt=system_prompt,
            mcp_servers=mcp_servers,
            skills_path=skills_path,
            rollout_id=rollout_id,
            timeout=timeout,
            model_attempts=model_attempts,
        )
        output_items, usage = parse_exec_jsonl(stdout)

        if usage.get("errors"):
            LOG.warning("codex reported errors: %s", usage["errors"])

        if not any(
            getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant"
            for item in output_items
        ):
            LOG.warning("codex produced no assistant message; padding empty output")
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
        # Under capture, name the response by the root thread's last served call, so terminal attribution can match it.
        terminal_response_id = (
            served_terminal_response_id(model_attempts, rollout_id)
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
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=usage["cached_input_tokens"]),
                output_tokens=output_tokens,
                output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=usage["reasoning_tokens"]),
                total_tokens=input_tokens + output_tokens,
            ),
            metadata={AGENT_TIMEOUT_METADATA_KEY: str(timeout)},
        )

        if observations is not None:
            response = response.model_copy(update={"_ng_agent_observations": observations.model_dump(mode="json")})
        if timed_out:
            response = response.model_copy(update={"_ng_agent_timed_out": True})
        return response

    async def responses(
        self,
        request: Request,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        session_id = self._session_marker(request)
        if session_id is not None:
            state = self._require_agent_session(session_id)
            rollout_id = request.path_params.get("rollout_id")
            if state.request.episode_id.capture_key != rollout_id:
                raise AgentSessionConflictError("Codex activation does not match the seeded session and rollout route")
            if state.session.closing:
                raise AgentSessionConflictError("Codex session is closing")
            if state.task is None:
                prompt, system, media = self._sandbox_input(body)
                state.activation_request = body.model_copy(deep=True)
                state.task = asyncio.create_task(
                    self._sandbox_response(state, body, prompt=prompt, system=system, media=media)
                )
            elif body != state.activation_request:
                raise AgentSessionConflictError("Codex sessions support one activation; retry the same request")
            # The invocation belongs to the session; a disconnected waiter cannot cancel it.
            return (await asyncio.shield(state.task)).model_copy(deep=True)
        return await self._create_response(body)

    async def run(self, request: Request, body: CodexAgentRunRequest) -> CodexAgentVerifyResponse:
        if self._session_marker(request) is not None:
            raise AgentSessionConflictError("Use the agent session responses and close routes")
        if self.config.gzip_requests_enabled:
            raise HTTPException(
                422, "Codex requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
            )
        if self.config.resources_server is None:
            raise HTTPException(422, "Legacy /run requires resources_server")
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
            seed_resp_json = await get_response_json(seed_resp)

            # The run-level skills_ref (stamped by rollout collection) rides on the request body
            # (extra="allow"). Pass its path straight into _create_response so the CLI invocation
            # can stage the skills into its per-request CODEX_HOME.
            skills_path = ((body.model_extra or {}).get(SKILLS_REF_KEY_NAME) or {}).get("path")
            rollout_id = self.rollout_id_from_run(body)

            agent_resp = await self._create_response(
                body.responses_create_params,
                mcp_servers=self._rollout_mcp_servers(seed_resp_json),
                skills_path=skills_path,
                rollout_id=rollout_id,
            )
            agent_resp_json = agent_resp.model_dump(mode="json")
            observations = agent_resp_json.pop("_ng_agent_observations", None)
            timed_out = bool(agent_resp_json.pop("_ng_agent_timed_out", False))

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
            # A timed-out run can still end in an assistant message, so the last item alone is not enough.
            naturally = (
                not timed_out
                and getattr(last, "type", None) == "message"
                and getattr(last, "role", None) == "assistant"
            )

            return CodexAgentVerifyResponse.model_validate(
                verify_json
                | {"turns_used": turns, "finished_naturally": naturally, "agent_timed_out": timed_out}
                | ({"ng_agent_observations": observations} if observations is not None else {})
            )


if __name__ == "__main__":
    CodexAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = CodexAgent.run_webserver()  # noqa: F401
