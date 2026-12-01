# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Command-execution feedback contract for agent-visible recovery."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


FEEDBACK_SCHEMA_VERSION = "command_execution_feedback.v1"
PROTOCOL_ENV = "CUA_AGENT_EXECUTION_PROTOCOL"
PROTOCOL_LEGACY = "legacy_v1"
PROTOCOL_FEEDBACK = "feedback_v2"
CONTRACT_LEGACY = "legacy_none"
MAX_FAILURES_ENV = "CUA_MAX_IDENTICAL_COMMAND_FAILURES"

ExecutionStatus = Literal[
    "success",
    "process_error",
    "timeout",
    "transport_error",
    "protocol_error",
]

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REDACTION_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/\-]+=*", re.IGNORECASE),
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"nvapi-[A-Za-z0-9_\-]{12,}", re.IGNORECASE),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}", re.IGNORECASE),
    re.compile(r"glpat-[A-Za-z0-9_\-]{10,}", re.IGNORECASE),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{10,}", re.IGNORECASE),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(
        r"(?P<key>\b(?:api[_-]?key|apikey|secret|token|password)\b"
        r"\s*[:=]\s*)(?P<quote>['\"]?)[^\s,'\"<>]+",
        re.IGNORECASE,
    ),
)


class CommandExecutionFeedback(BaseModel):
    """Agent-visible command execution result with bounded sanitized fields."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["command_execution_feedback.v1"] = FEEDBACK_SCHEMA_VERSION
    success: bool
    status: ExecutionStatus
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    message: str = ""
    model_command_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    truncated: bool = False
    consecutive_identical_failure_count: int = Field(default=0, ge=0)


def agent_execution_protocol() -> str:
    protocol = os.environ.get(PROTOCOL_ENV, PROTOCOL_LEGACY).strip() or PROTOCOL_LEGACY
    if protocol not in {PROTOCOL_LEGACY, PROTOCOL_FEEDBACK}:
        raise ValueError(f"{PROTOCOL_ENV} must be {PROTOCOL_LEGACY!r} or {PROTOCOL_FEEDBACK!r}, got {protocol!r}")
    return protocol


def feedback_enabled(protocol: str | None = None) -> bool:
    return (protocol or agent_execution_protocol()) == PROTOCOL_FEEDBACK


def execution_feedback_contract(protocol: str | None = None) -> str:
    return FEEDBACK_SCHEMA_VERSION if feedback_enabled(protocol) else CONTRACT_LEGACY


def max_identical_command_failures() -> int:
    raw = os.environ.get(MAX_FAILURES_ENV, "5")
    try:
        value = int(raw)
    except ValueError:
        value = 5
    return max(1, value)


def command_sha256(command: str) -> str:
    return hashlib.sha256(str(command or "").encode("utf-8")).hexdigest()


def _redact_match(match: re.Match[str]) -> str:
    if "key" in match.groupdict():
        quote = match.groupdict().get("quote") or ""
        return f"{match.group('key')}{quote}<REDACTED>{quote}"
    return "<REDACTED>"


def sanitize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = _ANSI_RE.sub("", text)
    text = _CONTROL_RE.sub("", text)
    for pattern in _REDACTION_PATTERNS:
        text = pattern.sub(_redact_match, text)
    return text


def _cap_utf8(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    marker = "[truncated]\n"
    budget = max(0, max_bytes - len(marker.encode("utf-8")))
    tail = encoded[-budget:] if budget else b""
    return marker + tail.decode("utf-8", errors="ignore"), True


def _first_present(payload: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        if name in payload:
            return payload[name]
    return None


def _returncode(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as _exc:
        return None


def _normalize_status(payload: dict[str, Any], returncode: int | None) -> ExecutionStatus:
    raw_status = str(payload.get("status") or "").strip().lower()
    message = str(payload.get("message") or "").lower()
    if raw_status == "success":
        if payload.get("success") is False or returncode not in (None, 0):
            return "process_error"
        return "success"
    if raw_status in {
        "process_error",
        "timeout",
        "transport_error",
        "protocol_error",
    }:
        return raw_status  # type: ignore[return-value]
    if "timeout" in raw_status or "timeout" in message or "timed out" in message:
        return "timeout"
    if payload.get("success") is False:
        return "process_error"
    if returncode not in (None, 0):
        return "process_error"
    if raw_status in {"error", "failed", "failure"}:
        return "process_error"
    return "success"


def normalize_execution_result(
    result: Any,
    *,
    model_command: str,
    consecutive_identical_failure_count: int = 0,
) -> CommandExecutionFeedback:
    if not isinstance(result, dict):
        result = {
            "status": "protocol_error",
            "success": False,
            "message": "controller returned no usable result",
        }
    returncode = _returncode(_first_present(result, ("returncode", "return_code", "exit_code")))
    status = _normalize_status(result, returncode)
    explicit_success = result.get("success")
    success = bool(status == "success" and returncode in (None, 0) and explicit_success is not False)
    stdout, stdout_truncated = _cap_utf8(sanitize_text(_first_present(result, ("stdout", "output"))), 1024)
    stderr, stderr_truncated = _cap_utf8(sanitize_text(_first_present(result, ("stderr", "error"))), 2048)
    message = sanitize_text(result.get("message") or "")
    if not message:
        message = "command completed successfully" if success else f"command failed with status {status}"
    message, message_truncated = _cap_utf8(message, 512)
    return CommandExecutionFeedback(
        success=success,
        status=status if not success else "success",
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        message=message,
        model_command_sha256=command_sha256(model_command),
        truncated=stdout_truncated or stderr_truncated or message_truncated,
        consecutive_identical_failure_count=consecutive_identical_failure_count,
    )


def feedback_for_exception(
    model_command: str,
    exc: BaseException,
    *,
    status: ExecutionStatus = "transport_error",
) -> CommandExecutionFeedback:
    message, truncated = _cap_utf8(sanitize_text(str(exc)), 512)
    return CommandExecutionFeedback(
        success=False,
        status=status,
        returncode=None,
        stdout="",
        stderr="",
        message=message,
        model_command_sha256=command_sha256(model_command),
        truncated=truncated,
        consecutive_identical_failure_count=0,
    )


def _escaped_compact_json(feedback: CommandExecutionFeedback) -> str:
    payload = feedback.model_dump(mode="json")
    body = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return body.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def render_feedback_text(feedback: CommandExecutionFeedback) -> str:
    current = feedback
    for field_name in ("stdout", "stderr", "message"):
        body = _escaped_compact_json(current)
        text = f"<tool_response>{body}</tool_response>"
        if len(text.encode("utf-8")) <= 4096:
            return text
        data = current.model_dump(mode="json")
        old_value = str(data[field_name])
        capped, _ = _cap_utf8(
            old_value,
            max(0, len(old_value.encode("utf-8")) // 2),
        )
        data[field_name] = capped
        data["truncated"] = True
        current = CommandExecutionFeedback.model_validate(data)
    body = _escaped_compact_json(current)
    text = f"<tool_response>{body}</tool_response>"
    if len(text.encode("utf-8")) <= 4096:
        return text
    data = current.model_dump(mode="json")
    data["stdout"] = ""
    data["stderr"] = ""
    data["message"] = "[truncated]"
    data["truncated"] = True
    current = CommandExecutionFeedback.model_validate(data)
    return f"<tool_response>{_escaped_compact_json(current)}</tool_response>"


def render_feedback_batch(feedbacks: list[CommandExecutionFeedback]) -> str:
    return "\n".join(render_feedback_text(feedback) for feedback in feedbacks)


class RepeatedCommandFailureTracker:
    """Track consecutive identical parsed-command failures."""

    def __init__(self, max_failures: int | None = None) -> None:
        self.max_failures = max_failures or max_identical_command_failures()
        self.last_failed_sha: str | None = None
        self.last_failed_count = 0

    def reset(self) -> None:
        self.last_failed_sha = None
        self.last_failed_count = 0

    def update(self, feedback: CommandExecutionFeedback) -> tuple[CommandExecutionFeedback, bool]:
        if feedback.success:
            self.reset()
            return feedback, False
        if feedback.model_command_sha256 == self.last_failed_sha:
            count = self.last_failed_count + 1
        else:
            count = 1
        self.last_failed_sha = feedback.model_command_sha256
        self.last_failed_count = count
        data = feedback.model_dump(mode="json")
        data["consecutive_identical_failure_count"] = count
        updated = CommandExecutionFeedback.model_validate(data)
        return updated, count >= self.max_failures
