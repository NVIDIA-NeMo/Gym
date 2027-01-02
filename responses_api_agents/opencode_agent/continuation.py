# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Classify stopped OpenCode runs from their saved checkpoints and events."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from nemo_gym.agents import CleanupReceipt


ERROR_EVENT_CHARS = 4000
# OpenCode's name for a model call the endpoint refused for exceeding the context window.
CONTEXT_OVERFLOW_ERROR = "ContextOverflowError"
# OpenCode 1's name for an aborted step, which the OpenCode 2 store translation also gives one.
_ABORTED_ERROR = "MessageAbortedError"


@dataclass(frozen=True, kw_only=True)
class OpenCodeRunOutcome:
    """One stopped OpenCode run classified from its saved checkpoint and events."""

    status: Literal["completed", "incomplete", "failed"]
    error_type: Literal["server_error", "timeout", "permission_denied"] | None = None
    error: str | None = None
    incomplete_reason: Literal["max_output_tokens", "content_filter"] | None = None


def classify_opencode_run(
    export: dict[str, Any],
    *,
    cleanup: CleanupReceipt | None,
    previous_session_id: str | None,
    session_id: str | None,
    stdout: str,
    continuation: bool,
    rollout_stopped: bool = False,
) -> OpenCodeRunOutcome:
    """Require an OpenCode terminal result or a confirmed interrupted checkpoint.

    ``rollout_stopped``: a rollout stop (POST /rollouts/{rollout_id}/stop) ended the run as at its time limit, so a
    run it ended before OpenCode saved an assistant message is an empty timeout, not a failure.
    """
    error = cleanup["error"] if cleanup is not None else None
    timed_out = bool(cleanup is not None and cleanup["timed_out"])
    assistants = [message for message in export.get("messages", []) if message["info"].get("role") == "assistant"]
    if (
        cleanup is not None
        and cleanup["return_code"] not in (0, None)
        and not timed_out
        and not _recovered_context_overflow(assistants, cleanup, stdout)
    ):
        error = error or f"OpenCode exited with code {cleanup['return_code']}"
    for message in assistants:
        reported = message["info"].get("error")
        if not reported:
            continue
        if (
            timed_out
            and message is assistants[-1]
            and isinstance(reported, dict)
            and reported.get("name") == _ABORTED_ERROR
        ):
            # OpenCode 2 handles the stop signal sent at the time limit by saving the step it interrupted as
            # aborted. That abort is the timeout itself; OpenCode 1 leaves the same step unfinished.
            continue
        error = error or json.dumps(reported)
    if continuation and timed_out and (event := opencode_error_event(stdout)) is not None:
        error = error or f"OpenCode emitted an error event: {event}"
    resumable_checkpoint = bool(
        continuation
        and session_id
        and (previous_session_id is None or session_id == previous_session_id)
        and timed_out
        and cleanup is not None
        and cleanup["cleanup_confirmed"]
        and error is None
    )
    if not assistants and not resumable_checkpoint and not (rollout_stopped and timed_out):
        error = error or "OpenCode produced no assistant result"
    permission_denied = False
    incomplete = timed_out
    if assistants and not incomplete:
        last = assistants[-1]
        info = last["info"]
        finish = info.get("finish")
        if finish in {"length", "content-filter"} or (finish == "tool-calls" and not continuation):
            incomplete = True
        elif finish != "stop" or not info.get("time", {}).get("completed"):
            # Pinned OpenCode records a permission rejection as a tool error string.
            # Other tool errors must not be mistaken for a resumable permission yield.
            permission_denied = bool(
                error is None
                and finish == "tool-calls"
                and info.get("time", {}).get("completed")
                and cleanup is not None
                and cleanup["return_code"] == 0
                and cleanup["cleanup_confirmed"]
                and session_id
                and any(
                    part.get("type") == "tool"
                    and part.get("state", {}).get("status") == "error"
                    and part.get("state", {}).get("error")
                    == "The user rejected permission to use this specific tool call."
                    for part in last.get("parts", [])
                )
            )
            if permission_denied:
                incomplete = True
            else:
                error = error or f"OpenCode ended without a successful terminal assistant result (finish={finish!r})"
    if error:
        return OpenCodeRunOutcome(status="failed", error_type="server_error", error=error)
    if timed_out:
        return OpenCodeRunOutcome(status="incomplete", error_type="timeout")
    if permission_denied:
        return OpenCodeRunOutcome(status="incomplete", error_type="permission_denied")
    if incomplete:
        return OpenCodeRunOutcome(
            status="incomplete",
            incomplete_reason="max_output_tokens"
            if finish == "length"
            else "content_filter"
            if finish == "content-filter"
            else None,
        )
    return OpenCodeRunOutcome(status="completed")


def _recovered_context_overflow(assistants: list[dict[str, Any]], cleanup: CleanupReceipt, stdout: str) -> bool:
    """Whether OpenCode's exit code 1 only reports a context overflow its automatic compaction recovered from.

    OpenCode 1 exits 1 once it has emitted an error event, even when it then compacted the session and
    finished: its only error events name ContextOverflowError, a compaction summary follows, and the last
    assistant message, after that summary, finished with stop and carries no error.
    """
    if cleanup["return_code"] != 1 or cleanup["error"]:
        return False
    errors = list(_opencode_error_events(stdout))
    if not errors or any(
        not isinstance(error, dict) or error.get("name") != CONTEXT_OVERFLOW_ERROR for error in errors
    ):
        return False
    summaries = [i for i, message in enumerate(assistants) if message["info"].get("summary") is True]
    if not summaries or summaries[-1] == len(assistants) - 1:
        return False
    last = assistants[-1]["info"]
    return (
        not any(message["info"].get("error") for message in assistants)
        and last.get("finish") == "stop"
        and bool(last.get("time", {}).get("completed"))
    )


def _opencode_error_events(stdout: str) -> Iterator[Any]:
    """The error object of each explicit OpenCode error event (the event itself if it has none)."""
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "error":
            yield event.get("error") or event


def opencode_error_event(stdout: str) -> str | None:
    """Return the first explicit OpenCode error event, which an interrupted checkpoint must not hide."""
    error = opencode_error_event_error(stdout)
    return None if error is None else json.dumps(error)[:ERROR_EVENT_CHARS]


def opencode_error_event_error(stdout: str) -> Any:
    """Return the error object of the first explicit OpenCode error event (the event itself if it has none)."""
    # The event names the failing boundary, for example an APIError with the provider's status.
    return next(_opencode_error_events(stdout), None)
