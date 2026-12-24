# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Project the Toolbelt ATIF report into Gym's session response and observation formats."""

import json
import time
from typing import Any, Literal

from openai.types.completion_usage import CompletionUsage
from openai.types.responses import ResponseError

from nemo_gym.agents import AGENT_TIMEOUT_METADATA_KEY
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseUsage, accumulate_response_usage
from nemo_gym.models import chat_completion_usage_to_response_usage
from nemo_gym.trajectory import (
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ModelCallRef,
    ObservationGap,
    ToolCallObservation,
)


def _items(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep ReSum user turns, mixed content and calls, and the separate accepted answer from Mercor's exporter."""
    items: list[dict[str, Any]] = []
    for step in report["steps"]:
        text = step["message"]
        if step["source"] != "agent":
            items.append({"type": "message", "role": step["source"], "content": text})
            continue
        index = step["step_id"]
        if reasoning := step.get("reasoning_content"):
            items.append(
                {
                    "type": "reasoning",
                    "id": f"rs_{index}",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": reasoning}],
                }
            )
        calls = step.get("tool_calls") or []
        if text or not calls:
            items.append(
                {
                    "type": "message",
                    "id": f"msg_{index}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            )
        for call in calls:
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["tool_call_id"],
                    "name": call["function_name"],
                    "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                }
            )
        for result in (step.get("observation") or {}).get("results", []):
            items.append(
                {"type": "function_call_output", "call_id": result["source_call_id"], "output": result["content"]}
            )
    return items


def _usage(calls: list[dict[str, Any]]) -> NeMoGymResponseUsage | None:
    total = None
    for call in calls:
        if not (usage := call.get("usage")):
            return None
        measured = chat_completion_usage_to_response_usage(CompletionUsage.model_validate(usage))
        if measured is None:
            return None
        total = accumulate_response_usage(total, measured)
    return total


def _outcome(extra: dict[str, Any]) -> tuple[Literal["completed", "incomplete", "failed"], str | None]:
    budget = (extra.get("fault") or {}).get("budget")
    if extra["status"] == "completed":
        return "completed", None
    if budget == "steps":
        return "incomplete", "max_iterations"
    if budget == "wall_clock" or extra["status"] == "cancelled":
        return "incomplete", "wall_time"
    return "failed", None


def response_from_report(report: dict[str, Any], *, model: str, timeout: float) -> NeMoGymResponse:
    """Return the generated transcript. Harbor prepends the instruction when writing the verifier's ATIF."""
    extra = report["extra"]
    status, reason = _outcome(extra)
    error = None
    if status == "failed":
        message = f"ReAct Toolbelt ended with status {extra['status']}"
        if missing := extra.get("missing_servers"):
            message = f"Required MCP servers unavailable: {', '.join(missing)}"
        elif code := extra.get("model_error_status"):
            message = f"Model server returned HTTP {code}"
        error = ResponseError(code="server_error", message=message)
    return NeMoGymResponse.model_validate(
        {
            "id": f"toolbelt-{report['session_id']}",
            "created_at": int(time.time()),
            "model": model,
            "object": "response",
            "output": _items(report)[2:],
            "parallel_tool_calls": any(len(step.get("tool_calls", [])) > 1 for step in report["steps"]),
            "tool_choice": "auto",
            "tools": [],
            "metadata": {
                AGENT_TIMEOUT_METADATA_KEY: str(timeout),
                "elapsed_seconds": str(extra["time_elapsed"]),
                **({"stop_reason": reason} if reason else {}),
            },
            "status": status,
            "error": error,
            "usage": _usage(extra["calls"]),
        }
    )


def observations(report: dict[str, Any] | None, model_server: ModelServerRef) -> AgentObservationBundle:
    """Expose the full prompt, model calls, tool calls and context compactions when the session closes."""
    if not report:
        return AgentObservationBundle(
            source="react_toolbelt", gaps=[ObservationGap(code="observation_capture_failed", detail="No ATIF report")]
        )
    try:
        return _observations(report, model_server)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        # Invalid sandbox output must not prevent session close or echo raw task contents in a diagnostic.
        gap = ObservationGap(code="observation_capture_failed", detail=f"Invalid ATIF report ({type(error).__name__})")
        return AgentObservationBundle(source="react_toolbelt", gaps=[gap])


def _observations(report: dict[str, Any], model_server: ModelServerRef) -> AgentObservationBundle:
    extra = report["extra"]
    status, reason = _outcome(extra)
    items = _items(report)
    invocation = AgentInvocation.model_validate(
        {
            "invocation_id": "root",
            "conversation": items,
            "status": status,
            "stop_reason": reason,
            "duration_ms": extra["time_elapsed"] * 1000,
            "model_calls": [
                ModelCallRef(model_ref=model_server, response_id=call["id"])
                for call in extra["calls"]
                if call.get("id")
            ],
        }
    )
    tools = [
        ToolCallObservation(invocation_id="root", tool_call_id=item["call_id"], tool_name=item["name"])
        for item in items
        if item["type"] == "function_call"
    ]
    compactions = [
        ContextCompactionObservation(
            invocation_id="root",
            outcome="completed",
            trigger=event["trigger"],
            summary=event.get("summary"),
            tokens_before=event.get("tokens_before"),
            tokens_after=event.get("tokens_after"),
        )
        for event in extra.get("compactions", [])
    ]
    gaps = [ObservationGap(code="mcp_server_skipped", detail=name) for name in extra.get("skipped_servers", [])]
    for field in ("usage", "id"):
        if any(not call.get(field) for call in extra["calls"]):
            gaps.append(ObservationGap(code="observation_capture_failed", detail=f"Missing policy response {field}"))
    return AgentObservationBundle(source="react_toolbelt", records=[invocation, *tools, *compactions], gaps=gaps)
