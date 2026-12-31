# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tool spans and metrics derived from a finished rollout's v2 trajectory record.

Nothing is measured again: each tool execution the harness recorded becomes a `gym.tool` span under the rollout's
dispatch span, and a count and duration in the tool metrics. A span needs both recorded endpoints and a duration
needs a recorded duration; a missing one is left out, never written as zero.
"""

import logging
from typing import TYPE_CHECKING, Any, Mapping, Optional

from nemo_gym.core.operation_timing import OperationTiming
from nemo_gym.trajectory.trajectory_record import NG_TRAJECTORY_KEY, TrajectoryToolCall


if TYPE_CHECKING:
    from opentelemetry.trace import SpanContext


logger = logging.getLogger(__name__)

TOOL_SPAN_NAME = "gym.tool"
# The boundary a span takes its endpoints from, when a tool has several: the closest to the execution itself first.
_SPAN_BOUNDARY_ORDER = ("executor", "lifecycle", "transcript", "event_receipt")


def _span_timing(tool: TrajectoryToolCall) -> Optional[OperationTiming]:
    timed = [timing for timing in tool.timings if timing.started_at is not None and timing.completed_at is not None]
    return min(timed, key=lambda timing: _SPAN_BOUNDARY_ORDER.index(timing.boundary), default=None)


def _tool_calls(result: Mapping[str, Any]) -> list[TrajectoryToolCall]:
    trajectory = result.get(NG_TRAJECTORY_KEY)
    if not isinstance(trajectory, Mapping) or trajectory.get("schema_version") != "2.0":
        return []
    return [TrajectoryToolCall.model_validate(tool) for tool in trajectory.get("tool_calls") or []]


def record_tool_telemetry(result: Mapping[str, Any], dispatch_span_context: Optional["SpanContext"]) -> None:
    """Count a finished rollout's tool executions and, under its dispatch span, emit one span each.

    A tool whose recorded parent is another tool goes under that tool's span; parents are emitted first, and the
    record guarantees there are no cycles. Never raises: telemetry must not fail a rollout.
    """
    from nemo_gym.telemetry.gym_metrics import record_tool_call

    try:
        tools = _tool_calls(result)
        for tool in tools:
            record_tool_call(
                tool.tool_name,
                status=tool.status,
                durations={timing.boundary: timing.duration_ms for timing in tool.timings},
            )
        if dispatch_span_context is not None:
            trajectory = result.get(NG_TRAJECTORY_KEY) or {}
            rollout_id = trajectory.get("capture_key") or trajectory.get("rollout_id")
            if tools:
                _emit_tool_spans(tools, dispatch_span_context, rollout_id=rollout_id)
            if trajectory.get("model_calls"):
                _emit_model_spans(trajectory, dispatch_span_context, rollout_id=rollout_id)
    except Exception:
        logger.debug("Could not record tool telemetry.", exc_info=True)


def _emit_model_spans(trajectory: Mapping[str, Any], parent: "SpanContext", *, rollout_id: str | None) -> None:
    """Report captured request endpoints and upstream accounting even after the HTTP handler returned."""
    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import NonRecordingSpan, set_span_in_context

    from nemo_gym.telemetry._fallbacks import is_span_group_enabled, safe_set_span_attributes
    from nemo_gym.telemetry.span_groups import GymSpanGroup

    if not is_span_group_enabled(GymSpanGroup.MODEL_CALL):
        return
    tracer = otel_trace.get_tracer(__name__)
    context = set_span_in_context(NonRecordingSpan(parent))
    for call in trajectory["model_calls"]:
        start, end = call.get("started_at"), call.get("completed_at")
        if start is None or end is None or end < start:
            continue
        metadata = call.get("response_metadata") or {}
        usage = call.get("token_stats") or {}
        attempts = [op["http_attempts"] for op in metadata.get("model_operations") or [] if op.get("http_attempts")]
        attributes = {
            "nemo.gym.rollout.id": rollout_id,
            "nemo.gym.model.call_id": call.get("model_call_id"),
            "nemo.gym.model.agent_instance": call.get("agent_instance"),
            "nemo.gym.model.duration_ms": call.get("duration_ms")
            if call.get("duration_ms") is not None
            else (end - start) * 1000,
            "nemo.gym.model.ttft_ms": metadata.get("latency_ttft_ms"),
            "http.response.status_code": metadata.get("status_code"),
            "nemo.gym.model.upstream_status_code": metadata.get("upstream_status_code"),
            "nemo.gym.model.retries_total": sum(count - 1 for count in attempts) if attempts else None,
            "gen_ai.usage.input_tokens": usage.get("prompt_tokens"),
            "gen_ai.usage.output_tokens": usage.get("completion_tokens"),
        }
        span = tracer.start_span("gym.model.capture", context=context, start_time=int(start * 1e9))
        safe_set_span_attributes(span, {key: value for key, value in attributes.items() if value is not None})
        span.end(end_time=int(end * 1e9))


def _emit_tool_spans(
    tools: list[TrajectoryToolCall], dispatch_span_context: "SpanContext", *, rollout_id: str | None
) -> None:
    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import NonRecordingSpan, set_span_in_context

    from nemo_gym.telemetry._fallbacks import safe_set_span_attributes
    from nemo_gym.telemetry.gym_metrics import tool_span_attributes

    tracer = otel_trace.get_tracer("nemo.gym")
    # A span id is unique within its agent instance, and a parent is resolved within the same instance.
    by_key = {(tool.agent_instance, tool.span_id): tool for tool in tools if tool.span_id}
    # The span context each tool's children go under: its own span, or its nearest emitted ancestor's.
    emitted: dict[tuple, "SpanContext"] = {}

    def emit(tool: TrajectoryToolCall, parent: "SpanContext") -> Optional["SpanContext"]:
        timing = _span_timing(tool)
        if timing is None:
            return None
        span = tracer.start_span(
            TOOL_SPAN_NAME,
            context=set_span_in_context(NonRecordingSpan(parent)),
            start_time=int(timing.started_at * 1e9),
        )
        attributes = tool_span_attributes(tool, timing)
        if rollout_id:
            attributes["nemo.gym.rollout.id"] = rollout_id
        if timing.duration_ms is not None:
            attributes["nemo.gym.tool.duration_ms"] = timing.duration_ms
        if tool.failure_id:
            attributes["nemo.gym.tool.failure_id"] = tool.failure_id
        safe_set_span_attributes(span, attributes)
        span.end(end_time=int(timing.completed_at * 1e9))
        return span.get_span_context()

    for tool in tools:
        # Walk up to the nearest ancestor already emitted (iteratively: chains can be long), then emit downwards.
        chain, seen, current = [], set(), tool
        while current is not None:
            key = (current.agent_instance, current.span_id)
            if current.span_id and (key in emitted or key in seen):
                break
            chain.append(current)
            seen.add(key)
            current = by_key.get((current.agent_instance, current.parent_span_id)) if current.parent_span_id else None
        parent = dispatch_span_context
        if current is not None:
            parent = emitted.get((current.agent_instance, current.span_id), dispatch_span_context)
        for link in reversed(chain):
            # A tool without endpoints has no span; its children go under its nearest emitted ancestor instead,
            # the same whichever order the record lists them in.
            parent = emit(link, parent) or parent
            if link.span_id:
                emitted[(link.agent_instance, link.span_id)] = parent
