# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read exact tool identities and model-visible results from a Codex CLI session record."""

import json
import logging
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import JsonValue, TypeAdapter, ValidationError

from nemo_gym.agents import served_reply_id
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    NeMoGymResponseInputItem,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseUsage,
)
from nemo_gym.trajectory import (
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ModelCallRef,
    ObservationGap,
    ToolCallObservation,
    TrajectoryRecord,
    TrajectoryTurn,
    normalize_operation_timing,
    tool_attempt_id,
)


# Compaction format compatibility: tested with Codex 0.144.4.
# This covers native compacted records and summary wrappers here, plus request
# metadata and completed SSE responses in sandbox_launcher.mjs; revalidate them together.
# Source: https://github.com/openai/codex/tree/rust-v0.144.4/codex-rs/core/src
# (compact.rs and responses_metadata.rs).
# The prefix below wraps the persisted summary. Strip it only after a structured
# compacted event; helper requests are identified separately by native metadata.
_COMPACTION_PREFIX = (
    "Another language model started to solve this problem and produced a summary of its thinking process. "
    "You also have access to the state of the tools that were used by that language model. "
    "Use this to build on the work that has already been done and avoid duplicating work. "
    "Here is the summary produced by the other language model, use the information in this summary "
    "to assist with your own analysis:\n"
)


_ITEM = TypeAdapter(NeMoGymResponseInputItem)
LOG = logging.getLogger(__name__)
TESTED_CODEX_VERSION = "0.144.4"
# Codex writes U+2028 and similar unescaped inside JSON strings, so str.splitlines() would cut a record in two.
_LINE_END = re.compile(r"\r\n|\n|\r")


def _jsonl_lines(text: str) -> list[str]:
    """Split session records as the sandbox snapshot does: only \\n, \\r\\n and \\r end a line."""
    lines = _LINE_END.split(text)
    if lines[-1] == "":
        lines.pop()
    return lines


def _token_usage(payload: dict) -> NeMoGymResponseUsage | None:
    # A token_count with info=null is a rate-limit update, not a new usage snapshot.
    info = payload["info"]
    if info is None:
        return None
    usage = info["total_token_usage"]
    if any(type(usage[key]) is not int or usage[key] < 0 for key in ("input_tokens", "output_tokens", "total_tokens")):
        raise ValueError("invalid Codex token totals")
    cached = usage.get("cached_input_tokens")
    reasoning = usage.get("reasoning_output_tokens")
    return NeMoGymResponseUsage(
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        total_tokens=usage["total_tokens"],
        input_tokens_details=NeMoGymResponseInputTokensDetails(
            cached_tokens=cached if type(cached) is int and cached > 0 else None
        ),
        output_tokens_details=NeMoGymResponseOutputTokensDetails(
            reasoning_tokens=reasoning if type(reasoning) is int and reasoning > 0 else None
        ),
    )


def parse_codex_usage(transcript: str | None) -> NeMoGymResponseUsage | None:
    """Read the latest native cumulative totals when a failed turn omits CLI usage.

    These totals already include cached input and reasoning output. As in the CLI
    parser, zero detail counters cannot distinguish absent provider measurements.
    """
    for line in reversed(_jsonl_lines(transcript or "")):
        usage_record = False
        try:
            event = json.loads(line)
            if event["type"] != "event_msg" or event["payload"]["type"] != "token_count":
                continue
            usage_record = True
            usage = _token_usage(event["payload"])
            if usage is not None:
                return usage
        except (ValueError, TypeError, KeyError):
            if usage_record:
                LOG.warning("Codex token usage unavailable: unsupported token_count record")
                return None  # An older total would silently undercount the failed turn.
            continue
    return None


def read_codex_observations(
    home: Path,
    invocation_id: str,
    *,
    returncode: int | None,
    timed_out: bool,
    agent_instance: str | None = None,
    clock_domain: str | None = None,
    observation_schema_version: Literal["1.0", "2.0"] = "1.0",
) -> AgentObservationBundle:
    """Use native call IDs; never join CLI display item IDs to calls by ordering."""
    files = sorted(home.glob("sessions/**/*.jsonl"))
    return parse_codex_observations(
        "\n".join(line for path in files for line in _jsonl_lines(path.read_text(errors="replace")))
        if files
        else None,
        invocation_id,
        returncode=returncode,
        timed_out=timed_out,
        agent_instance=agent_instance,
        clock_domain=clock_domain,
        observation_schema_version=observation_schema_version,
    )


def _session_transcripts(transcript: str | None) -> list[tuple[dict, str]] | None:
    sessions = []
    metadata = None
    lines = []
    for line in _jsonl_lines(transcript or ""):
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if isinstance(event, dict) and event.get("type") == "session_meta":
            if metadata is not None:
                sessions.append((metadata, "\n".join(lines)))
            elif lines:
                return None  # No reliable boundary for the preceding records.
            metadata = event.get("payload")
            if not isinstance(metadata, dict) or not isinstance(metadata.get("id"), str) or not metadata["id"]:
                return None
            lines = []
        lines.append(line)
    if metadata is not None:
        sessions.append((metadata, "\n".join(lines)))
    return sessions


def _parent_thread(metadata: dict) -> str | None:
    source = metadata.get("source")
    if isinstance(source, dict):
        subagent = source.get("subagent")
        spawn = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
        if isinstance(spawn, dict) and isinstance(spawn.get("parent_thread_id"), str):
            return spawn["parent_thread_id"]
    return None


def _native_message_texts(messages: list[dict]) -> list[str] | None:
    texts = []
    for message in messages:
        parts = message.get("content")
        if not isinstance(parts, list) or any(
            not isinstance(part, dict) or not isinstance(part.get("text"), str) for part in parts
        ):
            return None
        texts.append("".join(part["text"] for part in parts))
    return texts


def terminal_message_id(transcript: str | None, *, rendered_messages: list[str]) -> str | None:
    """The provider message ID retained by the root session, excluding child rollouts.

    Codex 0.144.4 records OutputItemDone's ResponseItem in its native rollout
    (core/src/stream_events_utils.rs at 8c68d4c87dc54d38861f5114e920c3de2efa5876).
    CLI presentation IDs are a different namespace and cannot establish this join.
    """
    sessions = _session_transcripts(transcript)
    if not sessions or len({metadata["id"] for metadata, _ in sessions}) != len(sessions):
        return None
    roots = [text for metadata, text in sessions if _parent_thread(metadata) is None]
    if len(roots) != 1:
        return None
    messages = []
    for line in _jsonl_lines(roots[0]):
        try:
            event = json.loads(line)
        except ValueError:
            return None
        if not isinstance(event, dict):
            return None
        item = event.get("payload")
        if event.get("type") == "response_item" and isinstance(item, dict):
            if item.get("type") == "message" and item.get("role") == "assistant":
                messages.append(item)
    # Native identity chooses the provider reply. This comparison only rejects
    # a stale/truncated CLI stream that did not render that same root history.
    if not rendered_messages or _native_message_texts(messages) != rendered_messages:
        return None
    final = messages[-1] if messages else {}
    identity = final.get("id")
    if not isinstance(identity, str) or not identity or final.get("phase") not in (None, "final_answer"):
        return None
    return identity if sum(message.get("id") == identity for message in messages) == 1 else None


def codex_kept_trajectory(
    transcript: str | None,
    *,
    task_id: str,
    capture_key: str,
    model_ref: ModelServerRef,
    observations: AgentObservationBundle,
    rendered_messages: list[str] | None,
    model_attempts: list[dict],
) -> TrajectoryRecord:
    """Group kept output items through exact IDs delivered by the configured model proxy."""
    trajectory = TrajectoryRecord(
        schema_version=observations.schema_version,
        task_id=task_id,
        rollout_id=capture_key,
        invocations=[record for record in observations.records if isinstance(record, AgentInvocation)],
    )
    sessions = _session_transcripts(transcript)
    roots = [metadata["id"] for metadata, _ in sessions or [] if metadata.get("source") in ("exec", "cli")]
    if len(roots) != 1 or len({metadata["id"] for metadata, _ in sessions or []}) != len(sessions or []):
        trajectory.gaps.append(ObservationGap(code="turn_invocation_unavailable"))
        return trajectory
    root = roots[0]
    parents = {metadata["id"]: _parent_thread(metadata) for metadata, _ in sessions}
    parsed = []
    for metadata, text in sessions:
        native_owner = metadata["id"]
        ancestor, visited = native_owner, set()
        while ancestor != root and ancestor in parents and ancestor not in visited:
            visited.add(ancestor)
            ancestor = parents[ancestor]
        if ancestor != root:
            trajectory.gaps.append(ObservationGap(code="turn_invocation_unavailable"))
            continue
        owner = capture_key if native_owner == root else f"{capture_key}.{native_owner}"
        records = []
        for line in _jsonl_lines(text):
            try:
                event = json.loads(line)
            except ValueError:
                trajectory.gaps.append(
                    ObservationGap(code="turn_model_call_evidence_unavailable", invocation_id=owner)
                )
                continue
            if not isinstance(event, dict):
                continue
            payload = event.get("payload")
            if (
                event.get("type") == "event_msg"
                and isinstance(payload, dict)
                and payload.get("type") == "thread_rolled_back"
            ):
                trajectory.gaps.append(ObservationGap(code="turn_history_unavailable", invocation_id=owner))
                return trajectory
            if event.get("type") != "response_item" or not isinstance(payload, dict):
                continue
            kind = payload.get("type")
            if kind == "message" and payload.get("role") != "assistant":
                continue
            if kind in (
                "additional_tools",
                "agent_message",
                "function_call_output",
                "custom_tool_call_output",
                "local_shell_call_output",
                "tool_search_output",
                "compaction",
                "compaction_summary",
                "compaction_trigger",
                "context_compaction",
            ):
                continue
            if kind not in (
                "message",
                "reasoning",
                "function_call",
                "custom_tool_call",
                "web_search_call",
                "local_shell_call",
                "tool_search_call",
                "image_generation_call",
            ):
                trajectory.gaps.append(ObservationGap(code="turn_output_unavailable", invocation_id=owner))
                continue
            records.append((event, payload))
        if native_owner == root:
            messages = [item for _, item in records if item.get("type") == "message"]
            if rendered_messages is None or _native_message_texts(messages) != rendered_messages:
                trajectory.gaps.append(ObservationGap(code="turn_output_unavailable", invocation_id=owner))
                return trajectory
        parsed.append((owner, records))
    if trajectory.gaps:
        owner = capture_key + ".unattributed"
        trajectory.invocations.append(AgentInvocation(invocation_id=owner))
        trajectory.turns.append(
            TrajectoryTurn(
                invocation_id=owner,
                task_id=task_id,
                rollout_id=capture_key,
                turn_no=1,
                timestamp=0.0,
                step_count=1,
            )
        )
    helpers = {
        ref.response_id
        for record in observations.records
        if isinstance(record, ContextCompactionObservation)
        for ref in record.model_calls
        if ref.model_ref == model_ref and ref.response_id
    }
    receipts = [
        attempt["reply"]
        for attempt in model_attempts
        if attempt.get("status") == 200
        and not attempt.get("transport_error")
        and isinstance(attempt.get("reply"), dict)
    ]
    turn_counts = Counter()
    for owner, records in parsed:
        by_call = {}
        for event, item in records:
            witnesses = []
            for field, kind in (("id", "item"), ("call_id", "tool")):
                identity = item.get(field)
                if isinstance(identity, str) and identity:
                    response_id = served_reply_id(receipts, identity=identity, kind=kind, invocation_id=owner)
                    witness = ModelCallRef(model_ref=model_ref, response_id=response_id) if response_id else None
                    witnesses.append(witness)
            ref = witnesses[0] if witnesses and all(value == witnesses[0] for value in witnesses) else None
            if ref is not None and ref.response_id in helpers:
                continue
            turn = by_call.get(ref.response_id) if ref is not None else None
            if turn is None:
                turn_counts[owner] += 1
                turn_no = turn_counts[owner]
                observed_at = _timestamp(event)
                turn = TrajectoryTurn(
                    invocation_id=owner,
                    task_id=task_id,
                    rollout_id=capture_key,
                    turn_no=turn_no,
                    timestamp=observed_at.timestamp() if observed_at else 0.0,
                    step_count=turn_no,
                    answer=[],
                    reasoning_content=[],
                    model_calls=[ref] if ref is not None else [],
                )
                trajectory.turns.append(turn)
                if ref is not None:
                    by_call[ref.response_id] = turn
            target = turn.reasoning_content if item.get("type") == "reasoning" else turn.answer
            target.append(item)
            if ref is None:
                trajectory.gaps.append(ObservationGap(code="turn_model_call_unavailable", invocation_id=owner))
    # Native item IDs choose membership. Complete output-item delivery intervals
    # order whole calls only when the intervals do not overlap.
    deliveries = defaultdict(list)
    ordinals = Counter()
    ends = {}
    for attempt in model_attempts:
        receipt = attempt.get("reply")
        if attempt.get("status") != 200 or attempt.get("transport_error") or not isinstance(receipt, dict):
            continue
        ordinal = receipt.get("ordinal")
        if (
            type(ordinal) is not int
            or ordinal < 1
            or not isinstance(receipt.get("response_id"), str)
            or not isinstance(receipt.get("invocation_id"), str)
        ):
            continue
        end = receipt.get("last_ordinal")
        if type(end) is not int or end < ordinal:
            continue
        ends[ordinal] = end
        deliveries[receipt.get("response_id"), receipt.get("invocation_id")].append(ordinal)
        ordinals[ordinal] += 1
    ordered = []
    for turn in trajectory.turns:
        receipt = deliveries.get((turn.model_calls[0].response_id, turn.invocation_id), []) if turn.model_calls else []
        if len(receipt) != 1 or ordinals[receipt[0]] != 1:
            # A gap alone does not make partial references inadmissible to consumers.
            # Retain the unresolved turn so selection cannot silently drop it.
            turn.model_calls = []
            trajectory.gaps.append(ObservationGap(code="turn_order_unavailable", invocation_id=turn.invocation_id))
        ordered.append((receipt[0] if len(receipt) == 1 else float("inf"), turn))
    previous = {}
    conflicting = set()
    intervals = sorted((start, ends[start], turn) for start, turn in ordered if turn.model_calls)
    for (left_start, left_end, left), (right_start, _, right) in zip(intervals, intervals[1:]):
        if right_start <= left_end:
            # Interleaved complete items do not define a whole-call return order.
            left.model_calls = []
            right.model_calls = []
            trajectory.gaps.append(ObservationGap(code="turn_order_unavailable"))
    for ordinal, turn in ordered:
        if turn.model_calls:
            if ordinal <= previous.get(turn.invocation_id, 0):
                conflicting.add(turn.invocation_id)
            previous[turn.invocation_id] = ordinal
    for _, turn in ordered:
        if turn.invocation_id in conflicting:
            turn.model_calls = []
            trajectory.gaps.append(ObservationGap(code="turn_order_unavailable", invocation_id=turn.invocation_id))
    trajectory.turns = [turn for _, turn in sorted(ordered, key=lambda pair: pair[0])]
    return trajectory


def _child_status(transcript: str) -> Literal["completed", "incomplete", "unknown"]:
    status = "unknown"
    for line in _jsonl_lines(transcript):
        try:
            event = json.loads(line)
            if event.get("type") != "event_msg":
                continue
            kind = event["payload"].get("type")
            if kind == "task_complete":
                status = "completed"
            elif kind in {"task_started", "turn_aborted"}:
                status = "incomplete"
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    return status


_CALL_RECORDS = {"function_call", "custom_tool_call", "web_search_call"}
_RESULT_RECORDS = {"function_call_output", "custom_tool_call_output"}


def _timestamp(event: dict) -> datetime | None:
    """An absent, malformed or zone-less record time is unknown, not the reader's local time."""
    try:
        observed_at = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
    except (TypeError, KeyError, AttributeError, ValueError):
        return None
    return observed_at if observed_at.tzinfo is not None else None


def _persisted_item_ids(lines: list[str]) -> set[str]:
    """Every call and item ID any persisted record uses, including records later in the stream."""
    reserved = set()
    for line in lines:
        try:
            event = json.loads(line)
            payload = event["payload"] if event["type"] == "response_item" else {}
        except (ValueError, TypeError, KeyError):
            continue
        if isinstance(payload, dict):
            reserved.update(payload[key] for key in ("id", "call_id") if isinstance(payload.get(key), str))
    return reserved


def _transcript_tools(
    attempts: list[dict], invocation_id: str, agent_instance: str | None, clock_domain: str | None
) -> tuple[list[ToolCallObservation], list[ObservationGap]]:
    """Persisted call/result records are transcript evidence, not executor or lifecycle timing.

    Codex 0.144.4 records no response ID, so the shared normalizer reports the missing model join.
    """
    tools, gaps = [], []
    producer_id = f"codex:{invocation_id}"
    for attempt in attempts:
        start, end = attempt["start"], attempt["end"]
        # Reversed endpoints are a clock discontinuity, not a negative native duration.
        duration = (end - start).total_seconds() * 1000 if start and end and end >= start else None
        timing, codes = normalize_operation_timing(
            boundary="transcript",
            timing_source="codex.response_item",
            clock_domain=clock_domain,
            started_at=start.timestamp() if start else None,
            completed_at=end.timestamp() if end else None,
            duration_ms=duration,
            duration_source="wall_clock" if duration is not None else None,
        )
        span_id = tool_attempt_id(producer_id=producer_id, invocation_id=invocation_id, operation_key=attempt["key"])
        tools.append(
            ToolCallObservation(
                invocation_id=invocation_id,
                agent_instance=agent_instance,
                tool_call_id=attempt["call_id"],
                native_tool_call_id=attempt["native"],
                span_id=span_id,
                producer_id=producer_id,
                tool_name=attempt["name"],
                timings=[timing] if timing is not None else [],
                status=attempt["status"],
                error_type=attempt["error_type"],
            )
        )
        codes += [code for code in attempt["gaps"] if code not in codes]
        if start is None:
            codes.append("tool_start_unavailable")
        if end is None:
            codes.append("tool_completion_unavailable")
        gaps.extend(
            ObservationGap(code=code, invocation_id=invocation_id, agent_instance=agent_instance, span_id=span_id)
            for code in codes
        )
        if attempt["status"] == "unknown":
            # The native ID keeps this gap identifiable after v1 projection drops span IDs.
            gaps.append(
                ObservationGap(
                    code="tool_outcome_unavailable",
                    invocation_id=invocation_id,
                    agent_instance=agent_instance,
                    span_id=span_id,
                    detail=attempt["native"],
                )
            )
    return tools, gaps


def _result_outcome(
    tool_name: str | None, output: object
) -> tuple[Literal["completed", "failed", "unknown"], str | None]:
    # Only the native execution envelope determines the exit code;
    # command stdout can itself contain arbitrary exit-code text.
    envelope = output.split("\nOutput:\n", 1)[0] if isinstance(output, str) else ""
    exit_code = re.search(r"^Process exited with code (-?\d+)$", envelope, re.MULTILINE)
    if tool_name == "exec_command" and exit_code:
        return ("completed", None) if int(exit_code[1]) == 0 else ("failed", "nonzero_exit")
    # Includes a command that returned a live session: that does not establish its process exited.
    return "unknown", None


def parse_codex_observations(
    transcript: str | None,
    invocation_id: str,
    *,
    returncode: int | None,
    timed_out: bool,
    status: Literal["completed", "failed", "incomplete", "unknown"] | None = None,
    error_type: str | None = None,
    gaps: list[ObservationGap] | None = None,
    agent_instance: str | None = None,
    clock_domain: str | None = None,
    observation_schema_version: Literal["1.0", "2.0"] = "1.0",
) -> AgentObservationBundle:
    """Keep Codex thread contexts separate and link children using session metadata."""
    sessions = _session_transcripts(transcript)
    roots = [meta["id"] for meta, _ in (sessions or []) if meta.get("source") in ("exec", "cli")]
    ids = [meta["id"] for meta, _ in (sessions or [])]
    if len(roots) != 1 or len(set(ids)) != len(ids):
        fallback_gaps = list(gaps or [])
        if (sessions is None or sessions) and not any(
            gap.code == "subagent_hierarchy_unavailable" for gap in fallback_gaps
        ):
            fallback_gaps.append(ObservationGap(code="subagent_hierarchy_unavailable"))
        return _parse_codex_transcript(
            transcript,
            invocation_id,
            returncode=returncode,
            timed_out=timed_out,
            status=status,
            error_type=error_type,
            gaps=fallback_gaps,
            agent_instance=agent_instance,
            clock_domain=clock_domain,
            observation_schema_version=observation_schema_version,
        )
    root = roots[0]
    names = {identity: invocation_id if identity == root else f"{invocation_id}.{identity}" for identity in ids}
    result = AgentObservationBundle(
        schema_version=observation_schema_version,
        source="codex",
        records=[],
        gaps=[gap for gap in (gaps or []) if gap.code != "subagent_hierarchy_unavailable"],
    )
    parents = {}
    for metadata, text in sessions:
        identity = metadata["id"]
        is_root = identity == root
        parent = _parent_thread(metadata)
        if not is_root and (parent not in names or parent == identity):
            result.gaps.append(ObservationGap(code="subagent_hierarchy_unavailable", invocation_id=names[identity]))
        parsed = _parse_codex_transcript(
            text,
            names[identity],
            returncode=returncode if is_root else None,
            timed_out=timed_out if is_root else False,
            status=status if is_root else _child_status(text),
            error_type=error_type if is_root else None,
            agent_instance=agent_instance,
            clock_domain=clock_domain,
            observation_schema_version=observation_schema_version,
        )
        invocation = next(record for record in parsed.records if isinstance(record, AgentInvocation))
        invocation.parent_invocation_id = names.get(parent) if not is_root else None
        parents[identity] = (parent, invocation)
        result.records.extend(parsed.records)
        result.gaps.extend(parsed.gaps)
    for identity, (parent, invocation) in parents.items():
        ancestor, visited = identity, set()
        while ancestor != root and ancestor in parents and ancestor not in visited:
            visited.add(ancestor)
            ancestor = parents[ancestor][0]
        if ancestor != root:
            invocation.parent_invocation_id = None
            result.gaps.append(ObservationGap(code="subagent_hierarchy_unavailable", invocation_id=names[identity]))
            continue
        if parent not in parents:
            continue
        conversation = parents[parent][1].conversation or []
        spawn_calls = {
            item.call_id for item in conversation if item.type == "function_call" and item.name == "spawn_agent"
        }
        matches = []
        for item in conversation:
            if (
                item.type != "function_call_output"
                or item.call_id not in spawn_calls
                or not isinstance(item.output, str)
            ):
                continue
            try:
                output = json.loads(item.output)
            except ValueError:
                continue
            if isinstance(output, dict) and output.get("agent_id") == identity:
                matches.append(item.call_id)
        if len(matches) == 1:
            invocation.spawned_by_tool_call_id = matches[0]
        else:
            result.gaps.append(
                ObservationGap(code="subagent_spawn_reference_unavailable", invocation_id=names[identity])
            )
    return result


def _parse_codex_transcript(
    transcript: str | None,
    invocation_id: str,
    *,
    returncode: int | None,
    timed_out: bool,
    status: Literal["completed", "failed", "incomplete", "unknown"] | None = None,
    error_type: str | None = None,
    gaps: list[ObservationGap] | None = None,
    agent_instance: str | None = None,
    clock_domain: str | None = None,
    observation_schema_version: Literal["1.0", "2.0"] = "1.0",
) -> AgentObservationBundle:
    """Parse one session's transcript, using the caller's final outcome and gaps when supplied.

    Written for and tested with the transcript format of Codex 0.144.4 (`TESTED_CODEX_VERSION`, the
    `codex_version` that `configs/codex_agent.yaml` pins). Recheck it when that pin changes.

    Schema 2.0 keeps one attempt per persisted call record. A request keeps its native call ID
    unless an earlier record used it; a reuse, or a result that no call can own, gets an ID derived
    from its record position that no persisted record or earlier allocation uses. Unlike
    OpenCode, Codex has no exact model-call join, so captured turns keep unproven native IDs that
    block the v1 projection from restoring qualified ones; qualifying only reuse keeps v1 native.
    A result closes the only open call with its native ID. A result for concurrent calls sharing
    that ID belongs to none of them; the group closes once it has had as many results as calls.
    """
    if observation_schema_version not in {"1.0", "2.0"}:
        raise ValueError("observation_schema_version must be 1.0 or 2.0")
    qualified = observation_schema_version == "2.0"
    conversation = []
    compactions = []
    tools = {}
    patch_outcomes = {}
    gaps = list(gaps or [])
    attempts = []
    open_calls = defaultdict(lambda: {"calls": [], "results": 0})
    used_call_ids = set()
    lines = _jsonl_lines(transcript or "")
    reserved_ids = _persisted_item_ids(lines) if qualified else set()

    def record_id(native: str, index: int) -> str:
        """A replay-stable ID that no persisted record or earlier allocation uses."""
        candidate, suffix = f"{native}:record-{index}", 0
        while candidate in reserved_ids:
            suffix += 1
            candidate = f"{native}:record-{index}.{suffix}"
        reserved_ids.add(candidate)
        return candidate

    # A record that could not be read may have been a tool call, unless it is a native event (token usage, a patch
    # outcome): then the tool history read is not complete, and its timing is unknown.
    tool_history_complete = True
    for index, line in enumerate(lines):
        native_event = False
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("expected a Codex CLI session record")
            if event.get("type") == "event_msg":
                native_event = True
                payload = event.get("payload") or {}
                if not isinstance(payload, dict):
                    raise ValueError("expected a native event payload")
                if payload.get("type") == "token_count":
                    _token_usage(payload)
                if payload.get("type") == "patch_apply_end" and type(payload.get("success")) is bool:
                    patch_outcomes.setdefault(payload["call_id"], []).append(payload["success"])
                continue
            if event.get("type") == "compacted":
                native_event = True
                message = event["payload"]["message"]
                if not isinstance(message, str) or not message.startswith(_COMPACTION_PREFIX):
                    raise ValueError("unsupported Codex compaction summary")
                compactions.append(
                    ContextCompactionObservation(
                        invocation_id=invocation_id,
                        observed_at=datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).timestamp(),
                        trigger="automatic",
                        outcome="completed",
                        summary=message.removeprefix(_COMPACTION_PREFIX),
                    )
                )
                continue
            if event.get("type") != "response_item":
                if event.get("type") not in {"session_meta", "turn_context", "compacted", "world_state"}:
                    raise ValueError("unsupported Codex session record type")
                continue
            item = dict(event["payload"])
            item.pop("internal_chat_message_metadata_passthrough", None)
            parsed = _ITEM.validate_python(item)
            if not qualified:
                timestamp = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).timestamp()
            conversation.append(parsed)
        except (ValueError, TypeError, KeyError, ValidationError):
            gaps.append(ObservationGap(code="agent_artifact_record_unparseable", invocation_id=invocation_id))
            tool_history_complete = tool_history_complete and native_event
            continue
        kind = item.get("type")
        if qualified and kind in _CALL_RECORDS | _RESULT_RECORDS:
            # Validation requires these IDs, so every tool record here has a native identity.
            native = item["id"] if kind == "web_search_call" else item["call_id"]
            observed_at = _timestamp(event)
            group = open_calls[native]
            if kind in _RESULT_RECORDS and len(group["calls"]) > 1:
                # A fresh result ID attaches to no attempt, in the group or elsewhere.
                conversation[-1] = parsed.model_copy(update={"call_id": record_id(native, index)})
                group["results"] += 1
                for attempt in group["calls"]:
                    attempt["status"], attempt["error_type"] = "unknown", None
                    if "tool_output_ambiguous" not in attempt["gaps"]:
                        attempt["gaps"].append("tool_output_ambiguous")
                if group["results"] >= len(group["calls"]):
                    del open_calls[native]
                continue
            if kind in _RESULT_RECORDS and group["calls"]:
                attempt = open_calls.pop(native)["calls"][0]
            else:
                # Persisted record position is stable on replay; native IDs can repeat across responses.
                # A hosted search has no call_id; its item ID is its conversation identity, which the
                # shared v1 projection cannot rename, so it stays native.
                call_id = native
                if kind != "web_search_call" and native in used_call_ids:
                    call_id = record_id(native, index)
                used_call_ids.add(native)
                attempt = {
                    "key": f"record:{index}",
                    "native": native,
                    "call_id": call_id,
                    "name": "web_search" if kind == "web_search_call" else item.get("name"),
                    "start": None,
                    "end": None,
                    "status": "incomplete",
                    "error_type": None,
                    "gaps": [],
                }
                attempts.append(attempt)
            if kind == "web_search_call":
                # Hosted search persists one record after it finishes; its request time is unknown.
                if item.get("status") in {"completed", "failed"}:
                    attempt["status"], attempt["end"] = item["status"], observed_at
                continue
            if kind in _CALL_RECORDS:
                attempt["start"] = observed_at
                group["calls"].append(attempt)
            else:
                # A result without its call record still keeps its known completion endpoint.
                attempt["end"] = observed_at
                attempt["status"], attempt["error_type"] = _result_outcome(attempt["name"], item.get("output"))
            # Through a Gym model server the item ID repeats the call ID; it is renamed with it.
            rename = {"call_id": attempt["call_id"]} | ({"id": attempt["call_id"]} if item.get("id") == native else {})
            conversation[-1] = parsed.model_copy(update=rename)
            continue
        if item.get("type") in {"function_call", "custom_tool_call"}:
            tools[item["call_id"]] = ToolCallObservation(
                invocation_id=invocation_id,
                tool_call_id=item["call_id"],
                tool_name=item["name"],
                started_at=timestamp,
                timing_source="artifact",
                status="incomplete",
            )
        elif item.get("type") == "web_search_call":
            tools[item["id"]] = ToolCallObservation(
                invocation_id=invocation_id,
                tool_call_id=item["id"],
                tool_name="web_search",
                status=item["status"] if item["status"] in {"completed", "failed"} else "incomplete",
                completed_at=timestamp if item["status"] in {"completed", "failed"} else None,
                timing_source="artifact",
            )
        elif item.get("type") in {"function_call_output", "custom_tool_call_output"} and item.get("call_id") in tools:
            tool = tools[item["call_id"]]
            tool.completed_at = max(timestamp, tool.started_at)
            tool.duration_ms = (tool.completed_at - tool.started_at) * 1000
            tool.status, tool.error_type = _result_outcome(tool.tool_name, item.get("output"))
    # Patch success is in native execution events, not in the model-visible output text.
    for tool in tools.values():
        if tool.tool_name == "apply_patch" and tool.tool_call_id in patch_outcomes:
            tool.status = "completed" if patch_outcomes[tool.tool_call_id][-1] else "failed"
            tool.error_type = "tool_error" if tool.status == "failed" else None
        if tool.status == "unknown":
            gaps.append(
                ObservationGap(code="tool_outcome_unavailable", invocation_id=invocation_id, detail=tool.tool_call_id)
            )
    native_ids = Counter(attempt["native"] for attempt in attempts)
    for attempt in attempts:
        # Events carry only the native call ID, so they classify a patch only when that ID is unique.
        # A spawned agent's fork copies parent events (not tool records) into its own session file,
        # so identical copies agree; conflicting outcomes leave the patch unknown.
        outcomes = set(patch_outcomes.get(attempt["native"], []))
        if attempt["name"] == "apply_patch" and native_ids[attempt["native"]] == 1 and len(outcomes) == 1:
            succeeded = next(iter(outcomes))
            attempt["status"], attempt["error_type"] = ("completed", None) if succeeded else ("failed", "tool_error")
    if qualified:
        transcript_tools, transcript_gaps = _transcript_tools(attempts, invocation_id, agent_instance, clock_domain)
        tools = {tool.span_id: tool for tool in transcript_tools}
        gaps.extend(transcript_gaps)
    if not tool_history_complete:
        gaps.append(ObservationGap(code="tool_timing_unavailable", invocation_id=invocation_id))
    if transcript is None:
        gaps.append(ObservationGap(code="agent_artifact_unavailable", invocation_id=invocation_id))
    if status is None:
        status = "incomplete" if timed_out else "completed" if returncode == 0 else "failed"
    return AgentObservationBundle(
        schema_version=observation_schema_version,
        source="codex",
        records=[
            AgentInvocation(
                invocation_id=invocation_id,
                agent_instance=agent_instance if qualified else None,
                conversation=conversation,
                status=status,
                error_type=error_type,
            ),
            *tools.values(),
            *compactions,
        ],
        gaps=gaps,
    )


def associate_codex_compaction_calls(
    bundle: AgentObservationBundle,
    attempts: list[dict[str, JsonValue]],
    *,
    model_ref: ModelServerRef | None,
) -> AgentObservationBundle:
    """Attach session-local helper identities before returning the agent's bundle.

    The session transport records only completed responses to explicit compaction
    requests. The native compacted event must independently confirm the summary.
    """
    result = bundle.model_copy(deep=True)
    events = [record for record in result.records if isinstance(record, ContextCompactionObservation)]
    invocations = [record for record in result.records if isinstance(record, AgentInvocation)]
    previous_refs = [ref for event in events for ref in event.model_calls]
    for invocation in invocations:
        invocation.model_calls = [ref for ref in invocation.model_calls if ref not in previous_refs]
    result.gaps = [gap for gap in result.gaps if gap.code != "compaction_model_call_reference_unavailable"]
    helpers = []
    for attempt in attempts:
        helper = attempt.get("compaction_response")
        if (
            attempt.get("status") == 200
            and not attempt.get("transport_error")
            and isinstance(helper, dict)
            and isinstance(helper.get("response_id"), str)
            and helper["response_id"]
            and isinstance(helper.get("summary"), str)
        ):
            helpers.append(helper)
    candidates = [
        [i for i, helper in enumerate(helpers) if event.summary and helper["summary"] == event.summary]
        for event in events
    ]
    counts = Counter(index for matches in candidates for index in matches)
    identities = Counter(helper["response_id"] for helper in helpers)
    for event, matches in zip(events, candidates):
        event.model_calls = []
        owners = [inv for inv in invocations if inv.invocation_id == event.invocation_id]
        if model_ref is not None and len(matches) == 1 and counts[matches[0]] == 1 and len(owners) == 1:
            helper = helpers[matches[0]]
            if identities[helper["response_id"]] == 1:
                reference = ModelCallRef(model_ref=model_ref, response_id=helper["response_id"])
                event.model_calls = [reference]
                if reference not in owners[0].model_calls:
                    owners[0].model_calls.append(reference)
                continue
        result.gaps.append(
            ObservationGap(code="compaction_model_call_reference_unavailable", invocation_id=event.invocation_id)
        )
    return result
