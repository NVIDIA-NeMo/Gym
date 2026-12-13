# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timezone
from io import StringIO
from math import isfinite
from pathlib import Path
from typing import Any

from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponseInputItem, NeMoGymResponseUsage
from nemo_gym.trajectory import (
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ModelCallRecord,
    ModelCallRef,
    ObservationGap,
    ToolCallObservation,
    join_agent_model_calls,
)


OpenClawSessionTree = list[tuple[str, str | None, list[dict[str, Any]]]]
OPENCLAW_OBSERVATION_SOURCE = "openclaw"


def openclaw_subagent_session_id(root_session_id: str) -> str:
    """The client session ID that the model calls of a root session's sub-agents carry."""
    return f"{root_session_id}-subagents"


_MILLISECOND_EPOCH_THRESHOLD = 100_000_000_000


def parse_openclaw_session_events(session_text: str) -> list[dict[str, Any]]:
    """Read JSONL records without splitting on Unicode separators inside JSON strings."""
    events = []
    for record in StringIO(session_text):
        line = record.removesuffix("\n").removesuffix("\r")
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            event = {"raw": line}
        events.append(event if isinstance(event, dict) else {"raw": line})
    return events


def discover_openclaw_session_tree(
    agents_root: Path,
    root_session_id: str,
) -> tuple[OpenClawSessionTree, list[ObservationGap]]:
    """Read exact retained-session lineage from OpenClaw's session stores."""
    agents_root = agents_root.resolve()
    stores = sorted(
        store
        for store in agents_root.glob("*/sessions/sessions.json")
        if not store.is_symlink() and store.resolve().is_relative_to(agents_root)
    )
    if not stores:
        return [], [ObservationGap(code="subagent_hierarchy_unavailable")]

    entries: dict[str, tuple[dict[str, Any], Path]] = {}
    duplicate_keys: set[str] = set()
    gaps: list[ObservationGap] = []
    incomplete = False
    for store in stores:
        try:
            data = json.loads(store.read_text())
        except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
            incomplete = True
            gaps.append(ObservationGap(code="agent_session_store_unreadable"))
            continue
        if not isinstance(data, dict):
            incomplete = True
            gaps.append(ObservationGap(code="agent_session_store_unreadable"))
            continue
        for session_key, entry in data.items():
            if not isinstance(session_key, str) or not isinstance(entry, dict):
                incomplete = True
                gaps.append(ObservationGap(code="agent_session_entry_unparseable"))
                continue
            if session_key in entries or session_key in duplicate_keys:
                incomplete = True
                gaps.append(ObservationGap(code="agent_session_identity_ambiguous", detail=session_key))
                entries.pop(session_key, None)
                duplicate_keys.add(session_key)
                continue
            entries[session_key] = (entry, store.parent)

    roots = [key for key, (entry, _) in entries.items() if entry.get("sessionId") == root_session_id]
    if len(roots) != 1:
        gaps.append(
            ObservationGap(
                code="subagent_hierarchy_unavailable",
                detail="root_session_not_found" if not roots else "root_session_ambiguous",
            )
        )
        return [], gaps

    root = roots[0]
    selected = {root}
    reported_parent_conflicts: set[str] = set()
    parents: dict[str, str | None] = {root: None}
    changed = True
    while changed:
        changed = False
        for key, (entry, _) in entries.items():
            if key in selected or key in reported_parent_conflicts:
                continue
            spawned_by = entry.get("spawnedBy")
            parent_key = entry.get("parentSessionKey")
            if spawned_by and parent_key and spawned_by != parent_key:
                if spawned_by in selected or parent_key in selected:
                    incomplete = True
                    gaps.append(
                        ObservationGap(
                            code="subagent_parent_ambiguous",
                            invocation_id=key,
                        )
                    )
                    reported_parent_conflicts.add(key)
                continue
            parent = spawned_by or parent_key
            if isinstance(parent, str) and parent in selected:
                selected.add(key)
                parents[key] = parent
                changed = True

    ordered = [root]
    while len(ordered) < len(selected):
        children = sorted(key for key in selected - set(ordered) if parents.get(key) in ordered)
        if not children:
            incomplete = True
            break
        ordered.extend(children)

    sessions: OpenClawSessionTree = []
    for key in ordered:
        entry, directory = entries[key]
        session_id = entry.get("sessionId")
        candidates: list[Path] = []
        session_file = entry.get("sessionFile")
        if isinstance(session_file, str) and session_file:
            candidates.append(directory / Path(session_file).name)
        if isinstance(session_id, str) and session_id:
            candidates.append(directory / f"{session_id}.jsonl")
        path = next(
            (
                candidate
                for candidate in candidates
                if candidate.is_file()
                and not candidate.is_symlink()
                and candidate.resolve().is_relative_to(agents_root)
            ),
            None,
        )
        events = parse_openclaw_session_events(path.read_text(errors="replace")) if path is not None else []
        if path is None:
            incomplete = True
            gaps.append(
                ObservationGap(
                    code="agent_transcript_unavailable",
                    invocation_id=key,
                    detail=session_id if isinstance(session_id, str) else None,
                )
            )
        sessions.append((key, parents[key], events))

    if incomplete:
        gaps.append(ObservationGap(code="subagent_hierarchy_incomplete"))
    return sessions, gaps


def openclaw_own_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a session's transcript events without the entries it copied from the session it was forked from.

    A sub-agent spawned with ``context="fork"`` starts its transcript with a copy of its parent's entries, and its
    header's ``inheritedThrough`` (OpenClaw 2026.11.5) names the last of them: the entries on the path to each
    named entry are copies. They stay in its conversation; its model calls, tool executions, context compactions,
    spawns and usage are those of its own entries.
    """
    through = next((event.get("inheritedThrough") for event in events if event.get("type") == "session"), None)
    path = {event["id"]: event.get("parentId") for event in events if isinstance(event.get("id"), str)}
    copied: set[str] = set()
    for entry_id in through if isinstance(through, list) else []:
        while isinstance(entry_id, str) and entry_id in path and entry_id not in copied:
            copied.add(entry_id)
            entry_id = path[entry_id]
    return [event for event in events if event.get("type") == "session" or event.get("id") not in copied]


def openclaw_model_call_messages(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the transcript's assistant messages that record a model call."""
    return [
        event["message"]
        for event in events
        if event.get("type") == "message"
        and isinstance(event.get("message"), dict)
        and event["message"].get("role") == "assistant"
        # The pinned CLI can append a synthetic final-text mirror with
        # aggregate run usage and stopReason="stop". It is neither another
        # model call nor evidence that the underlying call succeeded.
        and event["message"].get("api") != "cli"
    ]


def openclaw_dropped_call_name(message: dict[str, Any]) -> str | None:
    """Return the tool's name when a tool result is the error for a call to a tool OpenClaw does not know.

    OpenClaw drops such a call from the assistant message it saves and keeps only this result, whose text is
    ``Tool <name> not found``. Any other result returns ``None``.
    """
    name = message.get("toolName")
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    if isinstance(content, list):
        text = "".join(
            block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
        )
    if isinstance(name, str) and name.strip() and text.strip() == f"Tool {name} not found":
        return name
    return None


def _spawned_sessions(events: Iterable[dict[str, Any]]) -> dict[str, str]:
    """Map each sub-agent session key that an accepted ``sessions_spawn`` result names to that tool call's ID."""
    spawned: dict[str, str] = {}
    for event in events:
        message = event.get("message")
        if event.get("type") != "message" or not isinstance(message, dict) or message.get("role") != "toolResult":
            continue
        content = message.get("content")
        for part in content if isinstance(content, list) else []:
            try:
                result = json.loads(part["text"])
                if result["status"] == "accepted" and isinstance(message.get("toolCallId"), str):
                    spawned.setdefault(result["childSessionKey"], message["toolCallId"])
            except (TypeError, KeyError, ValueError, RecursionError):
                continue
    return spawned


# How a sub-agent ended, by the stop reason of its last model call; any other reason does not say.
_STOP_REASON_STATUS = {"stop": "completed", "length": "incomplete", "error": "failed"}


def build_openclaw_observation_tree(
    sessions: Iterable[
        tuple[
            str,
            str | None,
            Iterable[NeMoGymResponseInputItem],
            Iterable[dict[str, Any]],
        ]
    ],
    *,
    model_ref: ModelServerRef | None = None,
    runtime_log: str = "",
    capture_correlated: bool = False,
) -> AgentObservationBundle:
    """Combine per-session observations after exact store-based lineage discovery.

    ``sessions`` lists parents first. A sub-agent names the ``sessions_spawn`` call that started it when its
    parent's own entries hold that call's accepted result, and its status is what the stop reason of its last own
    model call says. ``runtime_log`` is the root session's run log.
    """
    combined = AgentObservationBundle(source=OPENCLAW_OBSERVATION_SOURCE)
    spawned: dict[str, str] = {}
    owned_responses: set[str] = set()
    for invocation_id, parent_id, conversation, events in sessions:
        events = list(events)
        own_events = openclaw_own_events(events)
        spawned.update(_spawned_sessions(own_events))
        bundle = build_openclaw_observations(
            invocation_id,
            conversation,
            events,
            transcript_available=any(event.get("type") == "message" for event in events),
            prefer_openclaw_session_id=False,
            capture_correlated=capture_correlated,
            model_ref=model_ref,
            runtime_log=runtime_log if parent_id is None else "",
            own_events=own_events if len(own_events) < len(events) else None,
        )
        combined.gaps.extend(gap for gap in bundle.gaps if gap.code != "subagent_hierarchy_unavailable")
        invocation = next((record for record in bundle.records if isinstance(record, AgentInvocation)), None)
        if invocation is None:
            combined.gaps.append(
                ObservationGap(
                    code="agent_invocation_unavailable",
                    invocation_id=invocation_id,
                )
            )
            continue
        invocation.parent_invocation_id = parent_id
        # A transcript can repeat calls copied from its parent: the first invocation that names a call owns it.
        invocation.model_calls = [call for call in invocation.model_calls if call.response_id not in owned_responses]
        owned_responses.update(call.response_id for call in invocation.model_calls if call.response_id)
        combined.records.extend(bundle.records)
        if parent_id is not None:
            last_call = (openclaw_model_call_messages(own_events) or [{}])[-1]
            invocation.status = _STOP_REASON_STATUS.get(str(last_call.get("stopReason")), "unknown")
            invocation.spawned_by_tool_call_id = spawned.get(invocation_id)
            if invocation.spawned_by_tool_call_id is None:
                combined.gaps.append(
                    ObservationGap(
                        code="subagent_spawn_tool_unavailable",
                        invocation_id=invocation_id,
                    )
                )
    return combined


def _timestamp(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and isfinite(value) and value >= 0:
        # Current Unix timestamps are ~1e9 seconds or ~1e12 milliseconds.
        return float(value) / 1000 if value >= _MILLISECOND_EPOCH_THRESHOLD else float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).timestamp()
        except ValueError:
            return None
    return None


def _model_visible_tool_calls(
    conversation: Iterable[NeMoGymResponseInputItem],
) -> list[tuple[str, str | None]]:
    """Return model-visible call IDs and tool names."""

    def field(item: Any, name: str) -> Any:
        return item.get(name) if isinstance(item, dict) else getattr(item, name, None)

    return [
        (call_id, field(item, "name"))
        for item in conversation
        if field(item, "type") == "function_call" and isinstance((call_id := field(item, "call_id")), str) and call_id
    ]


def _has_conversation_branches(events: Iterable[dict[str, Any]]) -> bool:
    children: dict[str, int] = {}
    for event in events:
        parent_id = event.get("parentId")
        if isinstance(parent_id, str) and parent_id:
            children[parent_id] = children.get(parent_id, 0) + 1
    return any(count > 1 for count in children.values())


def build_openclaw_observations(
    invocation_id: str,
    conversation: Iterable[NeMoGymResponseInputItem],
    events: Iterable[dict[str, Any]],
    *,
    transcript_available: bool,
    prefer_openclaw_session_id: bool = True,
    capture_correlated: bool = False,
    model_ref: ModelServerRef | None = None,
    runtime_log: str = "",
    own_events: Iterable[dict[str, Any]] | None = None,
) -> AgentObservationBundle:
    """Build one session's observations from its conversation and transcript events.

    ``own_events`` are the events of a forked session that it did not copy from its parent (see
    ``openclaw_own_events``). The copies stay in the conversation; the model calls, tool executions and context
    compactions reported are those of its own events.
    """
    events = list(events)
    openclaw_session_id = next(
        (
            event.get("id")
            for event in events
            if isinstance(event, dict)
            and event.get("type") == "session"
            and isinstance(event.get("id"), str)
            and event["id"]
        ),
        None,
    )
    if prefer_openclaw_session_id:
        invocation_id = openclaw_session_id or invocation_id
    conversation = list(conversation)
    invocation = AgentInvocation(invocation_id=invocation_id, conversation=conversation)
    bundle = AgentObservationBundle(
        source=OPENCLAW_OBSERVATION_SOURCE,
        records=[invocation],
        gaps=[
            ObservationGap(code="subagent_hierarchy_unavailable"),
            *([] if capture_correlated else [ObservationGap(code="model_call_ownership_unavailable")]),
            ObservationGap(code="context_compaction_unavailable"),
        ],
    )
    if not transcript_available:
        bundle.gaps.append(ObservationGap(code="agent_transcript_unavailable"))
        return bundle

    visible_tools = _model_visible_tool_calls(conversation)
    if own_events is not None:
        # A fork's records come from its own events; the entries it copied only stay in its conversation.
        events = list(own_events)
        visible_tools = [
            (part["id"], part.get("name"))
            for message in openclaw_model_call_messages(events)
            for part in (message["content"] if isinstance(message.get("content"), list) else [])
            if isinstance(part, dict) and part.get("type") == "toolCall" and isinstance(part.get("id"), str)
        ]
        # The conversation gives the result of a call OpenClaw dropped its call back; the fork owns that call too.
        saved_calls = {call_id for call_id, _ in visible_tools}
        for event in events:
            message = event.get("message") if isinstance(event, dict) else None
            if not isinstance(message, dict) or event.get("type") != "message" or message.get("role") != "toolResult":
                continue
            call_id = message.get("toolCallId") or message.get("tool_call_id")
            tool_name = openclaw_dropped_call_name(message)
            if isinstance(call_id, str) and call_id not in saved_calls and tool_name is not None:
                saved_calls.add(call_id)
                visible_tools.append((call_id, tool_name))
    response_ids = list(
        dict.fromkeys(
            response_id
            for event in events
            if event.get("type") == "message"
            and isinstance((message := event.get("message")), dict)
            and message.get("role") == "assistant"
            and isinstance((response_id := message.get("responseId")), str)
            and response_id
        )
    )
    if model_ref is not None and response_ids:
        invocation.model_calls = [
            ModelCallRef(model_ref=model_ref, response_id=response_id) for response_id in response_ids
        ]
        bundle.gaps = [gap for gap in bundle.gaps if gap.code != "model_call_ownership_unavailable"]

    if _has_conversation_branches(events):
        bundle.gaps.append(
            ObservationGap(
                code="agent_conversation_branching_unavailable",
                invocation_id=invocation_id,
            )
        )

    bundle.gaps = [gap for gap in bundle.gaps if gap.code != "context_compaction_unavailable"]
    # Verified against OpenClaw 2026.6.11 (the adapter runtime pin). This is a
    # diagnostic log format, not a stable API; recheck it on runtime upgrades.
    # Unmatched logs leave the trigger unknown rather than assuming automatic.
    completed = re.findall(
        r"embedded run auto-compaction complete: runId=(\S+) reason=(?:overflow|threshold) "
        r"compactionCount=(\d+) willRetry=(?:true|false)",
        runtime_log,
    )
    compaction_count = sum(event.get("type") == "compaction" for event in events)
    automatic = (
        bool(completed)
        and len({run_id for run_id, _ in completed}) == 1
        and [int(count) for _, count in completed] == list(range(1, compaction_count + 1))
    )
    tool_counts = Counter(call_id for call_id, _ in visible_tools)
    tool_metadata = {call_id: tool_name for call_id, tool_name in visible_tools if tool_counts[call_id] == 1}
    for call_id, count in tool_counts.items():
        if count > 1:
            bundle.gaps.append(
                ObservationGap(
                    code="tool_call_identity_ambiguous",
                    invocation_id=invocation_id,
                    detail=call_id,
                )
            )
    tools: dict[str, ToolCallObservation] = {}

    for event in events:
        if not isinstance(event, dict) or "raw" in event:
            bundle.gaps.append(ObservationGap(code="agent_artifact_record_unparseable"))
            continue

        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        if event.get("type") == "message" and message.get("role") == "toolResult":
            call_id = message.get("toolCallId") or message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in tool_metadata or call_id in tools:
                bundle.gaps.append(
                    ObservationGap(
                        code="tool_result_unowned",
                        invocation_id=invocation_id,
                        detail=call_id if isinstance(call_id, str) else None,
                    )
                )
                continue

            tool_name = tool_metadata[call_id]
            tool = ToolCallObservation(
                invocation_id=invocation_id,
                tool_call_id=call_id,
                tool_name=tool_name,
            )
            details = message.get("details") if isinstance(message.get("details"), dict) else {}
            duration = details.get("durationMs")
            completed_at = _timestamp(message.get("timestamp"))
            if completed_at is None:
                completed_at = _timestamp(event.get("timestamp"))
            if (
                isinstance(duration, (int, float))
                and not isinstance(duration, bool)
                and isfinite(duration)
                and duration >= 0
                and completed_at is not None
            ):
                tool.duration_ms = float(duration)
                tool.completed_at = completed_at
                tool.started_at = completed_at - float(duration) / 1000
                tool.timing_source = "artifact"

            native_status = details.get("status")
            if message.get("isError") is True or native_status in {"error", "failed"}:
                tool.status = "failed"
            elif native_status in {"completed", "success", "ok"}:
                tool.status = "completed"
            elif native_status == "timeout":
                tool.status = "timeout"
            elif message.get("isError") is False:
                tool.status = "completed"
            else:
                tool.status = "unknown"
            tools[call_id] = tool
            bundle.records.append(tool)
            continue

        if event.get("type") != "compaction":
            continue
        tokens_before = event.get("tokensBefore")
        tokens_after = event.get("tokensAfter")
        summary = event.get("summary")
        compaction = ContextCompactionObservation(
            invocation_id=invocation_id,
            observed_at=_timestamp(event.get("timestamp")),
            trigger=event.get("reason")
            if isinstance(event.get("reason"), str)
            else "automatic"
            if automatic
            else None,
            tokens_before=tokens_before if type(tokens_before) is int and tokens_before >= 0 else None,
            tokens_after=tokens_after if type(tokens_after) is int and tokens_after >= 0 else None,
            outcome="completed",
            summary=summary if isinstance(summary, str) else None,
            first_kept_item_id=(
                event.get("firstKeptEntryId") if isinstance(event.get("firstKeptEntryId"), str) else None
            ),
        )
        bundle.records.append(compaction)
        bundle.gaps.append(
            ObservationGap(
                code="compaction_model_call_boundary_unavailable",
                invocation_id=invocation_id,
            )
        )
        if compaction.summary is None:
            bundle.gaps.append(ObservationGap(code="compaction_summary_unavailable", invocation_id=invocation_id))
        if compaction.tokens_after is None:
            bundle.gaps.append(
                ObservationGap(
                    code="compaction_tokens_after_unavailable",
                    invocation_id=invocation_id,
                )
            )

    for call_id in tool_metadata.keys() - tools.keys():
        bundle.gaps.append(
            ObservationGap(
                code="tool_timing_unavailable",
                invocation_id=invocation_id,
                detail=call_id,
            )
        )
    for tool in tools.values():
        if tool.timing_source is None:
            bundle.gaps.append(
                ObservationGap(
                    code="tool_timing_unavailable",
                    invocation_id=invocation_id,
                    detail=tool.tool_call_id,
                )
            )
        if tool.status == "unknown":
            bundle.gaps.append(
                ObservationGap(
                    code="tool_outcome_unavailable",
                    invocation_id=invocation_id,
                    detail=tool.tool_call_id,
                )
            )
    return bundle


def reconcile_openclaw_calls(
    bundle: AgentObservationBundle, calls: list[ModelCallRecord]
) -> tuple[AgentObservationBundle, NeMoGymResponseUsage | None]:
    """Resolve native summaries and measured usage using session-owned captured exchanges.

    A sub-agent's calls carry the session ID of the root's sub-agents (``openclaw_subagent_session_id``). Those
    that no sub-agent's transcript names, because OpenClaw closed the call's stream when it stopped the sub-agent
    or removed the sub-agent's session, belong to one sub-agent invocation of that ID, not to the root session.
    """
    invocations = [record for record in bundle.records if isinstance(record, AgentInvocation)]
    root = next((record for record in invocations if record.parent_invocation_id is None), None)
    subagents_id = openclaw_subagent_session_id(root.invocation_id) if root is not None else None
    if (
        subagents_id is not None
        and all(record.invocation_id != subagents_id for record in invocations)
        and any(call.client_session_id == subagents_id for call in calls)
    ):
        unnamed = AgentInvocation(invocation_id=subagents_id, parent_invocation_id=root.invocation_id)
        bundle = bundle.model_copy(update={"records": [*bundle.records, unnamed]})
    bundle = join_agent_model_calls(bundle, calls)
    # The invocation stays only when it holds a call; every sub-agent's call counts in the usage.
    bundle.records = [
        record
        for record in bundle.records
        if not isinstance(record, AgentInvocation) or record.invocation_id != subagents_id or record.model_calls
    ]
    owners = {record.invocation_id for record in bundle.records if isinstance(record, AgentInvocation)}
    if subagents_id is not None:
        owners.add(subagents_id)
    calls = [call for call in calls if call.client_session_id in owners and call.model_call_id]
    if not calls or len({call.model_call_id for call in calls}) != len(calls):
        return bundle, None
    compactions = [record for record in bundle.records if isinstance(record, ContextCompactionObservation)]
    candidates = []
    for event in compactions:
        matches = []
        for call in calls:
            choices = (call.response or {}).get("choices") or []
            text = (choices[0].get("message") or {}).get("content") if len(choices) == 1 else None
            if (
                call.client_session_id == event.invocation_id
                and call.status_code == 200
                and not call.error_category
                and not call.tool_calls
                and not (call.request or {}).get("tools")
                and isinstance(text, str)
                and text.strip()
                and event.summary
                and (
                    event.summary == text.strip()
                    or event.summary.endswith("\n\n**Turn Context (split turn):**\n\n" + text.strip())
                )
                and event.observed_at is not None
                and call.completed_at is not None
                and call.completed_at <= event.observed_at
            ):
                matches.append(call)
        candidates.append(matches)
    counts = Counter(call.model_call_id for matches in candidates for call in matches)
    for event, matches in zip(compactions, candidates):
        event.model_calls = []
        if len(matches) == 1 and counts[matches[0].model_call_id] == 1:
            call = matches[0]
            event.model_calls = [
                ModelCallRef(
                    model_call_id=call.model_call_id,
                    model_ref=call.model_ref,
                    response_id=call.response_id,
                )
            ]
        else:
            bundle.gaps.append(
                ObservationGap(
                    code="compaction_model_call_match_ambiguous"
                    if matches
                    else "compaction_model_call_reference_unavailable",
                    invocation_id=event.invocation_id,
                )
            )
    unresolved = {event.invocation_id for event in compactions if not event.model_calls}
    bundle.gaps = [
        gap
        for gap in bundle.gaps
        if gap.code != "compaction_model_call_boundary_unavailable" or gap.invocation_id in unresolved
    ]

    # ResponseUsage requires numeric totals: retain the measured subtotal and an
    # explicit gap for unknown attempts. Per-call unknowns remain untouched.
    measured = [
        call
        for call in calls
        if any(value is not None for value in (call.tokens_in, call.tokens_out, call.tokens_total))
    ]
    if not measured:
        return bundle, None
    usage = NeMoGymResponseUsage.sum_from_list(
        [
            NeMoGymResponseUsage(
                input_tokens=call.tokens_in or 0,
                output_tokens=call.tokens_out or 0,
                total_tokens=call.tokens_total
                if call.tokens_total is not None
                else (call.tokens_in or 0) + (call.tokens_out or 0),
                input_tokens_details={"cached_tokens": call.cached_tokens},
                output_tokens_details={"reasoning_tokens": call.tokens_reasoning},
            )
            for call in measured
        ]
    )
    bundle.gaps = [
        gap
        for gap in bundle.gaps
        if gap.code
        not in {
            "auxiliary_model_usage_unavailable",
            "model_call_usage_identity_unavailable",
            "model_call_usage_unavailable",
        }
    ]
    if any(value is None for call in calls for value in (call.tokens_in, call.tokens_out, call.tokens_total)):
        bundle.gaps.append(
            ObservationGap(
                code="model_call_usage_unavailable",
                detail="Response usage is the measured subtotal; some captured attempts have unknown usage",
            )
        )
        usage.input_tokens_details.cached_tokens = None
        usage.output_tokens_details.reasoning_tokens = None
    if usage.input_tokens_details.cached_tokens is not None:
        bundle.gaps = [gap for gap in bundle.gaps if gap.code != "cached_token_usage_unavailable"]
    if usage.output_tokens_details.reasoning_tokens is not None:
        bundle.gaps = [gap for gap in bundle.gaps if gap.code != "reasoning_token_usage_unavailable"]
    return bundle, usage
