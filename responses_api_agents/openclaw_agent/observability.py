# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from io import StringIO
from math import isfinite
from pathlib import Path
from typing import Any, NamedTuple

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
    """Read exact retained-session lineage from OpenClaw's session stores on disk."""
    agents_root = agents_root.resolve()
    stores = sorted(
        store
        for store in agents_root.glob("*/sessions/sessions.json")
        if not store.is_symlink() and store.resolve().is_relative_to(agents_root)
    )

    def read_index(store: Path) -> str | None:
        try:
            return store.read_text()
        except (OSError, UnicodeError):
            return None

    def read_transcript(directory: Path, entry: dict[str, Any]) -> str | None:
        names = [Path(name).name for name in (entry.get("sessionFile"),) if isinstance(name, str) and name]
        session_id = entry.get("sessionId")
        if isinstance(session_id, str) and session_id:
            names.append(f"{session_id}.jsonl")
        for candidate in (directory / name for name in names):
            if candidate.is_file() and not candidate.is_symlink() and candidate.resolve().is_relative_to(agents_root):
                return candidate.read_text(errors="replace")
        return None

    return resolve_openclaw_session_tree(
        [(store.parent, read_index(store)) for store in stores], root_session_id, read_transcript
    )


def resolve_openclaw_session_tree[Store](
    indexes: Iterable[tuple[Store, str | None]],
    root_session_id: str,
    read_transcript: Callable[[Store, dict[str, Any]], str | None],
) -> tuple[OpenClawSessionTree, list[ObservationGap]]:
    """Resolve the lineage of the sessions under ``root_session_id`` from OpenClaw's session indexes.

    ``indexes`` pairs each session store with the text of its index, None when it could not be read.
    ``read_transcript`` returns the transcript of an index entry of that store, or None when there is none.
    Every reader of a session tree, from disk or from collected artifacts, resolves it here.
    """
    indexes = list(indexes)
    if not indexes:
        return [], [ObservationGap(code="subagent_hierarchy_unavailable")]

    entries: dict[str, tuple[dict[str, Any], Store]] = {}
    duplicate_keys: set[str] = set()
    gaps: list[ObservationGap] = []
    incomplete = False
    for store, index_text in indexes:
        try:
            data = json.loads(index_text) if index_text is not None else None
        except (json.JSONDecodeError, RecursionError):
            data = None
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
            entries[session_key] = (entry, store)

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
        entry, store = entries[key]
        session_id = entry.get("sessionId")
        transcript = read_transcript(store, entry)
        events = parse_openclaw_session_events(transcript) if transcript is not None else []
        if transcript is None:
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


# How the session tree is rebuilt from transcripts and the session index. Every reader of the tree follows these
# rules, and each rule is implemented once, by the function named with it.
#
# 1. Own and copied entries (``openclaw_own_entries``). A sub-agent spawned with ``context="fork"`` starts its
#    transcript with a copy of its parent's entries, entry IDs included.
#    - The header names ``inheritedThrough`` (OpenClaw 2026.11.5): the entries on the path to each named entry
#      are copies, every other entry is the session's own.
#    - Otherwise (OpenClaw 2026.6.5 writes ``parentSession`` and no ``inheritedThrough``): an entry whose ID an
#      ancestor's transcript holds is a copy. When the header names ``parentSession`` and the parent's transcript
#      is missing, the rest cannot be told apart: none of the entries counts as the session's own, and a
#      ``subagent_copied_entries_unavailable`` gap names the session.
#    - Without either header field, the entries that match no ancestor are the session's own.
#    Copied entries stay in the conversation. Model calls, tool executions, context compactions, spawns and
#    usage come from own entries only.
# 2. A model call (``openclaw_model_call_messages``): an assistant message that the CLI did not write
#    (``api`` is not ``"cli"``). Usage counts these messages, and a session ran if it has one among its own
#    entries.
# 3. The parent of a spawned sub-agent (``_spawn_parents``), by evidence in this order:
#    - the session index, for a session that is in it;
#    - the own entries of the session that hold the ``sessions_spawn`` call and its result;
#    - a copied spawn result, when exactly one session could have made the call. The sessions that could are
#      those whose own entries are not known (the transcript is missing, or rule 1 reported the gap) among
#      every session that holds the copy and its ancestors. With any other number the parent stays unresolved:
#      the sub-agent gets no invocation and a ``subagent_parent_ambiguous`` gap names it. The immediate parent
#      of the session that holds the copy is never assumed.
#    The spawn call's ID comes from the same evidence; the index alone leaves it unknown.
# 4. A spawn result that is not ``accepted`` reports a sub-agent only if that session ran (rule 2), whether or
#    not the session is in the index.
# 5. Gaps (``merge_openclaw_observation_gaps``): one ``agent_transcript_unavailable`` gap per invocation whose
#    transcript is missing, with that invocation's ID. Every caller adds the gaps it found itself through that
#    function.
# 6. Without a session index that names the root session, the tree is the root session alone, with a
#    ``subagent_hierarchy_unavailable`` gap (``_artifact_session_tree`` in ``app.py``). It goes through the same
#    builder, so rules 3 and 4 still report the sub-agents that the root's own entries show it spawned.
# 7. Usage (``reconcile_openclaw_calls``): the total is what the transcripts' model calls (rule 2) measured.
#    Model call capture replaces it only when capture holds, with its input and output token counts, every call
#    the transcripts measured: a call with a response ID by that ID, and one more captured call for each measured
#    call without one. Otherwise the transcripts' total and its gaps stay. A
#    ``model_call_capture_usage_unavailable`` gap says so, and is reported whenever the capture itself is
#    partial (writes still pending, unreadable records, or recording stopped), whichever total is used.
# 8. Status (``openclaw_stop_status``): a session ended as the stop reason of its last own model call (rule 2)
#    says: ``stop`` completed, ``length`` incomplete, ``error`` failed. A sub-agent whose last own call has another
#    stop reason, or that has no own call, stays ``unknown``. The root's status also depends on how its command
#    ended, which its caller knows.


class OpenClawOwnEntries(NamedTuple):
    """A session's transcript events without the entries it copied from the session it was forked from.

    ``known`` is False when the copies cannot be told from the session's own entries; ``events`` then holds
    no entry.
    """

    events: list[dict[str, Any]]
    known: bool = True


def _entry_ids(events: Iterable[dict[str, Any]]) -> set[str]:
    return {
        entry_id
        for event in events
        if event.get("type") != "session" and isinstance((entry_id := event.get("id")), str)
    }


def _ancestors(invocation_id: str, parents: dict[str, str | None]) -> list[str]:
    """Return the sessions above ``invocation_id`` in the tree, nearest first."""
    ancestors: list[str] = []
    parent = parents.get(invocation_id)
    while parent is not None and parent in parents and parent not in ancestors and parent != invocation_id:
        ancestors.append(parent)
        parent = parents[parent]
    return ancestors


def _has_transcript(events: Iterable[dict[str, Any]]) -> bool:
    return any(event.get("type") == "message" for event in events)


def openclaw_own_entries(
    sessions: Iterable[tuple[str, str | None, Iterable[dict[str, Any]]]],
) -> dict[str, OpenClawOwnEntries]:
    """Split each session's transcript events into its own and the entries it copied from its parent.

    ``sessions`` holds each session's ID, its parent's ID and its transcript events. See rule 1 above.
    """
    sessions = [(invocation_id, parent_id, list(events)) for invocation_id, parent_id, events in sessions]
    parents = {invocation_id: parent_id for invocation_id, parent_id, _ in sessions}
    transcripts = {invocation_id: events for invocation_id, _, events in sessions}
    owned: dict[str, OpenClawOwnEntries] = {}
    for invocation_id, parent_id, events in sessions:
        header = next((event for event in events if event.get("type") == "session"), {})
        through = header.get("inheritedThrough")
        through = [entry_id for entry_id in through if isinstance(entry_id, str)] if isinstance(through, list) else []
        if through:
            path = {
                entry_id: event.get("parentId")
                for event in events
                if event.get("type") != "session" and isinstance((entry_id := event.get("id")), str)
            }
            copied: set[str] = set()
            for entry_id in through:
                while isinstance(entry_id, str) and entry_id in path and entry_id not in copied:
                    copied.add(entry_id)
                    entry_id = path[entry_id]
        else:
            copied = set().union(
                *(_entry_ids(transcripts[ancestor]) for ancestor in _ancestors(invocation_id, parents))
            )
            parent_session = header.get("parentSession")
            if (
                isinstance(parent_session, str)
                and parent_session
                and parent_id in transcripts
                and not _has_transcript(transcripts[parent_id])
            ):
                owned[invocation_id] = OpenClawOwnEntries(
                    [event for event in events if event.get("type") == "session"], known=False
                )
                continue
        owned[invocation_id] = OpenClawOwnEntries(
            [
                event
                for event in events
                if event.get("type") == "session" or not (isinstance(event.get("id"), str) and event["id"] in copied)
            ]
        )
    return owned


# How a session ended, by the stop reason of its last model call. Any other stop reason, as of a call that started
# a tool or one that was aborted, does not say on its own how the session ended.
_STOP_REASON_STATUS = {"stop": "completed", "length": "incomplete", "error": "failed"}


def openclaw_stop_status(model_call: dict[str, Any]) -> str | None:
    """Return the status that a session's last model call establishes for it, or None when it establishes none."""
    stop_reason = model_call.get("stopReason")
    return _STOP_REASON_STATUS.get(stop_reason) if isinstance(stop_reason, str) else None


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


def _tool_call_ids(events: Iterable[dict[str, Any]], tool_name: str | None = None) -> set[str]:
    """Return the IDs of the tool calls that assistant messages make, or only of the calls to ``tool_name``."""
    call_ids: set[str] = set()
    for event in events:
        message = event.get("message")
        if event.get("type") != "message" or not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        for part in content if isinstance(content, list) else []:
            if (
                isinstance(part, dict)
                and part.get("type") == "toolCall"
                and isinstance((call_id := part.get("id")), str)
                and call_id
                and tool_name in (None, part.get("name"))
            ):
                call_ids.add(call_id)
    return call_ids


def _spawn_tool_calls(events: Iterable[dict[str, Any]]) -> dict[str, tuple[str, bool]]:
    """Map each sub-agent session key a ``sessions_spawn`` result names to that tool call's ID and acceptance.

    The second value says whether the result accepted the spawn: a failed spawn can name the session key it had
    reserved for a sub-agent that never ran.
    """
    events = list(events)
    spawn_calls = _tool_call_ids(events, "sessions_spawn")
    spawned: dict[str, tuple[str, bool]] = {}
    for event in events:
        message = event.get("message")
        if event.get("type") != "message" or not isinstance(message, dict) or message.get("role") != "toolResult":
            continue
        call_id = message.get("toolCallId")
        content = message.get("content")
        if not isinstance(call_id, str) or call_id not in spawn_calls or not isinstance(content, list):
            continue
        for part in content:
            try:
                result = json.loads(part["text"])
            except (TypeError, KeyError, ValueError, RecursionError):
                continue
            child = result.get("childSessionKey") if isinstance(result, dict) else None
            if isinstance(child, str) and child:
                spawned.setdefault(child, (call_id, result.get("status") == "accepted"))
    return spawned


def _spawn_parents(
    sessions: list[tuple[str, str | None, list[dict[str, Any]]]],
    owned: dict[str, OpenClawOwnEntries],
) -> tuple[dict[str, dict[str, tuple[str, bool]]], list[str]]:
    """Say which session made each ``sessions_spawn`` call that names a sub-agent. See rule 3 above.

    Returns, for each session, the sub-agents it spawned with the tool call's ID and acceptance, and the
    sub-agents missing from ``sessions`` that an accepted spawn names and whose parent is unresolved.
    """
    parents = {invocation_id: parent_id for invocation_id, parent_id, _ in sessions}
    spawned = {invocation_id: _spawn_tool_calls(owned[invocation_id].events) for invocation_id, _, _ in sessions}
    # The sessions whose own entries are not known: one of them made a call that only copies show.
    unknown = {
        invocation_id
        for invocation_id, _, events in sessions
        if not owned[invocation_id].known or not _has_transcript(events)
    }
    copies: dict[str, tuple[tuple[str, bool], list[set[str]]]] = {}
    for invocation_id, _, events in sessions:
        own = {id(event) for event in owned[invocation_id].events}
        makers = unknown & {invocation_id, *_ancestors(invocation_id, parents)}
        for child_id, spawn in _spawn_tool_calls(event for event in events if id(event) not in own).items():
            if not any(child_id in children for children in spawned.values()):
                copies.setdefault(child_id, (spawn, []))[1].append(makers)
    unresolved: list[str] = []
    for child_id, (spawn, holders) in copies.items():
        if child_id in parents:
            # The index names the parent; the copy gives its spawn call when that parent could have made it.
            if parents[child_id] in set().union(*holders):
                spawned[parents[child_id]][child_id] = spawn
            continue
        makers = set.intersection(*holders)
        if len(makers) == 1:
            spawned[makers.pop()][child_id] = spawn
        elif spawn[1]:
            unresolved.append(child_id)
    return spawned, unresolved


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

    The rules in the comment above ``OpenClawOwnEntries`` say how the tree is rebuilt. ``sessions`` lists each
    session of the index, parents first, with its parent, conversation and transcript events.

    A sub-agent names the ``sessions_spawn`` call that started it when that call's result is known; otherwise a
    ``subagent_spawn_tool_unavailable`` gap is reported for it. A sub-agent that a ``sessions_spawn`` result
    accepted and that is not among ``sessions``, as one spawned with ``cleanup="delete"`` is once it ends, keeps
    an invocation with its parent and spawn call, and gaps say that its transcript, its usage and which model
    calls it made are unavailable. When only copied entries show that spawn and more than one session could have
    made the call, it gets no invocation and a ``subagent_parent_ambiguous`` gap names it. A failed
    ``sessions_spawn`` reports no sub-agent, also when the session it reserved is among ``sessions``, unless that
    session's own entries hold a model call.

    A session keeps the entries it copied from its parent in its conversation; the model calls they name, the
    tool calls they make, the context compactions and the sub-agents they spawn stay with the session that made
    them. ``runtime_log`` is the root session's run log.
    """
    combined = AgentObservationBundle(source=OPENCLAW_OBSERVATION_SOURCE)
    sessions = [
        (invocation_id, parent_id, conversation, list(events))
        for invocation_id, parent_id, conversation, events in sessions
    ]
    transcripts = [(invocation_id, parent_id, events) for invocation_id, parent_id, _, events in sessions]
    owned = openclaw_own_entries(transcripts)
    spawned, unresolved = _spawn_parents(transcripts, owned)
    session_ids = {invocation_id for invocation_id, _, _, _ in sessions}
    owned_responses: set[str] = set()
    for invocation_id, parent_id, conversation, events in sessions:
        spawn_call_id, accepted = spawned.get(parent_id, {}).get(invocation_id, (None, True))
        if not accepted and not openclaw_model_call_messages(owned[invocation_id].events):
            # The failed spawn left the session it had reserved in the store, and no agent ran in it.
            continue
        bundle = build_openclaw_observations(
            invocation_id,
            conversation,
            events,
            transcript_available=_has_transcript(events),
            prefer_openclaw_session_id=False,
            capture_correlated=capture_correlated,
            model_ref=model_ref,
            runtime_log=runtime_log if parent_id is None else "",
            own_events=owned[invocation_id].events,
        )
        for gap in bundle.gaps:
            if gap.code == "agent_transcript_unavailable" and gap.invocation_id is None:
                gap.invocation_id = invocation_id
        combined.gaps.extend(gap for gap in bundle.gaps if gap.code != "subagent_hierarchy_unavailable")
        if not owned[invocation_id].known:
            combined.gaps.append(
                ObservationGap(
                    code="subagent_copied_entries_unavailable",
                    invocation_id=invocation_id,
                    detail="its parent's transcript is missing and its header does not say which entries it copied; "
                    "its model calls, tool executions, context compactions and spawns are not reported",
                )
            )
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
        invocation.model_calls = [call for call in invocation.model_calls if call.response_id not in owned_responses]
        owned_responses.update(call.response_id for call in invocation.model_calls if call.response_id)
        combined.records.extend(bundle.records)
        if parent_id is not None:
            own_calls = openclaw_model_call_messages(owned[invocation_id].events)
            invocation.status = (openclaw_stop_status(own_calls[-1]) if own_calls else None) or "unknown"
            invocation.spawned_by_tool_call_id = spawn_call_id
            if invocation.spawned_by_tool_call_id is None:
                combined.gaps.append(
                    ObservationGap(
                        code="subagent_spawn_tool_unavailable",
                        invocation_id=invocation_id,
                    )
                )
    for parent_id, children in spawned.items():
        for child_id, (call_id, accepted) in children.items():
            if child_id in session_ids or not accepted:
                continue
            combined.records.append(
                AgentInvocation(
                    invocation_id=child_id, parent_invocation_id=parent_id, spawned_by_tool_call_id=call_id
                )
            )
            combined.gaps.extend(
                ObservationGap(
                    code=code, invocation_id=child_id, detail="sessions_spawn accepted it; its session was not found"
                )
                for code in (
                    "agent_transcript_unavailable",
                    "model_call_usage_unavailable",
                    "model_call_ownership_unavailable",
                )
            )
    combined.gaps.extend(
        ObservationGap(
            code="subagent_parent_ambiguous",
            invocation_id=child_id,
            detail="a copied sessions_spawn result accepted it; the transcript of the session that made the call "
            "is missing",
        )
        for child_id in unresolved
    )
    merge_openclaw_observation_gaps(combined, [])
    return combined


def merge_openclaw_observation_gaps(
    bundle: AgentObservationBundle,
    gaps: Iterable[ObservationGap],
    *,
    root_session_key: str | None = None,
) -> None:
    """Add ``gaps`` to the bundle's, so that each missing transcript is reported once and names its invocation.

    ``gaps`` are the ones found outside the bundle: by the session index and by the caller. ``root_session_key``
    is the root session's key in OpenClaw's store when the root invocation has another ID; a gap that names the
    key then names the root invocation. An ``agent_transcript_unavailable`` gap without an invocation ID is the
    root's. One that names a session the bundle does not report, as the session a failed spawn reserved, is
    dropped.
    """
    invocations = [record for record in bundle.records if isinstance(record, AgentInvocation)]
    reported = {invocation.invocation_id for invocation in invocations}
    root_id = next(
        (invocation.invocation_id for invocation in invocations if invocation.parent_invocation_id is None), None
    )
    merged: list[ObservationGap] = []
    missing: dict[str | None, ObservationGap] = {}
    for gap in [*bundle.gaps, *gaps]:
        if root_session_key is not None and root_id is not None and gap.invocation_id == root_session_key:
            gap = gap.model_copy(update={"invocation_id": root_id})
        if gap.code == "agent_transcript_unavailable":
            if gap.invocation_id is None and root_id is not None:
                gap = gap.model_copy(update={"invocation_id": root_id})
            if gap.invocation_id is not None and gap.invocation_id not in reported:
                continue
            first = missing.setdefault(gap.invocation_id, gap)
            if first is not gap:
                first.detail = first.detail or gap.detail
                continue
        merged.append(gap)
    bundle.gaps = merged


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

    ``own_events`` holds the events of ``events`` that are the session's own when it copied the others from its
    parent (see ``openclaw_own_entries``); without it every event is the session's own. Copied entries stay in the
    conversation; the model calls, tool executions and context compactions reported here are those of the
    session's own entries, and a copied tool call gets no tool gap.
    """
    events = list(events)
    own_events = events if own_events is None else list(own_events)
    own = {id(event) for event in own_events}
    inherited_tool_calls = _tool_call_ids(event for event in events if id(event) not in own)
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

    response_ids = list(
        dict.fromkeys(
            response_id
            for message in openclaw_model_call_messages(own_events)
            if isinstance((response_id := message.get("responseId")), str) and response_id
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
    compaction_count = sum(event.get("type") == "compaction" for event in own_events)
    automatic = (
        bool(completed)
        and len({run_id for run_id, _ in completed}) == 1
        and [int(count) for _, count in completed] == list(range(1, compaction_count + 1))
    )
    visible_tools = _model_visible_tool_calls(conversation)
    tool_counts = Counter(call_id for call_id, _ in visible_tools)
    tool_metadata = {
        call_id: tool_name
        for call_id, tool_name in visible_tools
        if tool_counts[call_id] == 1 and call_id not in inherited_tool_calls
    }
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

    for event in own_events:
        if not isinstance(event, dict) or "raw" in event:
            bundle.gaps.append(ObservationGap(code="agent_artifact_record_unparseable"))
            continue

        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        if event.get("type") == "message" and message.get("role") == "toolResult":
            call_id = message.get("toolCallId") or message.get("tool_call_id")
            if isinstance(call_id, str) and call_id in inherited_tool_calls:
                continue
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


def _measured_usage(message: dict[str, Any]) -> bool:
    """Whether a transcript's model call carries a token count."""
    usage = message.get("usage")
    return isinstance(usage, dict) and any(
        type(usage.get(name)) is int and usage[name] > 0 for name in ("input", "output", "cacheRead", "cacheWrite")
    )


def _uncovered_transcript_calls(
    transcript_calls: Iterable[dict[str, Any]], captured: Iterable[ModelCallRecord]
) -> tuple[int, int]:
    """Count the measured transcript calls that ``captured`` does not hold, and all of them. See rule 7 above."""
    measured = [message for message in transcript_calls if _measured_usage(message)]
    response_ids = {
        response_id
        for message in measured
        if isinstance((response_id := message.get("responseId")), str) and response_id.strip()
    }
    unidentified = sum(
        not (isinstance(message.get("responseId"), str) and message["responseId"].strip()) for message in measured
    )
    # A captured call covers a measured one only when it has both of the counts it would replace.
    captured = [call for call in captured if call.tokens_in is not None and call.tokens_out is not None]
    missing = len(response_ids - {call.response_id for call in captured})
    spare = sum(call.response_id not in response_ids for call in captured)
    return missing + max(0, unidentified - spare), len(response_ids) + unidentified


def _capture_usage_gap(*reasons: str | None, capture_used: bool) -> list[ObservationGap]:
    """The gap that says why capture's usage is not the whole measured usage, when any of ``reasons`` is given."""
    given = [reason for reason in reasons if reason]
    if not given:
        return []
    outcome = (
        "usage is the total of the captured calls that remain" if capture_used else "usage is the transcripts' total"
    )
    return [ObservationGap(code="model_call_capture_usage_unavailable", detail=f"{'; '.join(given)}; {outcome}")]


def reconcile_openclaw_calls(
    bundle: AgentObservationBundle,
    calls: list[ModelCallRecord],
    *,
    transcript_calls: Iterable[dict[str, Any]] = (),
    partial_capture: str | None = None,
) -> tuple[AgentObservationBundle, NeMoGymResponseUsage | None]:
    """Resolve native summaries and measured usage using session-owned captured exchanges.

    ``transcript_calls`` are the transcripts' model call messages that the response's usage counts, and
    ``partial_capture`` says why ``calls`` may not be every captured call, when that is so. The returned usage is
    capture's total, or None when the transcripts' total stays: see rule 7 above.
    """
    # Every model call of a session tree carries the root session's ID. A call that a sub-agent's transcript names
    # is that sub-agent's; any other call stays with the root.
    # A transcript can repeat calls inherited from its parent: the first invocation that names a call owns it.
    invocations = [record for record in bundle.records if isinstance(record, AgentInvocation)]
    roots = {invocation.invocation_id for invocation in invocations if invocation.parent_invocation_id is None}
    owners: dict[str, str] = {}
    for invocation in invocations:
        for reference in invocation.model_calls:
            if reference.response_id:
                owners.setdefault(reference.response_id, invocation.invocation_id)
    calls = [
        call.model_copy(update={"client_session_id": owners[call.response_id]})
        if call.client_session_id in roots and owners.get(call.response_id, call.client_session_id) not in roots
        else call
        for call in calls
    ]
    bundle = join_agent_model_calls(bundle, calls)
    owners = {record.invocation_id for record in bundle.records if isinstance(record, AgentInvocation)}
    calls = [call for call in calls if call.client_session_id in owners and call.model_call_id]
    if not calls or len({call.model_call_id for call in calls}) != len(calls):
        bundle.gaps.extend(_capture_usage_gap(partial_capture, capture_used=False))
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
        bundle.gaps.extend(_capture_usage_gap(partial_capture, capture_used=False))
        return bundle, None
    uncovered, transcript_count = _uncovered_transcript_calls(transcript_calls, measured)
    lacks = f"capture lacks {uncovered} of the {transcript_count} measured transcript calls" if uncovered else None
    bundle.gaps.extend(_capture_usage_gap(lacks, partial_capture, capture_used=not uncovered))
    if uncovered:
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
    # A complete captured total resolves the rollout's usage gaps. A gap that names an invocation stays: the total
    # does not say what share of it a sub-agent without a transcript used.
    if not partial_capture:
        bundle.gaps = [
            gap
            for gap in bundle.gaps
            if gap.invocation_id is not None
            or gap.code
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
