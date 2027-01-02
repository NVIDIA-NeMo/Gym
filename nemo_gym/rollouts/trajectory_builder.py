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
"""Building a rollout's trajectory record from its model calls and the observations its agent reported."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Optional

from nemo_gym.artifacts.rollout_rows import (
    _strip_capture_payloads,
)
from nemo_gym.config.global_config import (
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
)
from nemo_gym.core.episode_context import maybe_rollout_id_from_run_body
from nemo_gym.core.episode_types import TaskId, is_materialized_task_row
from nemo_gym.core.failure_records import FailureBoundary, FailureEvent
from nemo_gym.core.failure_transport import FailureReportRow
from nemo_gym.data.task_materialization import TASK_ID_FIELDS
from nemo_gym.trajectory.tool_timing import (
    normalize_tool_calls,
    tool_attempt_id,
    tool_snapshot_advances,
    tool_snapshot_output,
)
from nemo_gym.trajectory.trajectory_format import project_result_v1, project_trajectory_v1, validate_failure_events
from nemo_gym.trajectory.trajectory_record import (
    NG_AGENT_OBSERVATIONS_KEY,
    NG_TRAJECTORY_KEY,
    NG_VERIFIER_INVOCATIONS_KEY,
    AgentInvocation,
    AgentObservationBundle,
    ContextCompactionObservation,
    ModelCallRef,
    ObservationGap,
    ToolCallObservation,
    TrajectoryModelCall,
    TrajectoryRecord,
    TrajectoryTokenStats,
    TrajectoryToolCall,
    TrajectoryTurn,
    VerifierInvocation,
)


if TYPE_CHECKING:
    pass


logger = logging.getLogger(__name__)


def _has_observation_gap(result: dict[str, Any], code: str) -> bool:
    for key in (NG_TRAJECTORY_KEY, NG_AGENT_OBSERVATIONS_KEY):
        observations = result.get(key)
        gaps = observations.get("gaps") if isinstance(observations, dict) else None
        if isinstance(gaps, list) and any(isinstance(gap, dict) and gap.get("code") == code for gap in gaps):
            return True
    return False


def _trajectory_identity(row: dict[str, Any]) -> tuple[str, str]:
    identity = row.get("trajectory_identity")
    if isinstance(identity, dict):
        task_id = identity.get("task_id")
        rollout_id = identity.get("rollout_id")
        if isinstance(task_id, str) and task_id and isinstance(rollout_id, str) and rollout_id:
            return task_id, rollout_id
    if is_materialized_task_row(row):
        task_id = TaskId.model_validate(row["task_id"]).task_id
    else:
        task_id = next((str(row[key]) for key in TASK_ID_FIELDS if row.get(key) is not None), None)
        if task_id is None:
            task_id = str(row[TASK_INDEX_KEY_NAME])
    rollout_id = maybe_rollout_id_from_run_body(row) or f"{row[TASK_INDEX_KEY_NAME]}-{row[ROLLOUT_INDEX_KEY_NAME]}"
    return task_id, rollout_id


def _turn_content(request: Any, response: Any) -> tuple[Any, Any, Any, int]:
    """Split one captured model call into the turn's question, answer, reasoning, and tool-call count.

    Handles the three dialects the Model Server captures: Responses API output items, chat-completions
    messages, and Anthropic Messages content blocks.
    """
    question = request.get("input", request.get("messages")) if isinstance(request, dict) else request
    if isinstance(request, dict) and isinstance(request.get("input"), list):
        # Responses API input messages may omit `type`, which defaults to "message"; turns state it.
        question = [
            {"type": "message", **item} if isinstance(item, dict) and "role" in item and "type" not in item else item
            for item in request["input"]
        ]
    if isinstance(response, dict) and isinstance(response.get("output"), list):
        output = [item for item in response["output"] if isinstance(item, dict)]
        reasoning = [item for item in output if item.get("type") == "reasoning"] or None
        answer = [item for item in output if item.get("type") != "reasoning"]
        tool_calls = sum(1 for item in answer if item.get("type") == "function_call")
        return question, answer, reasoning, tool_calls
    if isinstance(response, dict) and response.get("type") == "message" and isinstance(response.get("content"), list):
        blocks = [block for block in response["content"] if isinstance(block, dict)]
        thinking = ("thinking", "redacted_thinking")
        reasoning = [block for block in blocks if block.get("type") in thinking] or None
        answer = [block for block in blocks if block.get("type") not in thinking]
        tool_calls = sum(1 for block in answer if block.get("type") == "tool_use")
        return question, answer, reasoning, tool_calls
    choices = response.get("choices") if isinstance(response, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
        if not isinstance(message, dict) or not isinstance(message.get("tool_calls") or [], list):
            return question, None, None, 0
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        answer = {key: value for key, value in message.items() if key not in ("reasoning_content", "reasoning")}
        return question, answer, reasoning, len(message.get("tool_calls") or [])
    return question, None, None, 0


def _turns_from_model_calls(
    task_id: str,
    rollout_id: str,
    invocations: list[AgentInvocation],
    model_calls: list[TrajectoryModelCall],
    resolved: Any,
    *,
    verifier_invocations: Iterable[VerifierInvocation] = (),
    compactions: Sequence[ContextCompactionObservation] = (),
    include_payloads: bool = True,
) -> list[TrajectoryTurn]:
    """Build policy turns from captured calls for an agent that sent no trajectory.

    A call belongs to the invocation whose ``model_calls`` reference it. Unreferenced calls stay
    in the raw evidence but do not become turns: even a single-agent rollout may capture judge
    or auxiliary calls that do not belong to the agent. Compaction helpers remain invocation-owned
    calls for token accounting, but never become policy turns, even when agent ownership claims
    conflict. Preserve those claims for validation rather than choosing which owner is correct.
    Explicit verifier ownership also excludes a call from turns when an agent incorrectly references it;
    retain both ownership claims for validation.
    """
    verifier_call_ids = {
        ref.model_call_id for invocation in verifier_invocations for ref in invocation.model_calls if ref.model_call_id
    }
    invocation_by_call_id: dict[str, str] = {}
    invocation_by_response_id: dict[str, str] = {}
    for invocation in invocations:
        for ref in invocation.model_calls:
            if ref.model_call_id:
                invocation_by_call_id[ref.model_call_id] = invocation.invocation_id
            if ref.response_id:
                invocation_by_response_id[ref.response_id] = invocation.invocation_id

    compaction_calls: set[int] = set()
    for compaction in compactions:
        for ref in compaction.model_calls:
            matches = [
                call
                for call in model_calls
                if (ref.model_call_id is None or ref.model_call_id == call.model_call_id)
                and (ref.model_ref is None or ref.model_ref == call.response_metadata.model_ref)
                and (ref.response_id is None or ref.response_id == call.response_metadata.response_id)
            ]
            # Unresolved or ambiguous references must not silently hide policy calls.
            if len(matches) == 1:
                compaction_calls.add(id(matches[0]))

    turns: list[TrajectoryTurn] = []
    turn_counts: Counter = Counter()
    tool_counts: Counter = Counter()
    for call in model_calls:
        metadata = call.response_metadata
        if call.model_call_id in verifier_call_ids:
            continue
        if call.response is None or (metadata.status_code is not None and metadata.status_code >= 400):
            # HTTP error payloads are retained attempts, not model decisions.
            continue
        invocation_id = invocation_by_call_id.get(call.model_call_id or "") or invocation_by_response_id.get(
            metadata.response_id or ""
        )
        if invocation_id is None or id(call) in compaction_calls:
            continue
        question, answer, reasoning, tool_calls = _turn_content(call.request, call.response)
        # A row that references its requests leaves the question in the capture line the call names.
        payload_ref = call.payload_ref if call.request is None else None
        turn_counts[invocation_id] += 1
        turns.append(
            TrajectoryTurn(
                invocation_id=invocation_id,
                task_id=task_id,
                rollout_id=rollout_id,
                turn_no=turn_counts[invocation_id],
                timestamp=call.started_at or call.completed_at or 0.0,
                question=question if include_payloads else None,
                answer=answer if include_payloads else None,
                reasoning_content=reasoning if include_payloads else None,
                step_count=tool_counts[invocation_id],
                model_calls=[
                    ModelCallRef(
                        model_call_id=call.model_call_id,
                        model_ref=metadata.model_ref,
                        response_id=metadata.response_id,
                    )
                ],
                payload_ref=payload_ref,
            )
        )
        tool_counts[invocation_id] += tool_calls
    if turns and isinstance(resolved, bool):
        turns[-1] = turns[-1].model_copy(update={"resolved": resolved})
    return turns


# `FailureEvent.event_id` and `attempt_id` accept no more. A producer's own span ID can be longer.
_MAX_EVENT_ID_LENGTH = 128


def _record_tool_failures(
    tools: list[TrajectoryToolCall], gaps: list[ObservationGap], failure_events: dict[str, dict[str, Any]]
) -> tuple[list[ObservationGap], dict[str, dict[str, Any]]]:
    """Give each unsuccessful attempt that names no failure its own event, and drop the gap that event answers.

    Call it after attempts are merged, so that the event follows the retained outcome and owner. A producer's own
    failure reference stays as it is, even a dangling one, and an attempt without identity evidence gets no event.
    """
    attempts: dict[str | None, list[TrajectoryToolCall]] = {}
    for tool in tools:
        attempts.setdefault(tool.span_id, []).append(tool)
    unidentified = {(g.agent_instance, g.span_id) for g in gaps if g.code == "tool_attempt_identity_unavailable"}
    # On canonical replay, the gap is the only evidence left of a dangling producer reference.
    dangling = {
        (g.agent_instance, g.span_id)
        for g in gaps
        if g.code == "tool_failure_detail_unavailable" and g.detail is not None
    }
    events: dict[str, dict[str, Any]] = {}
    unanswered: list[ObservationGap] = []
    for gap in gaps:
        # A gap with a detail names the reference that the producer supplied.
        undescribed = gap.code == "tool_failure_detail_unavailable" and gap.detail is None
        matches = [tool for tool in attempts.get(gap.span_id, []) if gap.matches_tool(tool)] if undescribed else []
        if len(matches) != 1:
            unanswered.append(gap)
            continue
        (tool,) = matches
        # An imported gap can refer to a discarded snapshot. Only the retained attempt establishes a failure.
        key = (tool.agent_instance, tool.span_id)
        if tool.status not in {"failed", "timeout", "cancelled"} or tool.failure_id is not None or key in dangling:
            continue
        if (
            not tool.agent_instance
            or not tool.span_id
            or key in unidentified
            or len(tool.span_id) > _MAX_EVENT_ID_LENGTH
        ):
            unanswered.append(gap)
            continue
        # Span IDs are unique only within an agent instance. The event map is shared by the entire trajectory.
        identity = tool_attempt_id(
            producer_id=tool.agent_instance, invocation_id=tool.invocation_id, operation_key=tool.span_id
        )
        event_id = f"failure-{identity}"
        if event_id in failure_events:
            unanswered.append(gap)
            continue
        event = FailureEvent(
            event_id=event_id,
            boundary=FailureBoundary.AGENT,
            failure_kind=f"tool:{tool.status}",
            failure_reason=f"Agent reported a {tool.status} tool attempt",
            operation=(tool.tool_name or "tool")[:256],
            attempt_id=tool.span_id,
        )
        events[event.event_id] = event.model_dump(mode="json")
        tool.failure_id = event.event_id
    return unanswered, {**events, **failure_events}


def _build_trajectory_record(
    row: dict[str, Any],
    result: dict[str, Any],
    *,
    schema_version: Literal["1.0", "2.0"] | None = None,
    include_payloads: bool = True,
) -> TrajectoryRecord:
    task_id, rollout_id = _trajectory_identity(row)
    gaps: list[ObservationGap] = []
    invocations: list[AgentInvocation] = []
    verifier_invocations: list[VerifierInvocation] = []
    turns: list[TrajectoryTurn] = []
    tools: list[ToolCallObservation] = []
    failure_events: dict[str, dict[str, Any]] = {}
    model_calls: list[TrajectoryModelCall] = []
    compactions: list[ContextCompactionObservation] = []

    producer_turns_observed = False
    raw_trajectory = result.get(NG_TRAJECTORY_KEY)
    if isinstance(raw_trajectory, dict):
        try:
            trajectory = TrajectoryRecord.model_validate(raw_trajectory)
            producer_turns_observed = True
            mismatches = [
                field
                for field, producer, canonical in (
                    ("task_id", trajectory.task_id, task_id),
                    ("rollout_id", trajectory.rollout_id, rollout_id),
                )
                if producer != canonical
            ]
            if mismatches:
                gaps.append(ObservationGap(code="producer_trajectory_identity_mismatch", detail=",".join(mismatches)))
                turns = [
                    turn.model_copy(update={"task_id": task_id, "rollout_id": rollout_id}) for turn in trajectory.turns
                ]
            else:
                turns = trajectory.turns
            gaps.extend(trajectory.gaps)
            invocations = trajectory.invocations
            verifier_invocations = trajectory.verifier_invocations
            tools = list(trajectory.tool_calls)
            failure_events = dict(trajectory.failure_events)
            model_calls = trajectory.model_calls
        except Exception as exc:
            gaps.append(ObservationGap(code="producer_trajectory_invalid", detail=type(exc).__name__))

    previous_tool_outputs: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for tool in tools:
        if tool.span_id is None:
            # Legacy records take their model-visible output from their own transcript.
            # Resolve that snapshot before applying an incoming outcome, so an old
            # transcript cannot overwrite a newly completed snapshot afterwards.
            source_output = tool_snapshot_output(tool, invocations)
            if source_output is not None:
                tool.output = source_output
        previous_tool_outputs[(tool.invocation_id, tool.tool_call_id)].append(tool.output)
    observations_read = False
    observation_gaps: list[ObservationGap] = []
    observed_invocations: list[AgentInvocation] = []
    raw_observations = result.get(NG_AGENT_OBSERVATIONS_KEY)
    if raw_observations is not None:
        try:
            observations = AgentObservationBundle.model_validate(raw_observations)
            compactions = [
                record for record in observations.records if isinstance(record, ContextCompactionObservation)
            ]
            observation_gaps = observations.gaps
            observed_invocations = [record for record in observations.records if isinstance(record, AgentInvocation)]
            invocation_by_id = {record.invocation_id: record for record in invocations}
            conflicting_invocations: set[str] = set()
            for record in observed_invocations:
                retained = invocation_by_id.get(record.invocation_id)
                if retained is None:
                    invocations.append(record)
                    invocation_by_id[record.invocation_id] = record
                elif retained.agent_instance is None:
                    retained.agent_instance = record.agent_instance
                elif record.agent_instance is not None and retained.agent_instance != record.agent_instance:
                    conflicting_invocations.add(record.invocation_id)
                    gaps.append(
                        ObservationGap(
                            code="invocation_agent_instance_conflict",
                            invocation_id=record.invocation_id,
                            agent_instance=record.agent_instance,
                        )
                    )
            # Preserve conflicting snapshots in the raw bundle; they cannot supply tools
            # for the retained invocation owner. Unrelated observations remain usable.
            observed_tools = [
                record
                for record in observations.records
                if isinstance(record, ToolCallObservation) and record.invocation_id not in conflicting_invocations
            ]
            # Canonical tools merge by execution-attempt identity after capture is available.
            # Keep the v1 single-call update behavior only for records that have no attempt identity.
            for observed in observed_tools:
                existing = next(
                    (
                        tool
                        for tool in tools
                        if tool.span_id is None
                        and observed.span_id is None
                        and tool.invocation_id == observed.invocation_id
                        and tool.tool_call_id == observed.tool_call_id
                    ),
                    None,
                )
                if existing is not None:
                    merged_tool = existing.model_dump(mode="json")
                    update = observed.model_dump(mode="json", exclude_none=True)
                    advances = tool_snapshot_advances(existing.status, observed.status)
                    if observed.status != existing.status and not advances:
                        update.pop("status", None)
                        if observed.status not in {"unknown", "incomplete"}:
                            observation_gaps.append(
                                ObservationGap(code="tool_outcome_conflict", invocation_id=observed.invocation_id)
                            )
                    snapshot_output = tool_snapshot_output(observed, observed_invocations)
                    unique_request = (
                        sum(
                            record.invocation_id == observed.invocation_id
                            and record.tool_call_id == observed.tool_call_id
                            for record in observed_tools
                        )
                        == 1
                    )
                    if (
                        unique_request
                        and snapshot_output is not None
                        and (advances or existing.output is None and existing.status == observed.status)
                    ):
                        update["output"] = snapshot_output
                    elif (
                        unique_request
                        and snapshot_output is not None
                        and existing.status == observed.status
                        and existing.output != snapshot_output
                    ):
                        observation_gaps.append(
                            ObservationGap(code="tool_output_ambiguous", invocation_id=observed.invocation_id)
                        )
                    merged_tool.update(update)
                    tools[tools.index(existing)] = TrajectoryToolCall.model_validate(merged_tool)
                else:
                    tools.append(observed)
            observations_read = True
        except Exception as exc:
            gaps.append(ObservationGap(code="agent_observations_invalid", detail=type(exc).__name__))

    # Without a valid producer trajectory or valid observations, the empty tool list below is the collector's
    # default, not a report that no tool ran.
    if not producer_turns_observed and not observations_read:
        gaps.append(ObservationGap(code="tool_timing_unavailable"))

    turns.sort(key=lambda turn: (turn.timestamp, turn.invocation_id, turn.turn_no))

    capture = result.get("ng_model_call_capture")
    capture = capture if isinstance(capture, dict) else {}
    raw_calls = capture.get("calls") or []
    model_call_positions = {
        call.model_call_id: index for index, call in enumerate(model_calls) if call.model_call_id is not None
    }
    for raw_call in raw_calls:
        if not isinstance(raw_call, dict):
            continue
        model_call_id = raw_call.get("model_call_id")
        metadata = {
            key: raw_call[key]
            for key in (
                "response_id",
                "model_ref",
                "model",
                "dialect",
                "status_code",
                "response_status",
                "finish_reason",
                "upstream_attempted",
                "response_source",
                "upstream_status_code",
                "local_status_code",
                "local_response_reason",
                "failure_report",
                "model_operations",
                "requested_max_tokens",
                "applied_max_tokens",
                "output_budget_refit",
                "error_category",
                "latency_ttft_ms",
            )
            if raw_call.get(key) is not None
        }
        response = raw_call.get("response")
        if isinstance(response, dict) and isinstance(response.get("status"), str):
            metadata.setdefault("response_status", response["status"])
        projected = TrajectoryModelCall(
            model_call_id=model_call_id,
            agent_instance=raw_call.get("agent_instance"),
            agent_kind=raw_call.get("agent_kind"),
            clock_domain=raw_call.get("clock_domain"),
            client_session_id=raw_call.get("client_session_id"),
            client_assistant_message_id=raw_call.get("client_assistant_message_id"),
            started_at=raw_call.get("started_at"),
            completed_at=raw_call.get("completed_at"),
            duration_ms=raw_call.get("latency_total_ms"),
            request=raw_call.get("request") if raw_call.get("request") is not None else raw_call.get("request_raw"),
            response=raw_call.get("response")
            if raw_call.get("response") is not None
            else raw_call.get("response_raw"),
            response_metadata=metadata,
            payload_ref=raw_call.get("payload_ref"),
            token_stats=TrajectoryTokenStats(
                prompt_tokens=_nonnegative_int(raw_call.get("tokens_in")),
                completion_tokens=_nonnegative_int(raw_call.get("tokens_out")),
                reasoning_tokens=_nonnegative_int(raw_call.get("tokens_reasoning")),
                total_tokens=_nonnegative_int(raw_call.get("tokens_total")),
                cached_tokens=_nonnegative_int(raw_call.get("cached_tokens")),
            ),
        )
        position = model_call_positions.pop(model_call_id, None) if model_call_id is not None else None
        if position is None:
            model_calls.append(projected)
        else:
            merged = model_calls[position].model_dump(mode="json")
            update = projected.model_dump(mode="json", exclude_none=True)
            for key in ("response_metadata", "token_stats"):
                merged[key].update(update.pop(key))
            merged.update(update)
            projected = TrajectoryModelCall.model_validate(merged)
            model_calls[position] = projected

    # Join returned verifier outcomes with model-call references reconstructed from capture.
    for raw_invocation in [
        *(capture.get("verifier_invocations") or []),
        *(result.get(NG_VERIFIER_INVOCATIONS_KEY) or []),
    ]:
        try:
            invocation = VerifierInvocation.model_validate(raw_invocation)
            existing = next((i for i in verifier_invocations if i.invocation_id == invocation.invocation_id), None)
            if existing is None:
                verifier_invocations.append(invocation)
            else:
                existing.model_calls.extend(ref for ref in invocation.model_calls if ref not in existing.model_calls)
                for field in ("grading_operations", "sandbox_observations"):
                    returned = getattr(invocation, field)
                    if returned is None:
                        continue
                    observed = getattr(existing, field)
                    if observed is None:
                        setattr(existing, field, returned)
                    elif observed != returned:
                        # Contradictory returned facts cannot establish authoritative verifier coverage.
                        gaps.append(ObservationGap(code=f"verifier_{field}_conflict"))
                        setattr(existing, field, [])
                if invocation.grading_record is not None:
                    existing.grading_record = invocation.grading_record
                if invocation.status != "unknown":
                    existing.status = invocation.status
                    existing.failure_kind = invocation.failure_kind
        except Exception:
            gaps.append(ObservationGap(code="verifier_invocation_invalid"))

    for raw_gap in capture.get("gaps") or []:
        if isinstance(raw_gap, dict):
            try:
                gaps.append(ObservationGap.model_validate(raw_gap))
            except Exception:
                gaps.append(ObservationGap(code="model_call_capture_gap_invalid"))
    if not isinstance(raw_trajectory, dict):
        # An agent that sends its own trajectory owns its turns, and an empty list there means no turn
        # completed. Otherwise, build turns only from calls explicitly referenced by invocations.
        turns = _turns_from_model_calls(
            task_id,
            rollout_id,
            invocations,
            model_calls,
            result.get("resolved"),
            verifier_invocations=verifier_invocations,
            compactions=compactions,
            include_payloads=include_payloads,
        )
    if not model_calls:
        gaps.append(ObservationGap(code="model_calls_unavailable"))
    if not turns and not producer_turns_observed:
        # A producer that published a trajectory and reported no turns has told
        # us something; only the absence of a producer leaves turns unavailable.
        # Without this, `rollout_missing_agent_turns` is skipped in exactly the
        # case it exists to catch.
        gaps.append(ObservationGap(code="turns_unavailable"))
    if not any(invocation.conversation for invocation in invocations):
        gaps.append(ObservationGap(code="conversation_unavailable"))

    # Canonical-only saved trajectories are replayable without their original envelope.
    # Prefer already validated canonical events on ID conflicts, retaining an explicit gap.
    report = FailureReportRow.report(result)
    if report.omitted:
        gaps.append(ObservationGap(code="failure_report_unavailable"))
    for supplied in (
        result.get("failure_events"),
        {key: event.model_dump(mode="json") for key, event in report.events.items()},
    ):
        if supplied is None:
            continue
        if not isinstance(supplied, dict):
            gaps.append(ObservationGap(code="failure_events_invalid"))
            continue
        combined = dict(failure_events)
        conflicts = []
        try:
            for event_id, event in supplied.items():
                incoming = FailureEvent.model_validate({"event_id": event_id, **event}).model_dump(mode="json")
                if event_id in combined:
                    retained = FailureEvent.model_validate({"event_id": event_id, **combined[event_id]}).model_dump(
                        mode="json"
                    )
                    if retained != incoming:
                        conflicts.append(event_id)
                else:
                    combined[event_id] = event
            validate_failure_events(combined)
        except (ValueError, TypeError, KeyError):
            gaps.append(ObservationGap(code="failure_events_invalid"))
            continue
        failure_events = combined
        for event_id in conflicts:
            gaps.append(ObservationGap(code="failure_event_conflict", detail=event_id))
            # The event map retains canonical evidence; a conflicting producer cannot
            # establish which event an imported reference meant.
            tools = [
                tool.model_copy(update={"failure_id": None})
                if tool.failure_id == event_id and not isinstance(tool, TrajectoryToolCall)
                else tool
                for tool in tools
            ]
    tools, tool_gaps = normalize_tool_calls(
        tools,
        capture_key=rollout_id,
        producer_id=raw_observations.get("source", "trajectory")
        if isinstance(raw_observations, dict)
        else "trajectory",
        model_calls=model_calls,
        invocations=invocations,
        failure_events=failure_events,
        observation_gaps=observation_gaps,
        observation_invocations=observed_invocations,
    )
    gaps, failure_events = _record_tool_failures(tools, gaps + tool_gaps, failure_events)
    # A retained invocation may precede the bundle's newer tool snapshot. Keep its
    # typed result coherent with the accepted attempt without replacing unrelated
    # conversation text or any independently captured model request/response.
    for invocation in invocations:
        for item in invocation.conversation:
            if getattr(item, "type", None) not in {"function_call_output", "custom_tool_call_output"}:
                continue
            matching = [
                tool
                for tool in tools
                if tool.invocation_id == invocation.invocation_id
                and tool.tool_call_id == item.call_id
                and (invocation.agent_instance is None or tool.agent_instance in {None, invocation.agent_instance})
            ]
            previous = previous_tool_outputs.get((invocation.invocation_id, item.call_id), [])
            if (
                len(matching) == 1
                and matching[0].output is not None
                and len(previous) == 1
                and previous[0] != matching[0].output
            ):
                item.output = matching[0].output

    gaps = [
        gap
        for gap in gaps
        if not (
            gap.code == "tool_completion_unavailable"
            and gap.span_id is not None
            and len(matches := [tool for tool in tools if gap.matches_tool(tool)]) == 1
            and matches[0].status not in {"unknown", "incomplete"}
            and (matches[0].completed_at is not None or any(t.completed_at is not None for t in matches[0].timings))
        )
    ]
    version = (
        "2.0"
        if (
            isinstance(raw_observations, dict)
            and raw_observations.get("schema_version") == "2.0"
            or isinstance(raw_trajectory, dict)
            and raw_trajectory.get("schema_version") == "2.0"
        )
        else "1.0"
    )
    return TrajectoryRecord(
        schema_version=schema_version or version,
        failure_events=failure_events if (schema_version or version) == "2.0" else {},
        task_id=task_id,
        rollout_id=rollout_id,
        invocations=invocations,
        verifier_invocations=verifier_invocations,
        turns=turns,
        model_calls=model_calls,
        tool_calls=tools,
        gaps=list(
            {(gap.code, gap.agent_instance, gap.invocation_id, gap.span_id, gap.detail): gap for gap in gaps}.values()
        ),
    )


def _attach_trajectory_record(
    row: dict[str, Any],
    result: dict[str, Any],
    *,
    schema_version: Literal["1.0", "2.0"] | None = None,
    include_payloads: bool = True,
) -> None:
    try:
        record = _build_trajectory_record(
            row, result, schema_version=schema_version, include_payloads=include_payloads
        )
        trajectory = record.model_dump(mode="json", context={"defer_v1_projection": True})
        if record.schema_version == "1.0":
            raw_bundle = result.get(NG_AGENT_OBSERVATIONS_KEY)
            try:
                if raw_bundle is not None:
                    AgentObservationBundle.model_validate(raw_bundle)
            except (ValueError, TypeError):
                # The builder retained the validation gap. Keep the malformed raw evidence
                # and decline ID changes when its reference constraints cannot be read.
                trajectory = project_trajectory_v1(trajectory, restore_native_ids=False)
            else:
                trajectory, bundle = project_result_v1(trajectory, raw_bundle)
                if bundle is not None:
                    result[NG_AGENT_OBSERVATIONS_KEY] = bundle
        result[NG_TRAJECTORY_KEY] = trajectory
    except Exception as exc:
        result.pop(NG_TRAJECTORY_KEY, None)
        logger.warning("Could not project standardized trajectory evidence.", exc_info=True)
        gap = ObservationGap(code="trajectory_projection_failed", detail=type(exc).__name__).model_dump(
            mode="json", exclude_none=True
        )
        target = result.get("ng_model_call_capture")
        if not isinstance(target, dict):
            target = result.get(NG_AGENT_OBSERVATIONS_KEY)
        gap_attached = False
        if isinstance(target, dict):
            gaps = target.setdefault("gaps", [])
            if isinstance(gaps, list):
                gaps.append(gap)
                gap_attached = True
        if not gap_attached:
            try:
                task_id, rollout_id = _trajectory_identity(row)
                result[NG_TRAJECTORY_KEY] = TrajectoryRecord(
                    task_id=task_id,
                    rollout_id=rollout_id,
                    gaps=[ObservationGap.model_validate(gap)],
                ).model_dump(mode="json")
            except Exception:
                logger.warning("Could not retain the trajectory projection failure gap.", exc_info=True)
    else:
        # Raw capture payloads remain as a fallback on failure. After success,
        # ng_trajectory owns them, so remove only the duplicate copies.
        _strip_capture_payloads(result)


def _nonnegative_int(value: Any) -> Optional[int]:
    return value if type(value) is int and value >= 0 else None
