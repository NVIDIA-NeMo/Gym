# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Artifact normalization and single-rollout health checks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import Any

from nemo_gym.core.failure_kinds import VERIFIER_ERROR
from nemo_gym.core.failure_transport import SCORED_DESPITE_FAILURE_OPERATION
from nemo_gym.models.capture_format import opening_key
from nemo_gym.rollouts.health.timeouts import _timeout_events
from nemo_gym.rollouts.health.types import (
    ROLLOUT_INDEX_KEY,
    TASK_INDEX_KEY,
    CheckInput,
    CheckScope,
    CheckSpec,
    CheckSubject,
    Finding,
    _AgentStep,
    _CallBindings,
)
from nemo_gym.trajectory.trajectory_record import TrajectoryRecord


CHECK_REGISTRY: tuple[CheckSpec, ...] = (
    CheckSpec(
        id="check_execution_error",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.CHECK_EXECUTION,
        reads=frozenset({CheckInput.RECORD}),
    ),
    CheckSpec(
        id="record_unreadable",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.RECORD,
        reads=frozenset({CheckInput.RECORD}),
    ),
    CheckSpec(
        id="rollout_duplicate_identity",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.ROLLOUT,
        reads=frozenset({CheckInput.RECORD}),
    ),
    CheckSpec(
        id="rollout_missing_agent_turns",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.ROLLOUT,
        reads=frozenset({CheckInput.RECORD, CheckInput.TRAJECTORY, CheckInput.AGENT_TURNS}),
    ),
    CheckSpec(
        id="rollout_ended_on_failed_model_call",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.ROLLOUT,
        reads=frozenset({CheckInput.RECORD, CheckInput.TRAJECTORY, CheckInput.OBSERVED_MODEL_CALLS}),
    ),
    CheckSpec(
        id="agent_turn_hollow",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.AGENT_TURN,
        reads=frozenset({CheckInput.RECORD, CheckInput.TRAJECTORY, CheckInput.AGENT_TURNS}),
    ),
    CheckSpec(
        id="model_call_zero_completion_tokens",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.MODEL_CALL,
        reads=frozenset({CheckInput.RECORD, CheckInput.TRAJECTORY, CheckInput.OWNED_MODEL_CALLS}),
    ),
    CheckSpec(
        id="model_call_missing_token_counts",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.MODEL_CALL,
        reads=frozenset({CheckInput.RECORD, CheckInput.TRAJECTORY, CheckInput.OWNED_MODEL_CALLS}),
    ),
    CheckSpec(
        id="trajectory_capture_mismatch",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.TRAJECTORY_CAPTURE,
        reads=frozenset({CheckInput.RECORD, CheckInput.TRAJECTORY, CheckInput.OWNED_MODEL_CALLS}),
    ),
    CheckSpec(
        id="rollout_token_count_mismatch",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.ROLLOUT,
        reads=frozenset({CheckInput.RECORD, CheckInput.TRAJECTORY, CheckInput.OWNED_MODEL_CALLS}),
    ),
    CheckSpec(
        id="model_call_runaway_generation",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.MODEL_CALL,
        reads=frozenset({CheckInput.RECORD, CheckInput.TRAJECTORY, CheckInput.OWNED_MODEL_CALLS}),
    ),
    CheckSpec(
        id="rollout_tool_call_failed",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.ROLLOUT,
        reads=frozenset({CheckInput.RECORD, CheckInput.TRAJECTORY}),
    ),
    CheckSpec(
        id="rollout_verifier_error",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.ROLLOUT,
        reads=frozenset({CheckInput.RECORD}),
    ),
    CheckSpec(
        id="rollout_scored_despite_failure",
        evaluation_scope=CheckScope.ROLLOUT,
        subject=CheckSubject.ROLLOUT,
        reads=frozenset({CheckInput.RECORD}),
    ),
    CheckSpec(
        id="task_consistently_unhealthy",
        evaluation_scope=CheckScope.TASK,
        subject=CheckSubject.TASK,
        reads=frozenset({CheckInput.REPEAT_VERDICTS}),
    ),
    CheckSpec(
        id="task_no_successful_model_calls",
        evaluation_scope=CheckScope.TASK,
        subject=CheckSubject.TASK,
        reads=frozenset({CheckInput.REPEAT_DIGESTS}),
    ),
    CheckSpec(
        id="run_excessive_failures",
        evaluation_scope=CheckScope.RUN,
        subject=CheckSubject.RUN,
        reads=frozenset({CheckInput.RUN_ACCOUNTING}),
    ),
)

_ROLLOUT_SPECS = tuple(spec for spec in CHECK_REGISTRY if spec.evaluation_scope == CheckScope.ROLLOUT)
_TASK_SPECS = tuple(spec for spec in CHECK_REGISTRY if spec.evaluation_scope == CheckScope.TASK)


def normalize_ignored_checks(checks: Sequence[str] | str | None) -> tuple[str, ...]:
    """Normalize and validate check IDs supplied by library, CLI, or Hydra config."""
    if checks is None:
        return ()
    raw_checks = checks.split(",") if isinstance(checks, str) else checks
    normalized = tuple(
        dict.fromkeys(
            "rollout_ended_on_failed_model_call" if check.strip() == "model_call_failed" else check.strip()
            for check in raw_checks
            if check.strip()
        )
    )
    known_checks = {spec.id for spec in CHECK_REGISTRY}
    unknown_checks = sorted(set(normalized) - known_checks)
    if unknown_checks:
        raise ValueError(f"Unknown rollout health check(s): {', '.join(unknown_checks)}")
    return normalized


def _subject(task_index: int | str, rollout_index: int | str | None = None) -> dict[str, int | str]:
    subject: dict[str, int | str] = {TASK_INDEX_KEY: task_index}
    if rollout_index is not None:
        subject[ROLLOUT_INDEX_KEY] = rollout_index
    return subject


def _nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return any(_nonempty(item) for item in value)
    if isinstance(value, dict):
        return any(
            _nonempty(value.get(key))
            for key in (
                "text",
                "content",
                "output_text",
                "answer",
                "refusal",
                "encrypted_content",
                "reasoning",
                "reasoning_content",
                "summary",
            )
        )
    return False


def _reasoning_nonempty(value: Any) -> bool:
    """Whether a turn's reasoning holds anything, Anthropic Messages thinking blocks included.

    Kept out of ``_nonempty``, which also decides whether a response is actionable, so that thinking never counts
    as an answer there.
    """
    if isinstance(value, (list, tuple)):
        return any(_reasoning_nonempty(item) for item in value)
    if isinstance(value, dict):
        if value.get("type") == "thinking":
            return _nonempty(value.get("thinking")) or _nonempty(value.get("signature"))
        if value.get("type") == "redacted_thinking":
            return _nonempty(value.get("data"))
    return _nonempty(value)


def _call_ref_key(ref: Any) -> str | None:
    if not isinstance(ref, dict):
        return None
    if ref.get("model_call_id"):
        return f"call:{ref['model_call_id']}"
    model_ref = ref.get("model_ref")
    response_id = ref.get("response_id")
    if isinstance(model_ref, dict) and response_id:
        return f"response:{model_ref.get('type')}:{model_ref.get('name')}:{response_id}"
    return None


_AGENT_TOOL_CALL_TYPES = frozenset(
    {
        "function_call",
        "tool_call",
        "tool_use",
        "mcp_call",
        "mcp_list_tools",
        "mcp_approval_request",
        "file_search_call",
        "web_search_call",
        "computer_call",
        "image_generation_call",
        "code_interpreter_call",
        "local_shell_call",
        "custom_tool_call",
    }
)

_INCOMPLETE_MODEL_CALL_GAPS = frozenset(
    {
        "model_calls_unavailable",
        "model_call_capture_incomplete",
        "model_call_capture_records_unreadable",
        "model_call_capture_unreadable",
    }
)

_REFERENCE_CONTRADICTION_GAPS = {
    "model_call_reference_unmatched": "missing_captured_call",
    "model_call_reference_ambiguous": "duplicated_captured_call",
    "model_call_reference_conflict": "conflicting_call_ownership",
}

_LENGTH_LIMIT_FINISH_REASONS = frozenset({"length", "max_output_tokens", "max_tokens"})


def _item_has_tool_call(item: Any) -> bool:
    if isinstance(item, (list, tuple)):
        return any(_item_has_tool_call(value) for value in item)
    if not isinstance(item, dict):
        return False
    if item.get("type") in _AGENT_TOOL_CALL_TYPES:
        return True
    return bool(item.get("tool_calls"))


def _canonical_trajectory(record: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    raw = record.get("ng_trajectory")
    if raw is None:
        return None, None
    try:
        return TrajectoryRecord.model_validate(raw).model_dump(mode="json"), None
    except Exception as exc:
        return None, type(exc).__name__


def _trajectory_has_gap(trajectory: dict[str, Any], code: str) -> bool:
    return any(isinstance(gap, dict) and gap.get("code") == code for gap in trajectory.get("gaps") or [])


def _trajectory_has_any_gap(trajectory: dict[str, Any], codes: frozenset[str]) -> bool:
    return any(isinstance(gap, dict) and gap.get("code") in codes for gap in trajectory.get("gaps") or [])


def _trajectory_reference_contradictions(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        gap
        for gap in trajectory.get("gaps") or []
        if isinstance(gap, dict) and gap.get("code") in _REFERENCE_CONTRADICTION_GAPS
    ]


def _agent_steps(trajectory: dict[str, Any]) -> list[_AgentStep]:
    """Normalize canonical TrajectoryTurn records for structural checks."""
    steps = []
    for position, turn in enumerate(trajectory.get("turns") or []):
        refs = tuple(filter(None, (_call_ref_key(ref) for ref in turn.get("model_calls") or [])))
        steps.append(
            _AgentStep(
                locator={"turn": turn.get("turn_no", position)},
                has_message=_nonempty(turn.get("answer")) or _reasoning_nonempty(turn.get("reasoning_content")),
                has_tool_calls=_item_has_tool_call(turn.get("answer")),
                model_call_refs=refs,
            )
        )
    return steps


class PayloadUnavailable(Exception):
    """A check needs a request that the row only references (``payload_ref``), and no capture provides it.

    ``findings`` are what the check concluded without that request: a check that judges each model or turn on its
    own keeps the findings of those it could judge, and only its coverage is incomplete.
    """

    def __init__(self, message: str, *, findings: Sequence[Finding] = ()) -> None:
        super().__init__(message)
        self.findings = list(findings)


# For the record being evaluated: the opening key (`_conversation_head`) of the request a ``payload_ref`` names, read
# from the run's captures. It raises ``PayloadUnavailable`` when the line cannot be read; ``None`` without captures.
REFERENCED_CONVERSATION_HEADS: ContextVar[Callable[[dict[str, Any]], Any] | None] = ContextVar(
    "REFERENCED_CONVERSATION_HEADS", default=None
)


def _normalized_trajectory_calls(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    # The session each invocation belongs to: activations of one harness session share it.
    sessions = {
        invocation["invocation_id"]: invocation.get("harness_session_id") or invocation["invocation_id"]
        for invocation in trajectory.get("invocations") or []
        if isinstance(invocation, dict) and invocation.get("invocation_id")
    }
    calls: list[dict[str, Any]] = []
    for position, raw in enumerate(trajectory.get("model_calls") or []):
        metadata = raw.get("response_metadata") or {}
        tokens = raw.get("token_stats") or {}
        calls.append(
            {
                "call_index": position,
                # Ordering signal. `call_index` is the position in the merged
                # trajectory list, which is not chronological.
                "started_at": raw.get("started_at"),
                "model_call_id": raw.get("model_call_id"),
                "response_id": metadata.get("response_id"),
                "model_ref": metadata.get("model_ref"),
                "status_code": metadata.get("status_code"),
                "response_status": metadata.get("response_status"),
                "finish_reason": metadata.get("finish_reason"),
                "error_category": metadata.get("error_category"),
                "upstream_attempted": metadata.get("upstream_attempted"),
                "failure_report": metadata.get("failure_report"),
                "model_operations": metadata.get("model_operations"),
                "upstream_status_code": metadata.get("upstream_status_code"),
                "local_response_reason": metadata.get("local_response_reason"),
                "tokens_in": tokens.get("prompt_tokens"),
                "tokens_out": tokens.get("completion_tokens"),
                "request": raw.get("request"),
                "response": raw.get("response"),
                "payload_ref": raw.get("payload_ref"),
                "session": sessions.get(raw.get("client_session_id"), raw.get("client_session_id")),
            }
        )
    return calls


def _is_failed(call: dict[str, Any]) -> bool:
    status = call.get("status_code")
    response_status = call.get("response_status")
    return (
        (isinstance(status, int) and status >= 400)
        or bool(call.get("error_category"))
        or (isinstance(response_status, str) and response_status in {"failed", "error", "cancelled"})
    )


def _is_successful(call: dict[str, Any]) -> bool:
    status = call.get("status_code")
    return not _is_failed(call) and (status is None or (isinstance(status, int) and 200 <= status < 400))


# The categories vllm_model records for an upstream refusal on length: the conversation outgrew the window, or the
# request's own output budget exceeds all of it.
_LENGTH_REFUSAL_CATEGORIES = frozenset({"context_length_exceeded", "invalid_output_token_parameter"})


def _is_length_refusal(call: dict[str, Any]) -> bool:
    """An upstream refusal on length, of either kind: the engine generated nothing, so the token checks have nothing
    to read. Only an overflow (`_is_context_overflow_rejection`) can be the model's own end."""
    return (
        call.get("upstream_attempted") is True
        and call.get("upstream_status_code") == 400
        and not _LENGTH_REFUSAL_CATEGORIES.isdisjoint({call.get("local_response_reason"), call.get("error_category")})
    )


def _is_context_overflow_rejection(call: dict[str, Any]) -> bool:
    """Exclude only explicit upstream context rejections, never inferred empty generations."""
    return (
        call.get("upstream_attempted") is True
        and call.get("upstream_status_code") == 400
        and (
            call.get("local_response_reason") == "context_length_exceeded"
            or call.get("error_category") == "context_length_exceeded"
        )
    )


def _is_failed_attempt(call: dict[str, Any]) -> bool:
    """A failed model call that returned no finished response, so it has no usage to account for.

    Covers HTTP error replies and calls cut by a cancellation or timeout. This does not mean
    nothing was generated: the server may have spent tokens on a cut call, and a cut stream may
    have delivered part of its output first. Gym cannot tell which from the capture (the first
    streamed event can arrive before any token), so these calls are skipped rather than guessed
    at; `run.stats.model_call_errors.usage_unknown` counts them. Whether the rollout recovered is
    `rollout_ended_on_failed_model_call`'s question.

    A failed call that did finish (it has a finish reason) keeps the token checks, as does a
    body capture could not parse, which is a capture defect rather than a failed call.
    """
    return (
        _is_failed(call) and call.get("finish_reason") is None and call.get("error_category") != "capture_parse_error"
    )


def _call_identity(call: dict[str, Any]) -> str | None:
    if call.get("model_call_id"):
        return f"call:{call['model_call_id']}"
    model_ref = call.get("model_ref")
    response_id = call.get("response_id")
    if isinstance(model_ref, dict) and response_id:
        return f"response:{model_ref.get('type')}:{model_ref.get('name')}:{response_id}"
    if response_id:
        return f"response::{response_id}"
    return None


def _item_model_call_references(items: Any) -> tuple[tuple[str, dict[str, Any]], ...]:
    """Return usable model-call references from turns or invocations."""
    return tuple(
        (reference, raw_reference)
        for item in items or []
        if isinstance(item, dict)
        for raw_reference in item.get("model_calls") or []
        if isinstance(raw_reference, dict) and (reference := _call_ref_key(raw_reference)) is not None
    )


def _call_reference_signature(reference: dict[str, Any]) -> tuple[str, str, str, str]:
    model_ref = reference.get("model_ref")
    return (
        str(reference.get("model_call_id") or ""),
        str(model_ref.get("type") or "") if isinstance(model_ref, dict) else "",
        str(model_ref.get("name") or "") if isinstance(model_ref, dict) else "",
        str(reference.get("response_id") or ""),
    )


def _deduplicate_reference_items(
    reference_items: Sequence[tuple[str, dict[str, Any]]],
) -> tuple[tuple[str, dict[str, Any]], ...]:
    unique: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for reference, raw_reference in reference_items:
        signature = _call_reference_signature(raw_reference)
        if signature in seen:
            continue
        seen.add(signature)
        unique.append((reference, raw_reference))
    return tuple(unique)


def _bind_policy_call_views(
    trajectory: dict[str, Any], calls: list[dict[str, Any]]
) -> tuple[_CallBindings, _CallBindings]:
    """Bind turn-only and turn-or-invocation references with shared indexes and resolutions."""
    turn_reference_items = _deduplicate_reference_items(_item_model_call_references(trajectory.get("turns")))
    invocation_reference_items = _item_model_call_references(trajectory.get("invocations"))
    owned_reference_items = _deduplicate_reference_items((*turn_reference_items, *invocation_reference_items))

    calls_by_call_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    calls_by_response: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for call in calls:
        if call.get("model_call_id"):
            calls_by_call_id[str(call["model_call_id"])].append(call)
        model_ref = call.get("model_ref")
        response_id = call.get("response_id")
        if isinstance(model_ref, dict) and response_id:
            calls_by_response[(str(model_ref.get("type")), str(model_ref.get("name")), str(response_id))].append(call)

    resolved: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for _, raw_reference in owned_reference_items:
        model_call_id = raw_reference.get("model_call_id")
        model_ref = raw_reference.get("model_ref")
        response_id = raw_reference.get("response_id")
        if model_call_id:
            matches = [
                call
                for call in calls_by_call_id.get(str(model_call_id), [])
                if (model_ref is None or model_ref == call.get("model_ref"))
                and (response_id is None or response_id == call.get("response_id"))
            ]
        else:
            assert isinstance(model_ref, dict) and response_id
            response_key = (str(model_ref.get("type")), str(model_ref.get("name")), str(response_id))
            matches = calls_by_response.get(response_key, [])
        resolved[_call_reference_signature(raw_reference)] = matches

    call_positions = {id(call): position for position, call in enumerate(calls)}

    def build_bindings(reference_items: tuple[tuple[str, dict[str, Any]], ...]) -> _CallBindings:
        matched_calls: list[dict[str, Any]] = []
        matched_positions: set[int] = set()
        missing_references: list[str] = []
        duplicated_references: list[tuple[str, int]] = []
        for reference, raw_reference in reference_items:
            matches = resolved[_call_reference_signature(raw_reference)]
            if not matches:
                missing_references.append(reference)
            elif len(matches) > 1:
                duplicated_references.append((reference, len(matches)))
            else:
                call = matches[0]
                call_position = call_positions[id(call)]
                if call_position not in matched_positions:
                    matched_positions.add(call_position)
                    matched_calls.append(call)
        matched_calls.sort(key=lambda call: call_positions[id(call)])
        return _CallBindings(
            references=tuple(reference for reference, _ in reference_items),
            matched_calls=tuple(matched_calls),
            missing_references=tuple(missing_references),
            duplicated_references=tuple(duplicated_references),
            # What each reference resolved to, for the hollow-turn exemption. A missing reference resolves to (),
            # so its empty turn stays flagged.
            resolutions={
                _call_reference_signature(raw_reference): tuple(resolved[_call_reference_signature(raw_reference)])
                for _, raw_reference in reference_items
            },
        )

    return build_bindings(turn_reference_items), build_bindings(owned_reference_items)


def _replay_identity(call: dict[str, Any]) -> str | None:
    # Gym assigns model_call_id per invocation. Provider response IDs are only a
    # fallback: some backends reuse a placeholder response ID for distinct calls.
    return _call_identity(call)


def _call_locator(call: dict[str, Any], fallback: int) -> dict[str, int | str]:
    return {"call_id": str(call.get("model_call_id") or call.get("response_id") or fallback)}


def _chat_has_usable_tool_call(calls: Any) -> bool:
    if not isinstance(calls, list):
        return False
    for call in calls:
        if not isinstance(call, dict) or call.get("type") not in ("function", "custom"):
            continue
        payload = call.get(call["type"])
        if (
            isinstance(call.get("id"), str)
            and call["id"].strip()
            and isinstance(payload, dict)
            and isinstance(payload.get("name"), str)
            and payload["name"].strip()
        ):
            return True
    return False


def _response_has_usable_output(response: Any) -> bool:
    """Whether a saved response holds something the agent can act on: answer text, a refusal or a tool call, in the
    Responses, Chat Completions or Messages shape. Reasoning alone, a summary of it included, is not usable."""
    if not isinstance(response, dict):
        return False
    if _nonempty(response.get("output_text")):
        return True
    output = response.get("output")
    for item in output if isinstance(output, list) else []:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("type"), str)
            or not item["type"].strip()
            or item["type"] == "reasoning"
        ):
            continue
        if item["type"] == "function_call":
            # Empty required strings pass response-schema validation but cannot identify an executable call.
            if all(isinstance(item.get(key), str) and item[key].strip() for key in ("name", "call_id")):
                return True
            continue
        # Any other output item is a tool call of some kind.
        if item.get("type") != "message" or _nonempty(item.get("content")):
            return True
    content = response.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    for block in content if isinstance(content, list) else []:
        if isinstance(block, dict) and (
            block.get("type") == "tool_use" or (block.get("type") == "text" and _nonempty(block.get("text")))
        ):
            return True
    choices = response.get("choices")
    for choice in choices if isinstance(choices, list) else []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        if (
            _nonempty(choice.get("text"))
            or _nonempty(message.get("content"))
            or _nonempty(message.get("refusal"))
            or _chat_has_usable_tool_call(message.get("tool_calls"))
        ):
            return True
    return False


def _usage_tokens(usage: Any) -> tuple[int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None
    prompt = usage.get("input_tokens", usage.get("prompt_tokens"))
    completion = usage.get("output_tokens", usage.get("completion_tokens"))
    return (
        prompt if type(prompt) is int and prompt >= 0 else None,
        completion if type(completion) is int and completion >= 0 else None,
    )


def _token_count(call: dict[str, Any], key: str) -> int:
    value = call.get(key)
    return value if type(value) is int and value >= 0 else 0


def _transcript_tokens(record: dict[str, Any]) -> tuple[int, int, bool]:
    response = record.get("response")
    usage = response.get("usage") if isinstance(response, dict) else None
    prompt, completion = _usage_tokens(usage)
    return prompt or 0, completion or 0, prompt is not None and completion is not None


def _rollout_missing_agent_turns(
    record: dict[str, Any], trajectory: dict[str, Any], subject: dict[str, int | str]
) -> list[Finding]:
    steps = _agent_steps(trajectory)
    if any(step.has_model_activity for step in steps):
        return []
    detail: dict[str, Any] = {"reason": "no agent turn with model activity"}
    # A sandbox the provider ended for exceeding a resource limit explains the missing turns. The finding stays: the
    # detail only says the absence was expected.
    limit = record.get("sandbox_resource_limit")
    resource = limit.get("resource") if isinstance(limit, dict) else None
    if isinstance(resource, str) and resource:
        detail["expected_absence"] = f"sandbox_resource_limit:{resource}"
    return [Finding(check="rollout_missing_agent_turns", subject=subject, detail=detail)]


def _agent_turn_hollow(
    trajectory: dict[str, Any], bindings: _CallBindings, subject: dict[str, int | str]
) -> list[Finding]:
    # An empty turn that ended on its own model call being rejected for a full context is the model filling its
    # context, when another check accounts for that overflow (`_turn_ended_on_context_overflow`). The exemption is not
    # applied when an incomplete capture leaves those checks unobserved. The calls are optional evidence here: without
    # captured calls, every empty turn is still flagged.
    incomplete = _trajectory_has_any_gap(trajectory, _INCOMPLETE_MODEL_CALL_GAPS)
    chains = _model_chains(_normalized_trajectory_calls(trajectory))
    findings = []
    unavailable: PayloadUnavailable | None = None
    for step, turn in zip(_agent_steps(trajectory), trajectory.get("turns") or [], strict=True):
        if step.has_message or step.has_tool_calls:
            continue
        if not incomplete:
            try:
                if _turn_ended_on_context_overflow(turn, bindings, chains):
                    continue
            except PayloadUnavailable as error:
                # This turn cannot be judged; the others still are.
                unavailable = error
                continue
        findings.append(
            Finding(
                check="agent_turn_hollow",
                subject=subject,
                locator=step.locator,
                detail={"reason": "agent turn has no message or tool calls"},
            )
        )
    if unavailable is not None:
        raise PayloadUnavailable(str(unavailable), findings=findings) from unavailable
    return findings


def _turn_ended_on_context_overflow(
    turn: dict[str, Any], bindings: _CallBindings, chains: dict[Any, list[dict[str, Any]]]
) -> bool:
    """Whether a turn's own model calls end on a context-overflow rejection that another check accounts for.

    Each of the turn's references must resolve to exactly one call: a call that another turn's reference
    resolved says nothing about this turn. Of the turn's calls, the last in time decides, as in
    `_chain_ended_on_failure`, so an overflow followed by an empty retry is still hollow. When the calls
    cannot be ordered, every one must be an overflow.

    Each such overflow must be accounted for: by a success of the same model in the same conversation, or by
    `rollout_ended_on_failed_model_call` flagging that model's chain. An unordered chain that mixes in another
    conversation's success is flagged by neither, so its empty turn stays hollow.
    """
    calls = []
    for raw_reference in turn.get("model_calls") or []:
        if not isinstance(raw_reference, dict) or _call_ref_key(raw_reference) is None:
            continue
        matches = bindings.resolutions.get(_call_reference_signature(raw_reference), ())
        if len(matches) != 1:
            return False
        calls.append(matches[0])
    if not calls:
        return False
    ends = calls
    if all(call.get("started_at") is not None for call in calls):
        ends = sorted(calls, key=lambda call: (call.get("started_at") or 0.0, call.get("call_index") or 0))[-1:]
    for end in ends:
        if not _is_context_overflow_rejection(end):
            return False
        ref = end.get("model_ref")
        chain = chains.get((ref.get("type"), ref.get("name")) if isinstance(ref, dict) else None, [])
        answered = any(_is_successful(call) and _same_conversation(call, end) for call in chain)
        if not answered and not _chain_ended_on_failure(chain):
            return False
    return True


def _model_call_zero_completion_tokens(bindings: _CallBindings, subject: dict[str, int | str]) -> list[Finding]:
    return [
        Finding(
            check="model_call_zero_completion_tokens",
            subject=subject,
            locator=_call_locator(call, position),
            detail={"completion_tokens": 0},
        )
        for position, call in enumerate(bindings.matched_calls)
        if not _is_length_refusal(call) and not _is_failed_attempt(call) and call.get("tokens_out") == 0
    ]


def _model_call_missing_token_counts(bindings: _CallBindings, subject: dict[str, int | str]) -> list[Finding]:
    return [
        Finding(
            check="model_call_missing_token_counts",
            subject=subject,
            locator=_call_locator(call, position),
            detail={
                "missing": [
                    field
                    for field, key in (("prompt_tokens", "tokens_in"), ("completion_tokens", "tokens_out"))
                    if call.get(key) is None
                ]
            },
        )
        for position, call in enumerate(bindings.matched_calls)
        if not _is_length_refusal(call)
        and not _is_failed_attempt(call)
        and (call.get("tokens_in") is None or call.get("tokens_out") is None)
    ]


def _trajectory_capture_mismatch(
    trajectory: dict[str, Any],
    bindings: _CallBindings,
    subject: dict[str, int | str],
) -> list[Finding]:
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    for reference in bindings.missing_references:
        locator = reference.split(":")[-1]
        finding_key = ("missing_captured_call", locator)
        if finding_key in seen:
            continue
        seen.add(finding_key)
        findings.append(
            Finding(
                check="trajectory_capture_mismatch",
                subject=subject,
                locator={"call_id": locator},
                detail={"kind": "missing_captured_call"},
            )
        )
    for reference, count in bindings.duplicated_references:
        locator = reference.split(":")[-1]
        finding_key = ("duplicated_captured_call", locator)
        if finding_key in seen:
            continue
        seen.add(finding_key)
        findings.append(
            Finding(
                check="trajectory_capture_mismatch",
                subject=subject,
                locator={"call_id": locator},
                detail={"kind": "duplicated_captured_call", "count": count},
            )
        )
    for gap in _trajectory_reference_contradictions(trajectory):
        kind = _REFERENCE_CONTRADICTION_GAPS[gap["code"]]
        detail = gap.get("detail") or "unknown"
        locator = str(detail).split(":")[-1]
        if (kind, locator) in seen:
            continue
        findings.append(
            Finding(
                check="trajectory_capture_mismatch",
                subject=subject,
                locator={"call_id": locator},
                detail={
                    "kind": kind,
                    "observation_gap": gap["code"],
                    "invocation_id": gap.get("invocation_id"),
                },
            )
        )
    return findings


def _model_key(call: dict[str, Any]) -> Any:
    """The model a call went to, as `_model_chains` keys it."""
    ref = call.get("model_ref")
    return (ref.get("type"), ref.get("name")) if isinstance(ref, dict) else None


def _model_chains(calls: Sequence[dict[str, Any]]) -> dict[Any, list[dict[str, Any]]]:
    """Group calls by the model they went to."""
    chains: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for call in calls:
        chains[_model_key(call)].append(call)
    return chains


def _conversation_head(call: dict[str, Any]) -> str | None:
    """A key for how the conversation a call continues opens: its instructions, system prompt, or first message
    (``opening_key``).

    Calls of one conversation share it; another conversation on the same model server, such as a user simulator's,
    opens differently. A call whose request was not captured has none. A request the row only references is read
    from its capture; when that is not possible, ``PayloadUnavailable`` leaves the asking check unobserved.
    """
    request = call.get("request")
    if request is None and call.get("payload_ref") is not None:
        read_head = REFERENCED_CONVERSATION_HEADS.get()
        if read_head is None:
            raise PayloadUnavailable(f"request of model call {call.get('model_call_id')} is only referenced")
        return read_head(call["payload_ref"])
    return opening_key(request)


def _same_conversation(call: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether two calls continue one conversation: their requests open the same way, and no captured session
    tells them apart. Two agents can share instructions, so a session only ever separates calls."""
    head = _conversation_head(call)
    sessions = {call.get("session"), other.get("session")} - {None}
    return head is not None and head == _conversation_head(other) and len(sessions) <= 1


def _chain_ended_on_failure(chain: Sequence[dict[str, Any]]) -> bool:
    """Whether this model's own last call, in time, failed.

    Per model rather than across every captured call: a judge or auxiliary
    request landing after a failed policy call would otherwise read as the
    rollout recovering, and hide the failure.

    Without timestamps a multi-call chain cannot be ordered -- `call_index` is
    the position in the merged trajectory list, so a producer-supplied retry
    can precede the attempt it retried. Say nothing rather than call a
    recovered rollout unhealthy.

    A last call the upstream rejected because the context was full is the
    model's own end, scored like any other answer, once the model has answered
    earlier in the same conversation (`_same_conversation`). A success in another
    conversation on the same server, such as a user simulator's or another
    session's, says nothing of whether this request fit. Before any answer the request never fit the deployment (a
    prompt or output budget too large for it), which is a failure like any
    other. An unordered chain of only failures has no answer and ended on one of
    them, so it is flagged.
    """
    if not chain:
        return False
    failed = [call for call in chain if _is_failed(call)]
    if not failed:
        return False
    if all(call.get("started_at") is not None for call in chain):
        last = sorted(chain, key=lambda call: (call.get("started_at") or 0.0, call.get("call_index") or 0))[-1]
        if not _is_failed(last):
            return False
        if not _is_context_overflow_rejection(last):
            return True
        # Only an overflow needs the conversations compared, so referenced requests are read only then.
        return not any(_is_successful(call) and _same_conversation(call, last) for call in chain)
    return len(failed) == len(chain)


def _time_order(call: dict[str, Any]) -> tuple[float, int]:
    return (call.get("started_at") or 0.0, call.get("call_index") or 0)


def _last_call(chain: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return sorted(chain, key=_time_order)[-1]


def _has_model_outcome_timeout(record: dict[str, Any]) -> bool:
    """Whether the row carries a typed model-outcome timeout (`TimeoutEvent.model_outcome`). A row without one keeps
    every failed ending flagged."""
    events, _ = _timeout_events(record)
    return any(event.model_outcome for event in events)


def _is_cancelled_cut(call: dict[str, Any]) -> bool:
    """A call cancelled without an HTTP error status, as a time limit leaves the call in flight."""
    status = call.get("status_code")
    return not (isinstance(status, int) and status >= 400) and "cancelled" in {
        call.get("error_category"),
        call.get("response_status"),
    }


def _verifier_call_ids(trajectory: dict[str, Any]) -> frozenset[str]:
    """The model calls the trajectory's verifier invocations own (`exclude_verifier_model_calls`)."""
    return frozenset(
        str(reference["model_call_id"])
        for invocation in trajectory.get("verifier_invocations") or []
        if isinstance(invocation, dict)
        for reference in invocation.get("model_calls") or []
        if isinstance(reference, dict) and reference.get("model_call_id")
    )


def _agent_call_test(
    chain: Sequence[dict[str, Any]], owned_calls: Sequence[dict[str, Any]], verifier_call_ids: frozenset[str]
) -> tuple[Callable[[dict[str, Any]], bool], Callable[[dict[str, Any]], Any]]:
    """A test of whether a call is the agent's own, and the key of the conversation a call continues, over one chain.

    A call a verifier invocation owns is never the agent's. Otherwise a call is the agent's own when one of its turns
    binds it, when it continues a conversation the agent's turns own (`_same_conversation`), or when its model's chain
    holds one conversation and no verifier call. A judge or user simulator on the agent's model server opens another.
    A bound call needs no opening, so a row saved without request payloads keeps it. Each call's opening is read at
    most once, and the agent's openings and the one-conversation answer are worked out once per chain.
    """
    owned_ids = {id(call) for call in owned_calls}
    heads: dict[int, Any] = {}
    agent_openings: dict[Any, set[Any]] | None = None
    one_conversation: bool | None = None

    def head(call: dict[str, Any]) -> Any:
        if id(call) not in heads:
            heads[id(call)] = _conversation_head(call)
        return heads[id(call)]

    def is_verifier(call: dict[str, Any]) -> bool:
        return call.get("model_call_id") is not None and str(call["model_call_id"]) in verifier_call_ids

    def is_agent(call: dict[str, Any]) -> bool:
        nonlocal agent_openings, one_conversation
        if is_verifier(call):
            return False
        if id(call) in owned_ids:
            return True
        if agent_openings is None:
            agent_openings = defaultdict(set)
            for owned in owned_calls:
                if (opening := head(owned)) is not None:
                    agent_openings[opening].add(owned.get("session"))
        opening, session = head(call), call.get("session")
        sessions = agent_openings.get(opening) if opening is not None else None
        if sessions is not None and (session is None or None in sessions or session in sessions):
            return True
        if one_conversation is None:
            first = head(chain[0])
            one_conversation = (
                first is not None
                and not any(is_verifier(other) for other in chain)
                and all(head(other) == first for other in chain)
                and len({other.get("session") for other in chain} - {None}) <= 1
            )
        return one_conversation

    known_sessions: dict[tuple[str, Any], set[Any]] | None = None

    def role(call: dict[str, Any]) -> str:
        return "agent" if is_agent(call) else "verifier" if is_verifier(call) else "other"

    def conversation(call: dict[str, Any]) -> Any:
        """The conversation a call continues: the agent's own calls are one; a verifier's and any other caller's are
        told apart by role, opening and session. As in `_same_conversation`, only two known sessions tell calls apart,
        so a call without one joins the session its opening has, when that opening has a single one. A call without
        an opening stands alone."""
        nonlocal known_sessions
        if role(call) == "agent":
            return ("agent",)
        opening = head(call)
        if opening is None:
            return ("unknown", id(call))
        if known_sessions is None:
            known_sessions = defaultdict(set)
            for other in chain:
                if role(other) != "agent" and other.get("session") is not None and head(other) is not None:
                    known_sessions[(role(other), head(other))].add(other.get("session"))
        session = call.get("session")
        if session is None:
            sessions = known_sessions.get((role(call), opening), set())
            session = next(iter(sessions)) if len(sessions) == 1 else None
        return (role(call), opening, session)

    return is_agent, conversation


def _unexcused_ending(
    chain: Sequence[dict[str, Any]],
    timed_out: bool,
    owned_calls: Sequence[dict[str, Any]],
    verifier_call_ids: frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """The failed call a chain ended on that the row's typed events do not account for, or None when they account for
    every failed ending.

    The events account for the agent's own call cancelled when a model-outcome limit fired; a call with an HTTP error
    status, such as a 5xx, stays a failure. Every other conversation on the model keeps its own ending, judged as
    `_chain_ended_on_failure` judges a chain's: a judge that failed and was never retried stays a failure, and a
    context overflow after an answer in the same conversation is that conversation's own end. Without timestamps on
    every call the chain has no known order, so each of its failed calls must be a cut of the agent's. When the
    requests needed to tell conversations apart cannot be read, the chain is judged as without the events.
    """
    ordered = all(call.get("started_at") is not None for call in chain)
    last = _last_call(chain)
    if not timed_out:
        return last
    # An ending that is no cut is conclusive without reading any request.
    for call in [last] if ordered else chain:
        if _is_failed(call) and not _is_cancelled_cut(call):
            return call
    is_agent, conversation = _agent_call_test(chain, owned_calls, verifier_call_ids)
    try:
        if ordered:
            # The last call of the agent's own calls, and of each other conversation.
            agent_last: dict[str, Any] | None = None
            others: dict[Any, dict[str, Any]] = {}
            for call in sorted(chain, key=_time_order):
                if is_agent(call):
                    agent_last = call
                else:
                    others.pop(conversation(call), None)
                    others[conversation(call)] = call
            endings = [agent_last, *others.values()] if agent_last is not None else list(others.values())
        else:
            endings = list(chain)
        # Only an overflow needs the conversations that answered, so their openings are read only then.
        answered: set[Any] | None = None
        for call in endings:
            if not _is_failed(call) or (_is_cancelled_cut(call) and is_agent(call)):
                continue
            if _is_context_overflow_rejection(call):
                if answered is None:
                    answered = {conversation(other) for other in chain if _is_successful(other)}
                if conversation(call) in answered:
                    continue
            return call
    except PayloadUnavailable:
        return last
    return None


def _agent_models(owned: _CallBindings, calls: Sequence[dict[str, Any]], record: dict[str, Any]) -> frozenset[Any]:
    """The models the agent's own turns and invocations called (`_bind_policy_call_views`' owned view), and the
    policy model server the row names (`ng_policy_model_server`). A Harbor row's trajectory binds no call to a turn
    (`model_call_ownership_unavailable`), so the named policy server is what marks its agent's calls.

    The row's typed events speak for the agent's own calls only: a judge or user simulator chain that ended on a
    failed call stays a failure whatever the agent's run ended on.
    """
    policy = record.get("ng_policy_model_server")
    # A call without a model_ref names no model, so it is never the named policy server's.
    named = {key for key in map(_model_key, calls) if policy and key is not None and key[1] == policy}
    return frozenset({_model_key(call) for call in owned.matched_calls} | named)


def _failed_endings(
    calls: Sequence[dict[str, Any]],
    record: dict[str, Any],
    owned: _CallBindings,
    verifier_call_ids: frozenset[str] = frozenset(),
) -> list[bool]:
    """For each model chain that ended on a failed call, whether the row's typed events account for that call.

    A model whose conversations cannot be compared (a request the row only references, with no capture to read it
    from) leaves ``rollout_ended_on_failed_model_call`` unobserved, so it is left out here too.
    """
    timed_out = _has_model_outcome_timeout(record)
    agent_models = _agent_models(owned, calls, record)
    endings = []
    for key, chain in _model_chains(calls).items():
        try:
            if _chain_ended_on_failure(chain):
                endings.append(
                    key in agent_models
                    and _unexcused_ending(chain, timed_out, owned.matched_calls, verifier_call_ids) is None
                )
        except PayloadUnavailable:
            continue
    return endings


def _ended_on_failed_call(
    calls: Sequence[dict[str, Any]],
    record: dict[str, Any],
    owned: _CallBindings,
    verifier_call_ids: frozenset[str] = frozenset(),
) -> bool:
    """Whether any model's own last call failed, as ``rollout_ended_on_failed_model_call`` would flag it: other than
    one the row's typed events account for, and leaving out a model whose conversations cannot be compared."""
    return not all(_failed_endings(calls, record, owned, verifier_call_ids))


def _ended_on_model_outcome(
    calls: Sequence[dict[str, Any]],
    record: dict[str, Any],
    owned: _CallBindings,
    verifier_call_ids: frozenset[str] = frozenset(),
) -> bool:
    """Whether the rollout ended on failed calls that the row's typed events all account for.

    A rollout with another model's untyped failed ending counts under ``ended_on_error`` only, so the two counts
    partition the rollouts that ended on a failed call.
    """
    endings = _failed_endings(calls, record, owned, verifier_call_ids)
    return bool(endings) and all(endings)


def _rollout_ended_on_failed_model_call(
    record: dict[str, Any], trajectory: dict[str, Any], subject: dict[str, int | str]
) -> list[Finding]:
    """Flag a model whose own last call in the rollout failed.

    The bound-call checks cannot see this: binding resolves a reference by
    `(model_ref, response_id)` or `model_call_id`, and a call that failed came
    back with none of them, so it is absent from `matched_calls` no matter what
    the producer claims. Reading the captured calls directly also covers the
    agents that publish no trajectory at all.

    Judged per model and in time order -- see `_chain_ended_on_failure`. Only
    the chain's last call counts, so a failure the client retried successfully
    stays healthy; the signal is that the rollout ENDED on a failure, which is
    what makes its reward indistinguishable from a genuine zero. A last call
    the upstream rejected as a context-length overflow is not flagged once the
    model has answered earlier in the same conversation: that zero is the
    model's own result. A producer opts its agent's own endings out with typed
    events on the row (`_unexcused_ending`, `_agent_models`,
    `_agent_call_test`); a row without them is judged as before. A model
    whose conversations cannot be compared is not judged; the other models
    still are.
    """
    findings = []
    unavailable: PayloadUnavailable | None = None
    timed_out = _has_model_outcome_timeout(record)
    calls = _normalized_trajectory_calls(trajectory)
    owned = _bind_policy_call_views(trajectory, calls)[1]
    agent_models = _agent_models(owned, calls, record)
    verifier_calls = _verifier_call_ids(trajectory)
    for key, chain in _model_chains(calls).items():
        try:
            if not _chain_ended_on_failure(chain):
                continue
        except PayloadUnavailable as error:
            unavailable = error
            continue
        # The call to report: the chain's last, or the failed ending of another conversation the events do not cover.
        last = (
            _unexcused_ending(chain, timed_out, owned.matched_calls, verifier_calls)
            if key in agent_models
            else _last_call(chain)
        )
        if last is None:
            continue
        findings.append(
            Finding(
                check="rollout_ended_on_failed_model_call",
                subject=subject,
                locator=_call_locator(last, last.get("call_index")),
                detail={
                    "model_ref": "/".join(str(part) for part in key) if key else None,
                    "status": last.get("status_code"),
                    "error_category": last.get("error_category"),
                    "observed_calls": len(chain),
                    "successful_calls": sum(1 for call in chain if _is_successful(call)),
                },
            )
        )
    if unavailable is not None:
        raise PayloadUnavailable(str(unavailable), findings=findings) from unavailable
    return findings


def _rollout_token_count_mismatch(
    record: dict[str, Any], bindings: _CallBindings, subject: dict[str, int | str]
) -> list[Finding]:
    transcript_prompt, transcript_completion, transcript_usage_present = _transcript_tokens(record)
    capture_prompt = sum(_token_count(call, "tokens_in") for call in bindings.matched_calls)
    capture_completion = sum(_token_count(call, "tokens_out") for call in bindings.matched_calls)
    if transcript_usage_present and (
        transcript_prompt != capture_prompt or transcript_completion != capture_completion
    ):
        return [
            Finding(
                check="rollout_token_count_mismatch",
                subject=subject,
                detail={
                    "transcript_prompt": transcript_prompt,
                    "transcript_completion": transcript_completion,
                    "capture_prompt": capture_prompt,
                    "capture_completion": capture_completion,
                },
            )
        ]
    return []


def _repetition_stop_evidence(call: dict[str, Any]) -> dict[str, str]:
    response = call.get("response")
    response = response if isinstance(response, dict) else {}
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    evidence = {}
    if "repetition_detected" in (
        response.get("native_stop_reason"),
        response.get("stop_reason"),
        choice.get("stop_reason"),
    ):
        evidence["native_stop_reason"] = "repetition_detected"
    if "repetition" in (
        call.get("finish_reason"),
        response.get("native_finish_reason"),
        response.get("finish_reason"),
        choice.get("native_finish_reason"),
        choice.get("finish_reason"),
    ):
        evidence["native_finish_reason"] = "repetition"
    return evidence


def _is_repetition_stop(call: dict[str, Any]) -> bool:
    return bool(_repetition_stop_evidence(call))


def _model_call_runaway_generation(bindings: _CallBindings, subject: dict[str, int | str]) -> list[Finding]:
    return [
        Finding(
            check="model_call_runaway_generation",
            subject=subject,
            locator=_call_locator(call, position),
            detail={
                "finish_reason": call.get("finish_reason"),
                **_repetition_stop_evidence(call),
            },
        )
        for position, call in enumerate(bindings.matched_calls)
        if _is_repetition_stop(call)
        or (
            not _is_length_refusal(call)
            and call.get("finish_reason") in _LENGTH_LIMIT_FINISH_REASONS
            and call.get("response") is not None
            and not _response_has_usable_output(call.get("response"))
        )
    ]


# Prefixes of the text a harness returns to the model in place of a tool's result when the tool itself could not
# run, lower-case. A tool that ran and reported an error of its own is not listed. Add a prefix here once a harness
# is known to return one.
# Each marker with the tools that return it: OpenCode's built-in grep and glob return this text when they cannot
# run ripgrep.
_TOOL_FAILURE_MARKERS: dict[str, frozenset[str]] = {"ripgrep execution failed": frozenset({"grep", "glob"})}


def _tool_output_text(output: Any) -> str | None:
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        for key in ("output", "text"):
            if isinstance(output.get(key), str):
                return output[key]
    return None


def _rollout_tool_call_failed(trajectory: dict[str, Any], subject: dict[str, int | str]) -> list[Finding]:
    """One finding per rollout, counting the tool outputs that open with a harness tool-failure marker.

    A marker counts only from a tool that returns it (``_TOOL_FAILURE_MARKERS``), and a call recorded as ``completed``
    is not counted: a command that succeeded can print the same text, for example when it reads a log.

    A marker also counts only when no call to the same tools returned a non-empty output without it. OpenCode returns
    ``ripgrep execution failed`` both when ripgrep cannot run and when a search names a path that does not exist, so a
    search that returned results in the same rollout shows the tool works and the marked call was a bad path. Only a
    call recorded as ``completed`` shows that: a failed or cancelled call carries its error text as output."""
    marked: dict[str, int] = {}
    worked: set[str] = set()
    for call in trajectory.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        tool_name = call.get("tool_name")
        text = _tool_output_text(call.get("output"))
        opening = text.lstrip().lower() if text is not None else ""
        for marker, tools in _TOOL_FAILURE_MARKERS.items():
            if tool_name not in tools:
                continue
            if opening.startswith(marker):
                if call.get("status") != "completed":
                    marked[marker] = marked.get(marker, 0) + 1
            elif opening and call.get("status") == "completed":
                worked.add(marker)
    failed = sum(count for marker, count in marked.items() if marker not in worked)
    if not failed:
        return []
    return [
        Finding(
            check="rollout_tool_call_failed",
            subject=subject,
            detail={"reason": "tool output reports that the harness tool could not run", "count": failed},
        )
    ]


def _rollout_verifier_error(record: dict[str, Any], subject: dict[str, int | str]) -> list[Finding]:
    if record.get("failure_kind") != VERIFIER_ERROR:
        return []
    detail = {"reason": "the verifier reported an error", "failure_kind": VERIFIER_ERROR}
    failure_reason = record.get("failure_reason")
    if isinstance(failure_reason, str):
        detail["failure_reason"] = failure_reason[:200]
    return [Finding(check="rollout_verifier_error", subject=subject, detail=detail)]


def _rollout_scored_despite_failure(record: dict[str, Any], subject: dict[str, int | str]) -> list[Finding]:
    """One finding per rollout whose saved failure events include one a server recorded while carrying on.

    A server records such an event where it swallows a failure and returns a normal result (see
    ``observe_scored_despite_failure``), so the rollout was scored from a degraded path: a harness that crashed and
    scores zero, a judge that fell back to a default reward, a step limit that ended the run. Other saved events, such
    as the attempts of a model call that a retry recovered, are not counted here."""
    events = record.get("_ng_failure_events")
    if not isinstance(events, dict):
        return []
    marked = [
        event
        for event in events.values()
        if isinstance(event, dict) and event.get("operation") == SCORED_DESPITE_FAILURE_OPERATION
    ]
    if not marked:
        return []
    by_kind: dict[str, int] = defaultdict(int)
    for event in marked:
        by_kind[str(event.get("failure_kind"))] += 1
    return [
        Finding(
            check="rollout_scored_despite_failure",
            subject=subject,
            detail={
                "reason": "the rollout was scored although a server recorded a failure it carried on past",
                "count": len(marked),
                "failure_kinds": dict(sorted(by_kind.items())),
                "first_failure_reason": str(marked[0].get("failure_reason") or "")[:200],
            },
        )
    ]


_ROLLOUT_CHECKS: dict[
    str,
    Callable[
        [dict[str, Any], dict[str, Any], _CallBindings, dict[str, int | str]],
        list[Finding],
    ],
] = {
    "check_execution_error": lambda record, trajectory, bindings, subject: [],
    "record_unreadable": lambda record, trajectory, bindings, subject: [],
    "rollout_duplicate_identity": lambda record, trajectory, bindings, subject: [],
    "rollout_missing_agent_turns": lambda record, trajectory, bindings, subject: _rollout_missing_agent_turns(
        record, trajectory, subject
    ),
    "rollout_ended_on_failed_model_call": lambda record, trajectory, bindings, subject: (
        _rollout_ended_on_failed_model_call(record, trajectory, subject)
    ),
    "agent_turn_hollow": lambda record, trajectory, bindings, subject: _agent_turn_hollow(
        trajectory, bindings, subject
    ),
    "model_call_zero_completion_tokens": lambda record, trajectory, bindings, subject: (
        _model_call_zero_completion_tokens(bindings, subject)
    ),
    "model_call_missing_token_counts": lambda record, trajectory, bindings, subject: _model_call_missing_token_counts(
        bindings, subject
    ),
    "trajectory_capture_mismatch": lambda record, trajectory, bindings, subject: _trajectory_capture_mismatch(
        trajectory, bindings, subject
    ),
    "rollout_token_count_mismatch": lambda record, trajectory, bindings, subject: _rollout_token_count_mismatch(
        record, bindings, subject
    ),
    "model_call_runaway_generation": lambda record, trajectory, bindings, subject: _model_call_runaway_generation(
        bindings, subject
    ),
    "rollout_tool_call_failed": lambda record, trajectory, bindings, subject: _rollout_tool_call_failed(
        trajectory, subject
    ),
    "rollout_verifier_error": lambda record, trajectory, bindings, subject: _rollout_verifier_error(record, subject),
    "rollout_scored_despite_failure": lambda record, trajectory, bindings, subject: _rollout_scored_despite_failure(
        record, subject
    ),
}
