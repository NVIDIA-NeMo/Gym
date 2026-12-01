# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select sampled calls using separately witnessed harness history.

These policies choose unchanged whole calls. They never substitute sampled output
for a harness's actual conversation or establish that a sampled tool executed.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from nemo_gym.models.token_capture.staging.records import CallRecord


class _HermesSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invocation_id: str = Field(min_length=1, strict=True)
    response_id: str = Field(min_length=1, strict=True)
    sampled_message: dict[str, Any]
    history_messages: list[dict[str, Any]]
    sampled_output: list[dict[str, Any]] = Field(min_length=1)
    history_output: list[dict[str, Any]]
    contributed_to_history: StrictBool
    tool_calls_rewritten: StrictBool
    history_tool_call_indices: list[list[StrictInt | None]]


def _authored(items: object) -> list[dict[str, Any]]:
    from nemo_gym.models.chat_completions_converter import _RESPONSE_OUTPUT_BOUNDARY_TYPES

    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError("Expected an ordinary harness conversation")
    result = []
    for item in items:
        kind = item.get("type")
        if item.get("role") == "assistant" or kind in _RESPONSE_OUTPUT_BOUNDARY_TYPES:
            if kind == "message" and item.get("role") != "assistant":
                continue
            if kind not in (None, "message", "reasoning", "function_call"):
                raise ValueError("Unsupported generated item in harness history")
            result.append(item)
    return result


def _fingerprints(items: list[dict[str, Any]]) -> list[str]:
    from nemo_gym.models.token_capture.completion import output_item_fingerprint

    return [output_item_fingerprint(item) for item in items]


def _empty_message(item: dict[str, Any]) -> bool:
    return (
        item.get("type") == "message"
        and item.get("role") == "assistant"
        and item.get("content") == [{"type": "output_text", "text": "", "annotations": []}]
    )


def _arguments_key(value: str) -> str:
    try:
        return json.dumps(json.loads(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError):
        return value


def _validate_hermes_rewrite(sample: _HermesSample) -> None:
    from nemo_gym.models.token_capture.completion import completion_items

    raw = sample.sampled_output
    history = sample.history_output
    projected = []
    for message in sample.history_messages:
        if message.get("role") != "assistant":
            raise ValueError("Hermes history snapshot is not assistant-authored")
        projected.extend(completion_items({"choices": [{"message": message}]}))
    projected_history = history
    if projected and projected[0].get("type") == "function_call" and history and _empty_message(history[0]):
        projected_history = history[1:]
    if _fingerprints(projected) != _fingerprints(projected_history):
        raise ValueError("Hermes history messages contradict projected history output")
    if _authored(raw) != raw or _authored(history) != history:
        raise ValueError("Sample provenance must contain only generated output")
    raw_text = [item for item in raw if item.get("type") != "function_call"]
    history_text = [item for item in history if item.get("type") != "function_call"]
    # Hermes exports a blank assistant message for a textless tool-call turn.
    if not raw_text and len(history_text) == 1 and _empty_message(history_text[0]):
        history_text = []
    if _fingerprints(raw_text) != _fingerprints(history_text):
        raise ValueError("Unsupported Hermes text or reasoning rewrite")
    raw_calls = [item for item in raw if item.get("type") == "function_call"]
    history_calls = [item for item in history if item.get("type") == "function_call"]
    identities = [item.get("call_id") for item in raw_calls]
    if any(not isinstance(identity, str) or not identity for identity in identities) or len(set(identities)) != len(
        identities
    ):
        raise ValueError("Missing or ambiguous sampled tool-call identity")
    aliases = None
    if len(identities) >= 2 and all(identity.startswith("chatcmpl-tool-") for identity in identities):
        aliases = [f"call_{hashlib.sha256(identity.encode()).hexdigest()[:12]}" for identity in identities]
    actual_ids = [item.get("call_id") for item in history_calls]
    aliased = aliases is not None and any(identity in aliases for identity in actual_ids)
    expected_ids = aliases if aliased else identities
    if len(sample.history_tool_call_indices) != len(sample.history_messages):
        raise ValueError("Hermes history is missing source tool-call indices")
    if any(
        len(indices) != len(message.get("tool_calls") or [])
        for indices, message in zip(sample.history_tool_call_indices, sample.history_messages, strict=True)
    ):
        raise ValueError("Hermes history source tool-call indices do not cover constructed calls")
    claimed_indices = [index for row in sample.history_tool_call_indices for index in row]
    if any(type(index) is not int for index in claimed_indices):
        raise ValueError("Hermes history has untraceable source tool calls")
    retained_indices = []
    position = 0
    kept = set()
    rewritten = aliased
    for index, item in enumerate(raw_calls):
        if not isinstance(item.get("arguments"), str) or not isinstance(item.get("name"), str) or not item["name"]:
            raise ValueError("Malformed sampled function call")
        signature = (item["name"], _arguments_key(item["arguments"]))
        actual = history_calls[position] if position < len(history_calls) else None
        if actual is not None and actual.get("call_id") == expected_ids[index]:
            if actual.get("arguments") != item["arguments"]:
                raise ValueError("Unsupported Hermes tool-argument rewrite")
            name = actual.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("Malformed history function name")
            rewritten |= name != item["name"]
            position += 1
            retained_indices.append(index)
            kept.add(signature)
            kept.add((name, signature[1]))
        elif signature in kept:
            rewritten = True
        else:
            raise ValueError("Unsupported Hermes tool removal or ID rewrite")
    if retained_indices != claimed_indices:
        raise ValueError("Hermes history source tool-call indices disagree with retained output")
    if position != len(history_calls):
        raise ValueError("Hermes history contains an unwitnessed function call")
    if rewritten != sample.tool_calls_rewritten:
        raise ValueError("Hermes tool transformation declaration disagrees with output")


def _validate_result_pairing(conversation: list[dict[str, Any]], samples: list[_HermesSample]) -> None:
    authored_positions = [index for index, item in enumerate(conversation) if _authored([item])]
    tool_ids = [item.get("call_id") for item in conversation if item.get("type") == "function_call"]
    if len(set(tool_ids)) != len(tool_ids):
        raise ValueError("Hermes invocation reuses a tool-call identity")
    offset = 0
    for sample in samples:
        count = len(sample.history_output)
        end = offset + count
        start_position = authored_positions[end - 1] + 1
        end_position = authored_positions[end] if end < len(authored_positions) else len(conversation)
        expected = [item["call_id"] for item in sample.history_output if item.get("type") == "function_call"]
        observed = [
            item.get("call_id")
            for item in conversation[start_position:end_position]
            if item.get("type") == "function_call_output"
        ]
        if observed != expected:
            raise ValueError("Hermes retained tool calls lack exact ordered result pairing")
        offset = end


def _resolve_reference(
    reference: dict[str, Any], by_response: dict[str, CallRecord], by_call: dict[str, CallRecord]
) -> CallRecord:
    witnesses = []
    for key, index in (("response_id", by_response), ("model_call_id", by_call)):
        identity = reference.get(key)
        if identity:
            if identity not in index:
                raise ValueError("Invocation references a call outside this capture")
            witnesses.append(index[identity])
    if not witnesses or any(record != witnesses[0] for record in witnesses):
        raise ValueError("Missing or contradictory invocation call identity")
    record = witnesses[0]
    model_ref = reference.get("model_ref")
    if model_ref is not None and (
        record.model_ref is None or record.model_ref.model_dump(exclude_none=True) != model_ref
    ):
        raise ValueError("Invocation model server disagrees with capture")
    return record


def select_hermes_sampled_calls(records: list[CallRecord], result: dict[str, Any]) -> tuple[list[CallRecord], str]:
    """Select Hermes's contributed sampled calls for source-history forest training.

    Configure a framework's importable selection policy as
    ``nemo_gym.models.token_capture:select_hermes_sampled_calls``. The producer's
    ``hermes_sampled_responses`` response metadata must contain full sampled and
    actual history output, scoped to observed invocations. Capture fingerprints
    verify the sampled side; invocation conversations and ordinary response output
    independently verify the history side. Only declared function-name changes,
    duplicate suppression and Hermes's empty tool-turn message are supported.

    The returned original calls retain every sampled token, including a duplicate
    tool call the harness dropped. Execution evidence stays in tool observations.
    A rewritten later request must be captured as its own text root; this policy
    does not create token-prefix equivalence or support single-chain training.
    """
    from nemo_gym.models.token_capture.completion import completion_items

    by_response = {record.response_id: record for record in records}
    by_call = {record.model_call_id: record for record in records}
    if len(by_response) != len(records) or len(by_call) != len(records):
        raise ValueError("Capture contains reused call or response identities")
    response = result.get("response")
    if not isinstance(response, dict) or "responses" in result or response.get("contains_transitions"):
        raise ValueError("Hermes selection requires one ordinary response envelope")
    metadata = response.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("Malformed Hermes response metadata")
    encoded = metadata.get("hermes_sampled_responses")
    if not isinstance(encoded, str):
        raise ValueError("Hermes sampled-response provenance is missing")
    try:
        decoded = json.loads(encoded)
    except (TypeError, ValueError) as error:
        raise ValueError("Malformed Hermes sampled-response provenance") from error
    if not isinstance(decoded, list) or not decoded:
        raise ValueError("Hermes sampled-response provenance is empty")
    samples = [_HermesSample.model_validate(value) for value in decoded]
    identities = [sample.response_id for sample in samples]
    if len(set(identities)) != len(identities):
        raise ValueError("Hermes sampled-response provenance repeats a response")
    bundle = result.get("ng_agent_observations") or {}
    if not isinstance(bundle, dict):
        raise ValueError("Malformed Hermes invocation observations")
    observed = bundle.get("records")
    if not isinstance(observed, list):
        raise ValueError("Hermes selection requires invocation observations")
    invocations = {}
    for invocation in observed:
        if isinstance(invocation, dict) and invocation.get("kind") == "agent_invocation":
            identity = invocation.get("invocation_id")
            if not isinstance(identity, str) or not identity or identity in invocations:
                raise ValueError("Missing or ambiguous invocation identity")
            invocations[identity] = invocation
    roots = [
        identity for identity, invocation in invocations.items() if invocation.get("parent_invocation_id") is None
    ]
    if len(roots) != 1:
        raise ValueError("Hermes selection requires one observed root invocation")
    references = {}
    claimed = set()
    for identity, invocation in invocations.items():
        refs = invocation.get("model_calls")
        if not isinstance(refs, list) or any(not isinstance(ref, dict) for ref in refs):
            raise ValueError("Invocation is missing model-call references")
        resolved = [_resolve_reference(ref, by_response, by_call).response_id for ref in refs]
        if len(set(resolved)) != len(resolved) or claimed.intersection(resolved):
            raise ValueError("Invocation call ownership is ambiguous")
        claimed.update(resolved)
        references[identity] = set(resolved)
    if claimed != set(identities):
        raise ValueError("Hermes provenance does not cover invocation call references")
    history_by_invocation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    selected_by_invocation: dict[str, list[CallRecord]] = defaultdict(list)
    contributed: dict[str, list[_HermesSample]] = defaultdict(list)
    for sample in samples:
        if sample.invocation_id not in references or sample.response_id not in references[sample.invocation_id]:
            raise ValueError("Hermes provenance has foreign invocation ownership")
        record = by_response[sample.response_id]
        evidence = record.output_items
        converted = completion_items({"choices": [{"message": sample.sampled_message}]})
        if evidence is None or _fingerprints(sample.sampled_output) != [item.fingerprint for item in evidence]:
            raise ValueError("Hermes sampled output contradicts model capture")
        if [item.get("id") for item in sample.sampled_output] != [item.id for item in evidence]:
            raise ValueError("Hermes sampled item identities contradict model capture")
        if _fingerprints(converted) != _fingerprints(sample.sampled_output):
            raise ValueError("Hermes sampled message contradicts sampled output")
        if not sample.contributed_to_history:
            if sample.history_output:
                raise ValueError("Discarded Hermes response claims history output")
            continue
        if not sample.history_messages or not sample.history_output:
            raise ValueError("Contributed Hermes response is missing history evidence")
        _validate_hermes_rewrite(sample)
        history_by_invocation[sample.invocation_id].extend(sample.history_output)
        selected_by_invocation[sample.invocation_id].append(record)
        contributed[sample.invocation_id].append(sample)
    for identity, invocation in invocations.items():
        if _fingerprints(history_by_invocation[identity]) != _fingerprints(_authored(invocation.get("conversation"))):
            raise ValueError("Hermes provenance contradicts its invocation conversation")
        _validate_result_pairing(invocation["conversation"], contributed[identity])
    root = roots[0]
    if _fingerprints(history_by_invocation[root]) != _fingerprints(_authored(response.get("output"))):
        raise ValueError("Hermes provenance contradicts ordinary response output")
    root_calls = selected_by_invocation[root]
    if not root_calls:
        raise ValueError("Hermes root invocation has no contributed sampled calls")
    terminal = root_calls[-1].response_id
    declared = result.get("terminal_response_id")
    if declared is not None and declared != terminal:
        raise ValueError("Declared scored terminal contradicts Hermes history")
    if response.get("id") in by_response and response["id"] != terminal:
        raise ValueError("Scored response identity contradicts Hermes history")
    selected = [
        record
        for identity in (root, *sorted(set(invocations) - {root}))
        for record in selected_by_invocation[identity]
    ]
    return selected, terminal
