# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep each model call's token metadata once in a rollout record."""

from typing import Any, Mapping

from nemo_gym.core.responses_api_types import REQUIRED_TOKEN_METADATA_FIELDS, TOKEN_METADATA_FIELDS
from nemo_gym.rollouts.trajectory_builder import _turn_content
from nemo_gym.trajectory.trajectory_record import NG_AGENT_OBSERVATIONS_KEY, NG_TRAJECTORY_KEY


_TOKEN_METADATA_COPY_KEYS = ("ng_model_call_capture", NG_TRAJECTORY_KEY, NG_AGENT_OBSERVATIONS_KEY)


def _present_token_metadata(item: Mapping[str, Any]) -> set[str]:
    return {field for field in TOKEN_METADATA_FIELDS if item.get(field) is not None}


def _strip_matching_items(value: Any, canonical: Mapping[str, Mapping[str, Any]]) -> int:
    """Remove the token metadata a canonical output item already holds from every item that repeats it.

    Token metadata is atomic: an item with any token field must carry all the required ones, even when
    ``routed_experts`` is a null placeholder. So a copy loses its whole group, placeholders included, or none of it.
    """
    removed = 0
    if isinstance(value, dict):
        item_id = value.get("id")
        held = canonical.get(item_id, {}) if isinstance(item_id, str) else {}
        if REQUIRED_TOKEN_METADATA_FIELDS <= held.keys() and all(
            field in held and value[field] == held[field] for field in _present_token_metadata(value)
        ):
            for field in TOKEN_METADATA_FIELDS.intersection(value):
                del value[field]
                removed += 1
        for key, child in value.items():
            if key not in TOKEN_METADATA_FIELDS:
                removed += _strip_matching_items(child, canonical)
    elif isinstance(value, list):
        for child in value:
            removed += _strip_matching_items(child, canonical)
    return removed


def _strip_turn_tokens(trajectory: dict) -> int:
    """Strip only exact copies of a uniquely linked call's projected answer or reasoning.

    A producer can supply its own turns. Neither the order of the calls nor a response id alone
    establishes which response supplied a turn. Never mutate the response through a shared item.
    """
    calls: dict[str, dict | None] = {}
    for call in trajectory.get("model_calls") or []:
        call_id = call.get("model_call_id") if isinstance(call, dict) else None
        if isinstance(call_id, str) and call_id:
            calls[call_id] = None if call_id in calls else call

    removed = 0
    for turn in trajectory.get("turns") or []:
        refs = turn.get("model_calls") if isinstance(turn, dict) else None
        if not isinstance(refs, list) or len(refs) != 1 or not isinstance(refs[0], dict):
            continue
        ref = refs[0]
        call_id = ref.get("model_call_id")
        call = calls.get(call_id) if isinstance(call_id, str) else None
        if call is None:
            continue
        metadata = call.get("response_metadata") or {}
        if any(ref.get(key) is not None and ref[key] != metadata.get(key) for key in ("response_id", "model_ref")):
            continue
        for field in ("answer", "reasoning_content"):
            value = turn.get(field)
            items = value if isinstance(value, list) else [value]
            copies = [
                i
                for i, item in enumerate(items)
                if isinstance(item, dict) and REQUIRED_TOKEN_METADATA_FIELDS <= _present_token_metadata(item)
            ]
            if not copies:
                continue
            _, answer, reasoning, _ = _turn_content(None, call.get("response"))
            if value != (answer if field == "answer" else reasoning):
                continue
            stripped = items.copy()
            for i in copies:
                stripped[i] = {k: v for k, v in items[i].items() if k not in TOKEN_METADATA_FIELDS}
                removed += len(items[i]) - len(stripped[i])
            turn[field] = stripped if isinstance(value, list) else stripped[0]
    return removed


def strip_duplicate_token_metadata(result: dict[str, Any]) -> int:
    """Keep token metadata on ``response.output`` or, for other calls, on the linked model response.

    Copies appear in the model-call capture, trajectory, and agent observations. The first pass strips copies when
    ``response.output`` holds an item with the same ``id`` that carries the required token fields and the same
    values for every field the copy has. Turns can then use their linked responses. Metadata is never removed
    without a complete canonical twin. Returns the number of fields removed.
    """
    response = result.get("response")
    output = response.get("output") if isinstance(response, Mapping) else None
    canonical = {
        item["id"]: {field: item[field] for field in present}
        for item in output or []
        if isinstance(item, Mapping) and isinstance(item.get("id"), str) and (present := _present_token_metadata(item))
    }
    removed = 0
    if canonical:
        removed = sum(_strip_matching_items(result.get(key), canonical) for key in _TOKEN_METADATA_COPY_KEYS)
    trajectory = result.get(NG_TRAJECTORY_KEY)
    if isinstance(trajectory, dict):
        removed += _strip_turn_tokens(trajectory)
    return removed
