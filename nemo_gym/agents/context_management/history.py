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

"""Append-only semantic history, media identities, and policy view structures."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel


BUILTIN_SEMANTIC_PART_KINDS = frozenset(
    {
        "system_text",
        "task_text",
        "policy_text",
        "safety_text",
        "user_text",
        "reasoning",
        "assistant_action",
        "tool_call",
        "tool_result",
        "environment_text",
        "code",
        "file",
        "patch",
        "execution_log",
        "image",
        "video",
        "audio",
        "derived_placeholder",
        "derived_summary",
        "derived_extract",
        "derived_outline",
        "derived_diff",
    }
)

# Wire-level semantic kinds are versioned strings rather than a permanently
# closed Literal. Built-ins remain validated, and agent packages may register
# additional typed kinds before constructing authority-mode history.
SemanticPartKind = str
_REGISTERED_SEMANTIC_PART_KINDS = set(BUILTIN_SEMANTIC_PART_KINDS)


def register_semantic_part_kind(kind: str) -> None:
    if not kind or kind in _REGISTERED_SEMANTIC_PART_KINDS:
        raise ValueError(f"Invalid or duplicate semantic part kind {kind!r}")
    _REGISTERED_SEMANTIC_PART_KINDS.add(kind)


def unregister_semantic_part_kind(kind: str) -> None:
    if kind in BUILTIN_SEMANTIC_PART_KINDS:
        raise ValueError(f"Cannot unregister built-in semantic part kind {kind!r}")
    _REGISTERED_SEMANTIC_PART_KINDS.discard(kind)


LineageDisposition = Literal[
    "kept",
    "dropped",
    "replaced",
    "summarized",
    "transformed",
]


def canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=repr,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_id(prefix: str, *parts: Any) -> str:
    return f"{prefix}-{canonical_digest(parts)[:24]}"


_IMAGE_PART_TYPES = frozenset({"image", "image_url", "input_image"})
_TOKEN_METADATA_FIELDS = frozenset(
    {
        "prompt_token_ids",
        "generation_token_ids",
        "generation_log_probs",
        "routed_experts",
    }
)
_PRIVATE_ID_FIELDS = frozenset(
    {
        "_nemo_gym_event_id",
        "_nemo_gym_part_id",
        "_nemo_gym_observation_group_id",
        "_nemo_gym_media_id",
        "_nemo_gym_semantic_kind",
    }
)


@dataclass(frozen=True)
class SemanticPart:
    part_id: str
    kind: SemanticPartKind
    content_index: int | None
    # Compute once when appended; lineage includes even images omitted from later views.
    digest: str
    observation_group_id: str | None = None


@dataclass(frozen=True)
class SemanticEvent:
    event_id: str
    turn_id: int
    role: str
    item: Mapping[str, Any]
    parts: tuple[SemanticPart, ...]
    is_initial_context: bool = False
    conditions_action_turn: int | None = None


@dataclass(frozen=True)
class KeepPartRef:
    event_id: str
    part_id: str


@dataclass(frozen=True)
class OmissionArtifact:
    artifact_id: str
    source_first_part_id: str
    source_last_part_id: str
    source_part_count: int
    source_digest: str
    text: str
    anchor_part_id: str


@dataclass(frozen=True)
class UnitLineageRecord:
    source_unit_id: str
    source_digest: str
    disposition: LineageDisposition
    output_unit_ids: tuple[str, ...]
    output_digests: tuple[str, ...]


@dataclass(frozen=True)
class TransformationLineageRecord:
    transformation_id: str
    transformation_type: str
    transformation_version: str
    configuration_digest: str
    deterministic: bool
    lossy: bool
    generator_contract_id: str | None
    unit_records: tuple[UnitLineageRecord, ...]
    validator_result: Literal["passed"]


@dataclass(frozen=True)
class PolicyDecisionRecord:
    policy_name: str
    policy_version: str
    config_digest: str
    protected_part_ids: tuple[str, ...]
    changed_part_ranges: tuple[tuple[str, str], ...]
    retained_part_count: int
    omitted_part_count: int
    selection_digest: str
    inserted_artifact_ids: tuple[str, ...]
    decision_turn: int
    lineage: TransformationLineageRecord


@dataclass(frozen=True)
class HistoryViewPlan:
    keep: tuple[KeepPartRef, ...]
    artifacts: tuple[OmissionArtifact, ...]
    decision: PolicyDecisionRecord

    @property
    def retained_part_ids(self) -> frozenset[str]:
        return frozenset(ref.part_id for ref in self.keep)


@dataclass(frozen=True)
class MaterializedHistoryView:
    items: tuple[Mapping[str, Any], ...]
    image_part_ids: tuple[str, ...]
    descriptor: tuple[str, ...]
    decision: PolicyDecisionRecord


@dataclass(frozen=True)
class RewriteBoundaryEvent:
    event_id: str
    trigger_after_step: int
    applies_to_step: int
    reason: str
    policy_name: str
    policy_version: str
    config_digest: str
    previous_view_digest: str
    current_view_digest: str
    changed_part_ranges: tuple[tuple[str, str], ...]
    retained_part_count: int
    omitted_part_count: int
    retained_media_count: int
    removed_media_count: int
    inserted_artifact_ids: tuple[str, ...]
    schedule_name: str = "per_action"
    schedule_version: str = "1"
    schedule_config_digest: str | None = None
    chunk_id: str | None = None
    block_index: int | None = None


@dataclass(frozen=True)
class FinalizedChunkRecord:
    chunk_id: str
    block_index: int
    eligible_action_ids: tuple[str, ...]
    completion_evidence_ids: tuple[str, ...]
    first_action_turn: int
    last_action_turn: int
    configured_actions_per_chunk: int
    policy_config_digest: str
    actual_action_count: int
    early_close_reason: str | None
    active_observation_group_count: int
    active_raw_image_count: int


@dataclass(frozen=True)
class ContextMeasurements:
    prompt_token_count: int
    active_image_count: int
    vision_token_count: int


@dataclass(frozen=True)
class GuardEvaluation:
    guard_name: str
    measured_value: int
    configured_limit: int
    exceeded: bool
    excess: int


@dataclass(frozen=True)
class GuardOutcomeRecord:
    rollout_id: str
    chunk_id: str | None
    applies_to_step: int
    completed_action_count: int
    pending_observation_group_ids: tuple[str, ...]
    guard_name: str
    measured_value: int
    configured_limit: int
    early_chunk_close: bool
    post_compaction_value: int | None
    decision: Literal["admit", "admit_after_compaction", "reject"]


@dataclass(frozen=True)
class PreparedHistoryView:
    view: MaterializedHistoryView
    view_digest: str
    append_compatible: bool
    boundary: RewriteBoundaryEvent | None
    context_epoch: int


def _as_item_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, BaseModel):
        value = item.model_dump()
    elif isinstance(item, Mapping):
        value = dict(item)
    else:
        raise TypeError(f"History items must be mappings or Pydantic models, got {type(item)!r}")
    return deepcopy(value)


def strip_completion_evidence(item: Any) -> dict[str, Any]:
    """Return semantic API content with private token evidence removed."""

    value = _as_item_dict(item)
    for key in _TOKEN_METADATA_FIELDS | _PRIVATE_ID_FIELDS:
        value.pop(key, None)

    content = value.get("content")
    if isinstance(content, list):
        stripped_content = []
        for part in content:
            if not isinstance(part, Mapping):
                stripped_content.append(deepcopy(part))
                continue
            stripped_part = dict(part)
            for key in _PRIVATE_ID_FIELDS:
                stripped_part.pop(key, None)
            stripped_part.pop("logprobs", None)
            stripped_content.append(stripped_part)
        value["content"] = stripped_content
    return value


def _part_kind(*, role: str, item_type: str, part_type: str | None, initial: bool) -> SemanticPartKind:
    if part_type in _IMAGE_PART_TYPES:
        return "image"
    if item_type == "reasoning":
        return "reasoning"
    if item_type in {"function_call"} or role == "assistant":
        return "assistant_action"
    if item_type == "function_call_output":
        return "environment_text"
    if role in {"system", "developer"}:
        return "system_text"
    if initial:
        return "user_text"
    return "environment_text"


class SemanticHistory:
    """Append-only semantic history used to derive model request views."""

    def __init__(self, rollout_id: str):
        if not rollout_id:
            raise ValueError("rollout_id must be non-empty")
        self.rollout_id = rollout_id
        self._events: list[SemanticEvent] = []
        self._next_event = 0

    @property
    def events(self) -> tuple[SemanticEvent, ...]:
        return tuple(self._events)

    @property
    def parts(self) -> tuple[tuple[SemanticEvent, SemanticPart], ...]:
        return tuple((event, part) for event in self._events for part in event.parts)

    def append_items(
        self,
        items: Sequence[Any] | str,
        *,
        turn_id: int,
        is_initial_context: bool = False,
        conditions_action_turn: int | None = None,
    ) -> tuple[SemanticEvent, ...]:
        if isinstance(items, str):
            items = [{"role": "user", "type": "message", "content": items}]

        appended: list[SemanticEvent] = []
        for raw_item in items:
            semantic_item = strip_completion_evidence(raw_item)
            private_item = _as_item_dict(raw_item)
            event_number = self._next_event
            self._next_event += 1
            event_id = private_item.get("_nemo_gym_event_id", f"event-{event_number:06d}")
            if any(event.event_id == event_id for event in self._events):
                raise ValueError(f"Duplicate semantic event ID {event_id!r}")

            role = str(semantic_item.get("role") or "unknown")
            item_type = str(semantic_item.get("type") or "message")
            content = semantic_item.get("content")
            parts: list[SemanticPart] = []

            if isinstance(content, list):
                default_group_id = private_item.get(
                    "_nemo_gym_observation_group_id",
                    f"observation-{event_number:06d}",
                )
                private_content = private_item.get("content") or []
                for content_index, content_part in enumerate(content):
                    private_part = (
                        private_content[content_index]
                        if content_index < len(private_content) and isinstance(private_content[content_index], Mapping)
                        else {}
                    )
                    part_type = (
                        str(content_part.get("type"))
                        if isinstance(content_part, Mapping) and content_part.get("type") is not None
                        else None
                    )
                    part_id = private_part.get(
                        "_nemo_gym_part_id",
                        f"part-{event_number:06d}-{content_index:03d}",
                    )
                    kind = _part_kind(
                        role=role,
                        item_type=item_type,
                        part_type=part_type,
                        initial=is_initial_context,
                    )
                    declared_kind = private_part.get("_nemo_gym_semantic_kind")
                    if declared_kind is not None:
                        kind = str(declared_kind)
                    if kind not in _REGISTERED_SEMANTIC_PART_KINDS:
                        raise ValueError(f"Unregistered semantic part kind {kind!r}")
                    observation_group_id = None
                    if kind == "image":
                        observation_group_id = private_part.get("_nemo_gym_observation_group_id", default_group_id)
                    parts.append(
                        SemanticPart(
                            part_id=part_id,
                            kind=kind,
                            content_index=content_index,
                            digest=_part_digest(kind, content_part, observation_group_id),
                            observation_group_id=observation_group_id,
                        )
                    )
            else:
                part_id = private_item.get("_nemo_gym_part_id", f"part-{event_number:06d}-000")
                kind = str(
                    private_item.get("_nemo_gym_semantic_kind")
                    or _part_kind(
                        role=role,
                        item_type=item_type,
                        part_type=None,
                        initial=is_initial_context,
                    )
                )
                if kind not in _REGISTERED_SEMANTIC_PART_KINDS:
                    raise ValueError(f"Unregistered semantic part kind {kind!r}")
                parts.append(
                    SemanticPart(
                        part_id=part_id,
                        kind=kind,
                        content_index=None,
                        digest=_part_digest(kind, semantic_item, None),
                    )
                )

            event = SemanticEvent(
                event_id=event_id,
                turn_id=turn_id,
                role=role,
                item=semantic_item,
                parts=tuple(parts),
                is_initial_context=is_initial_context,
                conditions_action_turn=conditions_action_turn,
            )
            self._events.append(event)
            appended.append(event)
        return tuple(appended)


def _config_digest(value: Mapping[str, Any]) -> str:
    return canonical_digest(value)


def _part_digest(kind: str, payload: Any, observation_group_id: str | None) -> str:
    return canonical_digest({"kind": kind, "payload": payload, "observation_group_id": observation_group_id})


def _semantic_part_digest(event: SemanticEvent, part: SemanticPart) -> str:
    return part.digest


def _lineage_record(
    history: SemanticHistory,
    *,
    transformation_type: str,
    transformation_version: str,
    configuration_digest: str,
    disposition_by_part_id: Mapping[
        str,
        tuple[LineageDisposition, tuple[str, ...], tuple[str, ...]],
    ],
    lossy: bool,
) -> TransformationLineageRecord:
    unit_records: list[UnitLineageRecord] = []
    for event, part in history.parts:
        try:
            disposition, output_ids, output_digests = disposition_by_part_id[part.part_id]
        except KeyError as exc:
            raise ValueError(f"Lineage does not account for semantic part {part.part_id!r}") from exc
        unit_records.append(
            UnitLineageRecord(
                source_unit_id=part.part_id,
                source_digest=_semantic_part_digest(event, part),
                disposition=disposition,
                output_unit_ids=output_ids,
                output_digests=output_digests,
            )
        )
    identity = canonical_digest(
        {
            "type": transformation_type,
            "version": transformation_version,
            "config": configuration_digest,
            "units": unit_records,
        }
    )
    return TransformationLineageRecord(
        transformation_id=f"transform-{identity[:24]}",
        transformation_type=transformation_type,
        transformation_version=transformation_version,
        configuration_digest=configuration_digest,
        deterministic=True,
        lossy=lossy,
        generator_contract_id=None,
        unit_records=tuple(unit_records),
        validator_result="passed",
    )


def normalize_semantic_items(items: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    """Normalize a legacy request input for comparison with a semantic view."""

    return tuple(strip_completion_evidence(item) for item in items)


def _ordered_id_digest(ids: Sequence[str]) -> str:
    return hashlib.sha256("\x1f".join(ids).encode("utf-8")).hexdigest()


def _semantic_items_digest(items: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(
        items,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=repr,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _view_digest(view: MaterializedHistoryView) -> str:
    payload = {
        "items_digest": _semantic_items_digest(view.items),
        "descriptor": view.descriptor,
        "image_part_ids": view.image_part_ids,
    }
    return _config_digest(payload)
