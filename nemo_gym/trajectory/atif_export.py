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
"""Strict and diagnostic offline conversion from Gym rollout trajectories to ATIF v1.7."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, field_validator

from nemo_gym import __version__
from nemo_gym.config.config_types import ConfigError, RunExportConfig
from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    rollout_agent_label,
)
from nemo_gym.config.harness_version import harness_version_location
from nemo_gym.core.responses_api_types import (
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymMessage,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseInputItem,
    NeMoGymResponseMcpCall,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseReasoningItem,
)
from nemo_gym.trajectory.atif_json import json_values_equal as _json_values_equal
from nemo_gym.trajectory.atif_json import strict_json_loads as _strict_json_loads
from nemo_gym.trajectory.atif_v1_7 import (
    ATIF_SCHEMA_VERSION,
    AtifAgent,
    AtifContent,
    AtifContentPart,
    AtifFinalMetrics,
    AtifImageSource,
    AtifObservation,
    AtifObservationResult,
    AtifStep,
    AtifStepMetrics,
    AtifToolCall,
    AtifTrajectoryV1_7,
)
from nemo_gym.trajectory.row_media import (
    NG_ROW_MEDIA_KEY,
    RowMediaUnavailable,
    referenced_paths,
    restore_row_media,
    row_media_dirs,
)
from nemo_gym.trajectory.trajectory_record import ModelCallRef, TrajectoryModelCall, TrajectoryRecord
from nemo_gym.utils.path_utils import saved_rollout_config_path


class AtifExportError(ConfigError):
    """A rollout cannot be represented by Gym's supported ATIF profile."""


class ExportAtifConfig(RunExportConfig):
    """Settings of ``gym eval export atif``."""

    format: Literal["atif"] = "atif"
    output_dirpath: Path
    session_id: str = Field(min_length=1)
    profile: Literal["strict", "diagnostic"] = "strict"
    agent_version: str = Field(default="auto", min_length=1)
    model_call_capture_dir: Path | None = Field(
        default=None,
        description=(
            "The run's model-call capture directory, where rows written with row_media: reference keep their images. "
            "Defaults to the one in the run's saved config next to the rollouts file."
        ),
    )

    @field_validator("session_id", "agent_version")
    @classmethod
    def reject_blank_identity(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain a non-whitespace character")
        return value


@dataclass(frozen=True)
class AtifExportResult:
    output_dirpath: Path
    trajectory_count: int
    manifest_fpath: Path
    image_count: int = 0


# ATIF (v1.6 and later) keeps an image as a file beside the trajectory and names it in an image content part by a path
# relative to the trajectory file, under images/ by convention (Harbor's `ImageSource`). An image URL is allowed too.
ATIF_IMAGES_DIR = "images"
# The media types ATIF's ImageSource accepts, with the file extension each is written under.
_ATIF_IMAGE_EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/webp": "webp"}
# Spellings producers use for a type above; Harbor's own agents map image/jpg the same way.
_IMAGE_MEDIA_TYPE_ALIASES = {"image/jpg": "image/jpeg"}
# The media type of an image URL, read from its path, since the export does not fetch it.
_IMAGE_URL_SUFFIXES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_BASE64_DATA_URL = re.compile(r"data:([^;,]+);base64,(.*)", re.S | re.I)


class AtifImageFiles:
    """The image files of an ATIF export, by their path relative to the trajectory file.

    Each image is ``<directory>/<sha256 of its bytes>.<extension>``, so an image that appears twice is stored once and
    a name always means the same bytes. ``files`` maps each path to the bytes; :meth:`write` writes them under the
    folder that holds the trajectory.
    """

    def __init__(self, directory: str = ATIF_IMAGES_DIR) -> None:
        if not directory or "/" in directory or "\\" in directory or directory in (".", ".."):
            raise ValueError(f"the image directory must be one folder name, got {directory!r}")
        self.directory = directory
        self.files: dict[str, bytes] = {}

    def add(self, data: bytes, media_type: str) -> str:
        """Keep ``data`` and return the relative path that names it."""
        path = f"{self.directory}/{hashlib.sha256(data).hexdigest()}.{_ATIF_IMAGE_EXTENSIONS[media_type]}"
        self.files.setdefault(path, data)
        return path

    def write(self, root: Path) -> None:
        """Write every image under ``root``, the folder of the trajectory file."""
        for path, data in self.files.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


@dataclass
class _AgentGroup:
    question: list[Any]
    reasoning: list[Any]
    answer: list[Any]
    step: AtifStep


@dataclass(frozen=True)
class _ModelCallIndex:
    calls: list[TrajectoryModelCall]
    by_id: dict[str, list[int]]
    by_response: dict[tuple[str, str, str], list[int]]


_TRAINING_METADATA_FIELDS = frozenset(
    {
        "prompt_token_ids",
        "generation_token_ids",
        "generation_log_probs",
        "routed_experts",
    }
)
_CONVERSATION_ADAPTER = TypeAdapter(list[NeMoGymResponseInputItem])
_KNOWN_INCOMPLETE_FINISH_REASONS = frozenset(
    {
        "aborted",
        "canceled",
        "cancelled",
        "content_filter",
        "failed",
        "incomplete",
        "length",
        "max_output_tokens",
        "max_tokens",
        "model_context_window_exceeded",
        "pause_turn",
        "refusal",
        "timed_out",
        "timeout",
    }
)


def _path_error(path: str, detail: str) -> AtifExportError:
    return AtifExportError(f"{path}: {detail}")


def _reject_unknown_fields(value: dict[Any, Any], allowed: set[str] | frozenset[str], *, path: str) -> None:
    unknown = sorted((repr(key) for key in value if key not in allowed))
    if unknown:
        raise _path_error(path, f"unsupported fields would be dropped: {', '.join(unknown)}")


def _preflight_model_ref(value: Any, *, path: str) -> None:
    if isinstance(value, dict):
        _reject_unknown_fields(value, frozenset({"type", "name"}), path=path)


def _preflight_model_call_refs(value: Any, *, path: str) -> None:
    if not isinstance(value, list):
        return
    for index, reference in enumerate(value):
        if isinstance(reference, dict):
            _preflight_model_ref(reference.get("model_ref"), path=f"{path}[{index}].model_ref")


def _preflight_training_metadata(item: dict[Any, Any], *, path: str) -> None:
    present = sorted(_TRAINING_METADATA_FIELDS.intersection(item))
    if present:
        raise _path_error(
            path,
            "training token IDs, log probabilities, and routed-expert metadata are outside the initial "
            f"ATIF export profile (found: {', '.join(present)})",
        )


def _preflight_parts(value: Any, *, path: str, supported_fields: dict[str, frozenset[str]]) -> None:
    if not isinstance(value, list):
        return
    for index, part in enumerate(value):
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if not isinstance(part_type, str) or not part_type.strip():
            raise _path_error(f"{path}[{index}].type", "expected a non-empty supported content-part type")
        allowed = supported_fields.get(part_type)
        if allowed is not None:
            _reject_unknown_fields(part, allowed, path=f"{path}[{index}]")


def _preflight_conversation(conversation: Any, *, path: str) -> None:
    """Reject raw fields that supported Pydantic variants would silently erase."""

    if not isinstance(conversation, list):
        return
    input_part_fields = {
        "input_text": frozenset({"type", "text"}),
        "input_image": frozenset({"type", "image_url", "file_id", "detail"}),
    }
    output_part_fields = {
        "output_text": frozenset({"type", "text", "annotations", "logprobs"}),
    }
    reasoning_part_fields = {
        "summary_text": frozenset({"type", "text"}),
        "reasoning_text": frozenset({"type", "text"}),
    }

    for index, item in enumerate(conversation):
        item_path = f"{path}[{index}]"
        if not isinstance(item, dict):
            continue
        _preflight_training_metadata(item, path=item_path)
        item_type = item.get("type")
        if not isinstance(item_type, str) or not item_type.strip():
            raise _path_error(f"{item_path}.type", "expected a non-empty supported conversation item type")
        if item_type not in {"message", "reasoning", "function_call", "function_call_output"}:
            raise _path_error(f"{item_path}.type", f"unsupported conversation item type {item_type!r}")
        if item.get("caller") is not None:
            raise _path_error(f"{item_path}.caller", "Responses tool callers are not representable in ATIF v1.7")
        if item_type == "message" and item.get("role") == "assistant":
            _reject_unknown_fields(
                item,
                frozenset({"id", "content", "role", "status", "type", "phase"}) | _TRAINING_METADATA_FIELDS,
                path=item_path,
            )
            if item.get("phase") is not None:
                raise _path_error(
                    f"{item_path}.phase",
                    "Responses message phase is not representable in ATIF v1.7",
                )
            _preflight_parts(item.get("content"), path=f"{item_path}.content", supported_fields=output_part_fields)
        elif item_type == "message" and item.get("role") in ("system", "user", "developer"):
            _reject_unknown_fields(
                item,
                frozenset({"content", "role", "status", "type", "phase"}) | _TRAINING_METADATA_FIELDS,
                path=item_path,
            )
            if item.get("phase") is not None:
                raise _path_error(
                    f"{item_path}.phase",
                    "Responses message phase is not representable in ATIF v1.7",
                )
            if "status" in item and not isinstance(item.get("content"), list):
                raise _path_error(
                    f"{item_path}.status",
                    "source-message status is only supported with multipart content",
                )
            _preflight_parts(item.get("content"), path=f"{item_path}.content", supported_fields=input_part_fields)
        elif item_type == "reasoning":
            _reject_unknown_fields(
                item,
                frozenset({"id", "summary", "type", "encrypted_content", "content"}) | _TRAINING_METADATA_FIELDS,
                path=item_path,
            )
            _preflight_parts(item.get("summary"), path=f"{item_path}.summary", supported_fields=reasoning_part_fields)
            _preflight_parts(item.get("content"), path=f"{item_path}.content", supported_fields=reasoning_part_fields)
        elif item_type == "function_call":
            _reject_unknown_fields(
                item,
                frozenset({"arguments", "call_id", "name", "type", "id", "status", "namespace", "caller"})
                | _TRAINING_METADATA_FIELDS,
                path=item_path,
            )
            if item.get("namespace") is not None:
                raise _path_error(
                    f"{item_path}.namespace",
                    "namespaced Responses function calls are not representable in ATIF v1.7",
                )
        elif item_type == "function_call_output":
            _reject_unknown_fields(
                item,
                frozenset({"call_id", "output", "type", "id", "status", "caller"}),
                path=item_path,
            )
            _preflight_parts(item.get("output"), path=f"{item_path}.output", supported_fields=input_part_fields)


def _preflight_raw_trajectory(value: Any) -> None:
    if not isinstance(value, dict):
        return

    invocations = value.get("invocations")
    if isinstance(invocations, list):
        for index, invocation in enumerate(invocations):
            if isinstance(invocation, dict):
                invocation_path = f"ng_trajectory.invocations[{index}]"
                _preflight_conversation(
                    invocation.get("conversation"),
                    path=f"{invocation_path}.conversation",
                )
                _preflight_model_call_refs(
                    invocation.get("model_calls"),
                    path=f"{invocation_path}.model_calls",
                )

    turns = value.get("turns")
    if isinstance(turns, list):
        for index, turn in enumerate(turns):
            if isinstance(turn, dict):
                turn_path = f"ng_trajectory.turns[{index}]"
                for field_name in ("question", "answer", "reasoning_content"):
                    _preflight_conversation(turn.get(field_name), path=f"{turn_path}.{field_name}")
                _preflight_model_call_refs(turn.get("model_calls"), path=f"{turn_path}.model_calls")

    model_calls = value.get("model_calls")
    if isinstance(model_calls, list):
        for index, model_call in enumerate(model_calls):
            if not isinstance(model_call, dict):
                continue
            metadata = model_call.get("response_metadata")
            if isinstance(metadata, dict):
                _preflight_model_ref(
                    metadata.get("model_ref"),
                    path=f"ng_trajectory.model_calls[{index}].response_metadata.model_ref",
                )


def _json_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def _canonical_conversation_copy(value: Any, *, path: str) -> Any:
    """Validate a redundant turn copy and compare its normalized supported fields."""

    if value is None:
        return None
    try:
        items = _CONVERSATION_ADAPTER.validate_python(value, strict=True)
    except (TypeError, ValidationError) as exc:
        raise _path_error(path, "missing or invalid Responses conversation items") from exc
    return _json_value(items)


def _validate_json_value(value: Any, *, path: str) -> None:
    """Reject Python values that cannot round-trip through UTF-8 JSON unchanged."""

    if value is None or isinstance(value, bool) or isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _path_error(path, "non-finite numbers are not valid JSON")
        return
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise _path_error(path, "contains an unpaired Unicode surrogate and is not valid UTF-8 JSON") from exc
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, path=f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise _path_error(path, "JSON object keys must be strings")
            _validate_json_value(key, path=f"{path}.<key>")
            _validate_json_value(item, path=f"{path}.{key}")
        return
    raise _path_error(path, f"{type(value).__name__} is not a JSON value")


def _atif_media_type(value: str, *, path: str) -> str:
    media_type = value.strip().lower()
    media_type = _IMAGE_MEDIA_TYPE_ALIASES.get(media_type, media_type)
    if media_type not in _ATIF_IMAGE_EXTENSIONS:
        raise _path_error(path, f"image type {value!r} is not one ATIF can hold (PNG, JPEG, GIF or WebP)")
    return media_type


def _data_url_bytes(url: str, *, path: str) -> tuple[str, bytes] | None:
    """The media type and bytes of a base64 ``data:`` image URL; ``None`` for any other URL."""
    match = _BASE64_DATA_URL.fullmatch(url)
    if match is None:
        if url[:5].lower() == "data:":
            raise _path_error(path, "a data: image URL must be base64")
        return None
    media_type = _atif_media_type(match.group(1), path=path)
    try:
        data = base64.b64decode("".join(match.group(2).split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise _path_error(path, "the data: URL is not valid base64") from exc
    if not data:
        raise _path_error(path, "the data: URL holds no image")
    return media_type, data


def _image_part(raw: dict[str, Any], *, path: str) -> AtifContentPart:
    """An ``input_image`` part as an ATIF image part.

    A base64 ``data:`` URL is checked here and stays the part's path until :func:`_store_images` writes the image as a
    file and names it. An ``http(s)`` URL stays the path: ATIF allows a URL, and the export never fetches it (a
    verifier sandbox often has no network). Its type comes from its file extension. ``detail`` is not kept: ATIF has no
    field for it, and it tells the model how closely to look, not what the image is. An image given only by
    ``file_id`` is refused, because the export has no bytes to write for it.
    """
    url = raw.get("image_url")
    if not isinstance(url, str) or not url:
        detail = "an image given only by file_id has no bytes to export" if raw.get("file_id") else "expected a URL"
        raise _path_error(f"{path}.image_url", detail)
    inline = _data_url_bytes(url, path=f"{path}.image_url")
    if inline is not None:
        return AtifContentPart(type="image", source=AtifImageSource(media_type=inline[0], path=url))
    try:
        parsed = urlsplit(url)
        _ = parsed.port  # urllib validates the port only when it is read.
    except ValueError as exc:
        raise _path_error(f"{path}.image_url", "invalid image URL") from exc
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise _path_error(f"{path}.image_url", "expected a base64 data: URL or an http(s) URL")
    media_type = _IMAGE_URL_SUFFIXES.get(PurePosixPath(parsed.path).suffix.lower())
    if media_type is None:
        raise _path_error(
            f"{path}.image_url",
            "an image URL must end in .png, .jpg, .jpeg, .gif or .webp: ATIF records the image's type, and the "
            "export does not fetch URLs",
        )
    return AtifContentPart(type="image", source=AtifImageSource(media_type=media_type, path=url))


def _store_images(trajectory: AtifTrajectoryV1_7, images: AtifImageFiles | None) -> None:
    """Move each inline (``data:``) image of ``trajectory`` into ``images`` and name its file in the part, in place.

    Without ``images`` an inline image is refused: the trajectory has no place for its bytes.
    """
    for step_index, step in enumerate(trajectory.steps):
        contents = [(f"steps[{step_index}].message", step.message)]
        for result_index, result in enumerate(step.observation.results if step.observation is not None else []):
            contents.append((f"steps[{step_index}].observation.results[{result_index}].content", result.content))
        for where, content in contents:
            for part_index, part in enumerate(content if isinstance(content, list) else []):
                if part.type != "image" or part.source is None:
                    continue
                inline = _data_url_bytes(part.source.path, path=f"{where}[{part_index}].source")
                if inline is None:
                    continue
                if images is None:
                    raise _path_error(
                        f"{where}[{part_index}]",
                        "image content parts need a place for their files; pass images=AtifImageFiles() and write "
                        "them beside the trajectory",
                    )
                part.source = AtifImageSource(media_type=inline[0], path=images.add(inline[1], inline[0]))


def _text_content(value: Any, *, path: str) -> AtifContent:
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or not value:
        raise _path_error(path, "expected non-empty scalar or multipart text content")

    parts: list[AtifContentPart] = []
    for index, part in enumerate(value):
        raw = _json_value(part)
        if isinstance(raw, dict) and raw.get("type") == "input_image":
            parts.append(_image_part(raw, path=f"{path}[{index}]"))
            continue
        if not isinstance(raw, dict) or raw.get("type") not in {"input_text", "output_text", "text"}:
            raise _path_error(f"{path}[{index}]", "only text and image content parts are supported")
        text = raw.get("text")
        if not isinstance(text, str):
            raise _path_error(f"{path}[{index}].text", "expected a string")
        if raw.get("annotations") not in (None, []) or raw.get("logprobs") not in (None, []):
            raise _path_error(f"{path}[{index}]", "annotations and log probabilities are not representable")
        parts.append(AtifContentPart(type="text", text=text))
    return parts


def _message_content(item: Any, *, path: str) -> AtifContent:
    if isinstance(item, (NeMoGymEasyInputMessage, NeMoGymMessage)):
        if isinstance(item, NeMoGymMessage) and item.status != "completed":
            raise _path_error(f"{path}.status", f"expected completed, got {item.status!r}")
        return _text_content(item.content, path=f"{path}.content")
    if isinstance(item, NeMoGymResponseOutputMessage):
        if item.status != "completed":
            raise _path_error(f"{path}.status", f"expected completed, got {item.status!r}")
        if not item.content:
            raise _path_error(f"{path}.content", "expected at least one output_text part")
        return _text_content(item.content, path=f"{path}.content")
    raise _path_error(path, f"unsupported message type {type(item).__name__}")


def _reasoning_text(items: list[NeMoGymResponseReasoningItem], *, path: str) -> str | None:
    if not items:
        return None

    segments: list[str] = []
    for item_index, item in enumerate(items):
        raw = item.model_dump(mode="json", exclude_none=True)
        content = raw.get("content") or []
        summary = raw.get("summary") or []
        if raw.get("encrypted_content") is not None:
            raise _path_error(f"{path}[{item_index}]", "encrypted reasoning is not supported")
        if content and summary:
            raise _path_error(
                f"{path}[{item_index}]",
                "reasoning with both content and summary cannot be represented without dropping one",
            )
        source = content if content else summary
        if not source:
            raise _path_error(
                f"{path}[{item_index}]", "encrypted or empty reasoning cannot be represented as ATIF text"
            )
        for segment_index, segment in enumerate(source):
            text = segment.get("text") if isinstance(segment, dict) else None
            if not isinstance(text, str):
                raise _path_error(f"{path}[{item_index}][{segment_index}]", "reasoning segment does not contain text")
            segments.append(text)
    if len(segments) != 1:
        raise _path_error(path, "multiple reasoning segments cannot be represented without changing boundaries")
    return segments[0]


def _parse_arguments(call: NeMoGymResponseFunctionToolCall, *, path: str) -> dict[str, Any]:
    try:
        arguments = _strict_json_loads(call.arguments)
    except (TypeError, json.JSONDecodeError, ValueError) as exc:
        raise _path_error(f"{path}.arguments", "expected a JSON object string") from exc
    if not isinstance(arguments, dict):
        raise _path_error(f"{path}.arguments", "expected a JSON object")
    return arguments


def _live_reasoning_text(items: list[NeMoGymResponseReasoningItem], *, path: str, reasons: set[str]) -> str | None:
    """The live profile's reading of a step's reasoning items: lossy where a model is, never failing on it.

    Empty and encrypted reasoning (OpenAI reasoning models answer with ``summary: []`` unless a summary
    is requested) export without ``reasoning_content``; several segments, from several items or one
    item's summary list (one ``<think>`` block each), join with newlines. Each departure from the strict
    mapping is named in ``reasons``, so the trajectory says it is partial. Only a segment without text
    (a converter defect) still raises.
    """
    segments: list[str] = []
    for item_index, item in enumerate(items):
        raw = item.model_dump(mode="json", exclude_none=True)
        content = raw.get("content") or []
        summary = raw.get("summary") or []
        if raw.get("encrypted_content") is not None:
            reasons.add("encrypted_reasoning")
        if content and summary:
            reasons.add("reasoning_summary_dropped")
        source = content if content else summary
        if not source and raw.get("encrypted_content") is None:
            reasons.add("empty_reasoning")
        for segment_index, segment in enumerate(source):
            text = segment.get("text") if isinstance(segment, dict) else None
            if not isinstance(text, str):
                raise _path_error(f"{path}[{item_index}][{segment_index}]", "reasoning segment does not contain text")
            segments.append(text)
    if len(segments) > 1:
        reasons.add("joined_reasoning_segments")
    return "\n".join(segments) if segments else None


def _live_arguments(
    call: NeMoGymResponseFunctionToolCall | NeMoGymResponseMcpCall, *, reasons: set[str]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The live profile's tool arguments: a string that is not a JSON object becomes ``{}``, kept verbatim.

    A harness that survives a malformed call (it hands the model a tool error and goes on) produced a
    gradable episode; the original string travels in the call's ``extra`` and the trajectory is partial.
    """
    try:
        arguments = _strict_json_loads(call.arguments)
    except (TypeError, json.JSONDecodeError, ValueError):
        arguments = None
    if isinstance(arguments, dict):
        return arguments, None
    reasons.add("unparsable_arguments")
    return {}, {"raw_arguments": call.arguments}


def _tool_record_extra(record: Any, *, source_item_id: str | None = None) -> dict[str, Any] | None:
    source = record.model_dump(
        mode="json",
        include={"sandbox_id", "started_at", "completed_at", "duration_ms", "timing_source"},
        exclude_none=True,
    )
    if source_item_id is not None:
        source["source_item_id"] = source_item_id
    return {"nemo_gym": source} if source else None


def _source_item_ids(group: _AgentGroup) -> dict[str, Any]:
    """Return provider item identities that ATIF has no standard fields for."""

    source_items: dict[str, Any] = {}
    reasoning_ids = [item.id for item in group.reasoning]
    if reasoning_ids:
        source_items["reasoning_ids"] = reasoning_ids
    if len(group.answer) == 1 and isinstance(group.answer[0], NeMoGymResponseOutputMessage):
        source_items["message_id"] = group.answer[0].id
    return source_items


def _build_groups(trajectory: TrajectoryRecord, invocation: Any) -> tuple[list[AtifStep], list[_AgentGroup]]:
    steps: list[AtifStep] = []
    groups: list[_AgentGroup] = []
    conversation = invocation.conversation
    tool_records = {record.tool_call_id: record for record in trajectory.tool_calls}
    if len(tool_records) != len(trajectory.tool_calls):
        raise _path_error("ng_trajectory.tool_calls", "tool_call_id values must be unique")

    used_tool_ids: set[str] = set()
    prefix: list[Any] = []
    index = 0
    seen_agent_output = False
    while index < len(conversation):
        item = conversation[index]
        item_path = f"ng_trajectory.invocations[0].conversation[{index}]"

        if isinstance(item, (NeMoGymEasyInputMessage, NeMoGymMessage)):
            if item.role == "developer":
                raise _path_error(f"{item_path}.role", "developer messages are not supported")
            if item.role == "assistant":
                raise _path_error(f"{item_path}.role", "copied assistant context is not supported")
            if seen_agent_output:
                raise _path_error(item_path, "later system or user turns are not supported")
            steps.append(
                AtifStep(
                    step_id=len(steps) + 1,
                    source=item.role,
                    message=_message_content(item, path=item_path),
                )
            )
            prefix.append(item)
            index += 1
            continue

        seen_agent_output = True
        question = list(prefix)
        reasoning_items: list[NeMoGymResponseReasoningItem] = []
        while index < len(conversation) and isinstance(conversation[index], NeMoGymResponseReasoningItem):
            reasoning_items.append(conversation[index])
            prefix.append(conversation[index])
            index += 1

        if index >= len(conversation):
            raise _path_error(item_path, "reasoning is not followed by an agent answer")

        answer_items: list[Any] = []
        tool_calls: list[NeMoGymResponseFunctionToolCall] = []
        while index < len(conversation) and isinstance(conversation[index], NeMoGymResponseFunctionToolCall):
            call = conversation[index]
            if not call.call_id.strip():
                raise _path_error(f"ng_trajectory.invocations[0].conversation[{index}].call_id", "cannot be empty")
            if not call.name.strip():
                raise _path_error(f"ng_trajectory.invocations[0].conversation[{index}].name", "cannot be empty")
            if call.status not in (None, "completed"):
                raise _path_error(
                    f"ng_trajectory.invocations[0].conversation[{index}].status",
                    f"expected completed, got {call.status!r}",
                )
            if call.call_id in used_tool_ids:
                raise _path_error(item_path, f"duplicate function call ID {call.call_id!r}")
            tool_calls.append(call)
            answer_items.append(call)
            prefix.append(call)
            used_tool_ids.add(call.call_id)
            index += 1

        if tool_calls:
            outputs: dict[str, NeMoGymFunctionCallOutput] = {}
            output_sequence: list[NeMoGymFunctionCallOutput] = []
            while index < len(conversation) and isinstance(conversation[index], NeMoGymFunctionCallOutput):
                output = conversation[index]
                if output.call_id in outputs:
                    raise _path_error(item_path, f"duplicate function result ID {output.call_id!r}")
                if output.status not in (None, "completed"):
                    raise _path_error(item_path, f"function result {output.call_id!r} is {output.status!r}")
                outputs[output.call_id] = output
                output_sequence.append(output)
                prefix.append(output)
                index += 1

            expected_ids = {call.call_id for call in tool_calls}
            if set(outputs) != expected_ids:
                raise _path_error(
                    item_path,
                    f"function results must match this turn's calls exactly; expected {sorted(expected_ids)}, "
                    f"got {sorted(outputs)}",
                )

            atif_calls: list[AtifToolCall] = []
            records_by_id: dict[str, Any] = {}
            results_by_id: dict[str, AtifContent] = {}
            for call_index, call in enumerate(tool_calls):
                record = tool_records.get(call.call_id)
                if record is None:
                    raise _path_error(item_path, f"missing tool execution record for {call.call_id!r}")
                if record.invocation_id != invocation.invocation_id:
                    raise _path_error(item_path, f"tool execution {call.call_id!r} belongs to another invocation")
                if record.status != "completed":
                    raise _path_error(
                        item_path, f"tool execution {call.call_id!r} is {record.status!r}, not completed"
                    )
                if record.error_type is not None:
                    raise _path_error(item_path, f"completed tool execution {call.call_id!r} contains an error")
                if record.tool_name is not None and record.tool_name != call.name:
                    raise _path_error(item_path, f"tool execution {call.call_id!r} has a different tool name")
                output = outputs[call.call_id]
                result_content = _text_content(
                    output.output,
                    path=f"{item_path}.tool_results[{call.call_id!r}].output",
                )
                if record.output is not None and not _json_values_equal(
                    _json_value(record.output), _json_value(output.output)
                ):
                    raise _path_error(item_path, f"tool execution {call.call_id!r} has a different recorded output")
                records_by_id[call.call_id] = record
                results_by_id[call.call_id] = result_content
                atif_calls.append(
                    AtifToolCall(
                        tool_call_id=call.call_id,
                        function_name=call.name,
                        arguments=_parse_arguments(call, path=f"{item_path}.tool_calls[{call_index}]"),
                        extra=({"nemo_gym": {"source_item_id": call.id}} if call.id is not None else None),
                    )
                )
            results = [
                AtifObservationResult(
                    source_call_id=output.call_id,
                    content=results_by_id[output.call_id],
                    extra=_tool_record_extra(
                        records_by_id[output.call_id],
                        source_item_id=output.id,
                    ),
                )
                for output in output_sequence
            ]

            # simple_agent appends each image as a user message after all tool results. Preserve its
            # position in the next question without guessing which of the calls produced it.
            while index < len(conversation):
                image_turn = conversation[index]
                if not isinstance(image_turn, (NeMoGymEasyInputMessage, NeMoGymMessage)) or image_turn.role != "user":
                    break
                parts = _message_content(image_turn, path=f"ng_trajectory.invocations[0].conversation[{index}]")
                if not isinstance(parts, list) or [part.type for part in parts] not in (["image"], ["text", "image"]):
                    break
                results.append(
                    AtifObservationResult(content=parts, extra={"nemo_gym": {"observation_source": "user_turn"}})
                )
                prefix.append(image_turn)
                index += 1

            step = AtifStep(
                step_id=len(steps) + 1,
                source="agent",
                message="",
                reasoning_content=_reasoning_text(reasoning_items, path=f"{item_path}.reasoning"),
                tool_calls=atif_calls,
                observation=AtifObservation(results=results),
            )
        elif isinstance(conversation[index], NeMoGymResponseOutputMessage):
            message = conversation[index]
            answer_items.append(message)
            prefix.append(message)
            index += 1
            step = AtifStep(
                step_id=len(steps) + 1,
                source="agent",
                message=_message_content(message, path=item_path),
                reasoning_content=_reasoning_text(reasoning_items, path=f"{item_path}.reasoning"),
            )
        else:
            raise _path_error(item_path, f"unsupported conversation item {type(conversation[index]).__name__}")

        steps.append(step)
        groups.append(_AgentGroup(question=question, reasoning=reasoning_items, answer=answer_items, step=step))

    unused_tool_ids = set(tool_records) - used_tool_ids
    if unused_tool_ids:
        raise _path_error("ng_trajectory.tool_calls", f"unreferenced tool executions: {sorted(unused_tool_ids)}")
    if not groups:
        raise _path_error("ng_trajectory.invocations[0].conversation", "contains no agent output")
    return steps, groups


def _model_call_index(calls: list[TrajectoryModelCall]) -> _ModelCallIndex:
    by_id: dict[str, list[int]] = {}
    by_response: dict[tuple[str, str, str], list[int]] = {}
    for index, call in enumerate(calls):
        if call.model_call_id and call.model_call_id.strip():
            by_id.setdefault(call.model_call_id, []).append(index)
        metadata = call.response_metadata
        if metadata.model_ref is not None and metadata.response_id and metadata.response_id.strip():
            key = (metadata.model_ref.type, metadata.model_ref.name, metadata.response_id)
            by_response.setdefault(key, []).append(index)
    return _ModelCallIndex(calls=calls, by_id=by_id, by_response=by_response)


def _resolve_model_call(ref: ModelCallRef, calls: _ModelCallIndex, *, path: str) -> tuple[int, TrajectoryModelCall]:
    if ref.model_call_id is not None and not ref.model_call_id.strip():
        raise _path_error(f"{path}.model_call_id", "cannot be blank")
    if ref.response_id is not None and not ref.response_id.strip():
        raise _path_error(f"{path}.response_id", "cannot be blank")
    if ref.model_call_id:
        candidate_indices = calls.by_id.get(ref.model_call_id, [])
        if not candidate_indices:
            raise _path_error(path, f"unknown model_call_id {ref.model_call_id!r}")
        if len(candidate_indices) > 1:
            raise _path_error(path, "model_call_id matches more than one captured model call")
        index = candidate_indices[0]
        call = calls.calls[index]
    else:
        assert ref.model_ref is not None and ref.response_id is not None
        key = (ref.model_ref.type, ref.model_ref.name, ref.response_id)
        candidate_indices = calls.by_response.get(key, [])
        if not candidate_indices:
            raise _path_error(path, "model_ref and response_id do not match a captured model call")
        if len(candidate_indices) > 1:
            raise _path_error(path, "model_ref and response_id match more than one captured model call")
        index = candidate_indices[0]
        call = calls.calls[index]
    if call.model_call_id is not None and not call.model_call_id.strip():
        raise _path_error(f"ng_trajectory.model_calls[{index}].model_call_id", "cannot be blank")
    if call.response_metadata.response_id is not None and not call.response_metadata.response_id.strip():
        raise _path_error(
            f"ng_trajectory.model_calls[{index}].response_metadata.response_id",
            "cannot be blank",
        )
    if ref.response_id is not None and ref.response_id != call.response_metadata.response_id:
        raise _path_error(path, "response_id conflicts with the captured model call")
    if ref.model_ref is not None and ref.model_ref != call.response_metadata.model_ref:
        raise _path_error(path, "model_ref conflicts with the captured model call")
    return index, call


def _apply_turns(trajectory: TrajectoryRecord, groups: list[_AgentGroup]) -> set[int]:
    if len(trajectory.turns) != len(groups):
        raise _path_error(
            "ng_trajectory.turns",
            f"expected one turn for each of {len(groups)} agent steps, got {len(trajectory.turns)}",
        )

    calls = _model_call_index(trajectory.model_calls)
    used_calls: set[int] = set()
    previous_turn_no = 0
    total_tool_calls = 0
    for index, (turn, group) in enumerate(zip(trajectory.turns, groups, strict=True)):
        path = f"ng_trajectory.turns[{index}]"
        if turn.invocation_id != trajectory.invocations[0].invocation_id:
            raise _path_error(f"{path}.invocation_id", "does not match the root invocation")
        if turn.turn_no != previous_turn_no + 1:
            raise _path_error(f"{path}.turn_no", "turns must be ordered sequentially from 1")
        previous_turn_no = turn.turn_no
        if not _json_values_equal(
            _canonical_conversation_copy(turn.question, path=f"{path}.question"),
            _json_value(group.question),
        ):
            raise _path_error(f"{path}.question", "does not match the model-visible conversation prefix")
        if not _json_values_equal(
            _canonical_conversation_copy(turn.answer, path=f"{path}.answer"),
            _json_value(group.answer),
        ):
            raise _path_error(f"{path}.answer", "does not match the exported agent answer")
        if not _json_values_equal(
            _canonical_conversation_copy(turn.reasoning_content, path=f"{path}.reasoning_content"),
            _json_value(group.reasoning) or None,
        ):
            raise _path_error(f"{path}.reasoning_content", "does not match the exported reasoning")
        total_tool_calls += len(group.step.tool_calls or [])
        if turn.step_count != total_tool_calls:
            raise _path_error(f"{path}.step_count", "does not match the cumulative tool-call count")
        if len(turn.model_calls) != 1:
            raise _path_error(f"{path}.model_calls", "expected exactly one captured model call")

        call_index, call = _resolve_model_call(turn.model_calls[0], calls, path=f"{path}.model_calls[0]")
        if call_index in used_calls:
            raise _path_error(f"{path}.model_calls[0]", "model call is referenced by more than one turn")
        used_calls.add(call_index)
        metadata = call.response_metadata
        if metadata.response_status not in (None, "completed"):
            raise _path_error(path, f"model call is {metadata.response_status!r}, not completed")
        if metadata.error_category is not None:
            raise _path_error(path, "model call contains provider error evidence")
        if metadata.status_code is not None and not 200 <= metadata.status_code < 300:
            raise _path_error(path, f"model call returned non-success status {metadata.status_code}")
        if metadata.model is not None and not metadata.model.strip():
            raise _path_error(f"{path}.model_calls[0].model", "cannot be blank")

        finish_reason = metadata.finish_reason
        if finish_reason is not None and not finish_reason.strip():
            raise _path_error(f"{path}.model_calls[0].finish_reason", "cannot be blank")
        normalized_finish_reason = finish_reason.strip().lower() if finish_reason is not None else None
        if normalized_finish_reason in _KNOWN_INCOMPLETE_FINISH_REASONS:
            raise _path_error(path, f"finish reason {finish_reason!r} indicates an incomplete model response")
        dialect = metadata.dialect
        if finish_reason is not None and dialect == "chat":
            allowed_chat_reasons = {"tool_calls", "function_call"} if group.step.tool_calls else {"stop"}
            if normalized_finish_reason not in allowed_chat_reasons:
                raise _path_error(
                    path,
                    f"Chat finish reason {finish_reason!r} does not prove a completed response",
                )
        if finish_reason is not None and dialect == "messages":
            allowed_messages_reasons = {"tool_use"} if group.step.tool_calls else {"end_turn", "stop_sequence"}
            if normalized_finish_reason not in allowed_messages_reasons:
                raise _path_error(
                    path,
                    f"Messages stop reason {finish_reason!r} does not prove a completed response",
                )
        # A named or forced tool call finishes with "stop" on the chat backend, and a Responses call carries that
        # backend reason; truncation still reports its own reason and is rejected above.
        contradicting_reasons = {"end_turn", "stop_sequence"} | ({"stop"} if dialect != "responses" else set())
        if group.step.tool_calls and normalized_finish_reason in contradicting_reasons:
            raise _path_error(path, f"finish reason {finish_reason!r} contradicts the captured tool calls")
        if not group.step.tool_calls and normalized_finish_reason in {"tool_calls", "tool_use", "function_call"}:
            raise _path_error(path, f"finish reason {finish_reason!r} contradicts the captured text-only output")

        try:
            group.step.timestamp = datetime.fromtimestamp(turn.timestamp, UTC).isoformat().replace("+00:00", "Z")
        except (OverflowError, OSError, ValueError) as exc:
            raise _path_error(f"{path}.timestamp", "cannot be represented as an ISO 8601 timestamp") from exc
        group.step.model_name = metadata.model
        group.step.llm_call_count = 1
        stats = call.token_stats
        if stats.total_tokens is not None:
            for field_name, value in (
                ("prompt_tokens", stats.prompt_tokens),
                ("completion_tokens", stats.completion_tokens),
                ("reasoning_tokens", stats.reasoning_tokens),
                ("cached_tokens", stats.cached_tokens),
            ):
                if value is not None and value > stats.total_tokens:
                    raise _path_error(path, f"model-call {field_name} exceeds total_tokens")
            if (
                stats.prompt_tokens is not None
                and stats.completion_tokens is not None
                and stats.prompt_tokens + stats.completion_tokens > stats.total_tokens
            ):
                raise _path_error(path, "model-call prompt_tokens plus completion_tokens exceeds total_tokens")
        if (
            stats.cached_tokens is not None
            and stats.prompt_tokens is not None
            and stats.cached_tokens > stats.prompt_tokens
        ):
            raise _path_error(
                path,
                "model-call cached_tokens exceeds prompt_tokens; cached tokens must be a subset",
            )
        if (
            stats.reasoning_tokens is not None
            and stats.completion_tokens is not None
            and stats.reasoning_tokens > stats.completion_tokens
        ):
            raise _path_error(
                path,
                "model-call reasoning_tokens exceeds completion_tokens; reasoning tokens must be a subset",
            )
        if any(
            value is not None
            for value in (
                stats.prompt_tokens,
                stats.completion_tokens,
                stats.reasoning_tokens,
                stats.total_tokens,
                stats.cached_tokens,
            )
        ):
            extra = {
                key: value
                for key, value in {
                    "reasoning_tokens": stats.reasoning_tokens,
                    "total_tokens": stats.total_tokens,
                }.items()
                if value is not None
            }
            group.step.metrics = AtifStepMetrics(
                prompt_tokens=stats.prompt_tokens,
                completion_tokens=stats.completion_tokens,
                cached_tokens=stats.cached_tokens,
                # Match Relay's ATIF extension shape so Gym's importer and
                # other consumers can recover normalized usage details.
                extra=extra or None,
            )
        source_items = _source_item_ids(group)
        group.step.extra = {
            "nemo_gym": {
                "turn": {
                    "turn_no": turn.turn_no,
                    "step_count": turn.step_count,
                    **({"resolved": turn.resolved} if turn.resolved is not None else {}),
                },
                "model_call": call.model_dump(mode="json", exclude_none=True),
                **({"source_items": source_items} if source_items else {}),
            }
        }

    invocation_call_indices: list[int] = []
    for index, ref in enumerate(trajectory.invocations[0].model_calls):
        call_index, _ = _resolve_model_call(
            ref,
            calls,
            path=f"ng_trajectory.invocations[0].model_calls[{index}]",
        )
        invocation_call_indices.append(call_index)
    invocation_calls = set(invocation_call_indices)
    if len(invocation_call_indices) != len(invocation_calls):
        raise _path_error(
            "ng_trajectory.invocations[0].model_calls",
            "must not reference a captured model call more than once",
        )
    missing_from_invocation = used_calls - invocation_calls
    if missing_from_invocation:
        raise _path_error(
            "ng_trajectory.invocations[0].model_calls",
            f"must reference every turn-selected model call; missing indices: {sorted(missing_from_invocation)}",
        )
    return used_calls


def _final_metrics(groups: list[_AgentGroup], *, total_steps: int) -> AtifFinalMetrics:
    metrics = [group.step.metrics for group in groups]

    def total(field_name: str) -> int | None:
        if not metrics or any(metric is None for metric in metrics):
            return None
        values = [getattr(metric, field_name) for metric in metrics if metric is not None]
        return sum(values) if all(value is not None for value in values) else None

    return AtifFinalMetrics(
        total_prompt_tokens=total("prompt_tokens"),
        total_completion_tokens=total("completion_tokens"),
        total_cached_tokens=total("cached_tokens"),
        total_steps=total_steps,
    )


def gym_rollout_to_atif(
    rollout: dict[str, Any], *, session_id: str, agent_version: str, images: AtifImageFiles | None = None
) -> AtifTrajectoryV1_7:
    """Convert one rollout row, rejecting any structure Gym cannot represent completely.

    ``images`` receives the row's inline images (prompt images and images in tool results); each image part then names
    its file. Without it, a row with an inline image is refused.
    """

    if not isinstance(session_id, str) or not session_id.strip():
        raise _path_error("session_id", "expected a non-empty string")
    if not isinstance(agent_version, str) or not agent_version.strip():
        raise _path_error("agent_version", "expected a non-empty string")
    _validate_json_value(rollout, path="rollout")
    try:
        referenced = referenced_paths(rollout, ("ng_trajectory",))
    except RowMediaUnavailable as exc:
        raise _path_error(NG_ROW_MEDIA_KEY, str(exc)) from exc
    if referenced:
        raise _path_error(
            ".".join(str(step) for step in referenced[0]),
            f"{len(referenced)} image(s) of this row are stored by reference (row_media: reference); restore them "
            "with nemo_gym.trajectory.restore_row_media before exporting",
        )
    raw_trajectory = rollout.get("ng_trajectory")
    turns = raw_trajectory.get("turns") if isinstance(raw_trajectory, dict) else None
    for index, turn in enumerate(turns if isinstance(turns, list) else []):
        if isinstance(turn, dict) and turn.get("payload_ref") is not None and turn.get("question") is None:
            raise _path_error(
                f"ng_trajectory.turns[{index}].question",
                "only referenced (model_call_payloads: reference); restore it with "
                "nemo_gym.rollouts.resolve_model_call_payloads before exporting",
            )
    _preflight_raw_trajectory(raw_trajectory)
    try:
        trajectory = TrajectoryRecord.model_validate(raw_trajectory, strict=True)
    except (TypeError, ValidationError) as exc:
        raise _path_error("ng_trajectory", "missing or invalid v1.0 trajectory") from exc
    if trajectory.gaps:
        raise _path_error("ng_trajectory.gaps", "source coverage gaps are not supported by strict export")
    if not trajectory.task_id.strip() or not trajectory.rollout_id.strip():
        raise _path_error("ng_trajectory", "task_id and rollout_id cannot be blank")
    if len(trajectory.invocations) != 1:
        raise _path_error("ng_trajectory.invocations", "expected exactly one root invocation")
    invocation = trajectory.invocations[0]
    if not invocation.invocation_id.strip():
        raise _path_error("ng_trajectory.invocations[0].invocation_id", "cannot be blank")
    if invocation.parent_invocation_id is not None or invocation.spawned_by_tool_call_id is not None:
        raise _path_error("ng_trajectory.invocations[0]", "subagent invocations are not supported")
    if invocation.status != "completed":
        raise _path_error("ng_trajectory.invocations[0].status", f"expected completed, got {invocation.status!r}")
    if invocation.error_type is not None:
        raise _path_error("ng_trajectory.invocations[0].error_type", "completed invocation contains an error")

    agent_ref = rollout.get(AGENT_REF_KEY_NAME)
    if agent_ref is not None:
        _preflight_model_ref(agent_ref, path=AGENT_REF_KEY_NAME)
        agent_type = agent_ref.get("type") if isinstance(agent_ref, dict) else None
        if agent_type not in (None, "responses_api_agents"):
            raise _path_error(f"{AGENT_REF_KEY_NAME}.type", "expected responses_api_agents when present")
    agent_name = rollout_agent_label(rollout)
    if not isinstance(agent_name, str) or not agent_name.strip():
        raise _path_error(AGENT_REF_KEY_NAME, "expected a non-empty agent_ref.name or environment server stamp")

    task_index = _index(rollout, TASK_INDEX_KEY_NAME, path=TASK_INDEX_KEY_NAME)
    rollout_index = _index(rollout, ROLLOUT_INDEX_KEY_NAME, path=ROLLOUT_INDEX_KEY_NAME)

    steps, groups = _build_groups(trajectory, invocation)
    used_model_call_indices = _apply_turns(trajectory, groups)
    surplus_model_calls = [
        call.model_dump(mode="json", exclude_none=True)
        for index, call in enumerate(trajectory.model_calls)
        if index not in used_model_call_indices
    ]
    step_model_names = [group.step.model_name for group in groups]
    known_model_names = {name for name in step_model_names if name is not None}
    model_name = (
        next(iter(known_model_names)) if len(known_model_names) == 1 and None not in step_model_names else None
    )
    atif = AtifTrajectoryV1_7(
        schema_version=ATIF_SCHEMA_VERSION,
        session_id=session_id,
        trajectory_id=f"{session_id}:{task_index}:{rollout_index}",
        agent=AtifAgent(name=agent_name, version=agent_version, model_name=model_name),
        steps=steps,
        final_metrics=_final_metrics(groups, total_steps=len(steps)),
        extra={
            "nemo_gym": {
                "exporter": {"name": "nemo-gym", "version": __version__},
                "source": {
                    "format": "ng_trajectory",
                    "schema_version": trajectory.schema_version,
                    "task_id": trajectory.task_id,
                    "rollout_id": trajectory.rollout_id,
                    "task_index": task_index,
                    "rollout_index": rollout_index,
                    "invocation_id": invocation.invocation_id,
                    "invocation_status": invocation.status,
                    **(
                        {"invocation_duration_ms": invocation.duration_ms}
                        if invocation.duration_ms is not None
                        else {}
                    ),
                },
                "conversion": {"profile": "ng-trajectory-to-atif-v1", "status": "complete"},
                **({"surplus_model_calls": surplus_model_calls} if surplus_model_calls else {}),
            }
        },
    )
    _store_images(atif, images)
    return atif


def _index(row: dict[str, Any], key: str, *, path: str) -> int:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _path_error(path, "expected a non-negative integer")
    return value


def _encoded_trajectory(trajectory: AtifTrajectoryV1_7) -> bytes:
    try:
        return (trajectory.model_dump_json(indent=2, exclude_none=True) + "\n").encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise AtifExportError("Generated ATIF trajectory is not valid UTF-8 JSON") from exc


def _deployed_versions(source: Path) -> dict[str, str]:
    """Read only deployed pins. Never resolve interpolations in a saved config."""
    path = saved_rollout_config_path(source)
    if not path.is_file():
        return {}
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise AtifExportError(f"Cannot read deployed agent versions from {path}") from exc
    versions = {}
    for label, block in config.items() if isinstance(config, dict) else ():
        agents = block.get("responses_api_agents") if isinstance(block, dict) else None
        if not isinstance(agents, dict) or len(agents) != 1:
            continue
        agent, settings = next(iter(agents.items()))
        if not isinstance(agent, str) or not isinstance(settings, dict):
            continue
        location = harness_version_location(agent, settings)
        if location is None:
            continue
        name, child = location
        if child:
            settings = settings.get(child)
        version = settings.get(f"{name}_version") if isinstance(settings, dict) else None
        if isinstance(version, str) and version.strip() and "${" not in version and version != "latest":
            versions[label] = version
    return versions


def _diagnostic_segments(conversation: list[dict[str, Any]], reasons: set[str]) -> list[list[dict[str, Any]]]:
    """Keep valid items together so observations can still find calls across a gap."""
    segments: list[list[dict[str, Any]]] = [[]]
    open_calls: set[str] = set()
    seen_output = False
    for raw in conversation:
        if not isinstance(raw, dict):
            reasons.add("unsupported_item")
            continue
        if raw.get("status") not in (None, "completed"):
            reasons.add("incomplete_message")
        # A tool observation can have both an unsupported part and a useful text caption.
        field = "output" if raw.get("type") == "function_call_output" else "content"
        parts = raw.get(field)
        if isinstance(parts, list) and parts and raw.get("type") != "reasoning":
            kept = []
            for part in parts:
                try:
                    _transcript_text([part], path=field, reasons=reasons if raw.get("role") == "assistant" else None)
                except AtifExportError:
                    reasons.add("unsupported_content")
                else:
                    kept.append(part)
            if not kept:
                continue
            raw = {**raw, field: kept}
        try:
            (item,) = _CONVERSATION_ADAPTER.validate_python([raw])
        except ValidationError:
            reasons.add("unsupported_item")
            continue
        if isinstance(item, (NeMoGymEasyInputMessage, NeMoGymMessage)):
            if item.role == "assistant":
                reasons.add("copied_assistant_context")
                continue
            if seen_output and item.role in ("system", "developer"):
                # A compaction can follow reasoning with no final message.
                segments.append([])
                open_calls.clear()
                seen_output = False
                reasons.add("later_instruction")
        elif isinstance(item, NeMoGymResponseFunctionToolCall):
            if not item.call_id.strip() or not item.name.strip() or item.call_id in open_calls:
                reasons.add("invalid_tool_call")
                continue
            open_calls.add(item.call_id)
            seen_output = True
        elif isinstance(item, NeMoGymFunctionCallOutput):
            if item.call_id not in open_calls:
                reasons.add("unmatched_tool_result")
                continue
            open_calls.remove(item.call_id)
        elif isinstance(item, (NeMoGymResponseOutputMessage, NeMoGymResponseReasoningItem)):
            seen_output = True
        else:
            reasons.add("unsupported_item")
            continue
        segments[-1].append(raw)
    return segments


def _diagnostic_trajectory(
    row: dict[str, Any],
    *,
    session_id: str,
    trajectory_id: str,
    agent_name: str,
    agent_version: str,
    images: AtifImageFiles,
) -> AtifTrajectoryV1_7:
    """Project recorded conversations without enforcing training completeness or exporting raw model payloads."""
    source = row.get("ng_trajectory")
    if not isinstance(source, dict) or source.get("schema_version", "1.0") not in ("1.0", "2.0"):
        raise AtifExportError("Expected an ng_trajectory with schema version 1.0 or 2.0")
    invocations = source.get("invocations") or []
    if not invocations:
        raise AtifExportError("No recorded invocations")
    reasons = set()
    if agent_version == "unknown":
        reasons.add("agent_version_unavailable")
    if source.get("gaps"):
        reasons.add("source_gaps")
    if source.get("failure_events"):
        reasons.add("failure_events")
    tools = source.get("tool_calls") or []
    if any(tool.get("status") != "completed" for tool in tools):
        reasons.add("unfinished_tool")
    calls = []
    for call in source.get("model_calls") or []:
        metadata = call.get("response_metadata") or {}
        if metadata.get("error_category") or metadata.get("response_status") not in (None, "completed"):
            reasons.add("model_call_error")
        for key in ("status_code", "upstream_status_code", "local_status_code"):
            code = metadata.get(key)
            if code is not None and not 200 <= code < 300:
                reasons.add("model_call_error")
        if (metadata.get("finish_reason") or "").strip().lower() in _KNOWN_INCOMPLETE_FINISH_REASONS:
            reasons.add("incomplete_response")
        if any((op.get("http_attempts") or 0) > 1 for op in metadata.get("model_operations") or []):
            reasons.add("model_call_retried")
        calls.append({key: value for key, value in call.items() if key not in ("request", "response")})

    def project(invocation: dict[str, Any], identifier: str) -> AtifTrajectoryV1_7:
        status = invocation.get("status", "unknown")
        if status != "completed" or invocation.get("error_type"):
            reasons.add(f"invocation_{status}")
        steps = []
        for segment in _diagnostic_segments(invocation.get("conversation") or [], reasons):
            if not segment:
                continue
            part = transcript_to_atif(
                segment,
                [],
                session_id=session_id,
                agent_name=agent_name,
                agent_version=agent_version,
                images=images,
            )
            conversion = part.extra["nemo_gym"]["conversion"]
            reasons.update(conversion.get("reasons", []))
            if conversion.get("open_tool_calls"):
                reasons.add("open_tool_calls")
            for step in part.steps:
                steps.append(step.model_copy(update={"step_id": len(steps) + 1}))
        if not steps:
            # ATIF requires at least one step. Mark empty evidence explicitly without inventing a user or agent turn.
            reasons.add("no_exportable_messages")
            steps.append(AtifStep(step_id=1, source="system", message="", extra={"nemo_gym": {"placeholder": True}}))
        return AtifTrajectoryV1_7(
            schema_version=ATIF_SCHEMA_VERSION,
            trajectory_id=identifier,
            session_id=session_id,
            agent=AtifAgent(name=agent_name, version=agent_version),
            steps=steps,
            extra={"nemo_gym": {"invocation": {k: v for k, v in invocation.items() if k != "conversation"}}},
        )

    roots = [item for item in invocations if not item.get("parent_invocation_id")]
    if not roots:
        raise AtifExportError("No root invocation")
    root = project(roots[0], trajectory_id)
    by_id = {roots[0]["invocation_id"]: root}
    children = []
    additional_roots = []
    for index, invocation in enumerate(invocations):
        if invocation is roots[0]:
            continue
        child = project(invocation, f"{trajectory_id}:{index}")
        if invocation["invocation_id"] in by_id:
            raise AtifExportError("Duplicate invocation_id")
        by_id[invocation["invocation_id"]] = child
        if invocation.get("parent_invocation_id"):
            children.append((invocation, child))
        else:
            reasons.add("multiple_root_invocations")
            additional_roots.append(child)
    for invocation, child in children:
        parent = by_id.get(invocation.get("parent_invocation_id"))
        call_id = invocation.get("spawned_by_tool_call_id")
        if parent is None or not call_id:
            reasons.add("unlinked_invocation")
            continue
        matches = [
            step for step in parent.steps if any(call.tool_call_id == call_id for call in step.tool_calls or [])
        ]
        if len(matches) != 1:
            reasons.add("unlinked_invocation")
            continue
        step = matches[0]
        if step.observation is None:
            step.observation = AtifObservation(results=[])
        results = step.observation.results
        observation = next((r for r in results if r.source_call_id == call_id), None)
        if observation is None:
            observation = AtifObservationResult(source_call_id=call_id)
            results.append(observation)
        observation.subagent_trajectory_ref = [
            *(observation.subagent_trajectory_ref or []),
            {"trajectory_id": child.trajectory_id},
        ]
    if children:
        root.subagent_trajectories = [child.model_dump(mode="json", exclude_none=True) for _, child in children]
    if additional_roots:
        root.extra["nemo_gym"]["additional_invocations"] = [
            invocation.model_dump(mode="json", exclude_none=True) for invocation in additional_roots
        ]
    root.extra["nemo_gym"].update(
        source={
            key: source[key] for key in ("schema_version", "task_id", "rollout_id", "capture_key") if key in source
        },
        tool_calls=tools,
        model_calls=calls,
        failure_events=source.get("failure_events", {}),
        gaps=source.get("gaps", []),
        conversion={
            "profile": "diagnostic",
            "status": "partial" if reasons else "complete",
            "reasons": sorted(reasons),
        },
    )
    return root


def export_rollouts_to_atif(config: ExportAtifConfig) -> AtifExportResult:
    """Validate a rollout JSONL completely, then atomically publish ATIF files and a manifest."""

    source = config.rollouts_jsonl_fpath.expanduser().resolve()
    output = config.output_dirpath.expanduser().absolute()
    if not source.is_file():
        raise AtifExportError(f"Rollouts file not found: {source}")
    if os.path.lexists(output):
        raise AtifExportError(f"Output path already exists: {output}")

    versions = _deployed_versions(source) if config.agent_version == "auto" else {}
    diagnostic = config.profile == "diagnostic"
    keys: set[tuple[int, int]] = set()
    agent_names: set[str] = set()
    # The images of every row, written once under images/ beside the trajectory files that name them.
    images = AtifImageFiles()
    # Rows written with ``row_media: reference`` keep their images in the run's blob directories.
    media_capture_dirs: list[Path] | None = None
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        manifest_lines: list[str] = []
        row_errors: list[str] = []
        with source.open("rb") as handle:
            for line_no, line in enumerate(handle, 1):
                try:
                    if not line.strip():
                        raise _path_error(f"line {line_no}", "blank JSONL records are not supported")
                    try:
                        row = _strict_json_loads(line.decode("utf-8"))
                    except (TypeError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                        raise _path_error(f"line {line_no}", "invalid JSON") from exc
                    if not isinstance(row, dict):
                        raise _path_error(f"line {line_no}", "expected a JSON object")
                    if row.get(NG_ROW_MEDIA_KEY) is not None:
                        if media_capture_dirs is None:
                            media_capture_dirs = (
                                [config.model_call_capture_dir.expanduser()]
                                if config.model_call_capture_dir is not None
                                else row_media_dirs(source)[0]
                            )
                        try:
                            row = restore_row_media(
                                row, capture_dirs=media_capture_dirs, rollouts_dir=source.parent, in_place=True
                            )
                        except RowMediaUnavailable as exc:
                            raise _path_error(f"line {line_no}.{NG_ROW_MEDIA_KEY}", str(exc)) from exc
                    task_index = _index(row, TASK_INDEX_KEY_NAME, path=f"line {line_no}.{TASK_INDEX_KEY_NAME}")
                    rollout_index = _index(
                        row,
                        ROLLOUT_INDEX_KEY_NAME,
                        path=f"line {line_no}.{ROLLOUT_INDEX_KEY_NAME}",
                    )
                    key = (task_index, rollout_index)
                    if key in keys:
                        raise _path_error(f"line {line_no}", f"duplicate Gym rollout key {key}")
                    label = rollout_agent_label(row)
                    if isinstance(label, str):
                        agent_names.add(label)
                    version = (
                        versions.get(label, "unknown") if config.agent_version == "auto" else config.agent_version
                    )
                    # A later invocation can fail after an earlier one has produced images.
                    row_images = AtifImageFiles()
                    if diagnostic:
                        trajectory = _diagnostic_trajectory(
                            row,
                            session_id=config.session_id,
                            trajectory_id=f"{config.session_id}:{task_index}:{rollout_index}",
                            agent_name=label or "unknown",
                            agent_version=version,
                            images=row_images,
                        )
                    else:
                        if config.agent_version == "auto" and version == "unknown":
                            raise AtifExportError("No deployed harness version found. Supply --agent-version.")
                        trajectory = gym_rollout_to_atif(
                            row, session_id=config.session_id, agent_version=version, images=row_images
                        )
                    encoded = _encoded_trajectory(trajectory)
                    digest = hashlib.sha256(encoded).hexdigest()
                    filename = f"{task_index}-{rollout_index}.json"
                    manifest = {
                        "trajectory_path": filename,
                        TASK_INDEX_KEY_NAME: task_index,
                        ROLLOUT_INDEX_KEY_NAME: rollout_index,
                        "expected_sha256": digest,
                    }
                    if diagnostic:
                        manifest["conversion"] = trajectory.extra["nemo_gym"]["conversion"]
                    keys.add(key)
                    (staging / filename).write_bytes(encoded)
                    manifest_lines.append(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
                    images.files.update(row_images.files)
                except (AtifExportError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                    if diagnostic:
                        reason = str(exc) if isinstance(exc, AtifExportError) else type(exc).__name__
                        manifest_lines.append(
                            json.dumps({"line": line_no, "conversion": {"status": "failed", "reasons": [reason]}})
                        )
                        continue
                    if not isinstance(exc, AtifExportError):
                        raise
                    message = str(exc)
                    row_errors.append(
                        message if message.startswith(f"line {line_no}") else f"line {line_no}: {message}"
                    )

        if row_errors:
            details = "\n".join(f"- {message}" for message in row_errors)
            raise AtifExportError(f"ATIF export rejected {len(row_errors)} row(s):\n{details}")
        if not manifest_lines:
            raise AtifExportError("Rollouts file contains no records")
        if not diagnostic and len(agent_names) != 1:
            raise AtifExportError(
                "Strict ATIF export requires one agent_ref.name per file because --agent-version is batch-scoped"
            )
        (staging / "manifest.jsonl").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
        images.write(staging)
        if os.path.lexists(output):
            raise AtifExportError(f"Output path was created during export: {output}")
        staging.chmod(0o755)
        os.replace(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    return AtifExportResult(
        output_dirpath=output,
        trajectory_count=len(keys),
        manifest_fpath=output / "manifest.jsonl",
        image_count=len(images.files),
    )


# -- live transcripts -----------------------------------------------------------------------------
#
# The strict converter above reads the collector's ``ng_trajectory`` record after a run. The
# ``harbor`` environment server needs a trajectory *during* the episode: Harbor verifiers may read
# ``/logs/agent/trajectory.json`` before ``test.sh`` scores the turn, so the export below works
# from what the server has at that moment, the Responses API transcript (the task's input items
# and the agent's output items). It is complete for the shapes Gym's harnesses produce:
#
# - Responses-native harnesses (Hermes, miniSWE) emit reasoning, function calls and their outputs;
#   each call group with its outputs is one ``agent`` step with an ``observation``;
# - Terminus-style harnesses feed the terminal's output back as ``user`` turns. ATIF has no later
#   user turns, so a user message that follows agent output becomes the observation of the
#   agent step before it (the "Terminus extension"; the step says so under ``extra``).
#
# Anything the mapping cannot represent raises :class:`AtifExportError`; the caller masks the
# turn, so a converter defect can never appear as a reward.

TRANSCRIPT_EXPORT_PROFILE = "ng-transcript-to-atif-v1"
_TEXT_PART_TYPES = frozenset({"input_text", "output_text", "text"})


def _transcript_text(value: Any, *, path: str, reasons: set[str] | None = None) -> AtifContent:
    """Text and image content of a message or tool output; other parts (files, audio) are not representable.

    With ``reasons`` (the model's own output), a ``refusal`` part exports as its text and is noted there:
    the model refused, the harness went on, and the episode is still graded, as Harbor grades a refused
    Terminus turn (Harbor keeps an empty step; the text is kept here). Without it, a refusal is rejected
    like any other non-text part.
    """
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise _path_error(path, "expected text or a list of text parts")
    parts: list[AtifContentPart] = []
    for index, part in enumerate(value):
        raw = _json_value(part)
        if not isinstance(raw, dict):
            raise _path_error(f"{path}[{index}]", "only text and image content parts are supported")
        if raw.get("type") == "input_image":
            parts.append(_image_part(raw, path=f"{path}[{index}]"))
            continue
        if raw.get("type") == "refusal" and reasons is not None:
            field = "refusal"
            reasons.add("refusal")
        elif raw.get("type") in _TEXT_PART_TYPES:
            field = "text"
        else:
            raise _path_error(f"{path}[{index}]", "only text and image content parts are supported")
        text = raw.get(field)
        if not isinstance(text, str):
            raise _path_error(f"{path}[{index}].{field}", "expected a string")
        parts.append(AtifContentPart(type="text", text=text))
    if len(parts) == 1 and parts[0].type == "text":
        # One text part is the common case; Harbor's own exporter writes it as a plain string.
        return parts[0].text or ""
    return parts if parts else ""


def _transcript_items(items: Any, *, path: str) -> list[Any]:
    if items is None:
        return []
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    try:
        return _CONVERSATION_ADAPTER.validate_python(_json_value(items))
    except ValidationError as exc:
        raise _path_error(path, f"not a Responses API conversation: {exc.errors()[0].get('msg', exc)}") from exc


def _attach_user_observation(step: AtifStep, item: Any, *, path: str) -> None:
    """The Terminus extension: a user turn after agent output is what that step observed."""
    result = AtifObservationResult(content=_transcript_text(item.content, path=f"{path}.content"))
    results = list(step.observation.results) if step.observation is not None else []
    results.append(result)
    step.observation = AtifObservation(results=results)
    extra = dict(step.extra or {})
    extra.setdefault("nemo_gym", {})
    extra["nemo_gym"] = {**extra["nemo_gym"], "observation_source": "user_turn"}
    step.extra = extra


def transcript_to_atif(
    input_items: Any,
    output_items: Any,
    *,
    session_id: str,
    agent_name: str,
    agent_version: str,
    model_name: str | None = None,
    usage: Mapping[str, Any] | None = None,
    images: AtifImageFiles | None = None,
) -> AtifTrajectoryV1_7:
    """Convert a live Responses API transcript into an ATIF v1.7 trajectory.

    ``images`` receives the transcript's inline images (prompt images, images in tool results and in user turns that
    follow agent output); each image part then names its file. Without it, a transcript with an inline image is refused.

    ``input_items`` is the task's ``responses_create_params.input`` (a string or item list) and
    ``output_items`` the agent's ``response.output``. Shapes a model causes (reasoning without an answer
    when it ran out of tokens, several reasoning segments, empty or encrypted reasoning, arguments that are
    not a JSON object) export with the departure named under ``extra.nemo_gym.conversion`` (``status:
    partial``, ``reasons``); raises :class:`AtifExportError` only for what the mapping cannot represent at
    all (a copied assistant turn, a later system turn, a result for no call or a second
    ``function_call_output`` for the same ``call_id``, item types ATIF has no place for).

    An ``mcp_call`` is a tool call the model endpoint handled itself, possibly without running it; a model
    can call a built-in tool even when the request declares no tools. It exports as an agent step with that
    one tool call, with a status other than ``completed`` kept in the call's ``extra``. The endpoint's
    output, or else its error, becomes the step's observation, and an error is also kept in the result's
    ``extra``; a call with neither stays in ``open_tool_calls``, since no one ran it.
    """
    if not isinstance(session_id, str) or not session_id.strip():
        raise _path_error("session_id", "expected a non-empty string")
    if not isinstance(agent_name, str) or not agent_name.strip():
        raise _path_error("agent_name", "expected a non-empty string")
    if not isinstance(agent_version, str) or not agent_version.strip():
        raise _path_error("agent_version", "expected a non-empty string")
    conversation = _transcript_items(input_items, path="input") + _transcript_items(output_items, path="output")

    steps: list[AtifStep] = []
    agent_steps: list[AtifStep] = []
    open_calls: dict[str, AtifStep] = {}
    # Every endpoint call's ID, so a function call cannot reuse one; the unanswered ones stay open.
    endpoint_call_ids: set[str] = set()
    # Every function call ID exported, answered or not; an endpoint call may not reuse one.
    function_call_ids: set[str] = set()
    unanswered_endpoint_calls: list[str] = []
    pending_reasoning: list[NeMoGymResponseReasoningItem] = []
    reasons: set[str] = set()
    seen_agent_output = False

    def flush_reasoning(path: str) -> None:
        """Reasoning that no answer follows is the step of a turn cut off at ``max_output_tokens``.

        The converter emits a reasoning-only output for a response that ended inside the model's
        thinking; harnesses that compact and go on (Terminus) keep it in the transcript. It exports as
        an agent step with an empty message, so the episode's sandbox state is still graded.
        """
        nonlocal pending_reasoning
        if not pending_reasoning:
            return
        reasons.add("trailing_reasoning")
        step = AtifStep(
            step_id=len(steps) + 1,
            source="agent",
            message="",
            reasoning_content=_live_reasoning_text(pending_reasoning, path=f"{path}.reasoning", reasons=reasons),
            extra={"nemo_gym": {"incomplete": "max_output_tokens"}},
        )
        pending_reasoning = []
        steps.append(step)
        agent_steps.append(step)

    index = 0
    while index < len(conversation):
        item = conversation[index]
        path = f"transcript[{index}]"
        if isinstance(item, (NeMoGymEasyInputMessage, NeMoGymMessage)):
            if item.role == "assistant":
                raise _path_error(f"{path}.role", "copied assistant context is not supported")
            if seen_agent_output:
                if item.role != "user":
                    raise _path_error(path, "later system or developer turns are not supported")
                flush_reasoning(path)
                _attach_user_observation(agent_steps[-1], item, path=path)
            else:
                # ATIF has no developer source; developer instructions are system instructions to the model.
                steps.append(
                    AtifStep(
                        step_id=len(steps) + 1,
                        source="system" if item.role == "developer" else item.role,
                        message=_transcript_text(item.content, path=f"{path}.content"),
                        extra={"nemo_gym": {"role": "developer"}} if item.role == "developer" else None,
                    )
                )
            index += 1
            continue
        seen_agent_output = True
        if isinstance(item, NeMoGymResponseReasoningItem):
            pending_reasoning.append(item)
            index += 1
            continue
        if isinstance(item, NeMoGymResponseFunctionToolCall):
            calls: list[NeMoGymResponseFunctionToolCall] = []
            while index < len(conversation) and isinstance(conversation[index], NeMoGymResponseFunctionToolCall):
                calls.append(conversation[index])
                index += 1
            atif_calls: list[AtifToolCall] = []
            for offset, call in enumerate(calls):
                call_path = f"transcript[{index - len(calls) + offset}]"
                if not call.call_id.strip() or not call.name.strip():
                    raise _path_error(call_path, "function calls need a call_id and a name")
                if (
                    call.call_id in open_calls
                    or call.call_id in endpoint_call_ids
                    or any(call.call_id == c.tool_call_id for c in atif_calls)
                ):
                    raise _path_error(call_path, f"duplicate tool call ID {call.call_id!r}")
                arguments, argument_extra = _live_arguments(call, reasons=reasons)
                extra = ({"source_item_id": call.id} if call.id is not None else {}) | (argument_extra or {})
                atif_calls.append(
                    AtifToolCall(
                        tool_call_id=call.call_id,
                        function_name=call.name,
                        arguments=arguments,
                        extra={"nemo_gym": extra} if extra else None,
                    )
                )
            step = AtifStep(
                step_id=len(steps) + 1,
                source="agent",
                message="",
                reasoning_content=_live_reasoning_text(pending_reasoning, path=f"{path}.reasoning", reasons=reasons),
                tool_calls=atif_calls,
            )
            for call in atif_calls:
                open_calls[call.tool_call_id] = step
                function_call_ids.add(call.tool_call_id)
            pending_reasoning = []
            steps.append(step)
            agent_steps.append(step)
            continue
        if isinstance(item, NeMoGymResponseMcpCall):
            if not item.id or not item.id.strip() or not item.name.strip():
                raise _path_error(path, "MCP calls need an id and a name")
            if item.id in function_call_ids or item.id in endpoint_call_ids:
                raise _path_error(path, f"duplicate tool call ID {item.id!r}")
            endpoint_call_ids.add(item.id)
            arguments, argument_extra = _live_arguments(item, reasons=reasons)
            call_extra: dict[str, Any] = {"source_item_type": "mcp_call"}
            if item.server_label:
                call_extra["server_label"] = item.server_label
            if item.status is not None and item.status != "completed":
                call_extra["status"] = item.status
            observation = None
            if item.output is not None or item.error is not None:
                observation = AtifObservation(
                    results=[
                        AtifObservationResult(
                            source_call_id=item.id,
                            content=item.output if item.output is not None else item.error,
                            extra={"nemo_gym": {"error": item.error}} if item.error is not None else None,
                        )
                    ]
                )
            else:
                unanswered_endpoint_calls.append(item.id)
            step = AtifStep(
                step_id=len(steps) + 1,
                source="agent",
                message="",
                reasoning_content=_live_reasoning_text(pending_reasoning, path=f"{path}.reasoning", reasons=reasons),
                tool_calls=[
                    AtifToolCall(
                        tool_call_id=item.id,
                        function_name=item.name,
                        arguments=arguments,
                        extra={"nemo_gym": call_extra | (argument_extra or {})},
                    )
                ],
                observation=observation,
            )
            pending_reasoning = []
            steps.append(step)
            agent_steps.append(step)
            index += 1
            continue
        if isinstance(item, NeMoGymFunctionCallOutput):
            flush_reasoning(path)
            step = open_calls.pop(item.call_id, None)
            if step is None:
                raise _path_error(path, f"function result {item.call_id!r} matches no pending call")
            results = list(step.observation.results) if step.observation is not None else []
            results.append(
                AtifObservationResult(
                    source_call_id=item.call_id,
                    content=_transcript_text(item.output, path=f"{path}.output"),
                    extra={"nemo_gym": {"source_item_id": item.id}} if item.id is not None else None,
                )
            )
            step.observation = AtifObservation(results=results)
            index += 1
            continue
        if isinstance(item, NeMoGymResponseOutputMessage):
            message_reasons: set[str] = set()
            message = _transcript_text(item.content, path=f"{path}.content", reasons=message_reasons)
            reasons |= message_reasons
            step_extra = {"source_item_id": item.id} if item.id else {}
            if "refusal" in message_reasons:
                # The step's text is a refusal, not an answer; the marker says so next to the partial reason.
                step_extra["refusal"] = True
            step = AtifStep(
                step_id=len(steps) + 1,
                source="agent",
                message=message,
                reasoning_content=_live_reasoning_text(pending_reasoning, path=f"{path}.reasoning", reasons=reasons),
                extra={"nemo_gym": step_extra} if step_extra else None,
            )
            pending_reasoning = []
            steps.append(step)
            agent_steps.append(step)
            index += 1
            continue
        raise _path_error(path, f"unsupported transcript item {type(item).__name__}")
    flush_reasoning(f"transcript[{len(conversation) - 1}]")
    if not steps:
        raise _path_error("transcript", "contains no messages")

    final_metrics = AtifFinalMetrics(total_steps=len(steps))
    if usage:
        prompt = usage.get("input_tokens")
        completion = usage.get("output_tokens")
        if isinstance(prompt, int) and not isinstance(prompt, bool) and prompt >= 0:
            final_metrics.total_prompt_tokens = prompt
        if isinstance(completion, int) and not isinstance(completion, bool) and completion >= 0:
            final_metrics.total_completion_tokens = completion
    conversion: dict[str, Any] = {
        "profile": TRANSCRIPT_EXPORT_PROFILE,
        "status": "partial" if reasons else "complete",
        "open_tool_calls": sorted([*open_calls, *unanswered_endpoint_calls]),
    }
    if reasons:
        conversion["reasons"] = sorted(reasons)
    atif = AtifTrajectoryV1_7(
        schema_version=ATIF_SCHEMA_VERSION,
        session_id=session_id,
        trajectory_id=session_id,
        agent=AtifAgent(name=agent_name, version=agent_version, model_name=model_name or None),
        steps=steps,
        final_metrics=final_metrics,
        extra={
            "nemo_gym": {
                "exporter": {"name": "nemo-gym", "version": __version__},
                "source": {"format": "responses_transcript"},
                "conversion": conversion,
            }
        },
    )
    _store_images(atif, images)
    return atif


def encode_atif_trajectory(trajectory: AtifTrajectoryV1_7) -> bytes:
    """The trajectory as the UTF-8 JSON bytes Harbor reads from ``trajectory.json``."""
    return _encoded_trajectory(trajectory)
