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
"""The rollout rows a run writes: the private keys that mark a row, and the row as it is exported."""

import hashlib
import logging
from collections.abc import Mapping
from typing import Any

import orjson

from nemo_gym.config.global_config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME
from nemo_gym.trajectory.row_media import prune_row_media
from nemo_gym.trajectory.trajectory_record import (
    NG_TRAJECTORY_KEY,
    NG_VERIFIER_INVOCATIONS_KEY,
    TrajectoryRecord,
)


LOGGER = logging.getLogger(__name__)

NG_FAILURE_CLASS_KEY = "_ng_failure_class"
NG_TERMINAL_KEY = "_ng_failure_terminal"
# Set by the producer of a final failure row that must be counted as a zero in the metrics, whatever
# count_failure_classes_as_zero names (a rollout the evaluated model failed, for example).
NG_FAILURE_COUNTS_AS_ZERO_KEY = "_ng_failure_counts_as_zero"
# The attempt cap the collecting process ran with, stamped on each sidecar row: offline aggregation reads it
# instead of its own environment. The `_ng_failure_` prefix keeps it out of the metrics of a counted row.
NG_FAILURE_MAX_ATTEMPTS_KEY = "_ng_failure_max_attempts"
NG_NO_PERSIST_KEY = "_ng_no_persist"
# Response metadata an agent sets on the placeholder response it returns when no generation happened, for
# example when its remote service or simulator failed before the model answered. Recovery never keeps such a
# placeholder as an answer, while a model's own blank answer (no marker) stays one.
NG_NO_GENERATION_METADATA = {"ng_no_generation": "true"}
# Set only by Gym, on the result it builds for a row the dispatch budget never started.
NG_DISPATCH_DRAINED_KEY = "_ng_dispatch_drained"
_MODEL_CALL_PAYLOAD_KEYS = ("request", "response", "request_raw", "response_raw")
# Recovery and re-judging grade the answer a failed attempt saved under these keys, so a failure row keeps them exactly.
_SAVED_ANSWER_KEYS = frozenset({"response", "_ng_failure_response", "_ng_failure_partial_response"})
# A base64 data URL longer than this is replaced by a reference in a failure row.
_MAX_INLINE_MEDIA_CHARS = 1024


def is_no_generation_placeholder(response: Mapping[str, Any]) -> bool:
    """Whether ``response`` carries the ``NG_NO_GENERATION_METADATA`` marker."""
    metadata = response.get("metadata")
    return isinstance(metadata, Mapping) and all(
        metadata.get(key) == value for key, value in NG_NO_GENERATION_METADATA.items()
    )


def _strip_capture_payloads(result: dict[str, Any]) -> None:
    result.pop(NG_VERIFIER_INVOCATIONS_KEY, None)
    capture = result.get("ng_model_call_capture")
    calls = capture.get("calls") if isinstance(capture, dict) else None
    if isinstance(capture, dict):
        capture.pop("verifier_invocations", None)
    for call in calls if isinstance(calls, list) else []:
        if isinstance(call, dict):
            for key in _MODEL_CALL_PAYLOAD_KEYS:
                call.pop(key, None)


def _media_reference(data_url: str) -> str | None:
    """The reference that replaces a base64 data URL (its media type, decoded size and the SHA-256 of its payload),
    or None for a data URL that is not base64."""
    header, _, payload = data_url.partition(",")
    if not header.endswith(";base64"):
        return None
    media_type = header.removeprefix("data:").split(";", 1)[0] or "text/plain"
    size = len(payload) * 3 // 4 - (len(payload) - len(payload.rstrip("=")))
    return f"<omitted {media_type}: {size} bytes, sha256 {hashlib.sha256(payload.encode()).hexdigest()}>"


def _without_inline_media(row: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a failure row in which every long base64 data URL is replaced by a reference to it.

    Every attempt of a rollout saves its own failure row, and a trajectory repeats an image in each model request after
    the one that added it, so inline media can grow one row to hundreds of megabytes. The task's own media stay in the
    run's materialized inputs; media a tool returned during the attempt keep only their reference. Only a string that
    is itself a data URL is replaced, not one inside a longer string such as a tool reply saved as JSON text. Values
    under a saved-answer key are kept exactly, at any depth.
    """
    references: dict[str, str] = {}

    def omit(value: Any) -> Any:
        if isinstance(value, str):
            if len(value) <= _MAX_INLINE_MEDIA_CHARS or not value.startswith("data:"):
                return value
            if value not in references:
                references[value] = _media_reference(value) or value
            return references[value]
        if isinstance(value, dict):
            return {key: item if key in _SAVED_ANSWER_KEYS else omit(item) for key, item in value.items()}
        if isinstance(value, list):
            return [omit(item) for item in value]
        return value

    return omit(row)


# orjson writes an integer from -(2**63) to 2**64 - 1 and raises TypeError on any other.
_ORJSON_MIN_INTEGER, _ORJSON_MAX_INTEGER = -(2**63), 2**64 - 1


def _replace_wide_integers(value: dict[str, Any] | list[Any]) -> None:
    """Replace, in place, every integer orjson cannot write by the float nearest to it.

    An integer too large for a float becomes ``None``. Only an exact ``int`` is replaced: orjson writes a subclass
    such as an ``IntEnum`` member itself. A tuple on the way becomes a list, which is how orjson writes it.
    """
    for key, item in value.items() if isinstance(value, dict) else enumerate(value):
        if isinstance(item, tuple):
            value[key] = item = list(item)
        if isinstance(item, dict | list):
            _replace_wide_integers(item)
        elif type(item) is int and not _ORJSON_MIN_INTEGER <= item <= _ORJSON_MAX_INTEGER:
            try:
                value[key] = float(item)
            except OverflowError:
                value[key] = None


def dumps_row(row: dict[str, Any]) -> bytes:
    """Return ``row`` as JSON, as ``orjson.dumps`` does.

    A model can write an integer of any size into a tool call, and orjson refuses to write one outside 64 bits. Such
    an integer is replaced in ``row`` itself (``_replace_wide_integers``), so the caller's row is the row that was
    written and a later write of it succeeds. A row orjson refuses for another reason still raises; when orjson met
    a wide integer first, the integers are already replaced by then.
    """
    try:
        return orjson.dumps(row)
    except TypeError as error:
        if "64-bit" not in str(error):
            raise
    LOGGER.warning(
        "Rollout row (task %s, rollout %s) holds an integer outside 64 bits; replacing it by a float, or by null.",
        row.get(TASK_INDEX_KEY_NAME),
        row.get(ROLLOUT_INDEX_KEY_NAME),
    )
    _replace_wide_integers(row)
    return orjson.dumps(row)


def _rollout_for_export(result: dict[str, Any]) -> dict[str, Any]:
    """Keep canonical operation evidence in the exporter view, without conversation or capture payloads."""
    sanitized = dict(result)
    trajectory = result.get(NG_TRAJECTORY_KEY)
    if trajectory is not None:
        # Reuse the canonical schema and retain identities, statuses, timing, joins, causes and gaps.
        # Omitted payloads remain unavailable to consumers; this is not a complete response/answer export.
        sanitized[NG_TRAJECTORY_KEY] = TrajectoryRecord.model_validate(trajectory).model_dump(
            exclude_unset=True,
            exclude={
                "invocations": {"__all__": {"conversation"}},
                "turns": {"__all__": {"question", "answer", "reasoning_content"}},
                "model_calls": {"__all__": set(_MODEL_CALL_PAYLOAD_KEYS)},
                "tool_calls": {"__all__": {"output"}},
            },
        )
    sanitized.pop("ng_model_call_capture", None)
    capture = result.get("ng_model_call_capture")
    if isinstance(capture, dict):
        sanitized_capture = dict(capture)
        calls = capture.get("calls")
        if isinstance(calls, list):
            sanitized_capture["calls"] = [
                {key: value for key, value in call.items() if key not in _MODEL_CALL_PAYLOAD_KEYS}
                for call in calls
                if isinstance(call, dict)
            ]
        else:
            sanitized_capture.pop("calls", None)
        sanitized["ng_model_call_capture"] = sanitized_capture
    # A row written with ``row_media: reference`` lists its referenced images; keep the entries this view still has.
    prune_row_media(sanitized)
    return sanitized
