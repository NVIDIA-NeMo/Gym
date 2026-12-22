# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lossless prompt prefixes shared by capture lines and self-contained rollout trajectories."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, TypeGuard

import orjson


# Writers remember only block fingerprints. At most one partial block is repeated after a shared prefix.
_BLOCK = 64
_IDS = "prompt_token_ids"
DELTA = "prompt_token_delta"


def _paths(payload: object) -> Iterable[tuple]:
    """Only inspect the response items and Chat messages that carry Gym token metadata."""
    if isinstance(payload, dict):
        if _IDS in payload:
            yield (_IDS,)
        if isinstance(payload.get("choices"), list):
            for i, choice in enumerate(payload["choices"]):
                if isinstance(choice, dict) and isinstance(message := choice.get("message"), dict) and _IDS in message:
                    yield ("choices", i, "message", _IDS)
        if isinstance(payload.get("output"), list):
            for path in _paths(payload["output"]):
                yield ("output", *path)
    elif isinstance(payload, list):
        for i, item in enumerate(payload):
            if isinstance(item, dict) and _IDS in item:
                yield (i, _IDS)


def _locate(payload: Any) -> tuple[tuple, object]:
    paths = list(_paths(payload))
    if len(paths) != 1:
        return (), None
    for step in paths[0]:
        payload = payload[step]
    return paths[0], payload


def _replace(payload: Any, path: tuple, ids: list[int] | None) -> object:
    """Copy only the path to the single token-bearing item, keeping live responses untouched."""
    if not path:
        return ids
    result = payload.copy()
    result[path[0]] = _replace(payload[path[0]], path[1:], ids)
    return result


def _valid(ids: object) -> TypeGuard[list[int]]:
    return isinstance(ids, list) and all(type(token) is int for token in ids)


def _digest(ids: list[int]) -> bytes:
    return hashlib.blake2b(orjson.dumps(ids), digest_size=16).digest()


@dataclass(slots=True)
class Prompt:
    """One unambiguous prompt and its block fingerprints, prepared before taking the capture file lock."""

    path: tuple
    ids: list[int]
    blocks: tuple[bytes, ...]
    digest: str
    size: int

    @classmethod
    def from_payload(cls, payload: object) -> Prompt | None:
        path, ids = _locate(payload)
        if not isinstance(ids, list) or len(ids) < _BLOCK or not _valid(ids):
            return None
        blocks = tuple(_digest(ids[i : i + _BLOCK]) for i in range(0, len(ids), _BLOCK))
        raw = orjson.dumps(ids)
        return cls(path, ids, blocks, hashlib.blake2b(raw, digest_size=16).hexdigest(), len(raw))

    def encode(self, payload: object, bases: Iterable[tuple[str, tuple[bytes, ...]]]) -> tuple[object, dict | None]:
        """Choose the longest shared prefix, retaining the full array when a reference would cost more."""
        shared = 0
        base_id = None
        ids = self.ids
        for call_id, blocks in bases:
            count = 0
            for left, right in zip(self.blocks, blocks):
                if left != right:
                    break
                count += 1
            if count > shared:
                base_id, shared = call_id, count
                if count == len(self.blocks):
                    break
        if not shared:
            return payload, None
        length = min(len(ids), shared * _BLOCK)
        delta = {
            "base_model_call_id": base_id,
            "shared_prefix": length,
            "suffix": ids[length:],
            "digest": self.digest,
        }
        if len(orjson.dumps({DELTA: delta})) + 4 >= self.size:
            return payload, None
        return _replace(payload, self.path, None), delta


@dataclass(slots=True)
class _StoredPrompt:
    """Keep only the suffix per call, even when streaming through a long capture."""

    parent: _StoredPrompt | None
    shared: int
    suffix: list[int]

    def prefix(self, length: int) -> list[int] | None:
        if not 0 < length <= self.shared + len(self.suffix):
            return None
        parts = []
        node = self
        while length:
            if length > node.shared:
                parts.append(node.suffix[: length - node.shared])
                length = node.shared
            if node.parent is None:
                break
            node = node.parent
        return [token for part in reversed(parts) for token in part]


class PromptReader:
    """Rebuild prompts in file order. No row or capture depends on another file."""

    def __init__(self) -> None:
        self._bases: dict[str, list[_StoredPrompt]] = {}

    def decode(self, payload: object, *, call_id: object, spec: dict) -> object:
        """Reject missing or corrupt evidence instead of returning a truncated training prompt."""
        path, ids = _locate(payload)
        stored = None
        if DELTA in spec:
            delta = spec[DELTA]
            if not isinstance(delta, dict) or not path or ids is not None:
                raise ValueError("invalid prompt token delta")
            base_id = delta.get("base_model_call_id")
            bases = self._bases.get(base_id) if isinstance(base_id, str) else None
            shared, suffix = delta.get("shared_prefix"), delta.get("suffix")
            if not bases or type(shared) is not int or not _valid(suffix):
                raise ValueError("missing prompt base or invalid prompt token delta")
            # Independent writers can reuse a call ID and later extend either prompt.
            # The digest identifies the full result even when the most recent base differs.
            for base in reversed(bases):
                prefix = base.prefix(shared)
                if prefix is None:
                    continue
                ids = prefix + suffix
                if _digest(ids).hex() == delta.get("digest"):
                    break
            else:
                raise ValueError("prompt token digest mismatch or invalid shared_prefix")
            payload = _replace(payload, path, ids)
            stored = _StoredPrompt(base, shared, suffix)
        elif _valid(ids):
            stored = _StoredPrompt(None, 0, ids.copy())
        if isinstance(call_id, str) and call_id:
            if stored is None:
                self._bases.pop(call_id, None)
            else:
                self._bases.setdefault(call_id, []).append(stored)
        return payload


def compact_rollout_prompts(row: dict) -> dict:
    """Encode only the copy going to disk. Bases are earlier calls of this same trajectory."""
    trajectory = row.get("ng_trajectory")
    if not isinstance(trajectory, dict) or not isinstance(trajectory.get("model_calls"), list):
        return row
    recent: deque[tuple[str, tuple[bytes, ...]]] = deque(maxlen=6)
    by_id = {}
    saved = dict(trajectory)
    for group, field in (("model_calls", "response"), ("turns", "answer")):
        entries = trajectory.get(group)
        if not isinstance(entries, list):
            continue
        result = []
        for entry in entries:
            if isinstance(entry, dict) and (prompt := Prompt.from_payload(entry.get(field))):
                if group == "model_calls":
                    payload, delta = prompt.encode(entry[field], reversed(recent))
                    call_id = entry.get("model_call_id")
                    if isinstance(call_id, str) and call_id:
                        recent.append((call_id, prompt.blocks))
                        by_id[call_id] = prompt.blocks
                else:
                    # A turn can use the call it names even when the response is the first in the row.
                    refs = entry.get("model_calls")
                    ref = refs[0] if isinstance(refs, list) and len(refs) == 1 else None
                    call_id = ref.get("model_call_id") if isinstance(ref, dict) else None
                    bases = [(call_id, by_id[call_id])] if isinstance(call_id, str) and call_id in by_id else []
                    payload, delta = prompt.encode(entry[field], bases)
                if delta:
                    entry = {**entry, field: payload, DELTA: delta}
            result.append(entry)
        saved[group] = result
    return {**row, "ng_trajectory": saved}


def restore_prompt_tokens(trajectory: dict) -> dict:
    """Resolve row-local prompt deltas without capture files. Full trajectories pass through unchanged."""
    groups = (("model_calls", "response"), ("turns", "answer"))
    if not any(
        isinstance(entry, dict) and DELTA in entry
        for group, _ in groups
        if isinstance(trajectory.get(group), list)
        for entry in trajectory[group]
    ):
        return trajectory
    reader = PromptReader()
    restored = dict(trajectory)
    for group, field in groups:
        if not isinstance(trajectory.get(group), list):
            continue
        entries = []
        for entry in trajectory[group]:
            if isinstance(entry, dict):
                call_id = entry.get("model_call_id") if group == "model_calls" else None
                payload = reader.decode(entry.get(field), call_id=call_id, spec=entry)
                if DELTA in entry:
                    entry = {**entry, field: payload}
                    del entry[DELTA]
            entries.append(entry)
        restored[group] = entries
    return restored
