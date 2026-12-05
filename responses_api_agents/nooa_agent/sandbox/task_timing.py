#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Durable active-time accounting for CPU tasks that queue remote GPU work."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Callable

from queue_protocol import atomic_json


class TaskTiming:
    """Count task-active time while excluding intervals pending for a GPU slot.

    Calls are expected from one asyncio event loop.  State is atomically
    checkpointed so a continuation loses at most the interval since the last
    periodic checkpoint if the process is killed without a graceful signal.
    """

    def __init__(
        self,
        path: Path,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        wall_time: Callable[[], float] = time.time,
    ) -> None:
        self.path = path.resolve()
        self._monotonic = monotonic
        self._wall_time = wall_time
        self._last_tick = monotonic()
        self._open_waits: dict[str, tuple[float, float]] = {}
        self._state = self._load()
        self._state["session_id"] = uuid.uuid4().hex
        self._state["session_started_at"] = wall_time()
        self._state["state"] = "running"
        self.persist()

    def _load(self) -> dict[str, object]:
        defaults: dict[str, object] = {
            "schema_version": 1,
            "active_seconds": 0.0,
            "gpu_queue_blocked_seconds": 0.0,
            "gpu_queue_request_seconds": 0.0,
            "gpu_queue_wait_count": 0,
            "sessions_started": 0,
        }
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            value = {}
        if not isinstance(value, dict) or value.get("schema_version", 1) != 1:
            value = {}
        for key, default in defaults.items():
            raw = value.get(key, default)
            if isinstance(default, float):
                value[key] = max(0.0, float(raw)) if isinstance(raw, (int, float)) else default
            elif isinstance(default, int):
                value[key] = max(0, int(raw)) if isinstance(raw, (int, float)) else default
            else:
                value[key] = raw
        value["sessions_started"] = int(value["sessions_started"]) + 1
        value.pop("open_gpu_waits", None)
        return value

    def _advance(self) -> None:
        now = self._monotonic()
        elapsed = max(0.0, now - self._last_tick)
        self._last_tick = now
        key = "gpu_queue_blocked_seconds" if self._open_waits else "active_seconds"
        self._state[key] = float(self._state[key]) + elapsed

    def begin_gpu_wait(self, request_id: str, *, created_at: float) -> None:
        self._advance()
        self._open_waits[request_id] = (self._monotonic(), created_at)
        self.persist(advance=False)

    def finish_gpu_wait(self, request_id: str, *, claimed_at: float | None = None) -> None:
        self._advance()
        started = self._open_waits.pop(request_id, None)
        if started is not None:
            _started_mono, created_at = started
            finished_at = self._wall_time() if claimed_at is None else claimed_at
            request_wait = max(0.0, finished_at - created_at)
            self._state["gpu_queue_request_seconds"] = float(self._state["gpu_queue_request_seconds"]) + request_wait
            self._state["gpu_queue_wait_count"] = int(self._state["gpu_queue_wait_count"]) + 1
        self.persist(advance=False)

    def snapshot(self, *, persist: bool = False) -> dict[str, object]:
        self._advance()
        if persist:
            self.persist(advance=False)
        return {
            **self._state,
            "open_gpu_waits": {
                request_id: {"created_at": created_at} for request_id, (_mono, created_at) in self._open_waits.items()
            },
        }

    def remaining_active_seconds(self, limit: float) -> float:
        return max(0.0, float(limit) - float(self.snapshot()["active_seconds"]))

    def mark(self, state: str, **extra: object) -> None:
        self._advance()
        self._state["state"] = state
        self._state.update(extra)
        self.persist(advance=False)

    def persist(self, *, advance: bool = True) -> None:
        if advance:
            self._advance()
        self._state["updated_at"] = self._wall_time()
        self._state["open_gpu_waits"] = {
            request_id: {"created_at": created_at} for request_id, (_mono, created_at) in self._open_waits.items()
        }
        atomic_json(self.path, self._state)


_TASK_TIMING: TaskTiming | None = None


def get_task_timing() -> TaskTiming | None:
    global _TASK_TIMING
    path = os.environ.get("NOOA_TASK_TIMING_PATH")
    if not path:
        return None
    resolved = Path(path).resolve()
    if _TASK_TIMING is None or _TASK_TIMING.path != resolved:
        _TASK_TIMING = TaskTiming(resolved)
    return _TASK_TIMING
