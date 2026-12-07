#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Durable shared-filesystem request protocol for split GPU execution."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
MAX_COMMAND_CHARS = 1_000_000
MAX_STDIN_CHARS = 4_000_000
MAX_CAPTURE_CHARS = 1_000_000


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def initialise_queue(root: Path) -> None:
    for name in ("pending", "claimed", "done", "heartbeats"):
        (root / name).mkdir(parents=True, exist_ok=True)


def require_within(path: Path, root: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} escapes allowed root {root}: {resolved}") from exc
    return resolved


def truncate_capture(value: str) -> tuple[str, bool]:
    if len(value) <= MAX_CAPTURE_CHARS:
        return value, False
    return value[:MAX_CAPTURE_CHARS] + "\n... (remote output truncated)", True


@dataclass(frozen=True)
class RequestPaths:
    pending: Path
    claimed: Path
    done: Path


def request_paths(root: Path, request_id: str) -> RequestPaths:
    if not request_id or any(ch not in "0123456789abcdef" for ch in request_id):
        raise ValueError(f"Invalid request id: {request_id!r}")
    return RequestPaths(
        pending=root / "pending" / f"{request_id}.json",
        claimed=root / "claimed" / f"{request_id}.json",
        done=root / "done" / f"{request_id}.json",
    )


def new_request(
    *,
    command: str,
    stdin: str | None,
    cwd: Path,
    task_root: Path,
    environment: dict[str, str],
    timeout: float,
    queue_wait: float = 0.0,
) -> dict[str, Any]:
    """``queue_wait`` (Gym change): extra seconds the job may wait in the queue. The worker
    pool runs ``min(timeout_secs, deadline - start)``, so a job that starts within
    ``queue_wait`` gets its whole ``timeout`` of run time, counted from its start."""
    if not command or len(command) > MAX_COMMAND_CHARS:
        raise ValueError("GPU command must be nonempty and at most 1,000,000 characters")
    if stdin is not None and len(stdin) > MAX_STDIN_CHARS:
        raise ValueError("GPU command stdin exceeds 4,000,000 characters")
    if timeout <= 0:
        raise ValueError("GPU command timeout must be positive")
    now = time.time()
    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": uuid.uuid4().hex,
        "command": command,
        "stdin": stdin,
        "cwd": str(cwd.resolve()),
        "task_root": str(task_root.resolve()),
        "environment": environment,
        "timeout_secs": float(timeout),
        "created_at": now,
        "deadline": now + float(queue_wait) + float(timeout),
    }


def validate_request(payload: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported request schema: {payload.get('schema_version')!r}")
    request_id = payload.get("request_id")
    request_paths(runs_root, str(request_id))  # validates the identifier only
    command = payload.get("command")
    stdin = payload.get("stdin")
    if not isinstance(command, str) or not command or len(command) > MAX_COMMAND_CHARS:
        raise ValueError("Invalid GPU command")
    if stdin is not None and (not isinstance(stdin, str) or len(stdin) > MAX_STDIN_CHARS):
        raise ValueError("Invalid GPU command stdin")
    timeout = payload.get("timeout_secs")
    created_at = payload.get("created_at")
    deadline = payload.get("deadline")
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("Invalid GPU command timeout")
    if not isinstance(deadline, (int, float)):
        raise ValueError("Invalid GPU command deadline")
    if not isinstance(created_at, (int, float)):
        raise ValueError("Invalid GPU command creation time")
    task_root = require_within(Path(str(payload.get("task_root"))), runs_root, "task_root")
    cwd = require_within(Path(str(payload.get("cwd"))), task_root, "cwd")
    environment = payload.get("environment")
    if not isinstance(environment, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in environment.items()
    ):
        raise ValueError("Invalid GPU command environment")
    return {
        **payload,
        "request_id": str(request_id),
        "task_root": str(task_root),
        "cwd": str(cwd),
        "timeout_secs": float(timeout),
        "created_at": float(created_at),
        "deadline": float(deadline),
    }
