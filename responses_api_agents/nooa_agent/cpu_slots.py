# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dedicated CPUs per sandboxed episode.

The CPUs this process may use, minus the reserved ones, are cut into contiguous slots of ``cpus_per_episode``, and each episode runs under
``taskset --cpu-list`` on one slot. Here episodes start and end at any time and several
nooa_agent processes may share a node, so a slot is owned through an ``flock`` on a lock file
in a node-local dir: the kernel drops the lock when the owner closes it or dies, so a crash
never leaks a slot. When every slot is taken, an episode shares one (up to
``max_episodes_per_slot``, filling one extra seat per slot before a third); past that it runs
unpinned (the thread caps still apply).
"""

from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


logger = logging.getLogger(__name__)


class CpuPinningConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cpus_per_episode: int = Field(default=3, gt=0)
    # CPU list ("0-19,64") left to the node's servers (vLLM, Gym, trainer); never pinned to.
    reserved_cpus: str = ""
    # More episodes than slots: share a slot, up to this many per slot, before running unpinned.
    max_episodes_per_slot: int = Field(default=1, gt=0)
    # Node-local and shared by every nooa_agent process on the node.
    lock_dir: str = "/dev/shm/nooa-cpu-slots"


def parse_cpu_list(text: str) -> set[int]:
    """'0-3,8' -> {0, 1, 2, 3, 8}."""
    cpus: set[int] = set()
    for part in filter(None, (part.strip() for part in text.split(","))):
        low, _, high = part.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def cpu_slots(available: set[int], reserved: set[int], cpus_per_slot: int) -> list[tuple[int, ...]]:
    """Contiguous slots of the unreserved CPUs; a remainder too small for a slot is unused."""
    free = sorted(available - reserved)
    return [tuple(free[i : i + cpus_per_slot]) for i in range(0, len(free) - cpus_per_slot + 1, cpus_per_slot)]


class CpuSlot:
    """One held slot; ``release`` (or the owner's exit) frees it."""

    def __init__(self, fd: int, cpus: tuple[int, ...]) -> None:
        self._fd: int | None = fd
        self.cpus = cpus

    @property
    def cpu_list(self) -> str:
        return ",".join(map(str, self.cpus))

    def release(self) -> None:
        if self._fd is not None:
            os.close(self._fd)  # drops the flock
            self._fd = None


def acquire_cpu_slot(config: CpuPinningConfig) -> CpuSlot | None:
    """The first free seat of a slot, or None (no slot fits, or every seat is held)."""
    slots = cpu_slots(os.sched_getaffinity(0), parse_cpu_list(config.reserved_cpus), config.cpus_per_episode)
    lock_dir = Path(config.lock_dir)
    lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    for seat in range(config.max_episodes_per_slot):
        for cpus in slots:
            # Named by the CPUs, not a slot index: processes with other settings never mix them up.
            path = lock_dir / f"cpus-{cpus[0]}-{cpus[-1]}.seat{seat}.lock"
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            return CpuSlot(fd, cpus)
    logger.warning("no free CPU slot (%d slots of %d CPUs); running unpinned", len(slots), config.cpus_per_episode)
    return None
