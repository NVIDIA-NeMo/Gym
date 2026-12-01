# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from responses_api_agents.nooa_agent import cpu_slots
from responses_api_agents.nooa_agent.cpu_slots import CpuPinningConfig, acquire_cpu_slot
from responses_api_agents.nooa_agent.cpu_slots import cpu_slots as slots_of


def test_node_b_layout_gives_36_slots_of_3() -> None:
    reserved = cpu_slots.parse_cpu_list("0-19")
    assert reserved == set(range(20))
    slots = slots_of(set(range(128)), reserved, 3)
    assert len(slots) == 36 and slots[0] == (20, 21, 22) and slots[-1] == (125, 126, 127)
    assert cpu_slots.parse_cpu_list(" 1-2, 5 ,") == {1, 2, 5}
    assert len(slots_of(set(range(10)), set(), 3)) == 3  # CPU 9 is left over


@pytest.fixture
def node(monkeypatch, tmp_path):
    monkeypatch.setattr(cpu_slots.os, "sched_getaffinity", lambda pid: set(range(16)))
    return lambda **kw: CpuPinningConfig(lock_dir=str(tmp_path / "locks"), reserved_cpus="0-3", **kw)


def test_episodes_get_disjoint_slots_then_share_then_run_unpinned(node) -> None:
    config = node(cpus_per_episode=3, max_episodes_per_slot=2)
    held = [acquire_cpu_slot(config) for _ in range(4)]
    assert [slot.cpus for slot in held] == [(4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14, 15)]
    shared = [acquire_cpu_slot(config) for _ in range(4)]  # second seat of each slot
    assert [slot.cpus for slot in shared] == [slot.cpus for slot in held]
    assert acquire_cpu_slot(config) is None  # every seat taken: unpinned
    held[1].release()
    held[1].release()  # idempotent
    assert acquire_cpu_slot(config).cpus == (7, 8, 9)


def test_a_slot_held_by_a_dead_process_is_free_again(node, tmp_path) -> None:
    """Another process (another nooa_agent, or one that crashes) holds a slot through the lock file."""
    config = node(cpus_per_episode=6)  # 12 free CPUs: slots (4-9) and (10-15)
    Path(config.lock_dir).mkdir(parents=True)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(f"""
                import fcntl, os, sys, time
                fd = os.open({str(Path(config.lock_dir) / "cpus-4-9.seat0.lock")!r}, os.O_RDWR | os.O_CREAT)
                fcntl.flock(fd, fcntl.LOCK_EX)
                print("held", flush=True)
                time.sleep(60)
            """),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        slot = acquire_cpu_slot(config)
        assert slot.cpus == (10, 11, 12, 13, 14, 15)
        slot.release()
        os.kill(holder.pid, signal.SIGKILL)
        holder.wait()
        assert acquire_cpu_slot(config).cpus == (4, 5, 6, 7, 8, 9)
    finally:
        holder.kill()
        holder.wait()
