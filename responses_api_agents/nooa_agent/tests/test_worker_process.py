# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""WorkerProcess: workers start with subprocess.Popen (vfork) and are awaited through a pidfd."""

import asyncio
import os
import signal
import subprocess
import sys
import time

import pytest
import uvloop

from responses_api_agents.nooa_agent.local_sandbox_runner import WorkerProcess


async def _round_trip() -> tuple[str, int]:
    out_r, out_w = os.pipe()
    process = WorkerProcess(
        subprocess.Popen(
            [sys.executable, "-c", "import sys; print(sys.stdin.readline().strip()); sys.exit(3)"],
            stdin=subprocess.PIPE,
            stdout=out_w,
            start_new_session=True,
        )
    )
    os.close(out_w)
    process.stdin.write(b"token\n")
    process.stdin.flush()
    process.stdin.close()
    # Two waiters at once (the runner's exit watcher and _stop) both see the exit code.
    codes = await asyncio.wait_for(asyncio.gather(process.wait(), process.wait()), 10)
    assert codes == [3, 3] and process.returncode == 3
    with os.fdopen(out_r) as stream:
        return stream.read().strip(), process.returncode


@pytest.mark.parametrize("loop", ["asyncio", "uvloop"])
def test_round_trip_and_exit_code(loop: str) -> None:
    run = uvloop.run if loop == "uvloop" else asyncio.run
    assert run(_round_trip()) == ("token", 3)


def test_killed_group_reports_the_signal() -> None:
    async def body() -> int:
        process = WorkerProcess(subprocess.Popen(["sleep", "30"], stdin=subprocess.PIPE, start_new_session=True))
        assert process.returncode is None
        os.killpg(process.pid, signal.SIGKILL)
        return await asyncio.wait_for(process.wait(), 10)

    assert uvloop.run(body()) == -signal.SIGKILL


def test_spawn_does_not_block_the_loop_for_long() -> None:
    """Under uvloop, the loop's own spawn forks (~25 ms per GB of the parent); Popen does not."""

    async def body() -> float:
        started = time.perf_counter()
        processes = [WorkerProcess(subprocess.Popen(["true"], stdin=subprocess.PIPE)) for _ in range(20)]
        elapsed = time.perf_counter() - started
        await asyncio.wait_for(asyncio.gather(*(p.wait() for p in processes)), 10)
        return elapsed

    assert uvloop.run(body()) < 2.0
