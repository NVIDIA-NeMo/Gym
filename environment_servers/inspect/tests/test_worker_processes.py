# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stopping a worker on this machine ends the processes the worker started."""

import asyncio
import sys
from pathlib import Path

import pytest

from environment_servers.inspect.workers import HostWorkerLauncher


# Stands in for the worker module. It starts a child that writes ``late.txt`` once ``go`` exists, as a helper an
# eval left behind would keep working, says it is ready, then ends when told to stop (``obeys``) or at once
# (``exits``).
WORKER = """
import json
import os
import subprocess
import sys
import time
from pathlib import Path

folder = Path(os.environ["CHILD_FOLDER"])
child = (
    "import sys, time; from pathlib import Path; folder = Path(sys.argv[1]); (folder / 'started').write_text('');"
    "end = time.monotonic() + 30\\n"
    "while time.monotonic() < end and not (folder / 'go').exists(): time.sleep(0.02)\\n"
    "(folder / 'late.txt').write_text('still running')"
)
subprocess.Popen(
    [sys.executable, "-c", child, str(folder)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
while not (folder / "started").exists():
    time.sleep(0.02)
print(json.dumps({"type": "ready"}), flush=True)
if os.environ["WORKER_ENDS"] == "obeys":
    for line in sys.stdin:
        if json.loads(line).get("cmd") == "stop":
            break
"""


@pytest.mark.parametrize("ends", ["obeys", "exits"])
async def test_a_stopped_worker_takes_the_processes_it_started_with_it(tmp_path: Path, ends: str):
    source = tmp_path / "source"
    source.mkdir()
    (source / "inspect_worker.py").write_text(WORKER)
    launcher = HostWorkerLauncher(Path(sys.executable), tmp_path / "run")
    channel = await launcher.start("w1", {"PYTHONPATH": str(source), "CHILD_FOLDER": str(source), "WORKER_ENDS": ends})
    try:
        assert await asyncio.wait_for(channel.receive(), timeout=30) == {"type": "ready"}
        if ends == "exits":
            assert await asyncio.wait_for(channel.receive(), timeout=30) is None
    finally:
        await channel.stop()

    # The child is told to go on now that the worker is stopped: it is no longer there to do so.
    (source / "go").write_text("")
    await asyncio.sleep(1)
    assert not (source / "late.txt").exists()
    assert not (tmp_path / "run" / "workers" / "w1").exists()
    # A second stop has nothing left to do.
    await channel.stop()
