# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A one-shot Inspect worker command ends the processes the worker started."""

import sys
import time
from pathlib import Path

import pytest

from nemo_gym.data.tasks.inspect import worker_env
from nemo_gym.data.tasks.inspect.worker_env import WorkerEnvError, run_worker_command


# Stands in for the worker module. It starts a child that writes ``late.txt`` once ``go`` exists, as a process an
# eval left behind would keep working, then answers at once (``exit``) or never (``hang``).
WORKER = """
import json
import subprocess
import sys
import time
from pathlib import Path

folder = Path(__file__).parent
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
if sys.argv[1] == "hang":
    time.sleep(60)
print(json.dumps({"type": "done"}))
"""


@pytest.fixture
def worker_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "source"
    folder.mkdir()
    (folder / f"{worker_env.WORKER_MODULE}.py").write_text(WORKER)
    monkeypatch.setattr(worker_env, "worker_source_dir", lambda: folder)
    return folder


def _left_behind_child_wrote(folder: Path) -> bool:
    """Whether the worker's child, told to go on now that the command is over, was still there to do so."""
    assert (folder / "started").exists()
    (folder / "go").write_text("")
    time.sleep(1)
    return (folder / "late.txt").exists()


def test_a_worker_that_passes_its_time_limit_takes_the_processes_it_started_with_it(
    worker_folder: Path, tmp_path: Path
):
    started = time.monotonic()
    with pytest.raises(WorkerEnvError, match="did not finish `hang` in 3 s"):
        run_worker_command(sys.executable, "hang", {}, home=tmp_path / "home", timeout_s=3)

    waited = time.monotonic() - started
    assert not _left_behind_child_wrote(worker_folder)
    # The worker ends when asked, so the wait for it is shorter than the time a worker that does not is given.
    assert waited < 3 + worker_env.WORKER_GROUP_GRACE_S
    # The worker's log is kept for the error report.
    assert (tmp_path / "home" / "worker.log").exists()


def test_a_worker_that_finishes_leaves_none_of_the_processes_it_started(worker_folder: Path, tmp_path: Path):
    messages = run_worker_command(sys.executable, "exit", {}, home=tmp_path / "home", timeout_s=30)

    assert messages == [{"type": "done"}]
    assert not _left_behind_child_wrote(worker_folder)
