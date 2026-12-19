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
"""Timeout drain and escaped-child cleanup for miniswe_sandboxed_agent's TimedLocalEnvironment."""

import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from responses_api_agents.miniswe_sandboxed_agent import timed_environment


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        text = stat.read_text(errors="replace")
        close_paren = text.rfind(") ")
        if close_paren != -1 and text[close_paren + 2 :].split()[0] in ("Z", "X"):
            return False
    return True


def _kill_if_alive(pid: int | None) -> None:
    if pid is None:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _detached_sleeper_command(pid_file: Path) -> str:
    script = (
        "import os, pathlib, time\n"
        "print('before-detach', flush=True)\n"
        "if os.fork() > 0:\n"
        "    os._exit(0)\n"
        "os.setsid()\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "print('from-detached', flush=True)\n"
        "time.sleep(300)\n"
    )
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"


def test_timed_local_environment_bounds_timeout_and_cleans_detached_child(tmp_path: Path) -> None:
    env = timed_environment.TimedLocalEnvironment(cwd=str(tmp_path), timeout=1)
    pid_file = tmp_path / "detached.pid"
    detached_pid: int | None = None

    started = time.monotonic()
    try:
        result = env.execute({"command": _detached_sleeper_command(pid_file)})
        elapsed = time.monotonic() - started
        detached_pid = int(pid_file.read_text().strip())
        child_still_alive = _alive(detached_pid)
    finally:
        if detached_pid is None and pid_file.exists() and pid_file.read_text().strip().isdigit():
            detached_pid = int(pid_file.read_text().strip())
        _kill_if_alive(detached_pid)

    assert elapsed < 4.0
    assert not child_still_alive
    assert result["returncode"] == -1
    assert result["extra"]["exception_type"] == "TimeoutExpired"
    assert isinstance(result["extra"]["duration_ms"], float)
    assert "before-detach" in result["output"]
    assert "from-detached" in result["output"]


def test_timed_environment_drain_timeout_bounds_return_when_writer_survives(tmp_path: Path, monkeypatch) -> None:
    pid_file = tmp_path / "survivor.pid"
    monkeypatch.setattr(timed_environment, "_kill_command_tree", lambda *args, **kwargs: None)
    survivor_pid: int | None = None

    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired) as exc_info:
            timed_environment.run_local_command(
                _detached_sleeper_command(pid_file),
                str(tmp_path),
                dict(os.environ),
                timeout=0.4,
                drain_timeout=0.4,
            )
        elapsed = time.monotonic() - started
        survivor_pid = int(pid_file.read_text().strip())
    finally:
        if survivor_pid is None and pid_file.exists() and pid_file.read_text().strip().isdigit():
            survivor_pid = int(pid_file.read_text().strip())
        _kill_if_alive(survivor_pid)

    assert elapsed < 3.0
    assert "before-detach" in exc_info.value.output
    assert "from-detached" in exc_info.value.output
