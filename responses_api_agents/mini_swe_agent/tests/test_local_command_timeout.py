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
"""Timeout drain and escaped-child cleanup for mini-SWE's in-sandbox local command runner."""

import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from responses_api_agents.mini_swe_agent import sandbox_runner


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


def _detached_sleeper_command(pid_file: Path, *, sleep_seconds: int = 300, redirect_output: bool = False) -> str:
    """Shell command that forks a child into a new session (``os.setsid()``) and returns immediately."""
    if redirect_output:
        script = (
            "import os, pathlib, time\n"
            "if os.fork() > 0:\n"
            "    os._exit(0)\n"
            "os.setsid()\n"
            "fd = os.open(os.devnull, os.O_RDWR)\n"
            "for target in (0, 1, 2):\n"
            "    os.dup2(fd, target)\n"
            "os.close(fd)\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
            f"time.sleep({sleep_seconds})\n"
        )
    else:
        script = (
            "import os, pathlib, time\n"
            "print('before-detach', flush=True)\n"
            "if os.fork() > 0:\n"
            "    os._exit(0)\n"
            "os.setsid()\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
            "print('from-detached', flush=True)\n"
            f"time.sleep({sleep_seconds})\n"
        )
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"


def _wait_for_pid_file(path: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text().strip()
            if text.isdigit():
                return int(text)
        time.sleep(0.02)
    raise AssertionError(f"PID file {path} was not written within {timeout}s")


def test_detached_child_holding_stdout_times_out_in_bounded_time_and_is_cleaned_up(tmp_path: Path) -> None:
    pid_file = tmp_path / "detached.pid"
    command = _detached_sleeper_command(pid_file)
    detached_pid: int | None = None

    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired) as exc_info:
            sandbox_runner.run_local_command(command, str(tmp_path), dict(os.environ), timeout=1.0)
        elapsed = time.monotonic() - started
        detached_pid = int(pid_file.read_text().strip())
        child_still_alive = _alive(detached_pid)
    finally:
        if detached_pid is None and pid_file.exists() and pid_file.read_text().strip().isdigit():
            detached_pid = int(pid_file.read_text().strip())
        _kill_if_alive(detached_pid)

    assert elapsed < 4.0
    assert not child_still_alive
    assert "before-detach" in exc_info.value.output
    assert "from-detached" in exc_info.value.output


@pytest.mark.skipif(shutil.which("setsid") is None, reason="setsid CLI is not installed")
def test_setsid_command_holding_stdout_times_out_and_is_cleaned_up(tmp_path: Path) -> None:
    pid_file = tmp_path / "setsid.pid"
    command = f"setsid sh -c 'echo $$ > {pid_file}; echo setsid-started; exec sleep 300' &"
    detached_pid: int | None = None

    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired) as exc_info:
            sandbox_runner.run_local_command(command, str(tmp_path), dict(os.environ), timeout=1.0)
        elapsed = time.monotonic() - started
        detached_pid = int(pid_file.read_text().strip())
        child_still_alive = _alive(detached_pid)
    finally:
        if detached_pid is None and pid_file.exists() and pid_file.read_text().strip().isdigit():
            detached_pid = int(pid_file.read_text().strip())
        _kill_if_alive(detached_pid)

    assert elapsed < 4.0
    assert not child_still_alive
    assert "setsid-started" in exc_info.value.output


def test_execute_local_command_formats_timeout_and_preserves_submission_and_extra_env(tmp_path: Path) -> None:
    class FakeSubmitted(Exception):
        pass

    class FakeEnv:
        def __init__(self, cwd: Path) -> None:
            self.config = SimpleNamespace(cwd=str(cwd), env={"BASE_VAR": "from-config"}, timeout=1.0)
            self.checked: list[dict] = []

        def _check_finished(self, output: dict) -> None:
            self.checked.append(output)
            lines = output.get("output", "").lstrip().splitlines()
            if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
                raise FakeSubmitted(output)

    env = FakeEnv(tmp_path)

    # Normal execution sees config.env + extra_env without mutating config.env.
    normal = sandbox_runner.execute_local_command(
        env,
        {"command": f"echo $BASE_VAR:${sandbox_runner.TOOL_CALL_ID_VARIABLE}"},
        extra_env={sandbox_runner.TOOL_CALL_ID_VARIABLE: "call_42"},
    )
    assert normal == {"output": "from-config:call_42\n", "returncode": 0, "exception_info": ""}
    assert env.config.env == {"BASE_VAR": "from-config"}

    # Timeout with detached child produces mini-SWE's exact TimeoutExpired observation shape.
    pid_file = tmp_path / "exec_detached.pid"
    detached_pid: int | None = None
    try:
        timed_out = sandbox_runner.execute_local_command(
            env,
            {"command": _detached_sleeper_command(pid_file)},
            timeout=1.0,
        )
        detached_pid = int(pid_file.read_text().strip())
        child_still_alive = _alive(detached_pid)
    finally:
        _kill_if_alive(detached_pid)

    assert timed_out["returncode"] == -1
    assert timed_out["extra"]["exception_type"] == "TimeoutExpired"
    assert "timed out after 1.0 seconds" in timed_out["exception_info"]
    assert "before-detach" in timed_out["output"]
    assert not child_still_alive

    # Submission still propagates out of _check_finished untouched.
    with pytest.raises(FakeSubmitted):
        sandbox_runner.execute_local_command(env, {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})


def test_timeout_cleanup_preserves_detached_service_from_earlier_command(tmp_path: Path) -> None:
    service_pid_file = tmp_path / "service.pid"
    stuck_pid_file = tmp_path / "stuck.pid"
    service_pid: int | None = None
    stuck_pid: int | None = None

    try:
        # Step 1: intentional background service with redirected output returns cleanly.
        result = sandbox_runner.run_local_command(
            _detached_sleeper_command(service_pid_file, redirect_output=True),
            str(tmp_path),
            dict(os.environ),
            timeout=5.0,
        )
        assert result.returncode == 0
        service_pid = _wait_for_pid_file(service_pid_file)
        assert _alive(service_pid)

        # Step 2: detached child holding stdout open times out and is killed without touching Step 1's service.
        with pytest.raises(subprocess.TimeoutExpired):
            sandbox_runner.run_local_command(
                _detached_sleeper_command(stuck_pid_file, redirect_output=False),
                str(tmp_path),
                dict(os.environ),
                timeout=1.0,
            )
        stuck_pid = int(stuck_pid_file.read_text().strip())
        assert not _alive(stuck_pid)
        assert _alive(service_pid)
    finally:
        _kill_if_alive(service_pid)
        _kill_if_alive(stuck_pid)


def test_drain_timeout_bounds_return_even_when_pipe_writer_survives_cleanup(tmp_path: Path, monkeypatch) -> None:
    pid_file = tmp_path / "survivor.pid"
    command = _detached_sleeper_command(pid_file)
    # Simulate an unkillable (e.g. D-state or env-cleared non-Linux) pipe holder surviving cleanup.
    monkeypatch.setattr(sandbox_runner, "_kill_command_tree", lambda *args, **kwargs: None)
    survivor_pid: int | None = None

    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired) as exc_info:
            sandbox_runner.run_local_command(
                command,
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


def test_large_output_before_timeout_is_preserved(tmp_path: Path) -> None:
    payload = "START" + "x" * 16384 + "END"
    large_file = tmp_path / "large.txt"
    large_file.write_text(payload)

    with pytest.raises(subprocess.TimeoutExpired) as exc_info:
        sandbox_runner.run_local_command(
            f"cat {large_file}; sleep 30",
            str(tmp_path),
            dict(os.environ),
            timeout=1.0,
        )

    assert payload in exc_info.value.output


def test_terminated_base_exception_cleans_up_command_tree_and_propagates(tmp_path: Path, monkeypatch) -> None:
    pid_file = tmp_path / "term_detached.pid"
    command = _detached_sleeper_command(pid_file)
    detached_pid: int | None = None

    original_popen = subprocess.Popen

    def interrupting_popen(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        original_communicate = process.communicate

        def communicate(input=None, timeout=None):
            _wait_for_pid_file(pid_file)
            raise sandbox_runner.Terminated

        process.communicate = communicate
        process._original_communicate = original_communicate
        return process

    monkeypatch.setattr(sandbox_runner.subprocess, "Popen", interrupting_popen)

    try:
        with pytest.raises(sandbox_runner.Terminated):
            sandbox_runner.run_local_command(command, str(tmp_path), dict(os.environ), timeout=10.0)
        detached_pid = int(pid_file.read_text().strip())
        child_still_alive = _alive(detached_pid)
    finally:
        if detached_pid is None and pid_file.exists() and pid_file.read_text().strip().isdigit():
            detached_pid = int(pid_file.read_text().strip())
        _kill_if_alive(detached_pid)

    assert not child_still_alive


def test_procfs_scan_finds_escaped_children_by_marker_pipe_and_descendants(tmp_path: Path) -> None:
    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()

    def add_proc(
        pid: int,
        comm: str,
        state: str,
        ppid: int,
        pgid: int,
        *,
        environ: bytes = b"",
        fds: dict[str, str] | None = None,
    ) -> None:
        entry = fake_proc / str(pid)
        entry.mkdir()
        (entry / "stat").write_text(f"{pid} ({comm}) {state} {ppid} {pgid} {pgid} 0 -1 0\n")
        (entry / "environ").write_bytes(environ)
        fd_dir = entry / "fd"
        fd_dir.mkdir()
        for fd_name, target in (fds or {}).items():
            os.symlink(target, fd_dir / fd_name)

    marker = f"{sandbox_runner.COMMAND_MARKER_VARIABLE}=cmd-this".encode()
    other_marker = f"{sandbox_runner.COMMAND_MARKER_VARIABLE}=cmd-earlier".encode()
    pipe = "pipe:[424242]"

    # Runner itself and its sibling MCP server in self_pgid=50: never matched.
    add_proc(50, "mini-swe", "S", 1, 50)
    add_proc(51, "mcp-cli", "S", 50, 50)
    # Earlier step's detached service: different command marker, redirected output -> untouched.
    add_proc(80, "http-server", "S", 1, 80, environ=other_marker + b"\0PATH=/bin\0", fds={"1": "/dev/null"})
    # Timed-out command shell (already a zombie) -> skipped.
    add_proc(100, "sh", "Z", 50, 100, environ=marker + b"\0")
    # Escaped QEMU child in its own session with spaces/parens in comm, matched by env marker.
    add_proc(200, "qemu (x86_64)", "S", 1, 200, environ=b"HOME=/root\0" + marker + b"\0")
    # Escaped child that cleared its environment (`env -i setsid`), matched ONLY by pipe inode.
    add_proc(300, "sleep", "S", 1, 300, environ=b"", fds={"1": pipe})
    # Grandchild of the env-cleared child that closed stdout and moved to its own pgid -> matched via ppid.
    add_proc(301, "helper", "S", 300, 301, environ=b"", fds={"1": "/dev/null"})
    # Process-group peer of 200 (no marker, reparented to 1) -> matched via pgid 200.
    add_proc(201, "worker", "S", 1, 200, environ=b"")
    # Zombie carrying marker -> skipped.
    add_proc(400, "defunct", "Z", 1, 400, environ=marker + b"\0")

    pids, pgids = sandbox_runner._find_escaped_processes_procfs(
        root_pid=100,
        marker=marker,
        pipe_target=pipe,
        self_pid=50,
        self_pgid=50,
        proc_root=fake_proc,
    )

    assert pids == {200, 201, 300, 301}
    assert pgids == {200, 300, 301}
