# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import gc
import os
import shlex
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from subprocess import TimeoutExpired
from unittest.mock import MagicMock

import psutil
import pytest
from omegaconf import OmegaConf

import nemo_gym.server_runtime.supervisor.server_supervisor as server_supervisor
from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME
from nemo_gym.server_runtime.supervisor.server_venv import run_command
from nemo_gym.server_runtime.supervisor_pipe import SupervisorPipe


def _supervisor(processes, grace_s=0.1):
    supervisor = server_supervisor.ServerSupervisor()
    supervisor._processes = processes
    supervisor._head_server = None
    supervisor._server_shutdown_timeout_seconds = grace_s
    return supervisor


def _wait_for(path, process, timeout_s=5):
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        assert process.poll() is None and time.monotonic() < deadline
        time.sleep(0.01)


def _launch(tmp_path, script, *, logged=False):
    script_path = tmp_path / "server.py"
    script_path.write_text(script)
    config = OmegaConf.create(
        {"uv_cache_dir": str(tmp_path), "nemo_gym_log_dir": str(tmp_path / "logs") if logged else None}
    )
    return run_command(
        f"{shlex.quote(sys.executable)} {shlex.quote(str(script_path))}",
        tmp_path,
        server_name="server",
        global_config_dict=config,
        start_new_session=True,
    )


def _running(pid):
    """Whether ``pid`` is still a live process. It can exit between any two checks, so a process that is gone by the
    time it is looked up counts as stopped, the same as a zombie."""
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _kill_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def test_logged_server_has_own_session_and_receives_one_interrupt(tmp_path):
    ready, interrupts = tmp_path / "ready", tmp_path / "interrupts"
    process = _launch(
        tmp_path,
        f"""
import os, signal, time
from pathlib import Path
interrupts = Path({str(interrupts)!r})
def stop(*_):
    interrupts.write_text(interrupts.read_text() + 'SIGINT\\n' if interrupts.exists() else 'SIGINT\\n')
signal.signal(signal.SIGINT, stop)
Path({str(ready)!r}).write_text(str(os.getsid(0)))
while not interrupts.exists():
    time.sleep(0.01)
time.sleep(0.1)
print('cleanup finished', flush=True)
""",
        logged=True,
    )
    try:
        _wait_for(ready, process)
        assert int(ready.read_text()) == process.pid
        assert process.pid != os.getsid(0)
        supervisor = _supervisor({"server": process}, grace_s=2)
        supervisor.shutdown()
        supervisor.shutdown()
        assert process.returncode == 0
        assert interrupts.read_text() == "SIGINT\n"
        assert "cleanup finished" in (tmp_path / "logs/server.log").read_text()
    finally:
        _kill_group(process)


def test_server_launched_with_the_interrupt_blocked_still_receives_it(tmp_path):
    # Ray blocks SIGINT in every thread of its workers, and a process starts with the mask of the thread that launched
    # it: every server that a Ray worker launches starts with the interrupt blocked.
    # This test covers the blocked mask passing through the launch shell and the log tee. Its stand-in calls the helper
    # itself, so the call in `run_webserver` is covered by the unit test in
    # tests/unit_tests/server_runtime/test_base_server.py (test_uvicorn_starts_with_the_shutdown_signals_unblocked).
    started_blocked, ready, stopped = tmp_path / "started_blocked", tmp_path / "ready", tmp_path / "stopped"
    script = f"""
import signal, sys, time
from pathlib import Path
from nemo_gym.server_runtime.base_server import _unblock_shutdown_signals
blocked = signal.pthread_sigmask(signal.SIG_BLOCK, ())  # reads the mask, adds nothing
Path({str(started_blocked)!r}).write_text(str(signal.SIGINT in blocked))
_unblock_shutdown_signals()  # as run_webserver does first
def stop(*_):
    print('server stopping', flush=True)
    Path({str(stopped)!r}).touch()
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
Path({str(ready)!r}).touch()
while True:
    time.sleep(0.01)
"""

    def launch_from_a_thread_that_blocks_the_interrupt():
        signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGINT,))
        return _launch(tmp_path, script, logged=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        process = pool.submit(launch_from_a_thread_that_blocks_the_interrupt).result()
    try:
        _wait_for(ready, process, timeout_s=30)  # the stand-in imports the server runtime first
        assert started_blocked.read_text() == "True"  # the block reached it through its launch shell and log tee
        _supervisor({"server": process}, grace_s=10).shutdown()
        assert stopped.exists()  # yet it ran its own shutdown
        assert process.returncode == 0
        assert "server stopping" in (tmp_path / "logs/server.log").read_text()
    finally:
        _kill_group(process)


def test_shutdown_kills_descendant_after_its_wrapper_exited(tmp_path):
    ready = tmp_path / "child-pid"
    child = f"""
import os, signal, time
from pathlib import Path
signal.signal(signal.SIGINT, signal.SIG_IGN)
Path({str(ready)!r}).write_text(str(os.getpid()))
while True:
    time.sleep(0.01)
"""
    process = _launch(
        tmp_path,
        f"""
import subprocess, sys
subprocess.Popen([sys.executable, '-c', {child!r}], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
""",
    )
    try:
        process.wait(timeout=5)
        # The child creates the file before it writes its pid, so wait for the pid itself, not the file.
        deadline = time.monotonic() + 5
        while not (ready.exists() and ready.read_text().strip()):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        child_pid = int(ready.read_text())
        assert os.getpgid(child_pid) == process.pid
        _supervisor({"server": process}).shutdown()
        deadline = time.monotonic() + 2
        while _running(child_pid):
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        _kill_group(process)


def test_shutdown_tolerates_an_already_exited_group(tmp_path):
    process = _launch(tmp_path, "pass")
    process.wait(timeout=5)
    supervisor = _supervisor({"finished": process})
    supervisor.shutdown()
    assert supervisor._processes == {}


@pytest.mark.parametrize("value", [True, False, -1, "-1", "nan", "inf", float("-inf"), "later", []])
def test_invalid_shutdown_budget_is_rejected(value):
    with pytest.raises(ConfigError, match="finite nonnegative"):
        server_supervisor._server_shutdown_timeout_seconds(
            OmegaConf.create({SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME: value})
        )


@pytest.mark.parametrize(("value", "expected"), [(None, 1), (0, 0), ("0.5", 0.5), (2, 2)])
def test_shutdown_budget_accepts_finite_seconds(value, expected):
    assert (
        server_supervisor._server_shutdown_timeout_seconds(
            OmegaConf.create({SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME: value})
        )
        == expected
    )


def test_shutdown_uses_shared_grace_and_reap_deadlines(monkeypatch):
    now = [0.0]
    calls = []
    processes = [MagicMock(name="first"), MagicMock(name="second")]
    for process in processes:

        def wait(timeout, process=process):
            calls.append(("wait", process, timeout))
            now[0] += timeout
            raise TimeoutExpired("server", timeout)

        process.wait.side_effect = wait
    monkeypatch.setattr(server_supervisor, "monotonic", lambda: now[0])
    monkeypatch.setattr(server_supervisor, "_server_group_exists", lambda process: True)
    monkeypatch.setattr(
        server_supervisor, "_signal_server_group", lambda process, sig: calls.append(("signal", process, sig))
    )
    _supervisor(dict(zip(("first", "second"), processes)), grace_s=0.3).shutdown()
    waits = [call[2] for call in calls if call[0] == "wait"]
    assert waits == pytest.approx([0.3, 0, server_supervisor._FORCE_KILL_REAP_TIMEOUT_SEC, 0])
    kill_indexes = [i for i, call in enumerate(calls) if call[0] == "signal" and call[2] == signal.SIGKILL]
    assert len(kill_indexes) == 2
    assert max(kill_indexes) < next(
        i
        for i, call in enumerate(calls)
        if call[0] == "wait" and call[2] == pytest.approx(server_supervisor._FORCE_KILL_REAP_TIMEOUT_SEC)
    )


@pytest.mark.parametrize("ending", [signal.SIGHUP, signal.SIGKILL])  # a closed terminal, `kill -9`
def test_server_and_its_children_stop_when_the_supervisor_process_is_gone(tmp_path, ending):
    ready, stopped, child_pid = tmp_path / "ready", tmp_path / "stopped", tmp_path / "child_pid"
    (tmp_path / "server.py").write_text(
        f"""
import signal, subprocess, sys, time
from pathlib import Path
from nemo_gym.server_runtime.supervisor_pipe import stop_when_supervisor_is_gone
stop_when_supervisor_is_gone()  # as run_webserver does
def stop(*_):
    print('cleanup writes to stdout', flush=True)
    print('cleanup writes to stderr', file=sys.stderr, flush=True)
    Path({str(stopped)!r}).touch()
    sys.exit(0)
signal.signal(signal.SIGINT, stop)
child = subprocess.Popen([sys.executable, '-c',
    'import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); print(1, flush=True); time.sleep(60)'],
    stdout=subprocess.PIPE)
child.stdout.readline()
Path({str(child_pid)!r}).write_text(str(child.pid))
Path({str(ready)!r}).touch()
while True:
    time.sleep(0.01)
"""
    )
    # Both of the server's output streams are pipes to the supervisor's process, so they break when it ends.
    supervisor = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"""
import shlex, sys, time
from pathlib import Path
from subprocess import PIPE
from omegaconf import OmegaConf
from nemo_gym.server_runtime.supervisor.server_venv import run_command
from nemo_gym.server_runtime.supervisor_pipe import SupervisorPipe
pipe = SupervisorPipe(shutdown_timeout_seconds=1)
server = run_command(shlex.join([sys.executable, {str(tmp_path / "server.py")!r}]), Path({str(tmp_path)!r}),
    global_config_dict=OmegaConf.create({{"uv_cache_dir": {str(tmp_path)!r}}}), extra_env=pipe.server_env,
    stdout_target=PIPE, stderr_target=PIPE, start_new_session=True, pass_fds=(pipe.read_fd,))
print(server.pid, flush=True)
time.sleep(60)
""",
        ],
        stdout=subprocess.PIPE,
    )
    group = int(supervisor.stdout.readline())
    try:
        _wait_for(ready, supervisor, timeout_s=30)
        child = int(child_pid.read_text())
        supervisor.send_signal(ending)
        supervisor.wait(timeout=5)

        deadline = time.monotonic() + 10
        while _running(child) and time.monotonic() < deadline:
            time.sleep(0.01)

        assert stopped.exists()  # the server ran its own shutdown to the end
        assert not _running(child)  # which left behind a child that ignores the interrupt
    finally:
        supervisor.kill()
        with contextlib.suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)


def test_server_keeps_running_when_a_caller_only_drops_its_supervisor(tmp_path):
    # A trainer can start the servers and keep nothing but their addresses.
    pipe = SupervisorPipe(shutdown_timeout_seconds=0)
    read_fd, server_env = pipe.read_fd, pipe.server_env
    ready = tmp_path / "ready"
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"""
import time
from pathlib import Path
from nemo_gym.server_runtime.supervisor_pipe import stop_when_supervisor_is_gone
stop_when_supervisor_is_gone()
Path({str(ready)!r}).touch()
time.sleep(60)
""",
        ],
        env=os.environ | server_env,
        pass_fds=(read_fd,),
        start_new_session=True,
    )
    try:
        _wait_for(ready, process, timeout_s=30)
        del pipe
        gc.collect()
        with pytest.raises(subprocess.TimeoutExpired):
            process.wait(timeout=0.5)
    finally:
        _kill_group(process)
