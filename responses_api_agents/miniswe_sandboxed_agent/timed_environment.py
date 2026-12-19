# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run mini-SWE with a local environment that times each bash command where it executes.

The harness runs this file inside the sandbox in place of ``python -m minisweagent.run.mini``. Running it as a
script puts its directory on the agent process's ``sys.path`` only, so mini-SWE can load the environment class
below by name while the commands it runs keep their environment unchanged.
"""

from __future__ import annotations

import ctypes
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import Submitted


# Per-command marker inherited by descendants so timeout cleanup finds children that left the process group (e.g. setsid).
COMMAND_MARKER_VARIABLE = "NEMO_GYM_MINI_SWE_COMMAND_ID"
ESCAPED_CLEANUP_TIMEOUT_S = 1.0
POST_TIMEOUT_DRAIN_S = 2.0
POST_CLOSE_WAIT_S = 0.5


def _pipe_target(stream: Any) -> str | None:
    if stream is None or not Path("/proc/self/fd").exists():
        return None
    try:
        target = os.readlink(f"/proc/self/fd/{stream.fileno()}")
    except (OSError, ValueError):
        return None
    return target if target.startswith("pipe:[") else None


def _find_escaped_processes_procfs(
    *,
    root_pid: int,
    marker: bytes,
    pipe_target: str | None,
    self_pid: int,
    self_pgid: int,
    proc_root: Path = Path("/proc"),
) -> tuple[set[int], set[int]]:
    parents: dict[int, int] = {}
    groups: dict[int, int] = {}
    matched: set[int] = set()

    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return set(), set()

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid <= 1 or pid == self_pid:
            continue
        try:
            stat = (entry / "stat").read_text(errors="replace")
        except OSError:
            continue
        close_paren = stat.rfind(") ")
        if close_paren == -1:
            continue
        fields = stat[close_paren + 2 :].split()
        if len(fields) < 3 or fields[0] in ("Z", "X"):
            continue
        try:
            ppid = int(fields[1])
            pgid = int(fields[2])
        except ValueError:
            continue
        parents[pid] = ppid
        groups[pid] = pgid
        if pid == root_pid or pgid == root_pid:
            matched.add(pid)
            continue
        try:
            if marker in (entry / "environ").read_bytes().split(b"\0"):
                matched.add(pid)
                continue
        except OSError:
            pass
        if pipe_target is not None:
            try:
                for fd_entry in (entry / "fd").iterdir():
                    try:
                        if os.readlink(fd_entry) == pipe_target:
                            matched.add(pid)
                            break
                    except OSError:
                        continue
            except OSError:
                pass

    matched_pgids = {groups[pid] for pid in matched if groups[pid] > 1 and groups[pid] != self_pgid}
    changed = True
    while changed:
        changed = False
        for pid, ppid in parents.items():
            if pid in matched:
                continue
            pgid = groups[pid]
            if ppid in matched or (pgid > 1 and pgid != self_pgid and pgid in matched_pgids):
                matched.add(pid)
                if pgid > 1 and pgid != self_pgid:
                    matched_pgids.add(pgid)
                changed = True

    return matched, matched_pgids


def _find_escaped_processes_darwin(
    *,
    marker: bytes,
    self_pid: int,
    self_pgid: int,
) -> tuple[set[int], set[int]]:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        libc.proc_listpids.restype = ctypes.c_int
        libc.sysctl.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        libc.sysctl.restype = ctypes.c_int
    except (AttributeError, OSError):
        return set(), set()

    nbytes = libc.proc_listpids(1, 0, None, 0)
    if nbytes <= 0:
        return set(), set()
    count = nbytes // ctypes.sizeof(ctypes.c_int) + 64
    pid_buf = (ctypes.c_int * count)()
    nbytes = libc.proc_listpids(1, 0, pid_buf, ctypes.sizeof(pid_buf))
    if nbytes <= 0:
        return set(), set()

    matched: set[int] = set()
    matched_pgids: set[int] = set()
    for index in range(nbytes // ctypes.sizeof(ctypes.c_int)):
        pid = pid_buf[index]
        if pid <= 1 or pid == self_pid:
            continue
        mib = (ctypes.c_int * 3)(1, 49, pid)
        size = ctypes.c_size_t(0)
        if libc.sysctl(mib, 3, None, ctypes.byref(size), None, 0) != 0 or size.value <= 4:
            continue
        buf = ctypes.create_string_buffer(size.value)
        if libc.sysctl(mib, 3, buf, ctypes.byref(size), None, 0) != 0:
            continue
        raw = buf.raw[: size.value]
        argc = struct.unpack_from("i", raw, 0)[0]
        if argc < 0:
            continue
        pos = raw.find(b"\0", 4)
        if pos == -1:
            continue
        while pos < len(raw) and raw[pos] == 0:
            pos += 1
        for _ in range(argc):
            end = raw.find(b"\0", pos)
            if end == -1:
                pos = len(raw)
                break
            pos = end + 1
        if pos < len(raw) and marker in raw[pos:].split(b"\0"):
            matched.add(pid)
            try:
                pgid = os.getpgid(pid)
            except OSError:
                pgid = 0
            if pgid > 1 and pgid != self_pgid:
                matched_pgids.add(pgid)
    return matched, matched_pgids


def _find_escaped_processes(
    *,
    root_pid: int,
    marker: bytes,
    pipe_target: str | None,
    self_pid: int,
    self_pgid: int,
) -> tuple[set[int], set[int]]:
    if Path("/proc").is_dir():
        return _find_escaped_processes_procfs(
            root_pid=root_pid,
            marker=marker,
            pipe_target=pipe_target,
            self_pid=self_pid,
            self_pgid=self_pgid,
        )
    if sys.platform == "darwin":
        return _find_escaped_processes_darwin(marker=marker, self_pid=self_pid, self_pgid=self_pgid)
    return set(), set()


def _kill_command_tree(
    process: subprocess.Popen[Any],
    *,
    command_id: str,
    pipe_target: str | None,
    cleanup_timeout: float = ESCAPED_CLEANUP_TIMEOUT_S,
) -> None:
    if os.name != "posix":
        try:
            process.kill()
        except OSError:
            pass
        return

    self_pid = os.getpid()
    self_pgid = os.getpgrp()

    def signal_group(pgid: int) -> None:
        if pgid <= 1 or pgid == self_pgid:
            return
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def signal_pid(pid: int) -> None:
        if pid <= 1 or pid == self_pid:
            return
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    signal_group(process.pid)
    signal_pid(process.pid)

    marker = f"{COMMAND_MARKER_VARIABLE}={command_id}".encode()
    deadline = time.monotonic() + cleanup_timeout
    while True:
        pids, pgids = _find_escaped_processes(
            root_pid=process.pid,
            marker=marker,
            pipe_target=pipe_target,
            self_pid=self_pid,
            self_pgid=self_pgid,
        )
        if not pids and not pgids:
            break
        for pgid in pgids:
            signal_group(pgid)
        for pid in pids:
            signal_pid(pid)
        if time.monotonic() >= deadline:
            break
        time.sleep(0.02)


def _close_and_reap(process: subprocess.Popen[Any], *, wait_timeout: float = POST_CLOSE_WAIT_S) -> None:
    if process.stdout is not None:
        try:
            process.stdout.close()
        except OSError:
            pass
    try:
        process.wait(timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        pass


def _decode_output(raw: str | bytes | None) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw or ""


def _drain_after_timeout(
    process: subprocess.Popen[str],
    *,
    initial_output: str | bytes | None,
    drain_timeout: float,
) -> str:
    try:
        stdout, _ = process.communicate(timeout=drain_timeout)
    except subprocess.TimeoutExpired as drain_error:
        _close_and_reap(process)
        raw = drain_error.output if drain_error.output else initial_output
        return _decode_output(raw)
    return _decode_output(stdout)


def run_local_command(
    command: str,
    cwd: str,
    env: dict[str, str],
    timeout: float,
    *,
    drain_timeout: float = POST_TIMEOUT_DRAIN_S,
    cleanup_timeout: float = ESCAPED_CLEANUP_TIMEOUT_S,
) -> subprocess.CompletedProcess[str]:
    """Run a shell command in its own process group, bounding post-timeout drain and cleaning escaped children."""
    command_id = uuid4().hex
    run_env = {**env, COMMAND_MARKER_VARIABLE: command_id}
    process = subprocess.Popen(
        command,
        shell=True,
        text=True,
        cwd=cwd,
        env=run_env,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=os.name == "posix",
    )
    pipe_target = _pipe_target(process.stdout)
    try:
        stdout, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as error:
        _kill_command_tree(process, command_id=command_id, pipe_target=pipe_target, cleanup_timeout=cleanup_timeout)
        stdout = _drain_after_timeout(process, initial_output=error.output, drain_timeout=drain_timeout)
        raise subprocess.TimeoutExpired(command, timeout, output=stdout) from None
    except BaseException:
        _kill_command_tree(process, command_id=command_id, pipe_target=pipe_target, cleanup_timeout=cleanup_timeout)
        _close_and_reap(process)
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout=stdout)


class TimedLocalEnvironment(LocalEnvironment):
    """mini-SWE's local environment with command timing, bounded timeout drain, and escaped-child cleanup.

    mini-SWE copies ``output["extra"]`` into the saved tool observation. A submission raises ``Submitted`` after
    its command exited 0 and saves no observation, so its timing and tool call id go on the exit message that
    mini-SWE saves instead. Any other exception propagates unchanged and leaves the timing unknown.
    """

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        started_at = time.time()
        started = time.monotonic()
        command = action.get("command", "")
        workdir = cwd or self.config.cwd or os.getcwd()
        effective_timeout = timeout or self.config.timeout
        try:
            try:
                result = run_local_command(command, workdir, os.environ | self.config.env, effective_timeout)
                output: dict[str, Any] = {
                    "output": result.stdout,
                    "returncode": result.returncode,
                    "exception_info": "",
                }
            except Exception as error:
                output = {
                    "output": _decode_output(getattr(error, "output", None)),
                    "returncode": -1,
                    "exception_info": f"An error occurred while executing the command: {error}",
                    "extra": {"exception_type": type(error).__name__, "exception": str(error)},
                }
            self._check_finished(output)
        except Submitted as submitted:
            extra = submitted.messages[0].setdefault("extra", {})
            extra.update(_timing(started_at, started), tool_call_id=action.get("tool_call_id"))
            raise
        output["extra"] = {**output.get("extra", {}), **_timing(started_at, started)}
        return output


def _timing(started_at: float, started: float) -> dict[str, float]:
    return {"started_at": started_at, "completed_at": time.time(), "duration_ms": (time.monotonic() - started) * 1000}


if __name__ == "__main__":
    from minisweagent.run.mini import app

    app()
