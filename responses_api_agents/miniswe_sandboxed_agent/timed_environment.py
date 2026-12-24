# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run mini-SWE with a local environment that times each bash command where it executes.

The harness runs this file inside the sandbox in place of ``python -m minisweagent.run.mini``. Running it as a
script puts its directory on the agent process's ``sys.path`` only, so mini-SWE can load the environment class
below by name while the commands it runs keep their environment unchanged.
"""

import contextlib
import inspect
import os
import signal
import subprocess
import threading
import time

from minisweagent.environments import local
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import Submitted


# How long a timed-out command's output may stay open after its process group was killed.
_CLOSE_GRACE_S = 5


class TimedLocalEnvironment(LocalEnvironment):
    """mini-SWE's local environment, adding when each command it ran started and ended.

    mini-SWE copies ``output["extra"]`` into the saved tool observation. A submission raises ``Submitted`` after
    its command exited 0 and saves no observation, so its timing and tool call id go on the exit message that
    mini-SWE saves instead. Any other exception propagates unchanged and leaves the timing unknown.
    """

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        started_at = time.time()
        started = time.monotonic()
        try:
            output = super().execute(action, cwd, timeout=timeout)
        except Submitted as submitted:
            extra = submitted.messages[0].setdefault("extra", {})
            extra.update(_timing(started_at, started), tool_call_id=action.get("tool_call_id"))
            raise
        output["extra"] = {**output.get("extra", {}), **_timing(started_at, started)}
        return output


def _run(command: str, cwd: str, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Run one command within ``timeout``, even when a process it detached keeps its output open.

    A command ends when its shell exited and its output closed. At the limit its process group is killed. A process
    that left the group (``setsid``) and inherited the output survives that, and mini-SWE 2.4.6 waits for it without
    a limit; here it keeps running and the command returns with the output so far, at most ``_CLOSE_GRACE_S`` after
    the limit.
    """
    deadline = time.monotonic() + timeout
    process = subprocess.Popen(
        command, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
    )
    chunks: list[bytes] = []
    returned = threading.Event()

    def read_output() -> None:
        # Reads past the return as well, so a detached writer neither blocks on a full pipe nor dies on a closed one.
        with process.stdout as stream:
            while chunk := stream.read1(65536):
                if not returned.is_set():
                    chunks.append(chunk)

    reader = threading.Thread(target=read_output, daemon=True)
    timed_out = True
    try:
        reader.start()
        reader.join(timeout)
        if not reader.is_alive():
            process.wait(max(0, deadline - time.monotonic()))
            timed_out = False
    except subprocess.TimeoutExpired:
        pass
    finally:
        # Also when the reader could not start: the command never outlives this call unsupervised.
        if timed_out:
            # A group that already ended, or whose processes switched user, cannot be signalled; the limit still holds.
            with contextlib.suppress(OSError):
                os.killpg(process.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(_CLOSE_GRACE_S)
    reader.join(max(0, deadline + _CLOSE_GRACE_S - time.monotonic()))
    returned.set()
    output = b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    chunks.clear()
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout, output=output)
    return subprocess.CompletedProcess(command, process.returncode, stdout=output)


def _replace_run() -> None:
    """Put ``_run`` in place of mini-SWE's own, or refuse a mini-SWE where that would not take effect."""
    original = getattr(local, "_run", None)
    if (
        not callable(original)
        or list(inspect.signature(original).parameters) != list(inspect.signature(_run).parameters)
        or "_run" not in LocalEnvironment.execute.__code__.co_names
    ):
        raise RuntimeError(
            "mini-SWE's LocalEnvironment no longer runs commands through local._run(command, cwd, env, timeout), so a "
            "detached process could hold a command past its limit; update timed_environment.py for this version"
        )
    local._run = _run


_replace_run()


def _timing(started_at: float, started: float) -> dict:
    return {"started_at": started_at, "completed_at": time.time(), "duration_ms": (time.monotonic() - started) * 1000}


if __name__ == "__main__":
    from minisweagent.run.mini import app

    app()
