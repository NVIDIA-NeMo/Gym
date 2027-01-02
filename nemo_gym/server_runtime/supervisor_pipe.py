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
"""Stops a run's servers when the process that started them is gone, however that process ended."""

import os
from contextlib import suppress
from signal import SIGINT
from subprocess import DEVNULL, Popen
from threading import Thread


# The read end of the pipe and the shutdown grace period in seconds, for the server that inherits both.
SUPERVISOR_PIPE_ENV = "NEMO_GYM_SERVER_SUPERVISOR_PIPE"


class SupervisorPipe:
    """A pipe whose write end only the supervisor's process holds, so its servers read end-of-file once it is gone.

    The operating system closes the write end however the process ends. That covers SIGKILL and a closed terminal,
    which end it without `ServerSupervisor.shutdown`. The ends are plain descriptors, not file objects, so a caller
    that drops its supervisor and keeps running keeps its servers.
    """

    def __init__(self, shutdown_timeout_seconds: float) -> None:
        self.read_fd, self._write_fd = os.pipe()
        self.server_env = {SUPERVISOR_PIPE_ENV: f"{self.read_fd} {shutdown_timeout_seconds}"}

    def close(self) -> None:
        os.close(self.read_fd)
        os.close(self._write_fd)


def stop_when_supervisor_is_gone() -> None:
    """In a server that a supervisor started: shut this server down as `ServerSupervisor.shutdown` would, once the
    supervisor's process is gone. Does nothing in any other process."""
    # Taken out of the environment, so no process this server starts takes the descriptor number for its own.
    inherited = os.environ.pop(SUPERVISOR_PIPE_ENV, None)
    if inherited is None:
        return
    read_fd, shutdown_timeout_seconds = inherited.split()
    Thread(
        target=_wait_and_stop, args=(int(read_fd), shutdown_timeout_seconds), name="supervisor-pipe", daemon=True
    ).start()


def _wait_and_stop(read_fd: int, shutdown_timeout_seconds: str) -> None:
    os.read(read_fd, 1)  # Nothing is ever written, so this returns when the last write end closes.
    with suppress(OSError):
        print("The process that started this server is gone. Shutting down.", flush=True)
    # stderr was a pipe to that process and stdout may have been its terminal. A write to either would now raise and
    # could cut the server's own cleanup short.
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    # The supervisor starts every server in its own session, so this group holds the server and what it started.
    group = os.getpgrp()
    try:
        # In a session of its own, so it outlives this process and also ends what the server leaves behind.
        Popen(
            ["/bin/sh", "-c", 'sleep "$1"; kill -s KILL -- "-$2"', "sh", shutdown_timeout_seconds, str(group)],
            stdin=DEVNULL,
            stdout=DEVNULL,
            stderr=DEVNULL,
            start_new_session=True,
        )
    finally:
        os.killpg(group, SIGINT)
