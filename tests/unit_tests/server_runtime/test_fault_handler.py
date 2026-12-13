# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import signal
import subprocess
import sys
from unittest.mock import MagicMock, call

import pytest

import nemo_gym.server_runtime.base_server
from nemo_gym.server_runtime.base_server import _enable_fault_handler


# A stand-in for a server process: it calls the helper as `run_webserver` does, starts another Python program that
# aborts, and then aborts itself outside Python code, as the C library ends a process. The core size limit of zero
# keeps the kernel from writing a core file for either abort.
SERVER = """
import os, resource, subprocess, sys
from nemo_gym.server_runtime.base_server import _enable_fault_handler
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
_enable_fault_handler()
program = subprocess.run([sys.executable, "-c", "import os; os.abort()"], capture_output=True, text=True)
print(f"program exited with {program.returncode} and wrote {program.stderr!r}", flush=True)
def verify():
    os.abort()
verify()
"""


def test_a_server_that_aborts_outside_python_code_prints_its_python_stack_and_its_programs_do_not() -> None:
    environment = {name: value for name, value in os.environ.items() if name != "PYTHONFAULTHANDLER"}

    server = subprocess.run(
        [sys.executable, "-c", SERVER], capture_output=True, text=True, env=environment, timeout=120
    )

    assert server.returncode == -signal.SIGABRT
    assert "Fatal Python error: Aborted" in server.stderr
    assert 'File "<string>", line 9 in verify' in server.stderr
    # The fault handler is on in the server only: a program it starts exits as it would anywhere else.
    assert server.stdout == f"program exited with {-signal.SIGABRT} and wrote ''\n"


@pytest.mark.parametrize(
    ("already_on", "has_stderr", "enables"),
    [(False, True, True), (True, True, False), (False, False, False)],
    ids=["off", "already-on", "no-stderr"],
)
def test_a_process_with_the_fault_handler_on_or_without_stderr_is_left_as_it_is(
    monkeypatch: pytest.MonkeyPatch, already_on: bool, has_stderr: bool, enables: bool
) -> None:
    handler = MagicMock(is_enabled=MagicMock(return_value=already_on))
    stderr = MagicMock() if has_stderr else None
    monkeypatch.setattr(nemo_gym.server_runtime.base_server, "faulthandler", handler)
    monkeypatch.setattr(sys, "__stderr__", stderr)

    _enable_fault_handler()

    assert handler.enable.call_args_list == ([call(file=stderr)] if enables else [])
