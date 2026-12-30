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

"""Run one candidate on each unit test's input, every test in a process of its own.

Kept free of server dependencies for execution inside a verification sandbox
(``sandbox/sandbox_runner.py``). Nothing here grades, and the expected outputs never reach this code: each test's
process gets the candidate and that test's input, and reports what the candidate printed or returned, or how it
failed. The Resources Server compares the outputs with the expected ones (``grading.py``).
"""

import json
import multiprocessing
import os
import signal
import threading
import time
from multiprocessing.connection import wait

from sandbox_limits import MEMORY_POLICY, address_space_bytes, limit_address_space, task_deadline_s

from lcb_integration.testing_util import PRELUDE_MODULES, run_one_test


# Output past these limits scores as a wrong answer; they bound the result the server downloads.
MAX_TEST_OUTPUT_BYTES = 32 * 1024**2
MAX_TOTAL_OUTPUT_BYTES = 256 * 1024**2
# Room in a test's report for its status and error text.
_MAX_REPORT_HEADER_BYTES = 1024**2

# What a test's process reports, and the types its fields must have.
_REPORTED_STATUSES = frozenset({"ok", "timeout", "runtime_error", "preparation_error", "unserializable"})
_REPORT_FIELDS = {
    "status": str,
    "stage": str,
    "error": str,
    "error_message": str,
    "traceback": str,
    "execution_time": (int, float),
    "memory": dict,
}

_FORKSERVER = multiprocessing.get_context("forkserver")
# Each test's process forks from a server that has already imported the harness and the prelude's modules, so it
# starts in milliseconds and holds nothing but the inputs it is given.
_FORKSERVER.set_forkserver_preload([__name__, *PRELUDE_MODULES])


def _run_test_process(report, generation, test_input, fn_name, timeout, debug, memory_limit_mb) -> None:
    # Lead a process group, so the runner can stop whatever the candidate starts.
    os.setsid()
    memory = limit_address_space(memory_limit_mb) if memory_limit_mb is not None else None
    outcome = run_one_test(generation, test_input, fn_name, timeout=timeout, debug=debug)
    output = outcome.pop("output", "")
    header = json.dumps({**outcome, "memory": memory}).encode()
    # JSON never contains a NUL byte, so the first one ends the header.
    report.send_bytes(header + b"\0" + output.encode("utf-8", errors="replace"))


def _text(value):
    # Lone surrogates from candidate text would make the result invalid JSON for the server.
    return value.encode("utf-8", errors="replace").decode("utf-8") if isinstance(value, str) else value


def _valid_memory(value: object) -> bool:
    if value is None:
        return True
    if not isinstance(value, dict) or len(value) != 3 or value.get("memory_policy") != MEMORY_POLICY:
        return False
    baseline = value.get("baseline_address_space_bytes")
    limit = value.get("effective_address_space_limit_bytes")
    return type(baseline) is int and type(limit) is int and 0 <= baseline <= limit < 2**63


def _outcome(message: bytes, max_output_bytes: int) -> dict:
    """Check a test's report; the candidate controls its process, so anything malformed is the candidate's failure."""
    header, separator, output = message.partition(b"\0")
    try:
        fields = json.loads(header) if separator and len(header) <= _MAX_REPORT_HEADER_BYTES else None
    except (ValueError, RecursionError):
        fields = None
    if (
        not isinstance(fields, dict)
        or not isinstance(fields.get("status"), str)
        or fields["status"] not in _REPORTED_STATUSES
        or not _valid_memory(fields.get("memory"))
        or fields.get("stage") not in (None, "compilation", "preparation", "test")
        or any(
            key not in _REPORT_FIELDS
            or (value is not None and (isinstance(value, bool) or not isinstance(value, _REPORT_FIELDS[key])))
            for key, value in fields.items()
        )
        or (fields.get("execution_time") is not None and not 0 <= fields["execution_time"] < 2**63)
    ):
        return {"status": "runtime_error", "error": "Malformed test report"}
    if len(output) > max_output_bytes:
        return {"status": "output_limit"}
    outcome = {key: _text(value) for key, value in fields.items() if value is not None}
    if outcome["status"] in ("ok", "unserializable"):
        outcome["output"] = output.decode("utf-8", errors="replace")
    return outcome


def _kill_group(process) -> None:
    # The process leads its own group once it starts running; before that, killpg finds no such group.
    for kill, target in ((os.killpg, process.pid), (os.kill, process.pid)):
        try:
            kill(target, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _run_test(
    generation: str,
    test_input: str,
    fn_name: str | None,
    *,
    first: bool,
    timeout: float,
    debug: bool,
    memory_limit_mb: int | None,
    deadline: float,
    max_output_bytes: int,
) -> dict:
    reader, writer = _FORKSERVER.Pipe(duplex=False)
    process = _FORKSERVER.Process(
        target=_run_test_process,
        args=(writer, generation, test_input, fn_name, timeout, debug, memory_limit_mb),
    )
    try:
        process.start()
    except Exception:
        if first:
            # No candidate code has run yet: the sandbox cannot run tests, so the sample is masked.
            raise
        # An earlier test of this candidate left the sandbox unable to start processes.
        reader.close()
        return {"status": "exited", "exit_code": None}
    finally:
        writer.close()
    # recv_bytes cannot time out, so a report that stalls midway ends when this kills its writer.
    watchdog = threading.Timer(max(0.0, deadline - time.monotonic()), _kill_group, (process,))
    watchdog.start()
    message = None
    try:
        if wait([reader, process.sentinel], timeout=max(0.0, deadline - time.monotonic())) and reader.poll():
            message = reader.recv_bytes(max_output_bytes + _MAX_REPORT_HEADER_BYTES)
    except EOFError:
        pass
    except OSError:
        # recv_bytes refuses a message longer than its limit.
        return {"status": "output_limit"}
    finally:
        watchdog.cancel()
        _kill_group(process)
        process.join(timeout=5)
        reader.close()
    if message is not None:
        return _outcome(message, max_output_bytes)
    if time.monotonic() >= deadline:
        return {"status": "deadline"}
    return {"status": "exited", "exit_code": process.exitcode}


def run_tests(
    generation: str,
    inputs: list[str],
    fn_name: str | None,
    *,
    timeout: float,
    debug: bool = False,
    memory_limit_mb: int | None = None,
    deadline_s: float | None = None,
) -> dict:
    """Run *generation* on each of *inputs* in order, each in a new process, and return the outcomes.

    Each outcome is what one test's process reported: ``ok`` with the candidate's stdout, or with its return value
    as JSON when *fn_name* is set; or a failure. Without the expected outputs a wrong answer cannot be told from a
    right one here, so running continues past ``ok`` and stops after the first failure. *timeout* limits compilation
    and each test. The overall deadline *deadline_s* defaults to ``task_deadline_s(timeout, len(inputs))``.
    A test still running then ends as ``deadline``. *memory_limit_mb* adds an address-space cap above each test process's
    baseline.
    """
    if memory_limit_mb is not None:
        # Fails here, in the runner, so a sandbox that cannot measure memory masks the sample.
        address_space_bytes()
    deadline = time.monotonic() + (deadline_s if deadline_s is not None else task_deadline_s(timeout, len(inputs)))
    outcomes: list[dict] = []
    memory = None
    output_budget = MAX_TOTAL_OUTPUT_BYTES
    for index, test_input in enumerate(inputs):
        outcome = _run_test(
            generation,
            test_input,
            fn_name,
            first=index == 0,
            timeout=timeout,
            debug=debug,
            memory_limit_mb=memory_limit_mb,
            deadline=deadline,
            max_output_bytes=min(MAX_TEST_OUTPUT_BYTES, output_budget),
        )
        memory = outcome.pop("memory", None) or memory
        outcomes.append(outcome)
        if outcome["status"] != "ok":
            break
        output_budget -= len(outcome["output"].encode("utf-8"))
    return {"outcomes": outcomes, "memory": memory}
