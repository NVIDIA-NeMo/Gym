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

"""Upload the grading harness and candidate to the sandbox lent to ``/verify``.

Unit tests send only inputs to the candidate. The server compares the returned values with the expected
outputs. Assertion tests still run and grade in the sandbox. Candidate failures come back as ordinary grading
results. A sandbox or runner failure raises ``SandboxVerificationError`` so the server can mask the sample.
"""

import asyncio
import json
import multiprocessing
import os
import signal
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, StrictBool, StrictInt
from sandbox_limits import task_deadline_s

from nemo_gym.core import VERIFIER_ERROR
from nemo_gym.sandbox import AsyncSandbox, cpu_cap_env
from nemo_gym.verification import (
    RUNNER_FILE,
    SandboxVerificationConfig,
    SandboxVerificationError,
    run_verification_in_sandbox,
)


_CODE_GEN_DIR = Path(__file__).parent
_RUNNER = _CODE_GEN_DIR / "sandbox" / RUNNER_FILE
# The runner imports these files by their relative paths. Unit-test comparisons in lcb_integration/grading.py
# stay on the server.
_HARNESS_FILES = (
    "lcb_integration/__init__.py",
    "lcb_integration/correctness.py",
    "lcb_integration/testing_util.py",
    "assertion_harness/__init__.py",
    "assertion_harness/check.py",
    "plain_values.py",
    "sandbox_limits.py",
)
DEFAULT_WORK_DIR = "/tmp/code_gen_verify"
_T = TypeVar("_T")
# Interpreter start-up, process start/stop and result serialization on top of the
# harness's own global deadline.
_EXEC_OVERHEAD_S = 60


class _AssertionResult(BaseModel):
    result: list[StrictBool | StrictInt]
    metadata: dict[str, Any] | None = None


def exec_timeout_s(timeout: float, num_tests: int, *, deadline_s: float | None = None) -> float:
    """The deadline ``run_tests`` enforces on the tests (its own, or *deadline_s*), plus runner overhead."""
    grading_deadline_s = deadline_s if deadline_s is not None else task_deadline_s(timeout, num_tests)
    return grading_deadline_s + _EXEC_OVERHEAD_S


def _runner_files() -> dict[str, str]:
    return {
        RUNNER_FILE: _RUNNER.read_text(encoding="utf-8"),
        **{name: (_CODE_GEN_DIR / name).read_text(encoding="utf-8") for name in _HARNESS_FILES},
    }


# Fork only from a clean interpreter, never from the multithreaded resources server.
# Each submission still gets its own process, memory cap, timer and pair of one-way pipes.
_GRADER_CONTEXT = multiprocessing.get_context("forkserver")
_GRADER_CONTEXT.set_forkserver_preload(
    ["lcb_integration.grader_preload", "lcb_integration.grading", __name__, "__main__"]
)
_GRADERS = asyncio.Semaphore(min(os.process_cpu_count() or 1, 8))
# Process.start() also polls previous children. Serialize it with join() so two threads never
# consume the same forkserver exit status. Grading and pipe I/O still run concurrently.
_GRADER_LIFECYCLE = ThreadPoolExecutor(max_workers=1)


def _grade_in_child(request: Connection, response: Connection, timeout: float, memory_limit_mb: int) -> None:
    from lcb_integration.grading import grade_request

    grade_request(request, response, timeout, memory_limit_mb)


def _exchange(request: Connection, response: Connection, sentinel: int, in_outs: dict[str, Any], report: str) -> bytes:
    # A memory limit or timeout can terminate the reader partway through a large report.
    with suppress(BrokenPipeError):
        request.send_bytes(json.dumps(in_outs).encode())
        request.send_bytes(report.encode())
    try:
        output = response.recv_bytes()
    except EOFError:
        output = b""
    # Wait for exit without consuming the status or blocking other graders from starting.
    wait([sentinel])
    return output


def _reap_grader(process: BaseProcess) -> int | None:
    if process.pid is None:
        return None
    if process.is_alive():
        process.kill()
    process.join()
    return process.exitcode


async def _grade_report(
    in_outs: dict[str, Any], report: str, *, timeout: float, memory_limit_mb: int | None
) -> tuple[list[bool | int], dict[str, Any]]:
    """Decode and compare in a disposable trusted process, never in the submission or server process."""
    loop = asyncio.get_running_loop()
    try:
        async with _GRADERS, asyncio.timeout(exec_timeout_s(timeout, len(in_outs["inputs"]))):
            reader, request = _GRADER_CONTEXT.Pipe(duplex=False)
            response, writer = _GRADER_CONTEXT.Pipe(duplex=False)
            with reader, request, response, writer:
                process = _GRADER_CONTEXT.Process(
                    target=_grade_in_child, args=(reader, writer, timeout, memory_limit_mb or 4096)
                )
                exchange = None
                try:
                    await loop.run_in_executor(_GRADER_LIFECYCLE, process.start)
                    reader.close()
                    writer.close()
                    exchange = loop.run_in_executor(
                        None, _exchange, request, response, process.sentinel, in_outs, report
                    )
                    output = await asyncio.shield(exchange)
                finally:
                    # Queue cleanup behind start even when cancellation interrupts startup. Killing the
                    # child releases any blocked pipe I/O before we close our end of the pipes.
                    exitcode = await loop.run_in_executor(_GRADER_LIFECYCLE, _reap_grader, process)
                    if exchange is not None and not exchange.done():
                        await exchange
                    process.close()
    except TimeoutError as error:
        raise SandboxVerificationError(VERIFIER_ERROR, "Grader did not respond") from error
    except (OSError, EOFError) as error:
        raise SandboxVerificationError(VERIFIER_ERROR, f"Grader communication failed: {error}") from error
    if exitcode == -signal.SIGALRM:
        return [-3], {"stage": "grading", "error_code": -3, "error_message": "Time Limit Exceeded"}
    if exitcode:
        raise SandboxVerificationError(VERIFIER_ERROR, f"Grader failed (exit={exitcode})")
    try:
        results, metadata = json.loads(output)
    except ValueError as error:
        raise SandboxVerificationError(VERIFIER_ERROR, "Invalid grader response") from error
    return results, metadata


async def check_correctness_in_sandbox(
    sample: dict[str, str],
    generation: str,
    timeout: float,
    debug: bool,
    *,
    num_tests: int,
    config: SandboxVerificationConfig,
    sandbox: AsyncSandbox,
    work_dir: str = DEFAULT_WORK_DIR,
    memory_limit_mb: int | None = None,
    deadline_s: float | None = None,
) -> tuple[list[bool | int], dict[str, Any] | None]:
    """Run the candidate on the supplied inputs and compare the outputs on the server."""
    try:
        in_outs = json.loads(sample["input_output"])
    except (ValueError, MemoryError):
        return [-1], None
    # Comparing pairs would silently skip unmatched tests, and an empty result would earn full credit.
    if not in_outs["inputs"] or len(in_outs["inputs"]) != len(in_outs["outputs"]):
        raise SandboxVerificationError(VERIFIER_ERROR, "Unit tests need at least one input and one output per input")
    request: dict[str, Any] = {
        "generation": generation,
        "inputs": in_outs["inputs"],
        "fn_name": in_outs.get("fn_name"),
        "timeout": timeout,
        "debug": debug,
    }
    if memory_limit_mb is not None:
        request["memory_limit_mb"] = memory_limit_mb
    if deadline_s is not None:
        request["deadline_s"] = deadline_s
    report = await _run(
        request,
        parse_result=str,
        exec_timeout=exec_timeout_s(timeout, num_tests, deadline_s=deadline_s),
        config=config,
        sandbox=sandbox,
        work_dir=work_dir,
    )
    return await _grade_report(in_outs, report, timeout=timeout, memory_limit_mb=memory_limit_mb)


async def check_assertions_in_sandbox(
    generation: str,
    tests: list[str],
    *,
    time_limit_s: float,
    memory_limit_mb: int,
    config: SandboxVerificationConfig,
    sandbox: AsyncSandbox,
    work_dir: str = DEFAULT_WORK_DIR,
) -> tuple[list[bool | int], dict[str, Any] | None]:
    """Run assertion tests in the supplied sandbox."""
    # One time limit covers the candidate and all its tests; the 5 s slack matches run_tests's.
    deadline_s = time_limit_s + 5
    parsed = await _run(
        {
            "format": "assertions",
            "generation": generation,
            "tests": tests,
            "time_limit_s": time_limit_s,
            "memory_limit_mb": memory_limit_mb,
            "deadline_s": deadline_s,
        },
        parse_result=_AssertionResult.model_validate_json,
        exec_timeout=exec_timeout_s(time_limit_s, len(tests), deadline_s=deadline_s),
        config=config,
        sandbox=sandbox,
        work_dir=work_dir,
    )
    return parsed.result, parsed.metadata


async def _run(
    request: dict[str, Any],
    *,
    parse_result: Callable[[str], _T],
    exec_timeout: float,
    config: SandboxVerificationConfig,
    sandbox: AsyncSandbox,
    work_dir: str,
) -> _T:
    return await run_verification_in_sandbox(
        sandbox,
        files=_runner_files(),
        request=request,
        exec_timeout_s=exec_timeout,
        parse_result=parse_result,
        work_dir=work_dir,
        python=config.python,
        env=cpu_cap_env(config.resources.cpu) | config.env,
    )
