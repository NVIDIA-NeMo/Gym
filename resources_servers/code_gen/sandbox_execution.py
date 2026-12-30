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
import os
import signal
import sys
from collections.abc import Callable
from contextlib import suppress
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


# Each grader imports NumPy and holds a copy of the report. Bound simultaneous workers across sandbox loans.
_GRADERS = asyncio.Semaphore(min(os.process_cpu_count() or 1, 8))


async def _grade_report(
    in_outs: dict[str, Any], report: str, *, timeout: float, memory_limit_mb: int | None
) -> tuple[list[bool | int], dict[str, Any]]:
    """Decode and compare in a disposable trusted process, never in the submission or server process."""
    async with _GRADERS:
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "lcb_integration.grading",
                str(timeout),
                str(memory_limit_mb or 4096),
                cwd=_CODE_GEN_DIR,
                env=os.environ | cpu_cap_env(1),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
        except OSError as error:
            raise SandboxVerificationError(VERIFIER_ERROR, f"Could not start grader: {error}") from error
        try:
            # The child times each comparison. This outer deadline also bounds startup and pipe I/O.
            async with asyncio.timeout(exec_timeout_s(timeout, len(in_outs["inputs"]))):
                data = json.dumps(in_outs).encode() + b"\n" + report.encode()
                output, _ = await process.communicate(data)
        except TimeoutError as error:
            raise SandboxVerificationError(VERIFIER_ERROR, "Grader did not respond") from error
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.communicate()
    if process.returncode == -signal.SIGALRM:
        return [-3], {"stage": "grading", "error_code": -3, "error_message": "Time Limit Exceeded"}
    if process.returncode:
        raise SandboxVerificationError(VERIFIER_ERROR, f"Grader failed (exit={process.returncode})")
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
