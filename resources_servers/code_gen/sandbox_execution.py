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

Only the inputs or the candidate's side of each assertion go to the sandbox. The server keeps
the expected values and grades the outputs. Candidate failures come back as ordinary grading
results. A sandbox or runner failure raises ``SandboxVerificationError`` so the server can mask the sample.
"""

import asyncio
import functools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from assertion_harness.grading import grade_assertion_run, parse_assertion_run
from lcb_integration.grading import grade_outcomes, parse_unit_test_run
from task_data import AssertionCheck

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
# The harnesses, uploaded under the same relative paths so the runner can import them. lcb_integration/grading.py and
# assertion_harness/grading.py, which compare the candidate's outputs with the expected ones, stay on the server.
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


def exec_timeout_s(timeout: float, num_tests: int, *, deadline_s: float | None = None) -> float:
    """The deadline ``run_tests`` enforces on the tests (its own, or *deadline_s*), plus runner overhead."""
    grading_deadline_s = deadline_s if deadline_s is not None else (timeout + 1) * num_tests + 5
    return grading_deadline_s + _EXEC_OVERHEAD_S


def task_deadline_s(time_limit_s: float, num_tests: int) -> float:
    """The grading deadline for a task's own time limit: compilation, then every test case."""
    return time_limit_s + (time_limit_s + 1) * num_tests + 5


def _runner_files() -> dict[str, str]:
    return {
        RUNNER_FILE: _RUNNER.read_text(encoding="utf-8"),
        **{name: (_CODE_GEN_DIR / name).read_text(encoding="utf-8") for name in _HARNESS_FILES},
    }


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
    run = await _run(
        request,
        parse_result=functools.partial(parse_unit_test_run, num_tests=len(in_outs["inputs"])),
        exec_timeout=exec_timeout_s(timeout, num_tests, deadline_s=deadline_s),
        config=config,
        sandbox=sandbox,
        work_dir=work_dir,
    )
    # Large outputs take a while to compare; keep the event loop serving other requests meanwhile.
    return await asyncio.to_thread(grade_outcomes, in_outs, run.outcomes, memory=run.memory)


async def check_assertions_in_sandbox(
    generation: str,
    checks: tuple[AssertionCheck, ...],
    *,
    time_limit_s: float,
    memory_limit_mb: int | None,
    config: SandboxVerificationConfig,
    sandbox: AsyncSandbox,
    work_dir: str = DEFAULT_WORK_DIR,
) -> tuple[list[bool | int], dict[str, Any] | None]:
    """Run the assertion steps in the supplied sandbox and judge the reported values on the server."""
    # One time limit covers the candidate and all its tests; the 5 s slack matches run_tests's.
    deadline_s = time_limit_s + 5
    request: dict[str, Any] = {
        "format": "assertions",
        "generation": generation,
        "steps": [[check.step, check.source] for check in checks],
        "time_limit_s": time_limit_s,
        "deadline_s": deadline_s,
    }
    if memory_limit_mb is not None:
        request["memory_limit_mb"] = memory_limit_mb
    run = await _run(
        request,
        parse_result=functools.partial(parse_assertion_run, checks=checks),
        exec_timeout=exec_timeout_s(time_limit_s, len(checks), deadline_s=deadline_s),
        config=config,
        sandbox=sandbox,
        work_dir=work_dir,
    )
    return await asyncio.to_thread(grade_assertion_run, checks, run)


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
