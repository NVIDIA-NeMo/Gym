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

"""Run code_gen's grading harness in a workspace provided by its Environment Server."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, StrictBool, StrictInt

from nemo_gym.sandbox import AsyncSandbox, cpu_cap_env
from nemo_gym.verification import (
    RUNNER_FILE,
    SandboxVerificationConfig,
    run_verification_in_sandbox,
)


_CODE_GEN_DIR = Path(__file__).parent
_RUNNER = _CODE_GEN_DIR / "sandbox" / RUNNER_FILE
# The grading harnesses, uploaded under the same relative paths so the runner can import them.
_HARNESS_FILES = (
    "lcb_integration/__init__.py",
    "lcb_integration/correctness.py",
    "lcb_integration/testing_util.py",
    "assertion_harness/__init__.py",
    "assertion_harness/check.py",
    "sandbox_limits.py",
)
DEFAULT_WORK_DIR = "/tmp/code_gen_verify"
# Interpreter start-up, Manager start/stop and result serialization on top of the
# harness's own global deadline.
_EXEC_OVERHEAD_S = 60
# Sandbox memory on top of a task's own limit, for the runner, the harness and the tests.
SANDBOX_MEMORY_HEADROOM_MIB = 2048


class _RunnerResult(BaseModel):
    result: list[StrictBool | StrictInt]
    metadata: dict[str, Any] | None = None


def exec_timeout_s(timeout: float, num_tests: int, *, deadline_s: float | None = None) -> float:
    """The deadline ``check_correctness`` enforces on its child (its own, or *deadline_s*), plus runner overhead."""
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
    """Run the LiveCodeBench tests in the lent workspace with the supplied task and deadline limits."""
    request: dict[str, Any] = {"sample": sample, "generation": generation, "timeout": timeout, "debug": debug}
    if memory_limit_mb is not None:
        request["memory_limit_mb"] = memory_limit_mb
    if deadline_s is not None:
        request["deadline_s"] = deadline_s
    return await _grade(
        request,
        exec_timeout=exec_timeout_s(timeout, num_tests, deadline_s=deadline_s),
        config=config,
        sandbox=sandbox,
        work_dir=work_dir,
    )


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
    """Run assertion tests in the lent workspace and return their per-test results."""
    # One time limit covers the candidate and all its tests; the 5 s slack matches check_correctness's.
    deadline_s = time_limit_s + 5
    return await _grade(
        {
            "format": "assertions",
            "generation": generation,
            "tests": tests,
            "time_limit_s": time_limit_s,
            "memory_limit_mb": memory_limit_mb,
            "deadline_s": deadline_s,
        },
        exec_timeout=exec_timeout_s(time_limit_s, len(tests), deadline_s=deadline_s),
        config=config,
        sandbox=sandbox,
        work_dir=work_dir,
    )


async def _grade(
    request: dict[str, Any],
    *,
    exec_timeout: float,
    config: SandboxVerificationConfig,
    sandbox: AsyncSandbox,
    work_dir: str,
) -> tuple[list[bool | int], dict[str, Any] | None]:
    """Run the grading harness in the caller's workspace and leave the workspace available to its owner."""
    parsed = await run_verification_in_sandbox(
        sandbox,
        files=_runner_files(),
        request=request,
        exec_timeout_s=exec_timeout,
        parse_result=_RunnerResult.model_validate_json,
        work_dir=work_dir,
        python=config.python,
        # The same thread caps a fresh sandbox of config.resources gets.
        env=cpu_cap_env(config.resources.cpu) | config.env,
    )
    return parsed.result, parsed.metadata
