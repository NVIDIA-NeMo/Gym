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

"""Grade a submission in a sandbox, the only place a submission compiles or runs: the verifier group an
Environment Server lends ``/verify``, or a fresh sandbox of this server's own.

This module runs in the Gym server. Each verification uploads ``sandbox/sandbox_runner.py`` and
``ccc_eval.py``, the evaluator, which run only in the sandbox; nothing else from this server is
uploaded. The server itself only loads problem metadata, for scoring. A lent group grades through
``run_verification_in_sandbox`` (``evaluate_in_lent_sandbox``) and a fresh sandbox through
``run_verification_sandbox`` (``evaluate_in_sandbox``); both raise ``SandboxVerificationError`` on a sandbox or
runner failure so the caller can mask the sample.
The problem's grader files and tests are read from ``problem_data_dir``, which must already
exist in the sandbox (baked into the image or mounted), because full-problem test sets reach
hundreds of megabytes. Write it with ``split_problem_metadata.py``.

Submission failures (compile error, wrong answer, time limit) come back as normal results.
"""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from nemo_gym.sandbox import CPU_CAP_ENV_VARS, AsyncSandbox, SandboxProvider
from nemo_gym.verification import (
    RUNNER_FILE,
    SandboxVerificationConfig,
    run_verification_in_sandbox,
    run_verification_sandbox,
)


_CCC_DIR = Path(__file__).parent
_RUNNER = _CCC_DIR / "sandbox" / RUNNER_FILE
# The evaluator, uploaded under the same name so the runner can import it.
_HARNESS_FILES = ("ccc_eval.py",)
DEFAULT_WORK_DIR = "/tmp/ccc_verify"


class CCCSandboxConfig(SandboxVerificationConfig):
    """Sandbox settings for compiling and running submissions."""

    # Read-only per-problem metadata inside the sandbox, laid out by split_problem_metadata.py.
    problem_data_dir: str = "/data/ccc"
    # Absolute directory in the sandbox; each grade uses its own subdirectory, in a fresh sandbox or in the lent
    # group, which starts in it.
    work_dir: str = DEFAULT_WORK_DIR
    # Whole verification: grader and solution compiles plus every test that runs.
    exec_timeout_s: float = 3600


class _SubtaskResult(BaseModel):
    score: float
    outputs: list[dict[str, Any]]


class _RunnerResult(BaseModel, extra="allow"):
    test_case_results: dict[str, _SubtaskResult]


def _parse_result(raw: str) -> dict[str, Any]:
    # Validate the fields the server scores from, but return the runner's full output. Parse with json first: the
    # graded answer can hold a lone surrogate from the model, which pydantic's JSON parser rejects.
    result = json.loads(raw)
    _RunnerResult.model_validate(result)
    return result


def problem_file(problem_data_dir: str, competition_id: str | None, problem_id: str) -> str:
    """Where ``split_problem_metadata.py`` writes, and the runner reads, one problem's metadata."""

    def safe(text: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)

    return f"{problem_data_dir}/{safe(competition_id or '_')}/{safe(problem_id)}.jsonl"


async def evaluate_in_sandbox(
    entry: dict[str, Any],
    *,
    evaluator_config: Mapping[str, Any],
    provider: Mapping[str, Any] | SandboxProvider,
    config: CCCSandboxConfig,
    metadata: Mapping[str, str],
    work_dir: str | None = None,
) -> dict[str, Any]:
    """Sandboxed equivalent of ``CCCEvaluator.eval_single`` in a fresh sandbox, stopped on every path; raises
    ``SandboxVerificationError`` on infra failure. ``work_dir`` defaults to ``config.work_dir``."""
    return await run_verification_sandbox(
        provider=provider,
        config=config,
        files=_runner_files(),
        request=_request(entry, evaluator_config, config),
        exec_timeout_s=config.exec_timeout_s,
        parse_result=_parse_result,
        metadata=metadata,
        work_dir=work_dir or config.work_dir,
    )


async def evaluate_in_lent_sandbox(
    sandbox: AsyncSandbox,
    entry: dict[str, Any],
    *,
    evaluator_config: Mapping[str, Any],
    config: CCCSandboxConfig,
    work_dir: str | None = None,
) -> dict[str, Any]:
    """Grade ``entry`` as ``evaluate_in_sandbox`` does, in ``sandbox``, the verifier group an Environment Server lent
    ``/verify``, and leave it up for its owner to stop.

    The runner, evaluator and request go into a new directory under ``work_dir`` (``config.work_dir`` by default),
    and the runner waits for any earlier runner in the group to exit (``lock_path``), so test time limits never share
    the group's CPUs with another grade. The group started from the image this server declared, with no network; its
    CPUs and memory are the Environment Server's ``verifier_sandbox.resources``, so the runner sets the thread caps a
    fresh sandbox gets from its own CPUs, and ``problem_data_dir`` must be mounted or baked in there too.

    Raises:
        SandboxVerificationError: ``provider_unavailable`` if the group could not receive the files,
            ``verifier_error`` if it could not run the runner or report a valid result.
    """
    work_dir = work_dir or config.work_dir
    request = {
        **_request(entry, evaluator_config, config),
        "lock_path": lock_path(work_dir),
        # Set by the runner from the group's own CPUs, not from config.resources, which sizes this server's sandboxes.
        "cpu_cap_env_vars": list(CPU_CAP_ENV_VARS),
    }
    return await run_verification_in_sandbox(
        sandbox,
        files=_runner_files(),
        request=request,
        exec_timeout_s=config.exec_timeout_s,
        parse_result=_parse_result,
        work_dir=work_dir,
        python=config.python,
        env=dict(config.env),
    )


def lock_path(work_dir: str) -> str:
    """The file every runner in a lent group locks first, in the group's working directory."""
    return f"{work_dir.rstrip('/')}/.grade.lock"


def _runner_files() -> dict[str, str]:
    return {
        RUNNER_FILE: _RUNNER.read_text(encoding="utf-8"),
        **{name: (_CCC_DIR / name).read_text(encoding="utf-8") for name in _HARNESS_FILES},
    }


def _request(entry: dict[str, Any], evaluator_config: Mapping[str, Any], config: CCCSandboxConfig) -> dict[str, Any]:
    return {
        "entry": entry,
        "problem_file": problem_file(config.problem_data_dir, entry.get("competition_id"), entry["problem_id"]),
        "config": dict(evaluator_config),
    }
