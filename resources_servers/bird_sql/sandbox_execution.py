# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the gold and the model's SQL in a fresh provider sandbox instead of on the server's host.

This module runs in the Gym server. Each verification uploads ``sandbox/sandbox_runner.py``, which runs only in the
sandbox, and ``eval_utils.py``, the same execution and comparison code the host path runs; nothing else from this
server is uploaded. The databases are not uploaded: the sandbox image (or a volume mounted into it) holds them at
``<databases_dir>/<db_id>/<db_id>.sqlite``.

The upload and run go through ``nemo_gym.verification.run_verification_sandbox``, which raises
``SandboxVerificationError`` when the sandbox or the runner fails, so the caller can mask the sample instead of
scoring it zero. A query that fails or times out comes back as a normal result.
"""

import functools
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, StrictBool

from nemo_gym.sandbox import SandboxProvider
from nemo_gym.verification import (
    RUNNER_FILE,
    SandboxVerificationConfig,
    run_verification_sandbox,
)
from resources_servers.bird_sql.eval_utils import _OUTER_TIMEOUT_BUFFER_S


_BIRD_SQL_DIR = Path(__file__).parent
_RUNNER = _BIRD_SQL_DIR / "sandbox" / RUNNER_FILE
# The execution and comparison code the host path runs, uploaded next to the runner so it can import it.
_HARNESS_FILES = ("eval_utils.py",)
DEFAULT_WORK_DIR = "/tmp/bird_sql_verify"
# Interpreter start-up, opening the database and writing the result, on top of the two queries' own deadlines.
_EXEC_OVERHEAD_S = 60

ErrorTag = Literal["gold_sql_error", "gold_sql_timeout", "pred_sql_error", "pred_sql_timeout", "database_missing"]


class _RunnerResult(BaseModel):
    match: StrictBool
    error: Optional[ErrorTag] = None


def exec_timeout_s(timeout_s: float) -> float:
    """The deadline for the runner: each of the two queries may run to its backstop, plus runner overhead."""
    return 2 * (timeout_s + _OUTER_TIMEOUT_BUFFER_S) + _EXEC_OVERHEAD_S


@functools.cache
def _runner_files() -> dict[str, str]:
    return {
        RUNNER_FILE: _RUNNER.read_text(encoding="utf-8"),
        **{name: (_BIRD_SQL_DIR / name).read_text(encoding="utf-8") for name in _HARNESS_FILES},
    }


def sandbox_db_path(databases_dir: str, db_id: str) -> str:
    """Where the sandbox holds ``db_id``'s SQLite file. Raises ``ValueError`` if ``db_id`` is not a plain name."""
    if not db_id or db_id in (".", "..") or "/" in db_id or "\\" in db_id or "\x00" in db_id:
        raise ValueError(f"db_id is not a plain database name: {db_id!r}")
    return f"{databases_dir.rstrip('/')}/{db_id}/{db_id}.sqlite"


async def execute_and_compare_in_sandbox(
    *,
    db_path: str,
    gold_sql: str,
    pred_sql: str,
    timeout_s: float,
    provider: Mapping[str, Any] | SandboxProvider,
    config: SandboxVerificationConfig,
    metadata: Mapping[str, str],
    work_dir: str = DEFAULT_WORK_DIR,
) -> tuple[bool, Optional[str]]:
    """Sandboxed equivalent of ``execute_and_compare`` on SQLite. Returns ``(match, error_tag)``.

    ``db_path`` is the database's path inside the sandbox. ``error_tag`` is one of ``execute_and_compare``'s tags or
    ``database_missing``. Raises ``SandboxVerificationError`` when the sandbox or the runner fails.
    """
    parsed = await run_verification_sandbox(
        provider=provider,
        config=config,
        files=_runner_files(),
        request={
            "dialect": "sqlite",
            "db_path": db_path,
            "gold_sql": gold_sql,
            "pred_sql": pred_sql,
            "timeout_s": timeout_s,
        },
        exec_timeout_s=exec_timeout_s(timeout_s),
        parse_result=_RunnerResult.model_validate_json,
        metadata=metadata,
        work_dir=work_dir,
    )
    return parsed.match, parsed.error
