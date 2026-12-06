# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the gold and the model's SQL in a fresh provider sandbox instead of on the server's host.

This module runs in the Gym server. Each verification uploads ``sandbox/sandbox_runner.py``, which runs only in the
sandbox, and ``eval_utils.py``, the same execution and comparison code the host path runs (plus
``setup_bird_spark.py`` for Spark, which opens the session); nothing else from this server is uploaded. The
databases are not uploaded: the sandbox image (or a volume mounted into it) holds every ``db_id`` as a SQLite file
at ``<databases_dir>/<db_id>/<db_id>.sqlite`` and, for the other dialects, as a schema of its PostgreSQL data
directory and as Parquet tables in its Spark warehouse (``build_sandbox_image.py``).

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
_HARNESS_FILES = {
    "sqlite": ("eval_utils.py", "gold_results.py"),
    "postgres": ("eval_utils.py", "gold_results.py"),
    "spark": ("eval_utils.py", "gold_results.py", "setup_bird_spark.py"),
}
DEFAULT_WORK_DIR = "/tmp/bird_sql_verify"
# Interpreter start-up, opening the database and writing the result, on top of the two queries' own deadlines.
_EXEC_OVERHEAD_S = 60
# Starting the engine before the queries run: the PostgreSQL server, or a JVM and the database's Spark tables.
_ENGINE_START_S = {"sqlite": 0, "postgres": 120, "spark": 240}

Dialect = Literal["sqlite", "postgres", "spark"]

ErrorTag = Literal["gold_sql_error", "gold_sql_timeout", "pred_sql_error", "pred_sql_timeout", "database_missing"]


class _RunnerResult(BaseModel):
    match: StrictBool
    error: Optional[ErrorTag] = None


def exec_timeout_s(timeout_s: float, dialect: Dialect = "sqlite") -> float:
    """The runner's deadline: the engine's start, each query run to its backstop, plus runner overhead."""
    return _ENGINE_START_S[dialect] + 2 * (timeout_s + _OUTER_TIMEOUT_BUFFER_S) + _EXEC_OVERHEAD_S


@functools.cache
def _runner_files(dialect: Dialect) -> dict[str, str]:
    return {
        RUNNER_FILE: _RUNNER.read_text(encoding="utf-8"),
        **{name: (_BIRD_SQL_DIR / name).read_text(encoding="utf-8") for name in _HARNESS_FILES[dialect]},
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
    dialect: Dialect = "sqlite",
    db_id: Optional[str] = None,
    spark_warehouse_dir: Optional[str] = None,
    postgres_data_dir: Optional[str] = None,
    postgres_dsn: Optional[str] = None,
    gold_result_path: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    """Sandboxed equivalent of ``execute_and_compare`` and its Spark and PostgreSQL variants.

    Returns ``(match, error_tag)``. ``db_path`` is the database's SQLite file inside the sandbox, which the gold
    query runs on in every dialect. ``postgres`` also needs ``db_id``, ``postgres_data_dir`` and ``postgres_dsn``;
    ``spark`` needs ``db_id`` and ``spark_warehouse_dir``. ``error_tag`` is one of ``execute_and_compare``'s tags or
    ``database_missing``. Raises ``SandboxVerificationError`` when the sandbox or the runner fails.

    ``gold_result_path`` is where the sandbox would hold the gold query's stored result
    (``gold_results.gold_result_path``). If that file exists the gold query is not run; if not, it runs as usual.
    """
    request: dict[str, Any] = {
        "dialect": dialect,
        "db_path": db_path,
        "gold_sql": gold_sql,
        "pred_sql": pred_sql,
        "timeout_s": timeout_s,
    }
    if dialect == "postgres":
        request |= {"db_id": db_id, "postgres_data_dir": postgres_data_dir, "postgres_dsn": postgres_dsn}
    elif dialect == "spark":
        request |= {"db_id": db_id, "spark_warehouse_dir": spark_warehouse_dir}
    missing = sorted(name for name, value in request.items() if value is None)
    if missing:
        raise ValueError(f"dialect {dialect!r} needs: {', '.join(missing)}")
    if gold_result_path is not None:
        request["gold_result_path"] = gold_result_path
    parsed = await run_verification_sandbox(
        provider=provider,
        config=config,
        files=_runner_files(dialect),
        request=request,
        exec_timeout_s=exec_timeout_s(timeout_s, dialect),
        parse_result=_RunnerResult.model_validate_json,
        metadata=metadata,
        work_dir=work_dir,
    )
    return parsed.match, parsed.error
