# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grade a BIRD SQLite answer in a verifier sandbox, so neither the model's SQL nor the gold SQL runs on this server.

Each grade runs ``sandbox_runner.py`` in its own directory of a sandbox: the runner, a copy of ``eval_utils.py`` and
the request go in as files, and the row's database is uploaded from this server (or found in the image under
``databases_dir``). The runner and its request are self-contained, with the database path relative to the runner's
directory, so the same files grade in the verifier group an Environment Server lends ``/verify``
(``grade_in_lent_sandbox``, through ``run_verification_in_sandbox``) and in a fresh sandbox of this server's own
(``grade_in_fresh_sandbox``, through ``run_verification_sandbox``). The runner runs on ``GRADER_RUNTIME``, a pinned
Python uploaded into the sandbox, so the queries run on the same SQLite whatever the image ships.

A sandbox that cannot start, run the runner or report a valid result raises ``SandboxVerificationError``: the grade is
inconclusive, which the caller masks instead of scoring the answer zero. Nothing falls back to running on the host.
"""

import json
import shlex
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from nemo_gym.agents import SandboxPythonRuntime
from nemo_gym.sandbox import AsyncSandbox, cpu_cap_env
from nemo_gym.verification import SandboxVerificationConfig, run_verification_in_sandbox, run_verification_sandbox
from resources_servers.bird_sql.eval_utils import _OUTER_TIMEOUT_BUFFER_S


_HERE = Path(__file__).parent
# The runner imports eval_utils, and both use only the standard library.
_RUNNER_SOURCES = {name: (_HERE / name).read_text() for name in ("sandbox_runner.py", "eval_utils.py")}
# The runner's interpreter: the pinned CPython build (3.13.14, with SQLite 3.53.1) that uv also gives this server's own
# environment, so a query gets the functions and the query planner the host grader had, whatever SQLite the image has.
# Built once on this host (downloaded and checked; see SandboxPythonRuntime) and uploaded once into each sandbox. It
# has no packages, so no constraints: its directory depends only on the CPython build, and a copy baked into an image
# there stays in use when this server's dependencies change.
GRADER_RUNTIME = SandboxPythonRuntime(
    harness="bird-sql-grader", requirements=(), import_check="import sqlite3", constraints=()
)
# Covers the upload and unpacking in the sandbox, and the host's one download of the CPython build (about 35 MB). A
# fresh sandbox lives ready_timeout_s, the runner's deadline and 300 s more (run_verification_sandbox), so the install
# ends inside those 300 s and leaves time for the database upload.
_RUNTIME_INSTALL_TIMEOUT_S = 240.0
# Interpreter start-up and writing the result, on top of the two queries.
_RUNNER_OVERHEAD_S = 30.0
# The startup probe grades this as both the gold and the model's query: it must match, and returns the version.
PROBE_SQL = "SELECT sqlite_version()"
_ERROR_TAGS = frozenset({"gold_sql_error", "gold_sql_timeout", "pred_sql_error", "pred_sql_timeout"})


class BirdSqlSandboxConfig(SandboxVerificationConfig):
    """The verifier sandbox: one per grade, from this server's provider, or the group an Environment Server lends."""

    # Debian-based, so it has the bash that most providers exec through and the bash, tar and gzip the runtime's
    # installer needs. Its own Python and SQLite (3.46.1) are not used unless ``python`` names them.
    image: str | None = "python:3.13.14-slim-trixie"
    # Interpreter in the sandbox that runs the runner. Unset, ``GRADER_RUNTIME`` is uploaded and runs it. Naming an
    # interpreter the image has skips the upload, and that interpreter's SQLite then decides which functions a query
    # can call and how fast it runs.
    python: str | None = None
    # Absolute directory in the sandbox; each grade uses its own subdirectory for the runner, request and database.
    work_dir: str = "/tmp/bird_sql"
    # Directory in the image, or a read-only provider mount, that holds ``<db_id>/<db_id>.sqlite``. Unset, the row's
    # database is uploaded from this server into each sandbox.
    databases_dir: str | None = None
    # Address-space cap for the runner, below the sandbox's memory: a query that needs more fails as a query instead
    # of the sandbox being killed and the grade lost.
    memory_limit_mib: int | None = Field(default=3072, ge=256)

    @model_validator(mode="after")
    def _cap_below_sandbox_memory(self) -> "BirdSqlSandboxConfig":
        memory_mib = self.resources.memory_mib
        if self.memory_limit_mib is not None and memory_mib is not None and self.memory_limit_mib >= memory_mib:
            raise ValueError(
                f"sandbox_config.memory_limit_mib ({self.memory_limit_mib}) must be below "
                f"sandbox_config.resources.memory_mib ({memory_mib})"
            )
        return self


class GraderRuntimeError(RuntimeError):
    """The pinned Python could not be downloaded to this host or installed in the sandbox."""


@dataclass
class LentDelivery:
    """What one ``/verify`` has put in the lent group: the path of the row's database once an attempt uploaded it, so
    a retry in the group grades on that copy, once it has the database's size, instead of uploading it again."""

    database: str | None = None


@dataclass(frozen=True)
class SqliteGrade:
    """The runner's verdict: ``error`` is ``None`` or a tag of ``eval_utils.execute_and_compare``."""

    match: bool
    error: str | None
    sqlite_version: str | None = None


def runner_timeout_s(sql_execution_timeout_s: float) -> float:
    """Deadline for one runner: two queries, each with eval_utils' backstop, plus start-up."""
    return 2 * (sql_execution_timeout_s + _OUTER_TIMEOUT_BUFFER_S) + _RUNNER_OVERHEAD_S


def parse_grade(text: str) -> SqliteGrade:
    """Read ``result.json``; anything but the runner's own result shape raises ``ValueError``."""
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("match"), bool):
        raise ValueError(f"invalid runner result: {text[:200]!r}")
    error = data.get("error")
    if error is not None and error not in _ERROR_TAGS:
        raise ValueError(f"invalid runner error tag: {error!r}")
    version = data.get("sqlite_version")
    return SqliteGrade(
        match=data["match"] and error is None,
        error=error,
        sqlite_version=version if isinstance(version, str) else None,
    )


async def grade_in_fresh_sandbox(
    *,
    provider: Mapping[str, Any],
    config: BirdSqlSandboxConfig,
    database: Path,
    db_id: str,
    gold_sql: str,
    pred_sql: str,
    sql_execution_timeout_s: float,
    metadata: Mapping[str, str],
    check_databases: Sequence[str] = (),
) -> SqliteGrade:
    """Grade one answer in a new sandbox, stopped on every path.

    ``database`` is this server's copy of the row's database, uploaded unless ``config.databases_dir`` names the
    image's copy. ``provider`` is a resolved provider config and ``metadata`` the sandbox metadata. The runner also
    opens every database in ``check_databases`` (paths in the sandbox) and fails if one does not open.

    Raises:
        SandboxVerificationError: ``provider_unavailable`` if the sandbox could not start or receive the database,
            ``verifier_error`` if it could not run the runner or report a valid result.
    """
    request, deliver_database = _grade_request(config, database, db_id, gold_sql, pred_sql, sql_execution_timeout_s)
    if check_databases:
        request["check_databases"] = list(check_databases)

    async def setup(sandbox: AsyncSandbox, call_dir: str) -> None:
        await _ensure_runtime(sandbox, config)
        if deliver_database is not None:
            await deliver_database(sandbox, call_dir)

    return await run_verification_sandbox(
        provider=provider,
        config=config.model_copy(update={"python": _python(config)}),
        files=_RUNNER_SOURCES,
        request=request,
        exec_timeout_s=runner_timeout_s(sql_execution_timeout_s),
        parse_result=parse_grade,
        metadata=metadata,
        work_dir=config.work_dir,
        setup=setup,
    )


async def grade_in_lent_sandbox(
    sandbox: AsyncSandbox,
    *,
    config: BirdSqlSandboxConfig,
    database: Path,
    db_id: str,
    gold_sql: str,
    pred_sql: str,
    sql_execution_timeout_s: float,
    delivered: LentDelivery | None = None,
) -> SqliteGrade:
    """Grade one answer in ``sandbox``, the verifier group an Environment Server lent ``/verify``, and leave it up.

    The runner and request go into a new directory under ``config.work_dir``, as in a fresh sandbox, and the database
    too, unless an earlier attempt of the same ``/verify`` (``delivered``) already uploaded it. That copy is kept for
    retries, and uploaded again over itself when its size is wrong; the Environment Server stops the group once
    ``/verify`` replies. The runner waits for any earlier runner in the group to exit (``lock_path``), so its query
    timeouts never share the group's CPU, and its deadline leaves room for one such wait. The group started from the
    image this server declared, with no network; its CPU and memory are the Environment Server's
    ``verifier_sandbox.resources``.

    Raises:
        SandboxVerificationError: ``provider_unavailable`` if the group could not receive the files or the database,
            ``verifier_error`` if it could not run the runner or report a valid result.
    """
    delivered = delivered if delivered is not None else LentDelivery()
    request, deliver_database = _grade_request(config, database, db_id, gold_sql, pred_sql, sql_execution_timeout_s)
    request["lock_path"] = f"{config.work_dir.rstrip('/')}/.grade.lock"
    # Kept for a retry, which grades on it; the group is stopped once /verify replies.
    request["delete_database"] = False
    if deliver_database is not None and delivered.database is not None:
        request["database"] = delivered.database

    async def setup(held: AsyncSandbox, call_dir: str) -> None:
        await _ensure_runtime(held, config)
        if deliver_database is None:
            return
        if delivered.database is None:
            await deliver_database(held, call_dir)
            delivered.database = f"{call_dir}/{database.name}"
        elif await _size_in(held, delivered.database) != request["database_bytes"]:
            # An upload that ended early but reported success: the runner refuses the short copy, on every retry.
            await held.upload(database, delivered.database)

    return await run_verification_in_sandbox(
        sandbox,
        files=_RUNNER_SOURCES,
        request=request,
        # Room for one runner that an earlier /verify left running in the group to finish, then this one.
        exec_timeout_s=2 * runner_timeout_s(sql_execution_timeout_s),
        parse_result=parse_grade,
        work_dir=config.work_dir,
        python=_python(config),
        # The environment a fresh sandbox of config starts with.
        env=cpu_cap_env(config.resources.cpu) | config.env,
        setup=setup,
    )


async def _size_in(sandbox: AsyncSandbox, path: str) -> int | None:
    """The size of ``path`` in ``sandbox``, or ``None`` when ``stat`` cannot tell it."""
    result = await sandbox.exec(f"stat -c %s {shlex.quote(path)}", cwd="/", timeout_s=30)
    output = (result.stdout or "").strip()
    return int(output) if result.return_code == 0 and result.error_type is None and output.isdigit() else None


def _python(config: BirdSqlSandboxConfig) -> str:
    """The interpreter that runs the runner: the configured one, or the pinned runtime's."""
    return config.python or GRADER_RUNTIME.python


async def _ensure_runtime(sandbox: AsyncSandbox, config: BirdSqlSandboxConfig) -> None:
    """Upload the pinned runtime into ``sandbox`` unless an interpreter is configured or it is already there.

    A runtime an earlier attempt installed in a lent group is reused. A failed install raises ``GraderRuntimeError``,
    which the caller reports as a sandbox that could not take the files (``provider_unavailable``) and the startup
    probe as the runtime's download.
    """
    if config.python is not None or await GRADER_RUNTIME.is_installed(sandbox):
        return
    try:
        await GRADER_RUNTIME.install(sandbox, timeout_s=_RUNTIME_INSTALL_TIMEOUT_S)
    except Exception as error:
        raise GraderRuntimeError(
            f"downloading the grader's pinned Python to this host, or installing it in the sandbox, failed: {error!r}"
        ) from error


def _grade_request(
    config: BirdSqlSandboxConfig,
    database: Path,
    db_id: str,
    gold_sql: str,
    pred_sql: str,
    sql_execution_timeout_s: float,
) -> tuple[dict[str, Any], Callable[[AsyncSandbox, str], Awaitable[None]] | None]:
    """The runner's request for one grade, and the step that uploads the database into its directory, unless
    ``config.databases_dir`` names the image's copy."""
    upload = config.databases_dir is None
    request = {
        # Relative to the runner's directory when uploaded there.
        "database": database.name if upload else f"{config.databases_dir}/{db_id}/{db_id}.sqlite",
        "gold_sql": gold_sql,
        "pred_sql": pred_sql,
        "timeout_s": sql_execution_timeout_s,
        "memory_limit_mib": config.memory_limit_mib,
        "delete_database": upload,
        # Lets the runner tell a truncated upload, an infrastructure fault, from the model's query failing.
        "database_bytes": database.stat().st_size if upload else None,
        # The image's copy may sit on a read-only mount, where a WAL-mode database opens only immutable.
        "immutable": not upload,
    }

    async def deliver_database(sandbox: AsyncSandbox, call_dir: str) -> None:
        await sandbox.upload(database, f"{call_dir}/{database.name}")

    return request, deliver_database if upload else None


async def probe_sandbox(
    *,
    provider: Mapping[str, Any],
    config: BirdSqlSandboxConfig,
    database: Path,
    db_id: str,
    sql_execution_timeout_s: float,
    metadata: Mapping[str, str],
    check_databases: Sequence[str] = (),
) -> str:
    """Grade one known answer the way every row is graded, and return the SQLite version that grades.

    Run once at startup with a small database, so a provider that cannot start sandboxes or deliver the database or
    the runtime, an image without the shell its provider runs commands with, or a ``databases_dir`` the image lacks
    fails the server instead of masking every row. ``check_databases`` names every mounted database rows may grade
    on, each of which must open.

    Raises:
        SandboxVerificationError: The sandbox could not grade.
        RuntimeError: It graded, but not as expected.
    """
    grade = await grade_in_fresh_sandbox(
        provider=provider,
        config=config,
        database=database,
        db_id=db_id,
        gold_sql=PROBE_SQL,
        pred_sql=PROBE_SQL,
        sql_execution_timeout_s=sql_execution_timeout_s,
        metadata=metadata,
        check_databases=check_databases,
    )
    if not grade.match or grade.sqlite_version is None:
        raise RuntimeError(f"the probe answer did not match in the verifier sandbox: {grade}")
    return grade.sqlite_version
