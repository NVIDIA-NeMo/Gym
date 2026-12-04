# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grade one BIRD answer inside the verifier sandbox: ``python3 sandbox_runner.py request.json result.json``.

Runs only in the sandbox, next to an uploaded copy of ``eval_utils.py``, and uses only the standard library. The gold
query and then the model's query run through ``eval_utils.execute_and_compare``, the code the Resources Server ran
them with before, so a query is executed, timed out and compared exactly as it was there.

``request.json`` holds ``database`` (path of the SQLite file, relative to this directory or absolute), ``gold_sql``,
``pred_sql``, ``timeout_s`` (per query), ``memory_limit_mib`` (address-space cap, or null), ``delete_database``
(remove the file afterwards, for a copy uploaded for this grade), ``database_bytes`` (the uploaded copy's expected
size, or null), ``immutable`` (true for a copy on a read-only mount, such as an image's ``databases_dir``) and, in a
sandbox that stays up, ``lock_path`` (a file every runner in it locks, so one grades at a time). The startup probe
also sends ``check_databases``, every mounted database the server may grade on, each of which must open. The database
is opened read-only, so a query that writes fails as a query; a mounted copy is opened immutable too, which a WAL-mode
database on a read-only mount needs, after checking that no ``-wal`` file next to it holds changes it would not read.

``result.json`` gets ``{"match": bool, "error": tag or null, "sqlite_version": str}``, with the tags of
``execute_and_compare``. A nonzero exit means the sandbox could not grade.
"""

import asyncio
import fcntl
import json
import os
import resource
import sqlite3
import sys
from pathlib import Path


if sys.version_info < (3, 11):
    # eval_utils' timeouts rely on asyncio.TimeoutError being TimeoutError; on an older Python every slow query
    # would crash the runner instead of scoring as a timeout.
    sys.exit(f"the BIRD grader needs Python 3.11+, got {sys.version}")

from eval_utils import execute_and_compare, execute_sqlite  # noqa: E402


def _wal_changes(database: Path) -> str | None:
    """What an immutable open of ``database`` would miss: changes in a ``-wal`` file beside it, or ``None``."""
    wal = database.with_name(f"{database.name}-wal")
    if wal.is_file() and wal.stat().st_size > 0:
        return f"database {database} has changes in {wal.name}, which an immutable open would not read"
    return None


def _unreadable(database: Path, *, immutable: bool) -> str | None:
    """Why the grader could not read ``database``, or ``None``; the startup probe checks every mounted database."""
    if not database.is_file():
        return f"database {database} is missing in the sandbox"
    if immutable and (changes := _wal_changes(database)) is not None:
        return changes
    opened = execute_sqlite(database, "SELECT count(*) FROM sqlite_master", 30.0, read_only=True, immutable=immutable)
    return None if opened is not None else f"database {database} cannot be opened read-only"


async def _grade(request: dict) -> dict:
    database = Path(request["database"]).resolve()
    immutable = bool(request.get("immutable"))
    try:
        if not database.is_file():
            raise SystemExit(f"database {database} is missing in the sandbox")
        if immutable and (changes := _wal_changes(database)) is not None:
            raise SystemExit(changes)
        expected_bytes = request.get("database_bytes")
        if expected_bytes is not None and database.stat().st_size != expected_bytes:
            raise SystemExit(f"database {database} has {database.stat().st_size} bytes, expected {expected_bytes}")
        problems = [_unreadable(Path(path), immutable=immutable) for path in request.get("check_databases") or ()]
        if any(problems):
            raise SystemExit("\n".join(problem for problem in problems if problem))
        try:
            match, _gold, _pred, error = await execute_and_compare(
                db_path=database,
                gold_sql=request["gold_sql"],
                pred_sql=request["pred_sql"],
                semaphore=asyncio.Semaphore(1),
                timeout_s=request["timeout_s"],
                read_only=True,
                immutable=immutable,
            )
        except MemoryError:
            # A query that runs out of memory returns None from execute_sqlite; this is the comparison of two result
            # sets after both queries ran, and only the model's can be too large: the gold one is a benchmark answer.
            match, error = False, "pred_sql_error"
        return {"match": match, "error": error, "sqlite_version": sqlite3.sqlite_version}
    finally:
        # Providers that share /tmp with the host (local, Apptainer without --contain) would keep each copy.
        if request.get("delete_database"):
            database.unlink(missing_ok=True)


def main() -> None:
    request_path, result_path = sys.argv[1:3]
    request = json.loads(Path(request_path).read_text())
    if request.get("memory_limit_mib"):
        # A query that needs more memory fails with MemoryError, which execute_sqlite reports as a failed query (a
        # scored zero for the model's query), instead of the sandbox being killed and the grade lost.
        limit = int(request["memory_limit_mib"]) * 1024 * 1024
        _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)  # a process may not raise its hard limit
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    if request.get("lock_path"):
        # One grade at a time in a sandbox that stays up, such as the verifier group an Environment Server lends: a
        # runner left by an earlier /verify (whose client went away, or that ran on another worker) finishes before
        # this one's queries start their timeouts. The lock is held until this process exits.
        fcntl.flock(os.open(request["lock_path"], os.O_RDWR | os.O_CREAT, 0o600), fcntl.LOCK_EX)
    result = asyncio.new_event_loop().run_until_complete(_grade(request))
    Path(result_path).write_text(json.dumps(result))
    # Not asyncio.run(): its teardown joins the worker thread, and a query whose deadline passed may still hold it.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
