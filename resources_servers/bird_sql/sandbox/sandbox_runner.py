# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry point that runs inside the verification sandbox.

Usage: ``python sandbox_runner.py REQUEST_JSON RESULT_JSON``

Runs the gold query and the model's query on one database and compares their result sets with the same
``eval_utils`` functions the server runs when it grades on its own host. The server uploads ``eval_utils.py`` (and
``setup_bird_spark.py`` for Spark) next to this file with every verification, so the image only has to hold the
engines and the databases.

- ``sqlite``: both queries run on the database's SQLite file.
- ``postgres``: the gold query runs on the SQLite file and the model's query on the image's PostgreSQL server, which
  this runner starts on its local socket. The server holds one schema per ``db_id``.
- ``spark``: the gold query runs on the SQLite file and the model's query on a local Spark session over the
  image's Parquet copy of the database.

When the image holds the gold query's result (``gold_results.py``), the gold query is not run: its stored rows are
read, the file is removed before the model's query runs, and only the model's query is executed.

A query that fails or times out is a normal result (``error`` names which one), and so is a database the image
does not hold (``database_missing``). The runner exits nonzero only when grading itself could not run, which the
server treats as an infrastructure failure and masks.
"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from eval_utils import execute_and_compare, execute_and_compare_postgres, execute_and_compare_spark
from gold_results import decode_rows


_MISSING = {"match": False, "error": "database_missing"}
_POSTGRES_LOG = "/tmp/bird_sql_postgres.log"
_POSTGRES_START_TIMEOUT_S = 120


def _start_postgres(data_dir: str) -> None:
    """Start the image's PostgreSQL server on its local socket only and wait until it accepts connections."""
    command = [
        "pg_ctl",
        "--pgdata",
        data_dir,
        "--wait",
        "--timeout",
        str(_POSTGRES_START_TIMEOUT_S),
        "--log",
        _POSTGRES_LOG,
        "--options",
        "-c listen_addresses=''",
        "start",
    ]
    if os.geteuid() == 0:
        # The server refuses to run as root; the data directory belongs to the image's postgres user.
        command = ["runuser", "--user", "postgres", "--", *command]
    started = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if started.returncode != 0:
        log = Path(_POSTGRES_LOG).read_text(errors="replace")[-2000:] if Path(_POSTGRES_LOG).exists() else ""
        raise RuntimeError(f"PostgreSQL did not start (exit {started.returncode}): {started.stdout[-2000:]}\n{log}")


async def _postgres_has(dsn: str, db_id: str) -> bool:
    """Whether the server holds ``db_id``: without its schema every query would fail and score as a wrong answer."""
    import psycopg

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        cur = await conn.execute('SELECT 1 FROM "_bird_meta".loaded WHERE db_id = %s', (db_id,))
        return await cur.fetchone() is not None


def _stored_gold_rows(path: str | None) -> list | None:
    """The gold query's stored rows, or ``None`` when the image holds none for it (the gold query then runs).

    The file is removed once read: it holds this task's answer, and model-written Spark SQL can read files.
    """
    if not path or not Path(path).is_file():
        return None
    rows = decode_rows(Path(path).read_text(encoding="utf-8"))
    Path(path).unlink()
    return rows


async def _grade(request: dict) -> dict:
    dialect = request["dialect"]
    # The gold query is SQLite in every dialect, so the SQLite file is always needed.
    db_path = Path(request["db_path"])
    if not db_path.is_file():
        # Checked before connecting: sqlite3.connect would create an empty database here and then report the gold
        # query as broken, hiding that the image has no such database.
        return _MISSING
    queries = {
        "gold_sql": request["gold_sql"],
        "pred_sql": request["pred_sql"],
        # One verification per sandbox, so the two queries never wait on each other.
        "semaphore": asyncio.Semaphore(1),
        "timeout_s": request["timeout_s"],
        "gold_rows": _stored_gold_rows(request.get("gold_result_path")),
    }

    if dialect == "sqlite":
        match, _gold, _pred, error = await execute_and_compare(db_path=db_path, **queries)
    elif dialect == "postgres":
        from eval_utils import PostgresPool

        _start_postgres(request["postgres_data_dir"])
        if not await _postgres_has(request["postgres_dsn"], request["db_id"]):
            return _MISSING
        pool = PostgresPool(request["postgres_dsn"], 1)
        try:
            match, _gold, _pred, error = await execute_and_compare_postgres(
                db_path=db_path, pool=pool, db_id=request["db_id"], **queries
            )
        finally:
            await pool.close()
    elif dialect == "spark":
        from setup_bird_spark import is_loaded, open_bird_spark_database

        warehouse_dir = Path(request["spark_warehouse_dir"])
        if not is_loaded(warehouse_dir, request["db_id"]):
            return _MISSING
        session = open_bird_spark_database(warehouse_dir, request["db_id"])
        try:
            # A dead Spark session raises SparkUnavailableError: the runner then exits nonzero and the row is masked.
            match, _gold, _pred, error = await execute_and_compare_spark(db_path=db_path, session=session, **queries)
        finally:
            session.sparkContext.stop()
    else:
        raise ValueError(f"Unsupported dialect in the sandbox runner: {dialect!r}")
    return {"match": bool(match), "error": error}


def main(request_path: Path, result_path: Path) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    # The request holds the gold query. Remove it before any model-written SQL runs in this sandbox: Spark SQL can
    # read files by path.
    request_path.unlink()
    payload = asyncio.run(_grade(request))
    # Publish atomically so the server never reads a partially written result.
    pending = result_path.with_name(result_path.name + ".pending")
    pending.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(pending, result_path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
