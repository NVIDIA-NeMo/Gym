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
- ``mysql``: both queries run on a MySQL server this runner starts on loopback, over a copy of the image's data
  for the one database.

With ``gold_on_server`` (a dataset whose gold queries are written per dialect) the gold query runs on the same
PostgreSQL or MySQL server as the model's query, and no SQLite file is needed.

When the image holds the gold query's result (``gold_results.py``), the gold query is not run: its stored rows are
read, the file is removed before the model's query runs, and only the model's query is executed.

A query that fails or times out is a normal result (``error`` names which one), and so is a database the image
does not hold (``database_missing``). The runner exits nonzero only when grading itself could not run, which the
server treats as an infrastructure failure and masks.
"""

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from eval_utils import (
    execute_and_compare,
    execute_and_compare_postgres,
    execute_sqlite_async,
    normalize_rows,
    result_sets_match,
)
from gold_results import decode_rows, encode_prediction_rows, result_can_change


_MISSING = {"match": False, "error": "database_missing"}
_POSTGRES_LOG = "/tmp/bird_sql_postgres.log"
_POSTGRES_START_TIMEOUT_S = 120
_MYSQL_START_TIMEOUT_S = 120
_DATABASE_READ_TIMEOUT_S = 240  # when the request names none; the server sends its own
_MYSQL_PRIVATE_DATA = "/tmp/bird_sql_mysql_data"
# Directories of the server itself, and the record of what the image holds; every other directory is a database.
_MYSQL_SERVER_DIRECTORIES = ("mysql", "sys", "performance_schema", "_bird_meta")


def _read_once(paths: list[Path], deadline: float) -> None:
    """Read each of ``paths`` from start to end, so that they are in memory before a query on them is timed.

    A query's deadline is for the query. Where an image's files are fetched or cached per node, a node that has not
    served a file before reads it slowly (25 to 55 MB a second measured on OpenSandbox, against GB a second once
    cached). A query that needs much of a multi-GB database then misses a 30 s deadline it would meet in a second or
    two, and the row would be scored as a wrong answer. One pass over a file already in memory takes about a second
    per 4 GB.

    Raises once ``deadline`` (a ``time.monotonic`` value) has passed: the runner then fails, and the server retries
    the row in a new sandbox or masks it. A file this process may not read is skipped.
    """
    buffer = bytearray(8 << 20)
    for path in paths:
        try:
            with open(path, "rb", buffering=0) as f:
                while f.readinto(buffer):
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"Reading the database's files took too long (stopped in {path})")
        except PermissionError:
            continue


_POSTGRES_FILES_SQL = """
WITH own AS (
    SELECT c.oid, c.reltoastrelid FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = %s
), stored AS (
    SELECT oid FROM own
    UNION SELECT reltoastrelid FROM own WHERE reltoastrelid <> 0
    UNION SELECT i.indexrelid FROM pg_index i JOIN own ON i.indrelid = own.reltoastrelid
)
SELECT pg_relation_filepath(oid) FROM stored WHERE pg_relation_filepath(oid) IS NOT NULL
"""


async def _postgres_files(dsn: str, db_id: str, data_dir: str) -> list[Path]:
    """The files that hold ``db_id``'s tables, their indexes and their TOAST data, largest relations included in
    full (a relation over 1 GB continues in ``<file>.1``, ``<file>.2``, ...)."""
    import psycopg

    async with await psycopg.AsyncConnection.connect(dsn) as conn:
        cur = await conn.execute(_POSTGRES_FILES_SQL, (db_id,))
        relative = [row[0] for row in await cur.fetchall()]
    files = []
    for name in relative:
        first = Path(data_dir) / name
        files.append(first)
        segment = 1
        while (more := first.with_name(f"{first.name}.{segment}")).exists():
            files.append(more)
            segment += 1
    return files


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


def _stored_gold_rows(path: str | None, gold_sql: str) -> list | None:
    """The gold query's stored rows, or ``None`` when the image holds none for it (the gold query then runs).

    The file is removed once read: it holds this task's answer, and model-written Spark SQL can read files. Rows
    stored for a query whose result changes with the clock are not used: they were right on the day they were stored.
    """
    if not path or not Path(path).is_file():
        return None
    rows = decode_rows(Path(path).read_text(encoding="utf-8"))
    Path(path).unlink()
    return None if result_can_change(gold_sql) else rows


def _mysql_directory_name(db_id: str) -> str:
    """The name MySQL gives a database's directory: letters, digits and ``_`` as they are, other ASCII as ``@`` and
    four hex digits. (MySQL encodes some non-ASCII letters differently; such a name is then not found, see below.)"""
    return "".join(c if c.isascii() and (c.isalnum() or c == "_") else f"@{ord(c):04x}" for c in db_id)


def _private_mysql_data(data_dir: str, db_id: str) -> str:
    """Copy the server's own files and ``db_id``'s database out of the image, and return the copy's directory.

    The server cannot run on the image's files where they are. It reads every data file it opens with direct I/O, and
    the image layers of some runtimes (the nydus snapshotter, on OpenSandbox) answer such a read with EINVAL, so the
    server stops during startup. Files written inside the sandbox do not have that limit. The other databases
    are left out: the copy stays small however many databases the image holds, and their tables cannot be read from
    this sandbox. If ``db_id``'s directory is not found under its expected name, everything is copied.
    """
    source = Path(data_dir)
    wanted = source / _mysql_directory_name(db_id)
    target = Path(_MYSQL_PRIVATE_DATA)
    if target.exists():
        subprocess.run(["rm", "-rf", str(target)], check=True)
    if wanted.is_dir():
        keep = {wanted.name, *_MYSQL_SERVER_DIRECTORIES}
        # The server's own directories also include the ones InnoDB names with a leading `#` (redo log, temporary files).
        entries = [e for e in source.iterdir() if not e.is_dir() or e.name in keep or e.name.startswith("#")]
        command = ["cp", "-a", *(str(e) for e in entries), str(target)]
    else:
        command = ["cp", "-a", f"{source}/.", str(target)]
    target.mkdir(parents=True)
    copied = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if copied.returncode != 0:
        raise RuntimeError(f"Copying the MySQL data failed (exit {copied.returncode}): {copied.stdout[-2000:]}")
    if os.geteuid() == 0:
        # `cp -a` keeps the files' owner; the new directory itself has to belong to the server's user too.
        shutil.chown(target, user="mysql", group="mysql")
    return str(target)


def _start_mysql(data_dir: str, dsn: str, db_id: str) -> None:
    """Start a MySQL server on loopback over a private copy of ``db_id``'s data and wait until the reader login
    connects."""
    from resources_servers.bird_sql.setup_bird_mysql import connect

    data_dir = _private_mysql_data(data_dir, db_id)
    command = [
        "mysqld",
        f"--datadir={data_dir}",
        "--bind-address=127.0.0.1",
        "--port=3306",
        "--mysqlx=OFF",
        "--secure-file-priv=NULL",  # no file import or export for model-written SQL
        # The kernel's asynchronous I/O contexts are one pool for the whole host (fs.aio-max-nr), shared by every
        # sandbox on it. With native AIO a server that finds the pool used up fails to start.
        "--innodb-use-native-aio=OFF",
        # The copy holds one database; do not look for the files of the others the data dictionary lists.
        "--innodb-validate-tablespace-paths=OFF",
        "--skip-log-bin",
        "--socket=/tmp/bird_sql_mysql.sock",
        "--pid-file=/tmp/bird_sql_mysqld.pid",
        "--log-error=/tmp/bird_sql_mysqld.log",
        "--daemonize",
    ]
    if os.geteuid() == 0:
        command.append("--user=mysql")  # the server refuses to run as root
    log = Path("/tmp/bird_sql_mysqld.log")
    with contextlib.suppress(OSError):
        log.unlink()  # so a failure below reports this start, not an earlier one
    started = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + _MYSQL_START_TIMEOUT_S
    while started.returncode == 0:
        try:
            connect(dsn).close()
            return
        except Exception:  # noqa: BLE001 - not accepting connections yet
            if time.monotonic() > deadline:
                break
            time.sleep(0.25)
    tail = log.read_text(errors="replace")[-2000:] if log.exists() else ""
    raise RuntimeError(f"MySQL did not start (exit {started.returncode}): {started.stdout[-1000:]}\n{tail}")


async def _grade(request: dict) -> dict:
    dialect = request["dialect"]
    gold_on_server = bool(request.get("gold_on_server"))
    # Unless the gold runs on the server, it is SQLite, so the SQLite file is needed in every dialect.
    db_path = Path(request["db_path"])
    if not gold_on_server and not db_path.is_file():
        # Checked before connecting: sqlite3.connect would create an empty database here and then report the gold
        # query as broken, hiding that the image has no such database.
        return _MISSING
    queries = {
        "gold_sql": request["gold_sql"],
        "pred_sql": request["pred_sql"],
        # One verification per sandbox, so the two queries never wait on each other.
        "semaphore": asyncio.Semaphore(1),
        "timeout_s": request["timeout_s"],
        "gold_rows": _stored_gold_rows(request.get("gold_result_path"), request["gold_sql"]),
    }

    # One budget for reading this row's database files before its queries are timed (see `_read_once`).
    read_deadline = time.monotonic() + request.get("database_read_timeout_s", _DATABASE_READ_TIMEOUT_S)
    if dialect == "sqlite" or (not gold_on_server and queries["gold_rows"] is None):
        # A query is about to run on the SQLite file.
        _read_once([db_path], read_deadline)

    if dialect == "sqlite":
        match, _gold, _pred, error = await execute_and_compare(db_path=db_path, **queries)
    elif dialect == "postgres":
        from eval_utils import PostgresPool

        _start_postgres(request["postgres_data_dir"])
        if not await _postgres_has(request["postgres_dsn"], request["db_id"]):
            return _MISSING
        _read_once(
            await _postgres_files(request["postgres_dsn"], request["db_id"], request["postgres_data_dir"]),
            read_deadline,
        )
        pool = PostgresPool(request["postgres_dsn"], 1)
        try:
            match, _gold, _pred, error = await execute_and_compare_postgres(
                db_path=db_path, pool=pool, db_id=request["db_id"], gold_on_postgres=gold_on_server, **queries
            )
        finally:
            await pool.close()
    elif dialect == "mysql":
        from eval_utils import execute_and_compare_mysql

        from resources_servers.bird_sql.setup_bird_mysql import check_mysql_loaded

        _start_mysql(request["mysql_data_dir"], request["mysql_dsn"], request["db_id"])
        if request["db_id"] not in check_mysql_loaded(request["mysql_dsn"]):
            return _MISSING
        queries.pop("gold_rows")  # a stored gold result is a SQLite result; this gold is MySQL
        match, _gold, _pred, error = await execute_and_compare_mysql(
            db_path=db_path, dsn=request["mysql_dsn"], db_id=request["db_id"], gold_on_mysql=gold_on_server, **queries
        )
    elif dialect == "spark":
        gold = queries["gold_rows"]
        if gold is None:
            try:
                gold = await execute_sqlite_async(
                    db_path, queries["gold_sql"], queries["semaphore"], queries["timeout_s"], raise_on_timeout=True
                )
            except asyncio.TimeoutError:
                return {"match": False, "error": "gold_sql_timeout"}
        if gold is None:
            return {"match": False, "error": "gold_sql_error"}
        # The worker receives no gold SQL or rows and cannot read the root-owned answer directory.
        pred, error = await _spark_prediction(request)
        return {"match": error is None and result_sets_match(normalize_rows(gold), pred), "error": error}
    else:
        raise ValueError(f"Unsupported dialect in the sandbox runner: {dialect!r}")
    return {"match": bool(match), "error": error}


async def _spark_prediction(request: dict) -> tuple[list | None, str | None]:
    """Run untrusted Spark SQL under an unprivileged UID, outside the trusted grader/JVM."""
    if os.geteuid() != 0:
        raise RuntimeError("Sandboxed Spark grading needs a root grader to isolate its prediction worker")
    gold_path = request.get("gold_result_path")
    if gold_path:
        # Also protect answer directories in images built before the layer-isolation fix.
        gold_root = Path(gold_path).parent.parent
        if gold_root.exists():
            os.chmod(gold_root, 0o700)
    worker_request = {key: request[key] for key in ("db_id", "spark_warehouse_dir", "pred_sql", "timeout_s")}
    with tempfile.TemporaryDirectory(prefix="bird-spark-") as work:
        os.chown(work, 65532, 65532)
        # The trusted runner and its result path must stay unwritable by the worker.
        runner_dir = Path(__file__).resolve().parent
        os.chown(runner_dir, 0, 0)
        os.chmod(runner_dir, 0o755)
        for source in runner_dir.rglob("*.py"):
            os.chown(source, 0, 0)
            os.chmod(source, 0o644)
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            str(Path(__file__).resolve()),
            "--spark-worker",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=work,
            env={key: value for key, value in os.environ.items() if key in {"PATH", "JAVA_HOME", "LANG", "LC_ALL"}}
            | {"HOME": work, "TMPDIR": work},
            user=65532,
            group=65532,
            extra_groups=(),
            start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(json.dumps(worker_request).encode()),
                timeout=request["timeout_s"] + _DATABASE_READ_TIMEOUT_S + 120,
            )
        except BaseException:
            import signal

            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
            raise
    if process.returncode:
        raise RuntimeError(f"Spark prediction worker failed: {stderr.decode(errors='replace')[-2000:]}")
    results = [
        line.removeprefix(b"BIRD_SPARK_RESULT=")
        for line in stdout.splitlines()
        if line.startswith(b"BIRD_SPARK_RESULT=")
    ]
    if len(results) != 1:
        raise RuntimeError("Spark prediction worker returned no unique result")
    payload = json.loads(results[0])
    return (None if payload["rows"] is None else decode_rows(payload["rows"]), payload["error"])


def _spark_worker() -> None:
    from eval_utils import execute_spark_async
    from setup_bird_spark import _register_database, is_loaded, spark_session

    if os.geteuid() == 0:
        raise RuntimeError("Spark prediction worker must not run as root")
    request = json.load(sys.stdin)
    warehouse = Path(request["spark_warehouse_dir"])
    if not is_loaded(warehouse, request["db_id"]):
        print('BIRD_SPARK_RESULT={"rows":null,"error":"database_missing"}')
        return
    _read_once(
        sorted(p for p in (warehouse / request["db_id"]).rglob("*") if p.is_file()),
        time.monotonic() + _DATABASE_READ_TIMEOUT_S,
    )
    # Keep the writable Spark catalog in the worker workspace; loaded Parquet stays read-only.
    spark = spark_session(Path.cwd())
    spark.sparkContext.setLogLevel("ERROR")
    session = _register_database(spark, request["db_id"], warehouse / request["db_id"])

    async def execute_prediction():
        try:
            return await execute_spark_async(
                session, request["pred_sql"], asyncio.Semaphore(1), request["timeout_s"], raise_on_timeout=True
            )
        finally:
            # Stop Spark before asyncio.run waits for its executor threads. Cancellation alone
            # cannot release a collect() blocked in the JVM.
            session.sparkContext.stop()

    try:
        rows = asyncio.run(execute_prediction())
        error = None if rows is not None else "pred_sql_error"
    except asyncio.TimeoutError:
        rows, error = None, "pred_sql_timeout"
    try:
        encoded_rows = None if rows is None else encode_prediction_rows(rows)
    except TypeError:
        # Spark arrays, maps and structs cannot match SQLite scalar gold values. Reject the
        # prediction without turning an unsupported model result into a worker failure.
        encoded_rows, error = None, "pred_sql_error"
    print("BIRD_SPARK_RESULT=" + json.dumps({"rows": encoded_rows, "error": error}))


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
    if sys.argv[1:] == ["--spark-worker"]:
        _spark_worker()
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
