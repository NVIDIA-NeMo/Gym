# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execution-based evaluation utilities for BIRD text-to-SQL.

Mirrors the official BIRD eval (DAMO-ConvAI): execute both predicted and
ground-truth SQL against the per-db_id SQLite file, compare result sets via
``set(predicted) == set(ground_truth)``.

SQL execution uses ``asyncio.to_thread`` rather than Ray remote tasks.
When this resource server runs alongside a Ray-coordinated multi-node DP
vLLM (``gym env start`` attaches to the same Ray cluster), the vLLM engines
consume the Ray slots and ``@ray.remote`` sqlite tasks sit in the scheduler
queue past the per-query timeout, get cancelled, and every rollout reports
``gold_execution_error``. SQLite queries are fast and self-contained — no
reason to cross process boundaries; run them in the asyncio event loop's
default thread pool under a semaphore for bounded concurrency.
"""

import asyncio
import contextlib
import datetime
import decimal
import sqlite3
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Optional


ResultRow = tuple[Any, ...]
ResultSet = list[ResultRow]


# Extra time the outer ``wait_for`` allows beyond ``timeout_s``; see ``execute_sqlite_async``.
_OUTER_TIMEOUT_BUFFER_S = 10.0
# How many SQLite VM instructions run between progress-handler checks.
_PROGRESS_HANDLER_INTERVAL = 1000


def _deny_other_files(action: int, *_details: Any) -> int:
    """SQLite authorizer: refuse ``ATTACH`` and ``DETACH``, and with them ``VACUUM INTO``, which open or create
    files other than the task's database."""
    return sqlite3.SQLITE_DENY if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH) else sqlite3.SQLITE_OK


def execute_sqlite(db_path: Path, sql: str, timeout_s: Optional[float] = None) -> Optional[ResultSet]:
    """Execute SQL against a SQLite database file and return all rows.

    Returns ``None`` if execution raises (syntax error, missing table, etc.) or the statement has no result set
    (``BEGIN``, ``PRAGMA x = y``): there is nothing to compare, and it must not pass as a query that returned no rows.

    When ``timeout_s`` is given, a SQLite progress handler aborts the query from *inside* SQLite once it has
    been running that long, and ``TimeoutError`` is raised (distinct from the ``None`` returned for query errors).
    The clock starts when this function starts executing in its thread, so time spent queued for a worker does
    not count. An outer ``asyncio.wait_for`` alone only stops *waiting*: the blocking call keeps running and
    keeps occupying a thread-pool worker, so later queries queue behind it and spuriously time out.

    The file is opened read-only. The databases are shared by every rollout, so a model statement that writes
    (``DROP TABLE``, ``DELETE``, ...) must not change them: it fails like any other failing query, and a file that
    does not exist is an error rather than a new empty database. It also keeps a database that is a file of a
    container image where it is: opened for writing, an overlay filesystem first copies the whole file into the
    container's writable layer. No other file can be attached or created either (see ``_deny_other_files``).
    """
    # `with sqlite3.connect(...)` only commits/rolls back; it does not close the connection, so close explicitly.
    conn = None
    timed_out = False
    try:
        conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
        conn.set_authorizer(_deny_other_files)
        conn.text_factory = lambda b: b.decode(errors="ignore")
        if timeout_s is not None:
            start = time.monotonic()

            def abort_if_timed_out() -> int:
                nonlocal timed_out
                timed_out = time.monotonic() - start > timeout_s
                return int(timed_out)

            conn.set_progress_handler(abort_if_timed_out, _PROGRESS_HANDLER_INTERVAL)
        cur = conn.cursor()
        cur.execute(sql)
        if cur.description is None:
            return None
        return cur.fetchall()
    except Exception:
        if timed_out:
            raise TimeoutError(f"SQLite query exceeded {timeout_s}s") from None
        return None
    finally:
        if conn is not None:
            conn.close()


async def execute_sqlite_async(
    db_path: Path,
    sql: str,
    semaphore: asyncio.Semaphore,
    timeout_s: float = 30.0,
    raise_on_timeout: bool = False,
) -> ResultSet | None:
    """Execute SQL asynchronously in a worker thread, bounded by semaphore.

    Returns ``None`` on timeout (unless ``raise_on_timeout`` is True) or query exception.

    ``timeout_s`` is enforced inside the query by ``execute_sqlite`` so a timed-out query frees its thread
    before the semaphore is released. The outer deadline is only a backstop with an extra
    ``_OUTER_TIMEOUT_BUFFER_S``: the progress handler checks elapsed time periodically and may fire slightly
    after the deadline, and the inner timeout must win so that no query is left running in the background.
    Both deadlines start when a worker thread starts the query, so time queued for a thread does not count.

    A caller cancelled before a thread starts the query never runs it. One cancelled after keeps its semaphore
    slot until the thread finishes, so the slot is not handed to a new query while SQLite is still busy.
    """
    async with semaphore:
        loop = asyncio.get_running_loop()
        began = asyncio.Event()
        lock = threading.Lock()
        state = {"abandoned": False, "began": False}

        def run() -> ResultSet | None:
            with lock:
                if state["abandoned"]:
                    return None
                state["began"] = True
            loop.call_soon_threadsafe(began.set)
            return execute_sqlite(db_path, sql, timeout_s)

        work = loop.run_in_executor(None, run)
        try:
            await began.wait()
            done, _ = await asyncio.wait({work}, timeout=timeout_s + _OUTER_TIMEOUT_BUFFER_S)
        except asyncio.CancelledError:
            with lock:
                state["abandoned"] = True
                began_running = state["began"]
            if began_running:
                await _wait_through_cancellation(work)
            raise
        if not done:
            if raise_on_timeout:
                raise asyncio.TimeoutError
            return None
        try:
            return work.result()
        except TimeoutError:
            if raise_on_timeout:
                raise asyncio.TimeoutError from None
            return None


async def _wait_through_cancellation(work: asyncio.Future[Any]) -> None:
    """Wait until ``work`` finishes, also when cancelled again while waiting; the caller re-raises the cancel."""
    while not work.done():
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait({work})
    if not work.cancelled():
        work.exception()  # retrieved, so an error the cancelled caller no longer needs is not logged


def result_sets_match(gold: ResultSet, pred: ResultSet) -> bool:
    """BIRD's result-set comparison: unordered set equality over tuple rows."""
    try:
        return set(gold) == set(pred)
    except TypeError:
        # Rows may contain unhashable types (bytes, lists) — fall back to sorted lists.
        try:
            return sorted(map(repr, gold)) == sorted(map(repr, pred))
        except Exception:
            return False


def normalize_rows(rows: list[tuple[Any, ...]]) -> ResultSet:
    """Make engine-specific Python types comparable: floats/decimals rounded, dates stringified, bytes decoded."""

    def norm(value: Any) -> Any:
        if isinstance(value, (float, decimal.Decimal)):
            return round(float(value), 6)
        if isinstance(value, (datetime.date, datetime.datetime)):
            return str(value)
        if isinstance(value, bytes):
            return value.decode(errors="replace")
        return value

    return [tuple(norm(v) for v in row) for row in rows]


class SparkUnavailableError(RuntimeError):
    """The Spark session cannot run any query (for example its JVM exited), as opposed to one query failing.

    The model's answer was never measured, so this is a verifier failure and must not be scored as a wrong answer.
    """


def _spark_is_alive(session: Any) -> bool:
    try:
        session.sql("SELECT 1").collect()
        return True
    except Exception:
        return False


def execute_spark(session: Any, sql: str, job_group: str) -> Optional[ResultSet]:
    """Execute a single read-only query on a Spark session and return all rows.

    Returns ``None`` if the query itself fails or ``sql`` is not exactly one query (``SELECT``/``WITH``/set
    operation): the Spark warehouse is shared by every rollout, so DDL/DML from a model must never run. Raises
    ``SparkUnavailableError`` if the query failed and a trivial ``SELECT 1`` fails too, i.e. Spark itself is down.
    """
    import sqlglot
    from sqlglot import exp

    try:
        statements = sqlglot.parse(sql, read="spark")
        if len(statements) != 1 or not isinstance(statements[0], exp.Query):
            return None
        session.sparkContext.setJobGroup(job_group, sql[:200], interruptOnCancel=True)
        return normalize_rows([tuple(row) for row in session.sql(sql.strip().rstrip(";")).collect()])
    except Exception as e:
        if not _spark_is_alive(session):
            raise SparkUnavailableError("The Spark session cannot run queries (did its JVM exit?)") from e
        return None


async def execute_spark_async(
    session: Any,
    sql: str,
    semaphore: asyncio.Semaphore,
    timeout_s: float = 30.0,
    raise_on_timeout: bool = False,
) -> Optional[ResultSet]:
    """Execute SQL on Spark in a worker thread, bounded by semaphore.

    Returns ``None`` on timeout (unless ``raise_on_timeout`` is True) or query exception. On timeout the Spark job
    group is cancelled; ``asyncio.wait_for`` alone would leave the job running.
    """
    async with semaphore:
        job_group = uuid.uuid4().hex
        try:
            return await asyncio.wait_for(asyncio.to_thread(execute_spark, session, sql, job_group), timeout=timeout_s)
        except asyncio.TimeoutError:
            session.sparkContext.cancelJobGroup(job_group)
            if raise_on_timeout:
                raise
            return None


# SQLSTATE classes that mean the server or connection failed, not the query: connection exception, insufficient
# resources, operator intervention (except 57014, a statement timeout), system error, internal error.
_POSTGRES_INFRA_SQLSTATE_CLASSES = ("08", "53", "57", "58", "XX")


class PostgresPool:
    """The grader's PostgreSQL connections: one pool of ``size`` connections per resources-server process.

    Connections are opened once and reused, so a grade pays no connection setup (a server process forked per
    connection, plus SCRAM authentication), and one process never holds more than ``size`` server connections. Size it
    to the server's ``max_concurrency``: a grade holding the semaphore then always finds a free connection, and grades
    queue in the semaphore as they did before pooling. Every transaction starts ``BEGIN READ ONLY``, which also holds
    behind a transaction-mode pooler such as PgBouncer.

    The pool opens on first use because psycopg's pool needs a running event loop. Waiting longer than ``timeout_s``
    to open it or to get a connection raises: the server is unreachable or full, which is not the model's mistake.
    """

    def __init__(self, dsn: str, size: int, timeout_s: float = 30.0) -> None:
        import psycopg_pool  # noqa: F401 - imported here so a missing install fails startup, not every grade

        self.dsn = dsn
        self.size = size
        self.timeout_s = timeout_s
        self._pool: Any = None
        self._lock = asyncio.Lock()

    async def _open(self) -> Any:
        import psycopg
        from psycopg_pool import AsyncConnectionPool

        async def read_only(conn: psycopg.AsyncConnection) -> None:
            await conn.set_read_only(True)

        async with self._lock:
            if self._pool is None:
                # Connect once first, so a wrong DSN or an unreachable server raises its own error now rather than a
                # PoolTimeout after the pool has retried for ``timeout_s``.
                await (await psycopg.AsyncConnection.connect(self.dsn)).close()
                pool = AsyncConnectionPool(
                    self.dsn,
                    min_size=self.size,
                    max_size=self.size,
                    open=False,
                    configure=read_only,
                    check=AsyncConnectionPool.check_connection,  # replaces connections a server restart broke
                    timeout=self.timeout_s,
                    name="bird_sql",
                )
                try:
                    await pool.open(wait=True, timeout=self.timeout_s)
                except BaseException:
                    await pool.close()
                    raise
                self._pool = pool
        return self._pool

    @contextlib.asynccontextmanager
    async def connection(self) -> AsyncIterator[Any]:
        pool = self._pool or await self._open()
        async with pool.connection() as conn:
            yield conn

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


async def _run_postgres(conn: Any, db_id: str, sql: str, timeout_s: float) -> Optional[ResultSet]:
    """Run one query as a single prepared statement in a read-only transaction with ``search_path`` set to ``db_id``.

    A prepared statement cannot hold more than one command, so ``COMMIT; ...`` cannot leave the read-only
    transaction. The server's ``statement_timeout`` raises ``TimeoutError``; any other error caused by the query
    returns ``None``, including a result psycopg cannot convert (``'infinity'::date`` has no Python date). Connection
    and server failures raise, so they are not scored as the model's mistake.

    The transaction always rolls back: the connection goes back to the pool and serves other rollouts, so nothing the
    query sets (``SET TimeZone``, ``set_config(..., false)``) may outlive it.

    Parallel query is off: a parallel float ``SUM`` adds in a different order on every run (BIRD dev id 1476 gave 10
    different values in 10 runs), which would make the same answer pass or fail at random. It also keeps one rollout
    from taking several cores while hundreds run at once.
    """
    import psycopg

    try:
        async with conn.transaction(force_rollback=True):
            await conn.execute(
                "SELECT set_config('statement_timeout', %s, true), set_config('search_path', %s, true),"
                " set_config('max_parallel_workers_per_gather', '0', true)",
                (f"{int(timeout_s * 1000)}ms", psycopg.sql.Identifier(db_id).as_string(conn)),
            )
            cur = await conn.execute(sql, prepare=True)
            if cur.description is None:  # e.g. SET: no result set to compare
                return None
            return normalize_rows(await cur.fetchall())
    except psycopg.errors.QueryCanceled:
        raise TimeoutError(f"PostgreSQL query exceeded {timeout_s}s") from None
    except psycopg.Error as e:
        # psycopg's own errors carry no SQLSTATE: a lost or closed connection raises, and anything else (a DataError
        # for a value it cannot convert) is the query's. Server errors raise only for the infrastructure classes,
        # since OperationalError also covers query faults such as 54001 statement_too_complex.
        if e.sqlstate is None:
            if isinstance(e, (psycopg.OperationalError, psycopg.InterfaceError)):
                raise
        elif e.sqlstate[:2] in _POSTGRES_INFRA_SQLSTATE_CLASSES:
            raise
        return None
    except asyncio.CancelledError:
        # The backstop fired: stop the server-side query and close the connection, which may still be mid-query, so
        # the pool replaces it rather than handing it to the next grade.
        if not conn.closed:
            await conn.cancel_safe()
            await conn.close()
        raise


async def execute_postgres_async(
    pool: PostgresPool,
    db_id: str,
    sql: str,
    semaphore: asyncio.Semaphore,
    timeout_s: float = 30.0,
    raise_on_timeout: bool = False,
) -> Optional[ResultSet]:
    """Execute SQL on PostgreSQL schema ``db_id`` on a pooled connection, bounded by semaphore.

    Returns ``None`` on timeout (unless ``raise_on_timeout`` is True) or query error. ``timeout_s`` is enforced by the
    server (``statement_timeout``); the outer ``wait_for`` is a backstop that also cancels the server-side query. The
    connection is taken before the backstop starts, so time spent waiting for one never counts against the query.
    """
    async with semaphore, pool.connection() as conn:
        try:
            return await asyncio.wait_for(
                _run_postgres(conn, db_id, sql, timeout_s), timeout=timeout_s + _OUTER_TIMEOUT_BUFFER_S
            )
        except (asyncio.TimeoutError, TimeoutError):
            if raise_on_timeout:
                raise asyncio.TimeoutError from None
            return None


# MySQL errors that mean the server or connection failed, not the query: every client-side error (2000-2999) and the
# server's out-of-resources, connection-limit and shutdown errors.
_MYSQL_INFRA_ERRNOS = {
    1037,
    1038,
    1040,
    1041,
    1053,
    1077,
    1081,
    1129,
    1130,
    1152,
    1153,
    1154,
    1155,
    1156,
    1157,
    1158,
    1159,
    1160,
    1161,
    1203,
    1226,
}
_MYSQL_TIMEOUT_ERRNO = 3024  # max_execution_time exceeded


def _run_mysql(dsn: str, db_id: str, sql: str, timeout_s: float) -> Optional[ResultSet]:
    """Run one query on MySQL database ``db_id`` in a read-only transaction with a server-side time limit.

    The connection does not allow multiple statements, so ``COMMIT; ...`` is a syntax error rather than a way out of
    the read-only transaction. ``max_execution_time`` (SELECT only, which is all the read-only user can run) raises
    ``TimeoutError``; any other error caused by the query returns ``None``. Connection and server failures raise, so
    they are not scored as the model's mistake. ``read_timeout`` ends the worker thread if the server stops answering.
    """
    import pymysql

    from resources_servers.bird_sql.setup_bird_mysql import connect

    conn = connect(dsn, database=db_id, autocommit=False, read_timeout=int(timeout_s + _OUTER_TIMEOUT_BUFFER_S))
    try:
        with conn.cursor() as cur:
            cur.execute("SET SESSION max_execution_time = %s", (int(timeout_s * 1000),))
            cur.execute("START TRANSACTION READ ONLY")
            try:
                cur.execute(sql)
            except pymysql.err.MySQLError as e:
                errno = e.args[0] if e.args and isinstance(e.args[0], int) else None
                if errno == _MYSQL_TIMEOUT_ERRNO:
                    raise TimeoutError(f"MySQL query exceeded {timeout_s}s") from None
                if errno is None or 2000 <= errno < 3000 or errno in _MYSQL_INFRA_ERRNOS:
                    raise
                return None
            if cur.description is None:  # e.g. SET: no result set to compare
                return None
            return normalize_rows(list(cur.fetchall()))
    finally:
        try:
            conn.rollback()
        finally:
            conn.close()


async def execute_mysql_async(
    dsn: str,
    db_id: str,
    sql: str,
    semaphore: asyncio.Semaphore,
    timeout_s: float = 30.0,
    raise_on_timeout: bool = False,
) -> Optional[ResultSet]:
    """Execute SQL on MySQL database ``db_id`` in a worker thread, bounded by semaphore.

    Returns ``None`` on timeout (unless ``raise_on_timeout`` is True) or query error. ``timeout_s`` is enforced by the
    server (``max_execution_time``); the outer ``wait_for`` is a backstop.
    """
    async with semaphore:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_run_mysql, dsn, db_id, sql, timeout_s), timeout=timeout_s + _OUTER_TIMEOUT_BUFFER_S
            )
        except (asyncio.TimeoutError, TimeoutError):
            if raise_on_timeout:
                raise asyncio.TimeoutError from None
            return None


Runner = Callable[[str], Awaitable[Optional[ResultSet]]]


# Bytes of gold result sets one ``GoldResultCache`` keeps, counted by ``_result_bytes``.
GOLD_CACHE_MAX_BYTES = 64 * 1024 * 1024

GoldKey = tuple[str, str]


def _result_bytes(rows: ResultSet) -> int:
    """Memory a result set holds: the list, its row tuples and their values."""
    return sys.getsizeof(rows) + sum(sys.getsizeof(row) + sum(map(sys.getsizeof, row)) for row in rows)


class _GoldRun:
    def __init__(self, task: asyncio.Task[ResultSet | None]) -> None:
        self.task = task
        self.waiters = 0


class GoldResultCache:
    """One gold run per ``(database, gold SQL)``: the repeats of a task share it, also while it runs.

    A gold timeout or error goes to the repeat that started that run. A repeat that was waiting on it runs the gold
    once more for the others, so each repeat starts at most one run. A run that every waiting repeat has left is
    cancelled: if it is still queued, it never starts.

    Finished result sets are kept up to ``max_bytes``, least recently used first out. A larger one goes only to the
    repeats waiting on its run. Callers pass no cache for a gold query whose result can change
    (``gold_results.result_can_change``).
    """

    def __init__(self, max_bytes: int = GOLD_CACHE_MAX_BYTES) -> None:
        self._max_bytes = max_bytes
        self._bytes = 0
        self._results: OrderedDict[GoldKey, tuple[ResultSet, int]] = OrderedDict()
        self._running: dict[GoldKey, _GoldRun] = {}

    async def get(self, key: GoldKey, run: Callable[[], Awaitable[ResultSet | None]]) -> ResultSet | None:
        while True:
            if key in self._results:
                self._results.move_to_end(key)
                return self._results[key][0]
            entry = self._running.get(key)
            started_here = entry is None
            if entry is None:
                entry = self._running[key] = _GoldRun(asyncio.ensure_future(self._run(key, run)))
            entry.waiters += 1
            try:
                # Shielded: a cancelled repeat must not cancel the gold run that other repeats wait on.
                rows = await asyncio.shield(entry.task)
            except asyncio.CancelledError:
                if entry.waiters == 1 and not entry.task.done():
                    entry.task.cancel()
                    if self._running.get(key) is entry:
                        del self._running[key]
                raise
            except TimeoutError:
                if started_here:
                    raise
                continue
            finally:
                entry.waiters -= 1
            if rows is not None or started_here:
                return rows

    async def _run(self, key: GoldKey, run: Callable[[], Awaitable[ResultSet | None]]) -> ResultSet | None:
        try:
            rows = await run()
            if rows is not None:
                self._keep(key, rows)
            return rows
        finally:
            if self._running.get(key) is not None and self._running[key].task is asyncio.current_task():
                del self._running[key]

    def _keep(self, key: GoldKey, rows: ResultSet) -> None:
        size = _result_bytes(rows)
        if size > self._max_bytes:
            return
        self._results[key] = (rows, size)
        self._bytes += size
        while self._bytes > self._max_bytes:
            _, (_, evicted) = self._results.popitem(last=False)
            self._bytes -= evicted


async def _compare(
    run_gold: Runner,
    run_pred: Runner,
    gold_sql: str,
    pred_sql: str,
    *,
    gold_cache: GoldResultCache | None = None,
    gold_key: GoldKey | None = None,
) -> tuple[bool, Optional[ResultSet], Optional[ResultSet], Optional[str]]:
    """Run gold then pred (runners raise ``asyncio.TimeoutError`` on timeout) and compare.

    With ``gold_cache``, the gold runs once per ``gold_key`` and its result serves every later call.
    """
    try:
        if gold_cache is not None and gold_key is not None:
            gold_rows = await gold_cache.get(gold_key, lambda: run_gold(gold_sql))
        else:
            gold_rows = await run_gold(gold_sql)
    except asyncio.TimeoutError:
        return False, None, None, "gold_sql_timeout"
    if gold_rows is None:
        return False, None, None, "gold_sql_error"

    try:
        pred_rows = await run_pred(pred_sql)
    except asyncio.TimeoutError:
        return False, gold_rows, None, "pred_sql_timeout"
    if pred_rows is None:
        return False, gold_rows, None, "pred_sql_error"

    return result_sets_match(gold_rows, pred_rows), gold_rows, pred_rows, None


def _known_rows(rows: ResultSet) -> Runner:
    """A gold runner for a result that is already known, so the gold query is not run again."""

    async def run(_sql: str) -> Optional[ResultSet]:
        return rows

    return run


def _gold_budget(timeout_s: float, gold_timeout_s: float | None) -> float:
    return timeout_s if gold_timeout_s is None else gold_timeout_s


async def execute_and_compare(
    db_path: Path,
    gold_sql: str,
    pred_sql: str,
    semaphore: asyncio.Semaphore,
    timeout_s: float = 30.0,
    gold_rows: Optional[ResultSet] = None,
    *,
    gold_timeout_s: float | None = None,
    gold_cache: GoldResultCache | None = None,
) -> tuple[bool, Optional[ResultSet], Optional[ResultSet], Optional[str]]:
    """Execute both queries on SQLite and compare. Returns (match, gold, pred, error_tag).

    ``gold_rows`` is the gold query's result on SQLite when it is already known (the rows ``execute_sqlite``
    returned for it): only the model's query runs then. The Spark and PostgreSQL variants take it the same way.
    ``gold_timeout_s`` (default ``timeout_s``) bounds the gold query only, and ``gold_cache`` runs it once per
    database and query; the Spark, PostgreSQL and MySQL variants take both the same way.
    """

    gold_s = _gold_budget(timeout_s, gold_timeout_s)

    async def run_gold(sql: str) -> Optional[ResultSet]:
        return await execute_sqlite_async(db_path, sql, semaphore, gold_s, raise_on_timeout=True)

    async def run_pred(sql: str) -> Optional[ResultSet]:
        return await execute_sqlite_async(db_path, sql, semaphore, timeout_s, raise_on_timeout=True)

    if gold_rows is not None:
        run_gold = _known_rows(gold_rows)
    return await _compare(
        run_gold, run_pred, gold_sql, pred_sql, gold_cache=gold_cache, gold_key=(str(db_path), gold_sql)
    )


async def execute_and_compare_spark(
    db_path: Path,
    session: Any,
    gold_sql: str,
    pred_sql: str,
    semaphore: asyncio.Semaphore,
    timeout_s: float = 30.0,
    gold_rows: Optional[ResultSet] = None,
    *,
    gold_timeout_s: float | None = None,
    gold_cache: GoldResultCache | None = None,
) -> tuple[bool, Optional[ResultSet], Optional[ResultSet], Optional[str]]:
    """Run the BIRD gold SQL on SQLite and the model's Spark SQL on Spark, then compare. Same return as above.

    No gold transpilation: the gold stays the original SQLite query and only its result set is compared.
    """
    gold_s = _gold_budget(timeout_s, gold_timeout_s)

    async def run_gold(sql: str) -> Optional[ResultSet]:
        rows = await execute_sqlite_async(db_path, sql, semaphore, gold_s, raise_on_timeout=True)
        return None if rows is None else normalize_rows(rows)

    async def run_pred(sql: str) -> Optional[ResultSet]:
        return await execute_spark_async(session, sql, semaphore, timeout_s, raise_on_timeout=True)

    if gold_rows is not None:
        run_gold = _known_rows(normalize_rows(gold_rows))
    return await _compare(
        run_gold, run_pred, gold_sql, pred_sql, gold_cache=gold_cache, gold_key=(str(db_path), gold_sql)
    )


async def execute_and_compare_postgres(
    db_path: Path,
    pool: PostgresPool,
    db_id: str,
    gold_sql: str,
    pred_sql: str,
    semaphore: asyncio.Semaphore,
    timeout_s: float = 30.0,
    gold_rows: Optional[ResultSet] = None,
    gold_on_postgres: bool = False,
    *,
    gold_timeout_s: float | None = None,
    gold_cache: GoldResultCache | None = None,
) -> tuple[bool, Optional[ResultSet], Optional[ResultSet], Optional[str]]:
    """Run the BIRD gold SQL on SQLite and the model's PostgreSQL on PostgreSQL, then compare. Same return as above.

    No gold transpilation: the gold stays the original SQLite query and only its result set is compared. With
    ``gold_on_postgres`` the gold is itself PostgreSQL (a dataset written per dialect) and runs on the same schema as
    the model's SQL. ``gold_rows`` is a SQLite result, so it is not used then.
    """
    gold_s = _gold_budget(timeout_s, gold_timeout_s)

    async def run_gold(sql: str) -> Optional[ResultSet]:
        if gold_on_postgres:
            return await execute_postgres_async(pool, db_id, sql, semaphore, gold_s, raise_on_timeout=True)
        rows = await execute_sqlite_async(db_path, sql, semaphore, gold_s, raise_on_timeout=True)
        return None if rows is None else normalize_rows(rows)

    async def run_pred(sql: str) -> Optional[ResultSet]:
        return await execute_postgres_async(pool, db_id, sql, semaphore, timeout_s, raise_on_timeout=True)

    if gold_rows is not None and not gold_on_postgres:
        run_gold = _known_rows(normalize_rows(gold_rows))
    return await _compare(
        run_gold, run_pred, gold_sql, pred_sql, gold_cache=gold_cache, gold_key=(str(db_path), gold_sql)
    )


async def execute_and_compare_mysql(
    db_path: Path,
    dsn: str,
    db_id: str,
    gold_sql: str,
    pred_sql: str,
    semaphore: asyncio.Semaphore,
    timeout_s: float = 30.0,
    gold_on_mysql: bool = False,
    *,
    gold_timeout_s: float | None = None,
    gold_cache: GoldResultCache | None = None,
) -> tuple[bool, Optional[ResultSet], Optional[ResultSet], Optional[str]]:
    """Run the gold SQL and the model's MySQL, then compare. Same return as above.

    No gold transpilation. With ``gold_on_mysql`` the gold is itself MySQL (a dataset written per dialect) and runs on
    the same database as the model's SQL; otherwise it is the original SQLite query, run on SQLite.
    """
    gold_s = _gold_budget(timeout_s, gold_timeout_s)

    async def run_gold(sql: str) -> Optional[ResultSet]:
        if gold_on_mysql:
            return await execute_mysql_async(dsn, db_id, sql, semaphore, gold_s, raise_on_timeout=True)
        rows = await execute_sqlite_async(db_path, sql, semaphore, gold_s, raise_on_timeout=True)
        return None if rows is None else normalize_rows(rows)

    async def run_pred(sql: str) -> Optional[ResultSet]:
        return await execute_mysql_async(dsn, db_id, sql, semaphore, timeout_s, raise_on_timeout=True)

    return await _compare(
        run_gold, run_pred, gold_sql, pred_sql, gold_cache=gold_cache, gold_key=(str(db_path), gold_sql)
    )
