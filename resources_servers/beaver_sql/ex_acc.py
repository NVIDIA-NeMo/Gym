# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BEAVER's execution accuracy (``ex_acc``): run a query on MySQL, compare two results.

This follows the rule of BEAVER's official evaluator (``eval/utils/ex_acc.py`` in https://github.com/beaverbench/beaver
at 81a2a88a1) and is checked against that file on the same predictions (``benchmarks/beaver/official_check.py``). It
is written for Gym, not copied: the official repository has no license file.

Running a query:

- Each query gets its own connection and 10 seconds, counted on its own thread from the start of the connection to
  the last row read into a ``pandas.DataFrame``. A query that runs longer is a timeout, whatever it then returns (rows,
  an error or a lost connection). The query is then stopped on the server (``KILL QUERY``); the official evaluator
  abandons it, which leaves it loading the server for later queries. Its socket is shut down too if its thread is
  still waiting on the server (``MySqlRunner._settle``).
- A query that fails or times out, like a missing prediction, is an empty result. That holds for the gold query too.
- A failure to reach the data (no server, wrong password, unknown database) is not a result: it raises
  ``MySqlUnavailableError`` so the verifier can mask the row instead of scoring it.

Comparing two results (``results_match``):

- Both empty: a match. One empty: no match.
- Otherwise the rows are built into a ``pandas.DataFrame`` with the result's column names, every cell is converted
  with ``astype(str)`` and stripped, and the two sets of rows must be equal with the same number of columns. Row
  order, duplicate rows and column names don't matter.

The DataFrame step is kept on purpose. pandas infers a column's type from all its values, and that changes the text:
an integer column with a NULL becomes ``5.0`` and ``nan``, and a DATETIME column whose values are all at midnight
prints as dates. Converting each value on its own gives different verdicts in those cases. The pandas major version
matters too (pandas 3 keeps NULL as missing where pandas 2 prints ``None``); this server pins pandas 2, which is what
the official evaluator runs on (its setup is Python 3.10, and pandas 3 needs 3.11).
"""

import asyncio
import logging
import socket
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from resources_servers.beaver_sql.setup_beaver_mysql import connect_mysql, parse_mysql_dsn


logger = logging.getLogger(__name__)

# The official evaluator's limits, in seconds.
QUERY_TIMEOUT_S = 10.0
CONNECTION_TIMEOUT_S = 10

# Any failure to connect means the verifier couldn't reach the data, and so does losing the connection during a query
# (2006, 2013, 2055): the row is masked. Every other error is the query's, scored as an empty result. That includes
# access denied (1044, 1142): the verifier's user may only read, so a query that writes, creates a temporary table or
# uses another database fails, as it would for a read-only user anywhere. It also includes the server running short of
# a resource (sort memory 1038, temporary table space 1114, ...): a runaway query causes those itself. (A gold query
# that errors for any reason is masked by the verifier instead; see app.py.)
_CONNECTION_LOST_ERRNOS = frozenset({2006, 2013, 2055})
# The query was stopped: by our KILL QUERY (1317) or by a server-wide max_execution_time (3024).
_INTERRUPTED_ERRNOS = frozenset({1317, 3024})
_FETCH_CHUNK_ROWS = 10_000
# A result over this size isn't read to the end or compared: it never matches. The largest BEAVER gold result (dw,
# dw_real, neutron) has 622,224 rows. Text and binary cells count by length, other cells as 8 bytes. The row limit is
# low enough to be reached well within the 10 s, at PyMySQL's rate (about half the official driver's), so a huge result
# is stopped in a few seconds, as oversized, rather than running out of time and scoring as an empty one, and doesn't
# hold the server or the verifier while other queries run.
MAX_RESULT_ROWS = 1_000_000
MAX_RESULT_BYTES = 1 << 30
# A KILL connection may take this long to connect, send and read before it's given up on.
_KILL_IO_TIMEOUT_S = 2


class MySqlUnavailableError(RuntimeError):
    """The verifier couldn't reach the data; the row must be masked, not scored."""


@dataclass
class QueryOutcome:
    """A query's result: ``frame`` when ``status`` is ``ok``, else an empty result, unless ``oversized``."""

    status: Literal["ok", "error", "timeout", "missing"]
    frame: pd.DataFrame | None = None
    error: str | None = None
    seconds: float = 0.0
    # Returned more rows than MAX_RESULT_*: a non-empty result that matches nothing. Officially it's compared as a set,
    # so it could match a gold (the largest has 622,224 rows) whose rows equal its distinct rows, as with many repeats
    # of the gold's rows; and an empty gold only if the official driver runs out of time reading it.
    oversized: bool = False

    @property
    def empty(self) -> bool:
        return not self.oversized and (self.frame is None or self.frame.empty)


def missing_prediction() -> QueryOutcome:
    """No query to run: an empty result, as a missing prediction file is officially."""
    return QueryOutcome(status="missing")


def _approx_bytes(rows: list[tuple[Any, ...]]) -> int:
    return sum(len(c) if isinstance(c, (str, bytes, bytearray)) else 8 for row in rows for c in row)


def _rows_as_text(frame: pd.DataFrame) -> list[tuple[Any, ...]]:
    """Every cell as stripped text, typed column by column as pandas inferred it."""
    text = frame.astype(str)
    return [
        tuple(c.strip() if isinstance(c, str) else c for c in row) for row in text.itertuples(index=False, name=None)
    ]


def results_match(gold: QueryOutcome, pred: QueryOutcome) -> bool:
    """BEAVER's comparison: both empty, or equal sets of stripped-text rows with the same number of columns."""
    if gold.oversized or pred.oversized:
        return False
    if gold.empty or pred.empty:
        return gold.empty and pred.empty
    gold_rows, pred_rows = _rows_as_text(gold.frame), _rows_as_text(pred.frame)
    if len(gold_rows[0]) != len(pred_rows[0]):
        return False
    return set(gold_rows) == set(pred_rows)


@dataclass
class _Attempt:
    """State shared between the event loop and the thread running one query. ``started`` and ``ended`` are read on the
    query's own thread, so a busy event loop can't make a fast query look slow. ``finished`` is set when the outcome is
    known, ``done`` once the query's connection is cleaned up too: the outcome is decided on the first, the slot is
    released on the second."""

    notify: Callable[[], None] = lambda: None
    notify_done: Callable[[], None] = lambda: None
    connection_id: int | None = None
    outcome: QueryOutcome | None = None
    unavailable: BaseException | None = None
    started: float | None = None
    ended: float | None = None
    finished: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    # A duplicate of the query's socket, the query's thread's to close, held from before the greeting is read until the
    # outcome is known (from then on the thread no longer waits on that socket). The lock keeps a shutdown from another
    # thread off a descriptor that has been closed and reused, and makes publishing ``connection_id`` atomic with the
    # decision to shut down a connection still opening.
    handle: socket.socket | None = None
    handle_lock: threading.Lock = field(default_factory=threading.Lock)
    shut: bool = False
    # When the runner stops trying to stop this query (time.monotonic()); no KILL for it is started after this (one
    # already opening its connection may still be sent, each wait bounded by _KILL_IO_TIMEOUT_S).
    stop_deadline: float | None = None
    # The cleanup KILL CONNECTION of a query given up on, sent from the stop threads; the slot waits for it.
    deferred_kill: Future | None = None
    kill_queries_tried: int = 0

    def _shut_down_locked(self) -> None:
        if self.handle is not None:
            self.shut = True
            try:
                self.handle.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # already closed by the peer, or never connected

    def shut_down(self) -> None:
        """Shut the query's socket down, so the thread waiting on it gets end-of-file at once. Doesn't wait on the
        network; any thread. ``SHUT_RDWR`` acts on the connection, not on one descriptor, so the driver's own socket is
        cut off too. Does nothing once the query's thread has released the handle, just after the outcome is known."""
        with self.handle_lock:
            self._shut_down_locked()

    @property
    def stop_unconfirmed(self) -> bool:
        """The socket was shut down after the query started: its thread is free, but the server may still run it."""
        return self.shut and self.connection_id is not None

    def shut_down_if_opening(self) -> bool:
        """Shut the socket down if the query hasn't started (no ``connection_id`` yet); return whether it hadn't. The
        query's thread publishes the id under the same lock only if the query wasn't given up on, so a query either
        never starts or has an id to ``KILL``."""
        with self.handle_lock:
            if self.connection_id is not None:
                return False
            self._shut_down_locked()
            return True

    def release_handle(self) -> None:
        with self.handle_lock:
            if self.handle is not None:
                self.handle.close()
                self.handle = None


def _open_socket(host: str, port: int, timeout_s: float) -> socket.socket:
    """A TCP connection to the server, opened as PyMySQL opens one of its own (``Connection.connect``): the same
    options, and on failure the socket closed and the same error, ``OperationalError`` 2003 naming the host."""
    import pymysql

    sock = None
    try:
        sock = socket.create_connection((host, port), timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        return sock
    except BaseException as e:
        if sock is not None:
            sock.close()
        if isinstance(e, OSError):
            exc = pymysql.err.OperationalError(2003, f"Can't connect to MySQL server on {host!r} ({e})")
            exc.original_exception = e
            exc.traceback = traceback.format_exc()
            raise exc
        raise


class MySqlRunner:
    """Runs queries on the BEAVER MySQL server, at most ``max_concurrency`` at a time.

    Each query runs on its own thread, which times it and wakes the event loop when it ends; the loop's own timer only
    decides when to stop waiting. A query keeps its slot until its thread has closed its connection. A timed-out query
    keeps it while ``KILL QUERY`` is repeated, until its thread ends or ``stop_grace_s`` passes, so stopped queries don't
    pile up on the server behind new ones, and one the server can't stop doesn't hold the slot forever. The query's
    socket is shut down when its thread is still waiting on the server: at once while the connection is still opening,
    halfway through ``stop_grace_s`` once the query runs, so the thread can end before the slot is released (see
    ``_settle`` for what this doesn't cover). A request
    cancelled while its query runs stops the query the same way, and a cancellation that arrives while a query is being
    stopped waits for the stop, so the slot is never released early. A string with several statements runs them all, as
    the driver does officially, but only the first result counts, and the connection is killed so the rest can't run on
    unwatched: before it is closed, or, for a query given up on, from the stop threads just after.
    """

    def __init__(
        self,
        dsn: str,
        *,
        password: str | None = None,
        max_concurrency: int = 8,
        timeout_s: float = QUERY_TIMEOUT_S,
        connection_timeout_s: int = CONNECTION_TIMEOUT_S,
    ) -> None:
        self._params = parse_mysql_dsn(dsn, password)
        self._params.pop("database", None)
        self._semaphore = asyncio.Semaphore(max_concurrency)
        # Its own threads for stopping queries, so they never queue behind other work on the default executor.
        self._executor = ThreadPoolExecutor(max_workers=max(4, 2 * max_concurrency), thread_name_prefix="beaver-stop")
        self.timeout_s = timeout_s
        self.connection_timeout_s = connection_timeout_s
        # How long a timed-out query may take to stop before its slot is released anyway.
        self.stop_grace_s = 10.0
        self.kill_failures = 0
        self._clock = time.monotonic

    async def run(self, db_id: str, sql: str) -> QueryOutcome:
        async with self._semaphore:
            loop = asyncio.get_running_loop()
            finished, released = asyncio.Event(), asyncio.Event()

            def setter(event: asyncio.Event) -> Callable[[], None]:
                def notify() -> None:
                    try:
                        loop.call_soon_threadsafe(event.set)
                    except RuntimeError:
                        pass  # the loop has closed: nobody is waiting

                return notify

            attempt = _Attempt(notify=setter(finished), notify_done=setter(released))
            threading.Thread(target=self._execute, args=(db_id, sql, attempt), daemon=True).start()
            try:
                await asyncio.wait_for(finished.wait(), self.timeout_s)
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                # The request went away: stop the query before the slot is released.
                attempt.cancelled.set()
                await self._settle(db_id, attempt, released)
                raise
            timed_out = not attempt.finished.is_set()
            if timed_out:
                attempt.cancelled.set()
            await self._settle(db_id, attempt, released)
            if timed_out:
                if attempt.connection_id is None:
                    # Still connecting after the whole limit: the server is unreachable or overloaded, which says
                    # nothing about the query. (The official evaluator would score this as an empty result.)
                    raise MySqlUnavailableError(
                        f"could not connect to MySQL within {self.timeout_s:g} s: {attempt.unavailable or 'no answer'}"
                    )
                return QueryOutcome(status="timeout", error="timeout", seconds=self.timeout_s)
            seconds = attempt.ended - attempt.started
            if attempt.connection_id is not None and seconds > self.timeout_s:
                # Ended after the limit (the loop was busy when it passed): the official evaluator has already given up
                # on it, whether it then returned rows, failed or lost its connection.
                return QueryOutcome(status="timeout", error="timeout", seconds=seconds)
            if attempt.unavailable is not None:
                raise MySqlUnavailableError(str(attempt.unavailable)) from attempt.unavailable
            outcome = attempt.outcome
            assert outcome is not None
            outcome.seconds = seconds
            return outcome

    def _warn_if_abandoned(self, db_id: str, attempt: _Attempt, done: bool) -> None:
        if not done:
            # The query's thread didn't finish in time (closing its connection hangs, or the KILL CONNECTION of a query
            # that ended by itself does): the slot is released rather than held. Its statement may run on as the
            # read-only user until the server ends it.
            logger.warning(
                "BEAVER query on %s not finished %g s after it ended or was stopped (KILL QUERY tried %d times); "
                "abandoned",
                db_id,
                self.stop_grace_s,
                attempt.kill_queries_tried,
            )
        elif attempt.stop_unconfirmed:
            # The thread was still waiting on the server halfway through the grace period, so its socket was shut down
            # to free it; the slot was held for the whole grace period while KILL QUERY was tried, but nothing confirmed
            # the statement stopped.
            logger.warning(
                "BEAVER query on %s not confirmed stopped within %g s (KILL QUERY tried %d times); its socket was shut "
                "down, and its statement may run on until the server ends it",
                db_id,
                self.stop_grace_s,
                attempt.kill_queries_tried,
            )
        elif attempt.deferred_kill is not None and not attempt.deferred_kill.done():
            # Given up on with rows unread: its KILL CONNECTION, from the stop threads, hadn't ended (or started) by the
            # end of the grace period, so the slot was released without it, as an abandoned thread's would be.
            logger.warning(
                "BEAVER query on %s: its KILL CONNECTION hadn't ended %g s after it was given up on (KILL QUERY tried "
                "%d times); abandoned, and its statement may run on until the server ends it",
                db_id,
                self.stop_grace_s,
                attempt.kill_queries_tried,
            )

    async def _settle(self, db_id: str, attempt: _Attempt, released: asyncio.Event) -> None:
        """Hold the slot until the query's thread is done (its connection closed), for at most ``stop_grace_s``, and
        stop the query meanwhile if it was given up on; then warn if the query was abandoned or not confirmed stopped.

        The time limit is kept here, on the event loop, so a stop that stalls (a ``KILL`` that can't connect) or fails
        can't hold the slot longer, and no KILL for the query is started once it passes (one already opening its
        connection may still be sent). A cancellation meanwhile doesn't cut the wait short: it is raised once the wait
        is over and the warning given.

        A query given up on while its connection is still opening has nothing on the server to stop, so its socket is
        shut down at once: its thread stops waiting on a server that answers a byte at a time or not at all, and the
        slot is released as soon as the thread is done. Once the query runs, ``KILL QUERY`` is started first, and the
        slot isn't released while the server may still run the statement:

        - If the thread is still waiting on the server halfway through ``stop_grace_s`` (the server can't be reached to
          stop it, or stops sending mid-result), the socket is shut down to free the thread. The slot is still held to
          the end of the grace period while ``KILL QUERY`` is repeated, and a warning says the statement may run on.
        - A query given up on that left rows unread has its connection closed and then killed (``KILL CONNECTION``)
          from the stop threads rather than its own, and the slot waits for that KILL, as it waited for the thread
          before; if it hasn't ended by the end of the grace period, the slot is released and a warning says so.

        Not covered: a DNS lookup or TCP connect still under way (there is no socket yet; the thread closes it as soon
        as it has one); the cleanup of a query that ended by itself (a result over the size limit, or several
        statements), whose KILL CONNECTION is bounded per wait, not overall; closing a connection, which has no bound
        of its own; and the stop threads being busy (with KILLs to a server that answers slowly), which can delay or
        skip a KILL QUERY or a deferred KILL CONNECTION: the warnings say how many KILL QUERY were tried, and a
        skipped KILL CONNECTION is logged.
        """
        if attempt.done.is_set():
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.stop_grace_s
        fallback: asyncio.TimerHandle | None = None
        if attempt.cancelled.is_set():
            attempt.stop_deadline = time.monotonic() + self.stop_grace_s
            if not attempt.shut_down_if_opening():
                fallback = loop.call_later(self.stop_grace_s / 2, attempt.shut_down)
            try:
                stopping = loop.run_in_executor(self._executor, self._stop, attempt)
                stopping.add_done_callback(lambda f: f.cancelled() or f.exception())
            except RuntimeError as e:  # the executor has shut down: only the shutdown can end the query's wait
                logger.debug("BEAVER stop not started: %s", e)
        waiter = asyncio.ensure_future(released.wait())
        cancelled: asyncio.CancelledError | None = None
        try:
            while not attempt.done.is_set() and (remaining := deadline - loop.time()) > 0:
                try:
                    await asyncio.wait({waiter}, timeout=remaining)
                except asyncio.CancelledError as e:
                    cancelled = e
            # A deferred KILL CONNECTION: the slot waits for it, as it waited for the thread that used to send it.
            if attempt.done.is_set() and attempt.deferred_kill is not None:
                killed = asyncio.wrap_future(attempt.deferred_kill)
                while not killed.done() and (remaining := deadline - loop.time()) > 0:
                    try:
                        await asyncio.wait({killed}, timeout=remaining)
                    except asyncio.CancelledError as e:
                        cancelled = e
            # Freed by the shutdown, not by the server: hold the slot to the end of the grace period anyway, while
            # _stop repeats KILL QUERY, so a statement still running doesn't have new ones piled up behind it.
            while attempt.done.is_set() and attempt.stop_unconfirmed and (remaining := deadline - loop.time()) > 0:
                try:
                    await asyncio.sleep(remaining)
                except asyncio.CancelledError as e:
                    cancelled = e
        finally:
            waiter.cancel()
            if fallback is not None:
                fallback.cancel()
            self._warn_if_abandoned(db_id, attempt, attempt.done.is_set())
        if cancelled is not None:
            raise cancelled

    def _connect(self, database: str, sock: socket.socket):
        from pymysql.constants import CLIENT
        from pymysql.cursors import SSCursor

        # Unbuffered (SSCursor), so rows are read in chunks as they arrive, and with multi-statement strings
        # allowed: the official driver runs a string with several statements and returns the first result. Each read
        # and write while the connection opens is bounded (connect_mysql), so a server that accepts it and then goes
        # silent frees this thread and its socket within connection_timeout_s of the TCP connect.
        return connect_mysql(
            self.connection_timeout_s,
            sock,
            **self._params,
            database=database,
            charset="utf8mb4",
            client_flag=CLIENT.MULTI_STATEMENTS,
            cursorclass=SSCursor,
        )

    def _execute(self, db_id: str, sql: str, attempt: _Attempt) -> None:
        import pymysql

        attempt.started = self._clock()
        conn = cur = sock = None
        # Set while a result has rows left to read: closing the connection then would leave the query running.
        unread = False
        try:
            try:
                sock = _open_socket(self._params["host"], self._params["port"], self.connection_timeout_s)
                # Held before the greeting is read, so a query given up on can have its socket shut down from here on.
                with attempt.handle_lock:
                    attempt.handle = sock.dup()
                    given_up = attempt.cancelled.is_set()
                if given_up:
                    # Given up on while the TCP connect ran, before there was a socket to shut down.
                    sock.close()
                    return
                # No session settings: the model's SQL sees the server's defaults, as under the official evaluator.
                conn = self._connect(db_id, sock)
                cur = conn.cursor()
            except Exception as e:
                attempt.unavailable = e
                if conn is None and sock is not None:
                    sock.close()
                return
            with attempt.handle_lock:
                # Atomic with _settle's shut_down_if_opening: given up on before this, the query never starts.
                if attempt.cancelled.is_set():
                    # Connected only after the limit: the caller reports the server.
                    return
                attempt.connection_id = conn.thread_id()
            try:
                cur.execute(sql)
                columns, rows = [], []
                if cur.description is not None:
                    columns = [d[0] for d in cur.description]
                    # In chunks, so a timed-out query stops reading a large result (KILL QUERY can't stop the client
                    # reading rows the server has already sent) and memory stays bounded.
                    unread = True
                    size = 0
                    while chunk := cur.fetchmany(_FETCH_CHUNK_ROWS):
                        rows.extend(chunk)
                        size += _approx_bytes(chunk)
                        if attempt.cancelled.is_set():
                            attempt.outcome = QueryOutcome(status="timeout", error="timeout")
                            return
                        if len(rows) > MAX_RESULT_ROWS or size > MAX_RESULT_BYTES:
                            attempt.outcome = QueryOutcome(status="error", error="result too large", oversized=True)
                            return
                    unread = False
                attempt.outcome = QueryOutcome(status="ok", frame=pd.DataFrame(rows, columns=columns))
            except pymysql.err.MySQLError as e:
                errno = e.args[0] if e.args and isinstance(e.args[0], int) else None
                if attempt.cancelled.is_set() or errno in _INTERRUPTED_ERRNOS:
                    attempt.outcome = QueryOutcome(status="timeout", error="timeout")
                elif errno in _CONNECTION_LOST_ERRNOS:
                    attempt.unavailable = e
                else:
                    attempt.outcome = QueryOutcome(status="error", error=f"mysql {errno}")
            except MemoryError as e:
                # The verifier ran out of memory: not the query's fault.
                attempt.unavailable = e
            except Exception as e:
                # Anything else reading the result (an undecodable value, say) fails the query, as it does officially.
                attempt.outcome = QueryOutcome(status="error", error=type(e).__name__)
        finally:
            # The query's time ends here; cleaning up its connection isn't part of it.
            attempt.ended = self._clock()
            attempt.finished.set()
            attempt.notify()
            try:
                # The thread no longer waits on the query's socket: a shutdown from here on would only cut off cleanup.
                attempt.release_handle()
                if conn is not None:
                    if attempt.connection_id is not None and (unread or _more_results_pending(conn)):
                        # Closing with rows unread would leave the query running on the server (a result stopped at
                        # the size limit or the time limit), and statements after the first would run on after close,
                        # unwatched. Killing the connection ends both. For a query given up on, the KILL goes from the
                        # stop threads and the slot waits for it (_settle), so a server that can't take it holds
                        # neither this thread nor the slot past the grace period.
                        if attempt.cancelled.is_set():
                            attempt.deferred_kill = self._kill_later(attempt)
                        if attempt.deferred_kill is None:
                            self._kill(attempt.connection_id, "CONNECTION")
                    try:
                        conn.close()
                    except Exception:
                        pass
                    _discard_unread(conn, cur)
            finally:
                attempt.done.set()
                attempt.notify_done()

    def _stop(self, attempt: _Attempt) -> bool:
        """Stop a query that was given up on (``cancelled``) while it still runs, until ``attempt.stop_deadline``;
        return whether its thread is done. Runs on the runner's own threads; the slot's wait doesn't depend on it.

        ``KILL QUERY`` sent just before the query starts would stop nothing, so it is repeated every second. Each attempt
        is bounded by ``_KILL_IO_TIMEOUT_S`` per wait. The verifier's user may kill its own connections' queries without
        extra privileges. The deadline is the one the slot is held to, set when the query was given up on, so a stop
        that waited for a free stop thread starts no KILL after the slot is released (one already opening its connection
        may still be sent).
        """
        deadline = attempt.stop_deadline or time.monotonic()
        # Repeated while the thread runs, and after a shutdown freed it (the statement may still run on the server).
        while (not attempt.done.is_set() or attempt.stop_unconfirmed) and time.monotonic() < deadline:
            if attempt.cancelled.is_set() and attempt.connection_id is not None:
                attempt.kill_queries_tried += 1
                self._kill(attempt.connection_id, "QUERY")
            wait_s = min(1.0, max(0.0, deadline - time.monotonic()))
            if attempt.done.is_set():
                time.sleep(wait_s)
            else:
                attempt.done.wait(wait_s)
        return attempt.done.is_set()

    def _kill_later(self, attempt: _Attempt) -> Future | None:
        """``KILL CONNECTION`` for a query given up on, from the runner's stop threads, not started if it only gets a
        thread after the query's stop deadline (logged). ``None`` if the stop threads have shut down."""
        deadline = attempt.stop_deadline or time.monotonic() + self.stop_grace_s
        connection_id = attempt.connection_id

        def kill() -> None:
            if time.monotonic() < deadline:
                self._kill(connection_id, "CONNECTION")
            else:
                logger.warning(
                    "BEAVER KILL CONNECTION %s not sent: no stop thread was free before the query's stop deadline",
                    connection_id,
                )

        try:
            return self._executor.submit(kill)
        except RuntimeError as e:  # the executor has shut down
            logger.debug(
                "BEAVER stop threads gone, KILL CONNECTION %s sent from the query's thread: %s", connection_id, e
            )
            return None

    def _kill(self, connection_id: int, what: Literal["QUERY", "CONNECTION"]) -> None:
        try:
            import pymysql

            conn = pymysql.connect(
                **self._params,
                connect_timeout=_KILL_IO_TIMEOUT_S,
                read_timeout=_KILL_IO_TIMEOUT_S,
                write_timeout=_KILL_IO_TIMEOUT_S,
            )
            try:
                conn.cursor().execute(f"KILL {what} {int(connection_id)}")
            finally:
                conn.close()
        except Exception as e:
            # The query may have just finished (1094, unknown thread), or the server is gone.
            self.kill_failures += 1
            logger.debug("BEAVER KILL %s %s failed: %s", what, connection_id, e)


def _discard_unread(conn: Any, cur: Any) -> None:
    """After the connection is closed (and, with rows unread, killed), stop PyMySQL's unbuffered result and cursor from
    reading on when they're garbage-collected: there is nothing left to read, and each would log a traceback
    ("Exception ignored in ..."). Uses PyMySQL attributes (``_result``, ``unbuffered_active``, ``connection``)."""
    try:
        result = getattr(conn, "_result", None)
        if result is not None:
            result.unbuffered_active = False
        if cur is not None:
            cur.connection = None
    except Exception:
        pass


def _more_results_pending(conn: Any) -> bool:
    """Whether the server has more result sets coming on this connection (a string with several statements).

    PyMySQL records it on the connection's current result once its last row has been read.
    """
    try:
        return bool(getattr(getattr(conn, "_result", None), "has_next", False))
    except Exception:
        return False


class CannedRunner:
    """A stand-in for ``MySqlRunner`` that answers each query from a table: ``{sql: (columns, rows) | "error" |
    "timeout" | "unavailable"}``. Used by the verifier fixture and the unit tests."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, str]] = []

    async def run(self, db_id: str, sql: str) -> QueryOutcome:
        self.calls.append((db_id, sql))
        answer = self.answers.get(sql, "error")
        if answer == "unavailable":
            raise MySqlUnavailableError("canned: server unavailable")
        if answer in ("error", "timeout"):
            return QueryOutcome(status=answer, error=answer)
        columns, rows = answer
        return QueryOutcome(status="ok", frame=pd.DataFrame(rows, columns=columns))
