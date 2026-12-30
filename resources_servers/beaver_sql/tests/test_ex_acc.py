# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import datetime as dt
import importlib.util
import os
import socket
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pymysql
import pytest
from pymysql.constants import CLIENT
from pymysql.cursors import SSCursor

from resources_servers.beaver_sql.ex_acc import (
    CannedRunner,
    MySqlRunner,
    MySqlUnavailableError,
    QueryOutcome,
    missing_prediction,
    results_match,
)
from resources_servers.beaver_sql.setup_beaver_mysql import connect_mysql


def _ok(rows: list[tuple], columns: list[str] = None) -> QueryOutcome:
    if columns is None:
        columns = [f"c{i}" for i in range(len(rows[0]))] if rows else ["c0"]
    return QueryOutcome(status="ok", frame=pd.DataFrame(rows, columns=columns))


# (label, gold rows, predicted rows, expected verdict). The last group depends on pandas inferring each column's type
# from all its values, which a value-by-value conversion gets wrong.
CASES = [
    ("identical", [(1, "a")], [(1, "a")], True),
    ("row order", [(1, "a"), (2, "b")], [(2, "b"), (1, "a")], True),
    ("duplicate rows", [(1,)], [(1,), (1,)], True),
    ("column names ignored", [(1,)], [(1,)], True),
    ("decimal trailing zeros", [(Decimal("150.250"),)], [(Decimal("150.25"),)], False),
    ("decimal vs float", [(Decimal("150.25"),)], [(150.25,)], True),
    ("int vs text", [(1,)], [("1",)], True),
    ("whitespace stripped", [(" a",)], [("a ",)], True),
    ("column count", [(1,)], [(1, "x")], False),
    ("extra row", [(1,)], [(1,), (2,)], False),
    ("datetime at midnight vs date", [(dt.datetime(2020, 1, 1),)], [(dt.date(2020, 1, 1),)], True),
    ("datetime at midnight vs date text", [(dt.datetime(2020, 1, 1),)], [("2020-01-01",)], True),
    ("int column with NULL vs float column with NULL", [(5,), (None,)], [(5.0,), (None,)], True),
    ("NULL vs the text None", [("None",)], [(None,)], True),
    ("time vs text", [(dt.timedelta(hours=1),)], [("1:00:00",)], False),
    (
        "datetime column with NULL vs text",
        [(dt.datetime(2020, 1, 1, 3),), (None,)],
        [("2020-01-01 03:00:00",), ("None",)],
        False,
    ),
]


@pytest.mark.parametrize("label,gold,pred,expected", CASES, ids=[c[0] for c in CASES])
def test_results_match(label, gold, pred, expected) -> None:
    assert results_match(_ok(gold), _ok(pred)) is expected


def test_duplicate_column_names() -> None:
    assert results_match(_ok([(1, 1)], ["id", "id"]), _ok([(1, 1)], ["a", "b"]))


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        (_ok([]), missing_prediction(), True),
        (QueryOutcome(status="error"), QueryOutcome(status="timeout"), True),
        (_ok([(1,)]), missing_prediction(), False),
        (QueryOutcome(status="timeout"), _ok([(1,)]), False),
    ],
)
def test_empty_results(gold, pred, expected) -> None:
    assert results_match(gold, pred) is expected


_OFFICIAL = os.environ.get("BEAVER_OFFICIAL_EX_ACC")


@pytest.mark.skipif(not _OFFICIAL, reason="set BEAVER_OFFICIAL_EX_ACC to BEAVER's eval/utils/ex_acc.py to compare")
@pytest.mark.parametrize("label,gold,pred,expected", CASES, ids=[c[0] for c in CASES])
def test_agrees_with_official_evaluator(label, gold, pred, expected) -> None:
    spec = importlib.util.spec_from_file_location("beaver_official_ex_acc", Path(_OFFICIAL))
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    verdict, _ = official.compare_results(_ok(pred).frame, _ok(gold).frame)
    assert verdict is results_match(_ok(gold), _ok(pred)) is expected


def test_canned_runner() -> None:
    runner = CannedRunner({"A": (["x"], [(1,)]), "T": "timeout", "U": "unavailable"})
    assert asyncio.run(runner.run("dw", "A")).frame.shape == (1, 1)
    assert asyncio.run(runner.run("dw", "T")).status == "timeout"
    assert asyncio.run(runner.run("dw", "unknown")).status == "error"
    with pytest.raises(MySqlUnavailableError):
        asyncio.run(runner.run("dw", "U"))
    assert runner.calls == [("dw", "A"), ("dw", "T"), ("dw", "unknown"), ("dw", "U")]


# --- MySqlRunner against a fake driver -------------------------------------------------------------------------------


class _FakeServer:
    """Scripted answers per SQL text: (columns, rows), None (no result set), an Exception, or a float (sleep then
    rows). Records KILL QUERY and KILL CONNECTION targets; ``more_results`` is what a connection reports as still
    pending after its first result (a string with several statements)."""

    def __init__(self, script: dict[str, Any], connect_delay: float = 0.0, connect_error: Exception = None) -> None:
        self.script = script
        self.connect_delay = connect_delay
        self.connect_error = connect_error
        self.fetch_delay = 0.0
        self.executed: list[str] = []
        self.killed: list[int] = []
        self.killed_connections: list[int] = []
        self.more_results = False
        self.connects: list[dict[str, Any]] = []
        self.next_id = 100
        self.lock = threading.Lock()
        self.interrupt = threading.Event()
        # How long closing a connection takes, and when each connection (by id) was opened and closed. Closing a
        # connection with rows still unread takes drain_s more, as a driver may read them all, unless the connection
        # was killed first.
        self.close_delay = 0.0
        self.drain_s = 0.0
        self.opened: dict[int, float] = {}
        self.closed: dict[int, float] = {}

    def connect(self, **params: Any) -> "_FakeConnection":
        self.connects.append(params)
        if self.connect_delay:
            time.sleep(self.connect_delay)
        if self.connect_error is not None:
            raise self.connect_error
        with self.lock:
            self.next_id += 1
            self.opened[self.next_id] = time.monotonic()
            return _FakeConnection(self, self.next_id)


class _FakeResult:
    def __init__(self, server: _FakeServer) -> None:
        self.server = server

    @property
    def has_next(self) -> bool:
        return self.server.more_results


class _FakeConnection:
    def __init__(self, server: _FakeServer, connection_id: int) -> None:
        self.server, self.connection_id = server, connection_id
        self._result = _FakeResult(server)

    def thread_id(self) -> int:
        return self.connection_id

    def cursor(self) -> "_FakeCursor":
        self._cursor = _FakeCursor(self)
        return self._cursor

    def close(self) -> None:
        if self.server.close_delay:
            time.sleep(self.server.close_delay)
        unread = getattr(self, "_cursor", None) is not None and bool(self._cursor._rows)
        if unread and self.connection_id not in self.server.killed_connections:
            time.sleep(self.server.drain_s)
        self.server.closed[self.connection_id] = time.monotonic()


class _FakeCursor:
    def __init__(self, conn: _FakeConnection) -> None:
        self.conn = conn
        self.description = None
        self._rows: list[tuple] = []

    def execute(self, sql: str) -> None:
        server = self.conn.server
        server.executed.append(sql)
        if sql.startswith("KILL CONNECTION"):
            server.killed_connections.append(int(sql.split()[-1]))
            return
        if sql.startswith("KILL QUERY"):
            server.killed.append(int(sql.split()[-1]))
            server.interrupt.set()
            return
        answer = server.script[sql]
        if isinstance(answer, tuple) and answer[0] == "ignores kill":
            time.sleep(answer[1])
            answer = (["x"], [(1,)])
        if isinstance(answer, float):
            if server.interrupt.wait(answer):
                raise pymysql.err.DatabaseError(1317, "Query execution was interrupted")
            answer = (["x"], [(1,)])
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            return
        columns, self._rows = answer
        self.description = [(c,) for c in columns]

    def fetchmany(self, size: int) -> list[tuple]:
        chunk, self._rows = self._rows[:size], self._rows[size:]
        if chunk and self.conn.server.fetch_delay:
            time.sleep(self.conn.server.fetch_delay)
        return chunk


@pytest.fixture
def fake(monkeypatch):
    def install(script: dict[str, Any], **kwargs: Any) -> _FakeServer:
        server = _FakeServer(script, **kwargs)
        monkeypatch.setattr(pymysql, "connect", server.connect)
        return server

    return install


def _run(runner: MySqlRunner, sql: str) -> QueryOutcome:
    return asyncio.run(runner.run("dw", sql))


def test_runner_rows_and_params(fake) -> None:
    server = fake({"Q": (["a", "b"], [(1, "x")]), "SET @x = 1": None})
    runner = MySqlRunner("mysql://reader@db.example:3307/ignored", password="p@ss", max_concurrency=2)
    outcome = _run(runner, "Q")
    assert outcome.status == "ok" and list(outcome.frame.columns) == ["a", "b"] and not outcome.empty
    assert server.connects[0] == {
        "user": "reader",
        "password": "p@ss",
        "host": "db.example",
        "port": 3307,
        "database": "dw",
        # Each read and write while the connection opens is bounded, not only the TCP connect (connect_mysql).
        "connect_timeout": 10,
        "read_timeout": 10,
        "write_timeout": 10,
        "charset": "utf8mb4",
        "client_flag": CLIENT.MULTI_STATEMENTS,
        "cursorclass": SSCursor,
    }
    no_result_set = _run(runner, "SET @x = 1")
    assert no_result_set.status == "ok" and no_result_set.empty
    # Nothing but the model's SQL runs on its connection: no session settings it could observe.
    assert server.executed == ["Q", "SET @x = 1"]


@pytest.mark.parametrize(
    "error,status",
    [
        (pymysql.err.ProgrammingError(1064, "syntax"), "error"),
        (pymysql.err.DatabaseError(3024, "max_execution_time"), "timeout"),
        # Refused because the verifier's user may only read: the query's error, not the server's.
        (pymysql.err.ProgrammingError(1044, "access denied to database"), "error"),
        (pymysql.err.ProgrammingError(1049, "unknown database"), "error"),
        (ValueError("bad value"), "error"),
    ],
)
def test_runner_query_failures(fake, error, status) -> None:
    fake({"Q": error})
    assert _run(MySqlRunner("mysql://r@h"), "Q").status == status


@pytest.mark.parametrize("errno", [1038, 1114, 1037])
def test_runner_server_resource_errors_are_the_query_failure(fake, errno) -> None:
    # A runaway sort or GROUP BY causes these itself; officially they're errors, scored as an empty result.
    fake({"Q": pymysql.err.DatabaseError(errno, "out of sort memory")})
    assert _run(MySqlRunner("mysql://r@h"), "Q").status == "error"


@pytest.mark.parametrize("errno", [2013, 2006])
def test_runner_unavailable_during_query(fake, errno) -> None:
    fake({"Q": pymysql.err.OperationalError(errno, "gone")})
    with pytest.raises(MySqlUnavailableError):
        _run(MySqlRunner("mysql://r@h"), "Q")


def test_runner_unavailable_at_connect(fake) -> None:
    fake({}, connect_error=pymysql.err.InterfaceError(2003, "refused"))
    with pytest.raises(MySqlUnavailableError):
        _run(MySqlRunner("mysql://r@h"), "Q")


def test_runner_timeout_kills_the_query(fake) -> None:
    server = fake({"SLOW": 5.0})
    runner = MySqlRunner("mysql://r@h", timeout_s=0.2)
    start = time.monotonic()
    outcome = _run(runner, "SLOW")
    assert outcome.status == "timeout" and outcome.empty
    assert server.killed and server.killed[0] >= 101
    assert time.monotonic() - start < 3


def test_runner_releases_a_query_the_server_will_not_stop(fake) -> None:
    server = fake({"STUCK": ("ignores kill", 3.0)})
    runner = MySqlRunner("mysql://r@h", timeout_s=0.2)
    runner.stop_grace_s = 0.5
    start = time.monotonic()
    assert _run(runner, "STUCK").status == "timeout"
    assert time.monotonic() - start < 2.0 and server.killed


def test_runner_stops_reading_a_large_result_after_the_limit(fake, monkeypatch) -> None:
    # The server has sent every row; only the client is still reading when the limit passes.
    monkeypatch.setattr("resources_servers.beaver_sql.ex_acc._FETCH_CHUNK_ROWS", 10)
    server = fake({"BIG": (["x"], [(i,) for i in range(1000)])})
    server.fetch_delay = 0.05
    runner = MySqlRunner("mysql://r@h", timeout_s=0.2)
    start = time.monotonic()
    assert _run(runner, "BIG").status == "timeout"
    assert time.monotonic() - start < 2.0


def test_runner_reads_a_result_in_chunks(fake, monkeypatch) -> None:
    monkeypatch.setattr("resources_servers.beaver_sql.ex_acc._FETCH_CHUNK_ROWS", 3)
    fake({"Q": (["x"], [(i,) for i in range(10)])})
    assert _run(MySqlRunner("mysql://r@h"), "Q").frame.shape == (10, 1)


def test_runner_slow_connect_is_unavailable(fake) -> None:
    fake({"Q": (["x"], [(1,)])}, connect_delay=0.5)
    with pytest.raises(MySqlUnavailableError, match="could not connect"):
        _run(MySqlRunner("mysql://r@h", timeout_s=0.2), "Q")


@pytest.mark.parametrize(
    "answer",
    [
        (["x"], [(1,)]),
        pymysql.err.ProgrammingError(1064, "syntax"),
        pymysql.err.OperationalError(2013, "gone"),
    ],
    ids=["rows", "error", "connection lost"],
)
def test_runner_outcome_after_limit_is_a_timeout(fake, answer) -> None:
    # The query's thread saw it end after the limit, though the loop was too busy to stop waiting in time. The official
    # evaluator has given up by then: rows, an error or a lost connection all count as the timeout (a gold query's error
    # would otherwise be masked rather than scored as an empty gold result).
    fake({"Q": answer})
    runner = MySqlRunner("mysql://r@h", timeout_s=5.0)
    clock = iter([0.0, 6.0])
    runner._clock = lambda: next(clock)
    assert _run(runner, "Q").status == "timeout"


def test_runner_connect_failure_after_limit_is_still_unavailable(fake) -> None:
    fake({}, connect_error=pymysql.err.InterfaceError(2003, "refused"))
    runner = MySqlRunner("mysql://r@h", timeout_s=5.0)
    clock = iter([0.0, 6.0])
    runner._clock = lambda: next(clock)
    with pytest.raises(MySqlUnavailableError):
        _run(runner, "Q")


def test_the_slot_is_released_only_after_the_connection_is_closed(fake) -> None:
    # Closing takes longer than the limit: the query still finished in time, and the next one waits for the close.
    server = fake({"Q": (["x"], [(1,)])})
    server.close_delay = 0.5
    runner = MySqlRunner("mysql://r@h", max_concurrency=1, timeout_s=0.3)

    async def scenario():
        first = asyncio.create_task(runner.run("dw", "Q"))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(runner.run("dw", "Q"))
        return await first, await second

    first, second = asyncio.run(scenario())
    assert first.status == second.status == "ok" and first.seconds < 0.3
    # The first query's connection is 101, the second's 102.
    assert server.opened[102] >= server.closed[101]


def test_kill_query_failure_is_ignored(fake, monkeypatch) -> None:
    fake({})

    def refuse(**params: Any):
        raise pymysql.err.InterfaceError(2003, "refused")

    monkeypatch.setattr(pymysql, "connect", refuse)
    runner = MySqlRunner("mysql://r@h")
    runner._kill(7, "QUERY")
    assert runner.kill_failures == 1


def test_runner_verifier_out_of_memory_is_unavailable(fake) -> None:
    fake({"Q": MemoryError()})
    with pytest.raises(MySqlUnavailableError):
        _run(MySqlRunner("mysql://r@h"), "Q")


def test_runner_result_too_large_never_matches(fake, monkeypatch) -> None:
    monkeypatch.setattr("resources_servers.beaver_sql.ex_acc._FETCH_CHUNK_ROWS", 10)
    monkeypatch.setattr("resources_servers.beaver_sql.ex_acc.MAX_RESULT_ROWS", 25)
    fake({"BIG": (["x"], [(i,) for i in range(100)]), "WIDE": (["x"], [("y" * 100 + str(i),) for i in range(5)])})
    big = _run(MySqlRunner("mysql://r@h"), "BIG")
    assert (big.status, big.error, big.empty, big.oversized) == ("error", "result too large", False, True)
    # Officially a huge result is non-empty, so it doesn't match an empty gold result either.
    assert not results_match(QueryOutcome(status="ok", frame=pd.DataFrame([], columns=["x"])), big)
    monkeypatch.setattr("resources_servers.beaver_sql.ex_acc.MAX_RESULT_BYTES", 300)
    assert _run(MySqlRunner("mysql://r@h"), "WIDE").error == "result too large"


def test_repeats_count_toward_the_limit(fake, monkeypatch) -> None:
    # Every row read counts, repeats included, so a huge result stops early as oversized. Officially, comparing sets,
    # many repeats of a gold's rows could match; the README lists this as a departure.
    monkeypatch.setattr("resources_servers.beaver_sql.ex_acc._FETCH_CHUNK_ROWS", 10)
    monkeypatch.setattr("resources_servers.beaver_sql.ex_acc.MAX_RESULT_ROWS", 25)
    fake({"REPEATS": (["x"], [(1,) for _ in range(100)])})
    repeats = _run(MySqlRunner("mysql://r@h"), "REPEATS")
    assert (repeats.status, repeats.oversized) == ("error", True)


def test_cancelled_request_stops_its_query_before_releasing_the_slot(fake) -> None:
    server = fake({"SLOW": 5.0})
    runner = MySqlRunner("mysql://r@h", max_concurrency=1, timeout_s=10.0)

    async def scenario():
        task = asyncio.create_task(runner.run("dw", "SLOW"))
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The query was killed before the slot came back.
        assert server.killed
        start = time.monotonic()
        server.script["FAST"] = (["x"], [(1,)])
        assert (await runner.run("dw", "FAST")).status == "ok"
        assert time.monotonic() - start < 2

    asyncio.run(scenario())


@pytest.mark.parametrize("why", ["result too large", "timed out while reading"])
def test_a_result_left_unread_kills_its_connection_before_close(fake, monkeypatch, why) -> None:
    # Closing a connection with rows unread would read them all (a cartesian product: for ever) while the query runs on
    # the server. The connection is killed first, so the close is quick and the slot comes straight back.
    monkeypatch.setattr("resources_servers.beaver_sql.ex_acc._FETCH_CHUNK_ROWS", 10)
    if why == "result too large":
        monkeypatch.setattr("resources_servers.beaver_sql.ex_acc.MAX_RESULT_ROWS", 25)
    server = fake({"BIG": (["x"], [(i,) for i in range(1000)])})
    server.drain_s = 3.0
    if why == "timed out while reading":
        server.fetch_delay = 0.05
    runner = MySqlRunner("mysql://r@h", timeout_s=0.3)
    start = time.monotonic()
    outcome = _run(runner, "BIG")
    assert outcome.status == ("error" if why == "result too large" else "timeout")
    assert 101 in server.killed_connections and 101 in server.closed
    assert time.monotonic() - start < 1.5


def test_a_stop_that_cannot_start_still_holds_the_slot_until_the_query_ends(fake) -> None:
    # Nothing can send KILL QUERY (the runner's stop threads are gone): the slot is held until the query's thread is
    # done, within the grace period, rather than released at once.
    server = fake({"STUCK": ("ignores kill", 0.8)})
    runner = MySqlRunner("mysql://r@h", max_concurrency=1, timeout_s=0.2)
    runner._executor.shutdown()
    start = time.monotonic()
    assert _run(runner, "STUCK").status == "timeout"
    assert 101 in server.closed and time.monotonic() - start >= 0.7


def test_a_stalled_stop_does_not_hold_the_slot_past_the_grace_period(fake, monkeypatch) -> None:
    # KILL QUERY hangs (say, resolving the host); the slot comes back after stop_grace_s regardless.
    fake({"STUCK": ("ignores kill", 3.0)})
    runner = MySqlRunner("mysql://r@h", timeout_s=0.2)
    runner.stop_grace_s = 0.5
    monkeypatch.setattr(runner, "_kill", lambda connection_id, what: time.sleep(2.0))
    start = time.monotonic()
    assert _run(runner, "STUCK").status == "timeout"
    assert time.monotonic() - start < 1.5


@pytest.mark.parametrize("when", ["running, cancelled twice", "after the limit, while being stopped"])
def test_a_cancellation_during_the_stop_does_not_release_the_slot_early(fake, when) -> None:
    # The server takes a second to stop the query; the request is cancelled meanwhile.
    server = fake({"STUCK": ("ignores kill", 1.0)})
    runner = MySqlRunner("mysql://r@h", max_concurrency=1, timeout_s=10.0 if when.startswith("running") else 0.2)

    async def scenario():
        task = asyncio.create_task(runner.run("dw", "STUCK"))
        if when.startswith("running"):
            await asyncio.sleep(0.2)
            task.cancel()
            await asyncio.sleep(0.1)
            task.cancel()
        else:
            await asyncio.sleep(0.4)
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The slot came back only once the query's own connection (the first opened) was closed.
        assert 101 in server.closed

    asyncio.run(scenario())


def test_kill_connection_is_bounded(fake, monkeypatch) -> None:
    seen = {}

    def connect(**params):
        seen.update(params)
        raise pymysql.err.InterfaceError(2003, "refused")

    monkeypatch.setattr(pymysql, "connect", connect)
    MySqlRunner("mysql://r@h")._kill(7, "QUERY")
    assert seen["read_timeout"] == seen["write_timeout"] == seen["connect_timeout"] == 2


def test_connect_mysql_bounds_only_the_opening(monkeypatch) -> None:
    # The bounds apply while the connection opens, then are cleared, so a query may wait on the server as long as the
    # caller allows (a query_timeout_s above the connection timeout keeps working).
    class Conn:
        _read_timeout = _write_timeout = "unset"

    seen = {}

    def connect(**params):
        seen.update(params)
        return Conn()

    monkeypatch.setattr(pymysql, "connect", connect)
    conn = connect_mysql(3, host="h", user="r")
    assert seen == {"host": "h", "user": "r", "connect_timeout": 3, "read_timeout": 3, "write_timeout": 3}
    assert conn._read_timeout is None and conn._write_timeout is None


def test_pymysql_applies_a_cleared_read_timeout_on_the_next_read() -> None:
    # A guard on the driver, not on connect_mysql: connect_mysql relies on PyMySQL applying _read_timeout to the socket
    # before each read, so a PyMySQL release that stops doing so fails here. A real Connection on a socket pair, left as
    # the opening leaves it (socket bounded at 0.2 s), then cleared: a reply after 0.5 s is read.
    from pymysql.connections import Connection

    conn = Connection(defer_connect=True, read_timeout=0.2)
    client, server = socket.socketpair()
    try:
        client.settimeout(0.2)
        conn._sock, conn._rfile, conn._current_timeout, conn._next_seq_id = client, client.makefile("rb"), 0.2, 0
        conn._read_timeout = None
        threading.Timer(0.5, server.sendall, args=(b"\x01\x00\x00\x00\x07",)).start()  # one packet, payload 0x07
        assert conn._read_packet().get_all_data() == b"\x07"
        assert client.gettimeout() is None
    finally:
        client.close()
        server.close()


class _SilentPeer:
    """A TCP server on 127.0.0.1 that accepts connections and never sends anything, not even a MySQL greeting."""

    def __init__(self) -> None:
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.listener.settimeout(0.05)  # so the acceptor sees ``stopping`` promptly
        self.port = self.listener.getsockname()[1]
        self.accepted: list[socket.socket] = []
        self.stopping = threading.Event()
        self.acceptor = threading.Thread(target=self._accept, daemon=True)
        self.acceptor.start()

    def _accept(self) -> None:
        while not self.stopping.is_set():
            try:
                conn, _ = self.listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            conn.settimeout(None)
            self.accepted.append(conn)

    def wait_accepted(self, count: int, within_s: float) -> int:
        deadline = time.monotonic() + within_s
        while len(self.accepted) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        return len(self.accepted)

    def wait_closed_by_client(self, within_s: float) -> int:
        """How many accepted connections the client closed (the peer reads end-of-file), waiting up to ``within_s``."""
        deadline = time.monotonic() + within_s
        closed: set[int] = set()
        while len(closed) < len(self.accepted) and time.monotonic() < deadline:
            for i, conn in enumerate(self.accepted):
                if i not in closed:
                    conn.settimeout(0.01)
                    try:
                        if conn.recv(1) == b"":
                            closed.add(i)
                    except (TimeoutError, BlockingIOError):
                        pass
        return len(closed)

    def close(self) -> None:
        self.stopping.set()
        self.acceptor.join(timeout=5)
        self.listener.close()
        for conn in self.accepted:
            conn.close()


def test_a_server_that_never_greets_leaves_no_thread_or_socket_behind(caplog, monkeypatch) -> None:
    # Real PyMySQL against a peer that accepts the TCP connection and then says nothing. PyMySQL's connect_timeout
    # covers only the TCP connect; without a bound on the greeting read, each query's thread would wait forever and
    # keep its socket after its slot was released.
    workers: list[threading.Thread] = []

    class RecordingThread(threading.Thread):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if getattr(kwargs.get("target"), "__name__", None) == "_execute":
                workers.append(self)

    monkeypatch.setattr(threading, "Thread", RecordingThread)
    peer = _SilentPeer()
    try:
        runner = MySqlRunner(f"mysql://r@127.0.0.1:{peer.port}", timeout_s=0.3, connection_timeout_s=1)
        runner.stop_grace_s = 3.0
        for _ in range(3):
            with pytest.raises(MySqlUnavailableError):
                _run(runner, "SELECT 1")
        # Each query's thread finished its cleanup within the grace period, so its slot was released only after it had
        # closed its socket (an unfinished thread logs "abandoned").
        assert "abandoned" not in caplog.text
        assert len(workers) == 3
        for worker in workers:
            worker.join(timeout=1)
            assert not worker.is_alive()
        assert peer.wait_accepted(3, within_s=2) == 3
        assert peer.wait_closed_by_client(within_s=2) == 3
    finally:
        peer.close()


def test_a_busy_event_loop_does_not_time_out_a_fast_query(fake) -> None:
    # The query is timed on its own thread: blocking the loop past the limit doesn't turn a 0.05 s query into a timeout.
    fake({"FAST": 0.05})
    runner = MySqlRunner("mysql://r@h", timeout_s=1.0)

    async def scenario():
        task = asyncio.create_task(runner.run("dw", "FAST"))
        await asyncio.sleep(0.01)
        time.sleep(1.5)  # the loop is stuck, as during a large comparison
        return await task

    outcome = asyncio.run(scenario())
    assert outcome.status == "ok" and outcome.seconds < 1.0


def test_several_statements_kill_the_connection_after_the_first_result(fake) -> None:
    server = fake({"SELECT 1; DO SLEEP(60)": (["1"], [(1,)])})
    server.more_results = True
    outcome = _run(MySqlRunner("mysql://r@h"), "SELECT 1; DO SLEEP(60)")
    assert outcome.status == "ok" and outcome.frame.iloc[0, 0] == 1
    # The query's own connection (the first one opened), from a second connection.
    assert server.killed_connections == [101]


def test_one_statement_kills_nothing(fake) -> None:
    server = fake({"Q": (["x"], [(1,)])})
    _run(MySqlRunner("mysql://r@h"), "Q")
    assert server.killed_connections == [] and server.killed == []


@pytest.mark.parametrize("errno", [1049, 1045])
def test_runner_connect_errors_are_unavailable(fake, errno) -> None:
    fake({}, connect_error=pymysql.err.ProgrammingError(errno, "not loaded"))
    with pytest.raises(MySqlUnavailableError):
        _run(MySqlRunner("mysql://r@h"), "Q")
