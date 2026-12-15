# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import concurrent.futures
import datetime
import decimal
import importlib.util
import io
import sqlite3
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.core import (
    VERIFIER_ERROR,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    RequestFailureLog,
)
from nemo_gym.server_runtime import verifier_observability
from nemo_gym.trajectory import VerifierInvocation
from resources_servers.bird_sql.app import (
    BirdSqlResourcesServer,
    BirdSqlResourcesServerConfig,
    BirdSqlVerifyRequest,
    FailureCode,
    extract_sql_from_response,
)
from resources_servers.bird_sql.eval_utils import (
    GoldResultCache,
    SparkUnavailableError,
    _result_bytes,
    execute_and_compare,
    execute_and_compare_spark,
    execute_spark,
    execute_spark_async,
    execute_sqlite,
    execute_sqlite_async,
    normalize_rows,
    result_sets_match,
)
from resources_servers.bird_sql.setup_bird_sql import ensure_bird_sql


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_response(text: str) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="r",
        created_at=0.0,
        model="m",
        object="response",
        output=[
            NeMoGymResponseOutputMessage(
                id="msg",
                content=[NeMoGymResponseOutputText(annotations=[], text=text, type="output_text")],
                role="assistant",
                status="completed",
                type="message",
            )
        ],
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
    )


def _make_verify_request(
    text: str,
    db_id: str = "TestDB",
    gt_sql: str = "SELECT 1",
    difficulty: str = "simple",
    id_: int = 0,
    **kwargs,
) -> BirdSqlVerifyRequest:
    return BirdSqlVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        response=_make_response(text),
        question="test question",
        gt_sql=gt_sql,
        db_id=db_id,
        difficulty=difficulty,
        id=id_,
        **kwargs,
    )


@pytest.fixture
def tiny_db(tmp_path) -> Path:
    """Create a tiny SQLite DB with one table (over the server fixture's empty placeholder, if present)."""
    db_dir = tmp_path / "TestDB"
    db_dir.mkdir(exist_ok=True)
    db = db_dir / "TestDB.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,), (3,)])
    conn.commit()
    conn.close()
    return db


@pytest.fixture
def server_with_mocked_dbs(tmp_path, monkeypatch):
    """Build a BirdSqlResourcesServer whose DB root points at tmp_path (no download).

    ``verify`` refuses to run a query without the database file, so the default ``TestDB`` gets an
    empty placeholder file; tests that mock ``execute_and_compare`` never open it, and ``tiny_db``
    turns it into a real database.
    """
    (tmp_path / "TestDB").mkdir(exist_ok=True)
    (tmp_path / "TestDB" / "TestDB.sqlite").touch()
    monkeypatch.setattr(
        "resources_servers.bird_sql.app.ensure_bird_sql",
        lambda _path: tmp_path,
    )
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1",
        port=20099,
        entrypoint="",
        bird_sql_dir=str(tmp_path),
        max_concurrency=4,
        sql_execution_timeout_s=10.0,
    )
    server = BirdSqlResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    return server


# ---------------------------------------------------------------------------
# extract_sql_from_response
# ---------------------------------------------------------------------------


class TestExtractSqlFromResponse:
    def test_empty_returns_none(self):
        assert extract_sql_from_response("") is None
        assert extract_sql_from_response(None) is None

    def test_no_codeblock_returns_none(self):
        # Raw SQL without ```sql fences is NOT extracted — CODEBLOCK mode only.
        assert extract_sql_from_response("SELECT * FROM t;") is None

    def test_single_codeblock(self):
        text = "Let me think...\n```sql\nSELECT * FROM t\n```"
        assert extract_sql_from_response(text) == "SELECT * FROM t"

    def test_last_codeblock_wins(self):
        text = "```sql\nSELECT 1\n```\nthen\n```sql\nSELECT 2\n```"
        assert extract_sql_from_response(text) == "SELECT 2"

    def test_inline_block_comment_not_stripped(self):
        # SQLite's parser ignores comments natively, so we no longer strip them
        # (stripping was the source of a bug that ate whole SQL statements).
        text = "```sql\nSELECT 1 /* inline */ FROM t\n```"
        assert extract_sql_from_response(text) == "SELECT 1 /* inline */ FROM t"

    def test_line_comment_preserved_on_own_line(self):
        # Only leading/trailing whitespace is trimmed; internal newlines are
        # preserved so a `--` comment can't merge onto the same line as the
        # SQL that follows it (which would silently comment out everything).
        text = "```sql\n-- comment\nSELECT 1 FROM t\n```"
        assert extract_sql_from_response(text) == "-- comment\nSELECT 1 FROM t"

    def test_strips_leading_bold_header(self):
        text = "```sql**Answer** SELECT 1 FROM t```"
        assert extract_sql_from_response(text) == "SELECT 1 FROM t"

    def test_strips_leading_bold_header_preceded_by_whitespace(self):
        # Leading/trailing whitespace is trimmed before the bold-header check,
        # so a newline before ** no longer lets the header escape stripping.
        text = "```sql\n**Answer** SELECT 1 FROM t\n```"
        assert extract_sql_from_response(text) == "SELECT 1 FROM t"

    def test_requires_alpha_inside_block(self):
        # The extraction regex requires at least one a-z letter inside the fenced block.
        text = "```sql\n12345\n```"
        assert extract_sql_from_response(text) is None

    def test_fence_tag_case_insensitive(self):
        # The ```sql fence tag itself is matched case-insensitively, but the
        # captured SQL content's case is left untouched.
        text = "```SQL\nSELECT Name FROM Students\n```"
        assert extract_sql_from_response(text) == "SELECT Name FROM Students"

    def test_fence_tag_requires_word_boundary(self):
        # Case-insensitivity must not also match unrelated tags that merely start with
        # "sql" (```SQLite, ```sqlalchemy, ...).
        assert extract_sql_from_response("```SQLite\nSELECT 1\n```") is None
        assert extract_sql_from_response("```sqlalchemy\nSELECT 1\n```") is None

    def test_unfinished_block_preserves_previous_complete_block(self):
        text = "```sql SELECT 1```\n```sql SELECT 2"
        assert extract_sql_from_response(text) == "SELECT 1"

    def test_letter_requirement_preserves_cross_fence_matching(self):
        text = "```sql 123```\n```sql SELECT 2```"
        assert extract_sql_from_response(text) == "123```\n```sql SELECT 2"

    @pytest.mark.parametrize("content", ["SELECT x " * 100_000, "1 " * 500_000], ids=["letters", "digits"])
    def test_long_unterminated_response(self, content):
        # Generation can exhaust its context before closing a fence. Extraction
        # must not monopolize the resource server's event loop on that response.
        started = time.monotonic()
        assert extract_sql_from_response("```sql\n" + content) is None
        assert time.monotonic() - started < 2


# ---------------------------------------------------------------------------
# result_sets_match
# ---------------------------------------------------------------------------


class TestResultSetsMatch:
    def test_empty_both(self):
        assert result_sets_match([], []) is True

    def test_exact_match(self):
        assert result_sets_match([(1,), (2,)], [(1,), (2,)]) is True

    def test_unordered_match(self):
        assert result_sets_match([(1,), (2,)], [(2,), (1,)]) is True

    def test_duplicate_rows_collapsed(self):
        # BIRD uses set equality — duplicates don't matter.
        assert result_sets_match([(1,), (1,), (2,)], [(1,), (2,)]) is True

    def test_different(self):
        assert result_sets_match([(1,)], [(2,)]) is False

    def test_unhashable_fallback(self):
        # Lists are unhashable — fallback path (sorted repr) must still decide.
        a = [([1, 2],)]
        b = [([1, 2],)]
        assert result_sets_match(a, b) is True

    def test_fallback_failure_returns_false(self):
        # An object whose repr() raises drives both the set() path (unhashable)
        # and the sorted(map(repr, ...)) path (repr raises) to fail,
        # exercising the final "except Exception: return False" arm.
        class _BadRepr:
            __hash__ = None  # unhashable → triggers the TypeError fallback

            def __repr__(self):
                raise RuntimeError("repr boom")

        a = [(_BadRepr(),)]
        b = [(_BadRepr(),)]
        assert result_sets_match(a, b) is False


# ---------------------------------------------------------------------------
# execute_sqlite (sync) against a real DB
# ---------------------------------------------------------------------------


class TestExecuteSqlite:
    def test_returns_rows(self, tiny_db):
        assert execute_sqlite(tiny_db, "SELECT x FROM t ORDER BY x") == [(1,), (2,), (3,)]

    def test_syntax_error_returns_none(self, tiny_db):
        assert execute_sqlite(tiny_db, "SELEC BROKEN") is None

    def test_missing_table_returns_none(self, tiny_db):
        assert execute_sqlite(tiny_db, "SELECT * FROM does_not_exist") is None

    def test_timeout_aborts_runaway_query(self, tiny_db):
        # Infinite recursive CTE: only the in-SQLite progress handler can stop it.
        runaway = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c"
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            execute_sqlite(tiny_db, runaway, timeout_s=0.2)
        assert time.monotonic() - start < 5

    def test_timeout_does_not_affect_fast_or_failing_queries(self, tiny_db):
        assert execute_sqlite(tiny_db, "SELECT x FROM t ORDER BY x", timeout_s=30) == [(1,), (2,), (3,)]

    def test_reads_but_does_not_write(self, tiny_db, tmp_path):
        untouched = tiny_db.read_bytes()
        assert execute_sqlite(tiny_db, "SELECT x FROM t ORDER BY x") == [(1,), (2,), (3,)]
        assert execute_sqlite(tiny_db, "DELETE FROM t") is None
        assert execute_sqlite(tiny_db, "CREATE TABLE u (y INTEGER)") is None
        assert tiny_db.read_bytes() == untouched
        # Nor does it reach another file.
        assert execute_sqlite(tiny_db, f"VACUUM INTO '{tmp_path / 'copy.sqlite'}'") is None
        assert execute_sqlite(tiny_db, f"ATTACH DATABASE '{tmp_path / 'new.sqlite'}' AS other") is None
        assert sorted(p.name for p in tmp_path.iterdir()) == [tiny_db.parent.name]
        assert sorted(p.name for p in tiny_db.parent.iterdir()) == [tiny_db.name]
        # A file that does not exist is an error, not a new empty database.
        assert execute_sqlite(tmp_path / "missing.sqlite", "SELECT 1") is None
        assert not (tmp_path / "missing.sqlite").exists()

    @pytest.mark.parametrize("sql", ["BEGIN", "SAVEPOINT a", "PRAGMA cache_size = 10", "CREATE TEMP TABLE u (y)"])
    def test_a_statement_without_a_result_set_is_an_error_not_an_empty_result(self, tiny_db, sql):
        assert execute_sqlite(tiny_db, sql) is None
        assert execute_sqlite(tiny_db, "SELECT x FROM t WHERE x > 99") == []  # a query without rows still is one

    def test_takes_a_path_with_characters_special_in_a_uri(self, tiny_db, tmp_path):
        odd = tmp_path / "a b?c#d%20" / "db.sqlite"
        odd.parent.mkdir()
        odd.write_bytes(tiny_db.read_bytes())
        assert execute_sqlite(odd, "SELECT count(*) FROM t") == [(3,)]
        assert execute_sqlite(tiny_db, "SELEC BROKEN", timeout_s=30) is None


# ---------------------------------------------------------------------------
# execute_sqlite_async and execute_and_compare (asyncio.to_thread)
# ---------------------------------------------------------------------------


def _mock_execute_sqlite(monkeypatch, gold_result, pred_result):
    """Patch eval_utils.execute_sqlite to return canned results based on SQL string."""
    calls = []

    def fake_execute(db_path, sql, timeout_s=None):
        calls.append(sql)
        return gold_result if "GOLD_SQL" in sql else pred_result

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", fake_execute)
    return calls


@pytest.mark.asyncio
async def test_execute_sqlite_async_success(monkeypatch):
    _mock_execute_sqlite(monkeypatch, gold_result=[(1,)], pred_result=[(1,)])
    sem = asyncio.Semaphore(4)
    rows = await execute_sqlite_async(Path("/x.sqlite"), "SELECT 1 -- PRED", sem, timeout_s=5)
    assert rows == [(1,)]


@pytest.mark.asyncio
async def test_execute_sqlite_async_timeout_backstop(monkeypatch):
    """execute_sqlite is mocked, so the in-SQLite timeout is bypassed and the outer wait_for backstop trips."""

    def slow_execute(db_path, sql, timeout_s=None):
        time.sleep(10)
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", slow_execute)
    monkeypatch.setattr("resources_servers.bird_sql.eval_utils._OUTER_TIMEOUT_BUFFER_S", 0.0)

    sem = asyncio.Semaphore(4)
    rows = await execute_sqlite_async(Path("/x.sqlite"), "SELECT 1", sem, timeout_s=0.05)
    assert rows is None


@pytest.mark.asyncio
async def test_execute_sqlite_async_inner_timeout_frees_thread(tiny_db):
    """A real runaway query is aborted inside SQLite: None by default, TimeoutError with raise_on_timeout."""
    runaway = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c"
    sem = asyncio.Semaphore(1)

    assert await execute_sqlite_async(tiny_db, runaway, sem, timeout_s=0.2) is None
    with pytest.raises(TimeoutError):
        await execute_sqlite_async(tiny_db, runaway, sem, timeout_s=0.2, raise_on_timeout=True)
    # The semaphore (size 1) was released and the thread is free: a normal query still runs.
    assert await execute_sqlite_async(tiny_db, "SELECT x FROM t ORDER BY x", sem, timeout_s=5) == [(1,), (2,), (3,)]


@pytest.mark.asyncio
async def test_execute_and_compare_real_runaway_pred_reports_timeout(tiny_db):
    runaway = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c"
    match, gold, pred, err = await execute_and_compare(
        tiny_db, gold_sql="SELECT x FROM t", pred_sql=runaway, semaphore=asyncio.Semaphore(2), timeout_s=0.2
    )
    assert (match, pred, err) == (False, None, "pred_sql_timeout")
    assert gold == [(1,), (2,), (3,)]


@pytest.mark.asyncio
async def test_execute_and_compare_match(monkeypatch):
    _mock_execute_sqlite(monkeypatch, gold_result=[(1,), (2,)], pred_result=[(2,), (1,)])
    sem = asyncio.Semaphore(4)
    match, gold, pred, err = await execute_and_compare(
        Path("/x.sqlite"), gold_sql="SELECT GOLD_SQL", pred_sql="SELECT 1", semaphore=sem, timeout_s=5
    )
    assert match is True and err is None


@pytest.mark.asyncio
async def test_execute_and_compare_pred_error(monkeypatch):
    _mock_execute_sqlite(monkeypatch, gold_result=[(1,)], pred_result=None)
    sem = asyncio.Semaphore(4)
    match, _gold, pred, err = await execute_and_compare(
        Path("/x.sqlite"), gold_sql="SELECT GOLD_SQL", pred_sql="BROKEN", semaphore=sem, timeout_s=5
    )
    assert match is False and err == "pred_sql_error" and pred is None


@pytest.mark.asyncio
async def test_execute_and_compare_gold_error(monkeypatch):
    _mock_execute_sqlite(monkeypatch, gold_result=None, pred_result=[(1,)])
    sem = asyncio.Semaphore(4)
    match, gold, pred, err = await execute_and_compare(
        Path("/x.sqlite"), gold_sql="SELECT GOLD_SQL", pred_sql="SELECT 1", semaphore=sem, timeout_s=5
    )
    assert match is False and err == "gold_sql_error" and gold is None and pred is None


@pytest.mark.asyncio
async def test_execute_and_compare_pred_timeout(monkeypatch):
    def slow_execute(db_path, sql, timeout_s=None):
        if "SLOW" in sql:
            time.sleep(10)
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", slow_execute)
    monkeypatch.setattr("resources_servers.bird_sql.eval_utils._OUTER_TIMEOUT_BUFFER_S", 0.0)
    sem = asyncio.Semaphore(4)
    match, gold, pred, err = await execute_and_compare(
        Path("/x.sqlite"), gold_sql="SELECT 1", pred_sql="SELECT SLOW", semaphore=sem, timeout_s=0.05
    )
    assert match is False and err == "pred_sql_timeout" and gold == [(1,)] and pred is None


@pytest.mark.asyncio
async def test_execute_and_compare_gold_timeout(monkeypatch):
    def slow_execute(db_path, sql, timeout_s=None):
        if "SLOW" in sql:
            time.sleep(10)
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", slow_execute)
    monkeypatch.setattr("resources_servers.bird_sql.eval_utils._OUTER_TIMEOUT_BUFFER_S", 0.0)
    sem = asyncio.Semaphore(4)
    match, gold, pred, err = await execute_and_compare(
        Path("/x.sqlite"), gold_sql="SELECT SLOW", pred_sql="SELECT 1", semaphore=sem, timeout_s=0.05
    )
    assert match is False and err == "gold_sql_timeout" and gold is None and pred is None


@pytest.mark.asyncio
async def test_gold_cache_runs_gold_once_for_all_repeats(monkeypatch):
    calls = []

    def fake_execute(db_path, sql, timeout_s=None):
        calls.append(sql)
        time.sleep(0.05)
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", fake_execute)
    sem, cache = asyncio.Semaphore(8), GoldResultCache()

    def compare():
        return execute_and_compare(
            Path("/x.sqlite"), gold_sql="GOLD", pred_sql="PRED", semaphore=sem, gold_cache=cache
        )

    # Three repeats at once, then one later: the gold runs once, every prediction runs.
    results = await asyncio.gather(compare(), compare(), compare())
    results.append(await compare())
    assert all(r == (True, [(1,)], [(1,)], None) for r in results)
    assert calls.count("GOLD") == 1 and calls.count("PRED") == 4


@pytest.mark.asyncio
async def test_gold_cache_retries_a_gold_timeout(monkeypatch):
    slow = {"GOLD": True}

    def fake_execute(db_path, sql, timeout_s=None):
        if sql == "GOLD" and slow["GOLD"]:
            raise TimeoutError
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", fake_execute)
    sem, cache = asyncio.Semaphore(4), GoldResultCache()
    kwargs = dict(gold_sql="GOLD", pred_sql="PRED", semaphore=sem, gold_cache=cache)
    assert (await execute_and_compare(Path("/x.sqlite"), **kwargs))[3] == "gold_sql_timeout"
    slow["GOLD"] = False
    assert await execute_and_compare(Path("/x.sqlite"), **kwargs) == (True, [(1,)], [(1,)], None)


@pytest.mark.asyncio
async def test_gold_cache_returns_a_gold_timeout_only_to_the_repeat_that_started_the_run(monkeypatch):
    gold_runs = []

    def fake_execute(db_path, sql, timeout_s=None):
        if sql == "GOLD":
            gold_runs.append(sql)
            time.sleep(0.05)
            if len(gold_runs) == 1:
                raise TimeoutError
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", fake_execute)
    sem, cache = asyncio.Semaphore(8), GoldResultCache()

    def compare():
        return execute_and_compare(
            Path("/x.sqlite"), gold_sql="GOLD", pred_sql="PRED", semaphore=sem, gold_cache=cache
        )

    results = await asyncio.gather(compare(), compare(), compare())
    assert [r[3] for r in results] == ["gold_sql_timeout", None, None]
    assert results[1] == results[2] == (True, [(1,)], [(1,)], None)
    assert len(gold_runs) == 2


@pytest.mark.asyncio
async def test_gold_cache_keeps_running_when_one_waiting_rollout_is_cancelled(monkeypatch):
    gold_started, release_gold = asyncio.Event(), asyncio.Event()
    calls = []

    async def fake_execute_async(db_path, sql, semaphore, timeout_s=30.0, raise_on_timeout=False):
        calls.append(sql)
        if sql == "GOLD":
            gold_started.set()
            await release_gold.wait()
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite_async", fake_execute_async)
    sem, cache = asyncio.Semaphore(4), GoldResultCache()

    def compare():
        return execute_and_compare(
            Path("/x.sqlite"), gold_sql="GOLD", pred_sql="PRED", semaphore=sem, gold_cache=cache
        )

    first = asyncio.ensure_future(compare())
    await gold_started.wait()
    second = asyncio.ensure_future(compare())
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release_gold.set()
    assert await second == (True, [(1,)], [(1,)], None)
    assert calls.count("GOLD") == 1


@pytest.mark.asyncio
async def test_gold_run_whose_only_repeat_is_cancelled_never_starts(monkeypatch):
    calls = []

    def fake_execute(db_path, sql, timeout_s=None):
        calls.append(sql)
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", fake_execute)
    sem, cache = asyncio.Semaphore(1), GoldResultCache()

    def compare(gold):
        return execute_and_compare(Path("/x.sqlite"), gold_sql=gold, pred_sql="PRED", semaphore=sem, gold_cache=cache)

    await sem.acquire()  # hold the only slot
    a = asyncio.ensure_future(compare("GOLD_A"))
    await asyncio.sleep(0.01)
    a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await a
    b = asyncio.ensure_future(compare("GOLD_B"))
    await asyncio.sleep(0.01)
    sem.release()
    assert await b == (True, [(1,)], [(1,)], None)
    assert calls == ["GOLD_B", "PRED"]


@pytest.mark.asyncio
async def test_cancelled_query_keeps_its_slot_until_sqlite_finishes(monkeypatch):
    began, finish = threading.Event(), threading.Event()
    calls = []

    def fake_execute(db_path, sql, timeout_s=None):
        calls.append(sql)
        if sql == "A":
            began.set()
            finish.wait(5)
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", fake_execute)
    sem = asyncio.Semaphore(1)
    a = asyncio.ensure_future(execute_sqlite_async(Path("/x.sqlite"), "A", sem))
    await asyncio.to_thread(began.wait, 5)
    a.cancel()
    b = asyncio.ensure_future(execute_sqlite_async(Path("/x.sqlite"), "B", sem))
    await asyncio.sleep(0.05)
    assert calls == ["A"] and not a.done()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await a
    assert await b == [(1,)] and calls == ["A", "B"]


def test_prediction_time_limit_starts_when_sqlite_runs_it(monkeypatch):
    calls = []

    def fake_execute(db_path, sql, timeout_s=None):
        calls.append(sql)
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", fake_execute)
    monkeypatch.setattr("resources_servers.bird_sql.eval_utils._OUTER_TIMEOUT_BUFFER_S", 0.0)

    async def main():
        # Its own event loop, so the one-thread pool ends with this test.
        loop = asyncio.get_running_loop()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=1))
        busy = threading.Event()
        hold = loop.run_in_executor(None, busy.wait, 5)  # the only worker is busy with a gold query
        compare = asyncio.ensure_future(
            execute_and_compare(
                Path("/x.sqlite"),
                gold_sql="GOLD",
                pred_sql="PRED",
                semaphore=asyncio.Semaphore(4),
                timeout_s=0.25,
                gold_rows=[(1,)],
            )
        )
        await asyncio.sleep(0.5)  # queued past the prediction's time limit
        assert calls == []
        busy.set()
        await hold
        return await compare

    assert asyncio.run(main()) == (True, [(1,)], [(1,)], None)
    assert calls == ["PRED"]


@pytest.mark.asyncio
async def test_gold_cache_keeps_results_within_its_byte_budget():
    runs = []

    def runner(key, delay=0.0):
        async def run():
            runs.append(key)
            await asyncio.sleep(delay)
            return [(key,)]

        return run

    cache = GoldResultCache(max_bytes=_result_bytes([("A",)]))
    assert await cache.get(("db", "A"), runner("A")) == [("A",)]
    assert await cache.get(("db", "A"), runner("A")) == [("A",)]
    assert await cache.get(("db", "B"), runner("B")) == [("B",)]  # evicts A
    assert await cache.get(("db", "A"), runner("A")) == [("A",)]
    assert runs == ["A", "B", "A"]

    # A result over the budget is kept by no one, but the repeats waiting on its run still share it.
    small = GoldResultCache(max_bytes=0)
    runs.clear()
    shared = await asyncio.gather(*(small.get(("db", "C"), runner("C", 0.05)) for _ in range(3)))
    assert shared == [[("C",)]] * 3 and runs == ["C"]
    await small.get(("db", "C"), runner("C"))
    assert runs == ["C", "C"]


@pytest.mark.asyncio
async def test_gold_timeout_applies_to_gold_only(monkeypatch):
    budgets = {}

    def fake_execute(db_path, sql, timeout_s=None):
        budgets[sql] = timeout_s
        return [(1,)]

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", fake_execute)
    await execute_and_compare(
        Path("/x.sqlite"),
        gold_sql="GOLD",
        pred_sql="PRED",
        semaphore=asyncio.Semaphore(4),
        timeout_s=30.0,
        gold_timeout_s=600.0,
    )
    assert budgets == {"GOLD": 600.0, "PRED": 30.0}


# ---------------------------------------------------------------------------
# BirdSqlResourcesServer.verify end-to-end (mock execute_and_compare)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_verify_gold_failure_logged_with_running_totals(server_with_mocked_dbs, monkeypatch, caplog):
    async def fake(**_kw):
        return False, None, None, "gold_sql_timeout"

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fake)

    for _ in range(2):
        await server_with_mocked_dbs.verify(_make_verify_request("```sql\nSELECT 1\n```"))
    messages = [r.getMessage() for r in caplog.records if "gold-sql-timeout on" in r.getMessage()]
    assert len(messages) == 2
    assert "running totals over 2 verified" in messages[-1] and "gold-sql-timeout=2" in messages[-1]


@pytest.mark.asyncio
async def test_verify_no_codeblock_skips_execution(server_with_mocked_dbs, monkeypatch):
    """No ```sql``` block -> hard 0, no execution attempted (no query to run)."""

    async def fail_if_called(**_kw):
        raise AssertionError("execute_and_compare should not be called when no SQL was extracted")

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fail_if_called)

    body = _make_verify_request("the model produced only prose, no SQL fence")
    resp = await server_with_mocked_dbs.verify(body)
    assert resp.reward == 0.0
    assert resp.execution_match is False
    assert resp.had_codeblock is False
    assert resp.extracted_sql is None
    assert resp.failure_reason == FailureCode.NO_SQL_EXTRACTED


@pytest.mark.asyncio
async def test_verify_empty_response_skips_execution(server_with_mocked_dbs, monkeypatch):
    async def fail_if_called(**_kw):
        raise AssertionError("execute_and_compare should not be called when no SQL was extracted")

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fail_if_called)

    body = _make_verify_request("")
    resp = await server_with_mocked_dbs.verify(body)
    assert resp.reward == 0.0
    assert resp.had_codeblock is False
    assert resp.extracted_sql is None
    assert resp.failure_reason == FailureCode.NO_SQL_EXTRACTED


@pytest.mark.asyncio
async def test_verify_match(server_with_mocked_dbs, monkeypatch):
    async def fake(**_kw):
        return True, [(1,)], [(1,)], None

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fake)

    body = _make_verify_request("```sql\nSELECT x FROM t\n```", gt_sql="SELECT x FROM t")
    resp = await server_with_mocked_dbs.verify(body)
    assert resp.reward == 1.0
    assert resp.execution_match is True
    assert resp.failure_reason == FailureCode.NONE
    assert resp.extracted_sql == "SELECT x FROM t"
    assert resp.had_codeblock is True


def _assert_scored(resp, reward: float, failure_reason: FailureCode) -> None:
    """A measured answer: the reward counts, nothing is masked, no failure kind is named."""
    assert resp.reward == reward
    assert resp.failure_reason == failure_reason
    assert resp.mask_sample is False
    assert resp.failure_kind is None


def _assert_verifier_failure(resp, failure_reason: FailureCode, extracted_sql: str) -> None:
    """The verifier could not measure the answer: masked, typed, and the answer is kept on the row."""
    assert resp.reward == 0.0
    assert resp.mask_sample is True
    assert resp.failure_kind == VERIFIER_ERROR
    assert resp.failure_reason == failure_reason
    assert resp.execution_match is False
    assert resp.had_codeblock is True
    assert resp.extracted_sql == extracted_sql
    assert extracted_sql in resp.model_output


def _observed_verifier_failures(log: RequestFailureLog) -> list:
    return [
        (event.boundary, event.failure_kind, event.operation, event.stage, event.exception_type)
        for event in log.report.events.values()
    ]


@pytest.mark.asyncio
async def test_verify_mismatch_with_codeblock(server_with_mocked_dbs, monkeypatch):
    async def fake(**_kw):
        return False, [(1,)], [(2,)], None

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fake)

    body = _make_verify_request("```sql\nSELECT 2\n```")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 0.0, FailureCode.RESULT_MISMATCH)
    assert resp.execution_match is False
    assert resp.had_codeblock is True


@pytest.mark.asyncio
async def test_verify_pred_sql_error_with_codeblock(server_with_mocked_dbs, monkeypatch):
    """The model's own query failing is a wrong answer (the official BIRD rule), so it stays a scored 0."""

    async def fake(**_kw):
        return False, [(1,)], None, "pred_sql_error"

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fake)

    body = _make_verify_request("```sql\nBROKEN SQL\n```")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 0.0, FailureCode.EXECUTION_ERROR)


@pytest.mark.asyncio
async def test_verify_pred_sql_timeout_with_codeblock(server_with_mocked_dbs, monkeypatch):
    async def fake(**_kw):
        return False, [(1,)], None, "pred_sql_timeout"

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fake)

    body = _make_verify_request("```sql\nSLOW SQL\n```")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 0.0, FailureCode.EXECUTION_TIMEOUT)


@pytest.mark.asyncio
async def test_verify_gold_sql_error_is_a_typed_verifier_failure(server_with_mocked_dbs, monkeypatch):
    """A gold query that cannot run was never the model's doing: masked and typed, never a scored 0."""

    async def fake(**_kw):
        return False, None, None, "gold_sql_error"

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fake)

    body = _make_verify_request("```sql\nSELECT 1\n```")
    with RequestFailureLog.capture() as log:
        resp = await server_with_mocked_dbs.verify(body)
    _assert_verifier_failure(resp, FailureCode.GOLD_EXECUTION_ERROR, "SELECT 1")
    assert _observed_verifier_failures(log) == [("resources_server", VERIFIER_ERROR, "verify", "verification", None)]


@pytest.mark.asyncio
async def test_verify_gold_sql_timeout_is_a_typed_verifier_failure(server_with_mocked_dbs, monkeypatch):
    async def fake(**_kw):
        return False, None, None, "gold_sql_timeout"

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fake)

    body = _make_verify_request("```sql\nSELECT 1\n```")
    with RequestFailureLog.capture() as log:
        resp = await server_with_mocked_dbs.verify(body)
    _assert_verifier_failure(resp, FailureCode.GOLD_EXECUTION_TIMEOUT, "SELECT 1")
    assert _observed_verifier_failures(log) == [("resources_server", VERIFIER_ERROR, "verify", "verification", None)]


@pytest.mark.asyncio
async def test_verify_crash_is_a_typed_verifier_failure(server_with_mocked_dbs, monkeypatch):
    """A crash inside the executor is reported with its cause, not scored as a wrong answer."""

    async def fake(**_kw):
        raise RuntimeError("boom")

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fake)

    body = _make_verify_request("```sql\nSELECT 1\n```")
    with RequestFailureLog.capture() as log:
        resp = await server_with_mocked_dbs.verify(body)
    _assert_verifier_failure(resp, FailureCode.UNKNOWN_ERROR, "SELECT 1")
    assert _observed_verifier_failures(log) == [
        ("resources_server", VERIFIER_ERROR, "verify", "verification", "RuntimeError")
    ]
    [event] = log.report.events.values()
    assert event.failure_reason == "BIRD verifier crashed: RuntimeError"


@pytest.mark.asyncio
async def test_verify_missing_database_is_a_typed_verifier_failure(server_with_mocked_dbs, tmp_path, monkeypatch):
    """No database for the db_id: nothing is executed, nothing is created, and the row is masked and typed."""

    async def fail_if_called(**_kw):
        raise AssertionError("execute_and_compare should not run without a database")

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fail_if_called)

    body = _make_verify_request("```sql\nSELECT x FROM t\n```", db_id="NoSuchDB")
    with RequestFailureLog.capture() as log:
        resp = await server_with_mocked_dbs.verify(body)
    _assert_verifier_failure(resp, FailureCode.DATABASE_MISSING, "SELECT x FROM t")
    assert not (tmp_path / "NoSuchDB").exists()
    [event] = log.report.events.values()
    assert (event.failure_kind, event.failure_reason) == (
        VERIFIER_ERROR,
        "BIRD database for db_id='NoSuchDB' is missing",
    )


@pytest.mark.asyncio
async def test_verify_corrupt_database_is_a_typed_verifier_failure(server_with_mocked_dbs, tmp_path):
    """A file that is not a SQLite database fails the gold query: a verifier failure, never a scored 0."""
    db_dir = tmp_path / "TestDB"
    db_dir.mkdir(exist_ok=True)
    (db_dir / "TestDB.sqlite").write_bytes(b"this is not a sqlite database" * 64)

    body = _make_verify_request("```sql\nSELECT x FROM t\n```", gt_sql="SELECT x FROM t")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_verifier_failure(resp, FailureCode.GOLD_EXECUTION_ERROR, "SELECT x FROM t")


@pytest.mark.asyncio
async def test_verify_wrong_answer_against_real_database_stays_a_scored_zero(server_with_mocked_dbs, tiny_db):
    body = _make_verify_request("```sql\nSELECT x FROM t WHERE x = 2\n```", gt_sql="SELECT x FROM t WHERE x = 1")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 0.0, FailureCode.RESULT_MISMATCH)


@pytest.mark.asyncio
async def test_verify_broken_model_sql_against_real_database_stays_a_scored_zero(server_with_mocked_dbs, tiny_db):
    body = _make_verify_request("```sql\nSELECT nope FROM t\n```", gt_sql="SELECT x FROM t")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 0.0, FailureCode.EXECUTION_ERROR)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pred_sql",
    ["DROP TABLE t", "DELETE FROM t", "UPDATE t SET x = 0", "CREATE TABLE u AS SELECT x FROM t", "BEGIN", "VACUUM"],
)
async def test_verify_model_sql_that_writes_scores_zero_and_changes_nothing(server_with_mocked_dbs, tiny_db, pred_sql):
    # The gold returns no rows, and so would a statement that writes if it ran: it must fail instead.
    untouched = tiny_db.read_bytes()
    body = _make_verify_request(f"```sql\n{pred_sql}\n```", gt_sql="SELECT x FROM t WHERE x > 99")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 0.0, FailureCode.EXECUTION_ERROR)
    assert tiny_db.read_bytes() == untouched


@pytest.mark.asyncio
async def test_verify_correct_answer_against_real_database_scores_one(server_with_mocked_dbs, tiny_db):
    body = _make_verify_request("```sql\nSELECT x FROM t ORDER BY x DESC\n```", gt_sql="SELECT x FROM t")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 1.0, FailureCode.NONE)
    assert resp.execution_match is True


@pytest.mark.asyncio
async def test_verify_repeats_share_one_gold_run_with_the_gold_time_limit(
    server_with_mocked_dbs, tiny_db, monkeypatch
):
    runs = []

    def counting_execute(db_path, sql, timeout_s=None):
        runs.append((sql, timeout_s))
        return execute_sqlite(db_path, sql, timeout_s)

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", counting_execute)
    server_with_mocked_dbs.config.gold_sql_execution_timeout_s = 600.0
    body = _make_verify_request("```sql\nSELECT x FROM t WHERE x > 0\n```", gt_sql="SELECT x FROM t")
    for _ in range(3):
        _assert_scored(await server_with_mocked_dbs.verify(body), 1.0, FailureCode.NONE)
    assert runs.count(("SELECT x FROM t", 600.0)) == 1
    assert runs.count(("SELECT x FROM t WHERE x > 0", 10.0)) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gold",
    [
        "SELECT strftime('%Y', 'now') FROM t WHERE x = 1",
        "SELECT CAST(unixepoch('subsec') AS INTEGER) FROM t WHERE x = 1",
    ],
)
async def test_verify_grades_a_clock_reading_gold_query_against_the_current_clock(
    server_with_mocked_dbs, tiny_db, monkeypatch, gold
):
    year = ["2026"]

    def clock_execute(db_path, sql, timeout_s=None):
        return [(year[0],)] if sql == gold else execute_sqlite(db_path, sql, timeout_s)

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", clock_execute)
    body = _make_verify_request(f"```sql\n{gold}\n```", gt_sql=gold)
    _assert_scored(await server_with_mocked_dbs.verify(body), 1.0, FailureCode.NONE)
    year[0] = "2027"  # the year turns between two rows
    _assert_scored(await server_with_mocked_dbs.verify(body), 1.0, FailureCode.NONE)


@pytest.mark.asyncio
async def test_verify_records_a_programmatic_grading_observation(server_with_mocked_dbs, tiny_db):
    """A scored verify is a programmatic grade of the saved answer; a verifier failure grades nothing."""

    async def verify_under_invocation(text: str, **kwargs) -> VerifierInvocation:
        invocation = VerifierInvocation(invocation_id="verify-test")
        token = verifier_observability._active_verifier.set(invocation)
        try:
            await server_with_mocked_dbs.verify(_make_verify_request(text, **kwargs))
        finally:
            verifier_observability._active_verifier.reset(token)
        return invocation

    scored = await verify_under_invocation("```sql\nSELECT x FROM t\n```", gt_sql="SELECT x FROM t")
    [operation] = scored.grading_operations
    assert operation.outcome == "completed"
    assert operation.dependencies == []

    no_sql = await verify_under_invocation("no query here", gt_sql="SELECT x FROM t")
    [operation] = no_sql.grading_operations
    assert operation.outcome == "completed"

    failed = await verify_under_invocation("```sql\nSELECT x FROM t\n```", db_id="NoSuchDB")
    assert failed.grading_operations is None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class TestComputeMetrics:
    @staticmethod
    def _task_result(
        reward: float,
        difficulty: str = "simple",
        extracted: str = "SELECT 1",
        failure_reason: str | None = None,
    ) -> dict:
        """A rollout that reached verify(): had_codeblock is always set."""
        return {
            "reward": reward,
            "difficulty": difficulty,
            "extracted_sql": extracted,
            "had_codeblock": True,
            "failure_reason": failure_reason or ("none" if reward > 0 else "result_mismatch"),
        }

    def test_overall_and_subset(self, server_with_mocked_dbs):
        # Two tasks × two rollouts each.
        tasks = [
            # Task A (simple): [pass, fail]
            [
                self._task_result(1.0, "simple"),
                self._task_result(0.0, "simple"),
            ],
            # Task B (challenging): [fail, pass]
            [
                self._task_result(0.0, "challenging"),
                self._task_result(1.0, "challenging"),
            ],
        ]
        metrics = server_with_mocked_dbs.compute_metrics(tasks)

        # Overall pass@1[avg-of-2]/accuracy = avg of per-task means = (0.5 + 0.5) / 2 = 0.5 → 50.0
        assert metrics["pass@1[avg-of-2]/accuracy"] == pytest.approx(50.0)
        # Per-difficulty subset metrics must be present.
        assert "simple/pass@1[avg-of-2]/accuracy" in metrics
        assert "challenging/pass@1[avg-of-2]/accuracy" in metrics
        assert metrics["simple/pass@1[avg-of-2]/accuracy"] == pytest.approx(50.0)
        assert metrics["challenging/pass@1[avg-of-2]/accuracy"] == pytest.approx(50.0)

    def test_failure_breakdown_over_whole_dev_set(self, server_with_mocked_dbs):
        r = self._task_result
        tasks = [
            [r(1.0), r(0.0)],  # correct, wrong result
            [r(0.0, failure_reason="gold_execution_timeout"), r(0.0, failure_reason="execution_timeout")],
            [r(0.0, failure_reason="gold_execution_error"), r(0.0, failure_reason="execution_error")],
            [
                r(0.0, extracted=None, failure_reason="no_sql_extracted"),
                r(0.0, extracted=None, failure_reason="no_sql_extracted"),
            ],
        ]
        metrics = server_with_mocked_dbs.compute_metrics(tasks)

        expected_counts = {
            "rollouts": 8,
            "no_sql": 2,
            "gold-sql-timeout": 1,
            "pred-sql-timeout": 1,
            "sql-timeout": 2,
            "gold-sql-error": 1,
            "pred-sql-error": 1,
            "sql_errors": 2,
            "unclean": 6,  # everything except the correct and the wrong-result rollout
        }
        assert {k: metrics[f"{k}_count"] for k in expected_counts} == expected_counts
        assert metrics["pass@1[avg-of-2]/accuracy"] == pytest.approx(100 * 1 / 8)
        assert metrics["pass@1[avg-of-2]/no_sql"] == pytest.approx(100 * 2 / 8)
        assert metrics["pass@1[avg-of-2]/unclean"] == pytest.approx(100 * 6 / 8)
        assert metrics["pass@1[avg-of-2]/sql-timeout"] == pytest.approx(100 * 2 / 8)

    def test_unknown_error_is_unclean_but_not_a_named_failure(self, server_with_mocked_dbs):
        scores = server_with_mocked_dbs._score_fn(self._task_result(0.0, failure_reason="unknown_error"))
        assert scores["unclean"] == 1.0 and scores["accuracy"] == 0.0
        assert sum(v for k, v in scores.items() if k not in ("accuracy", "unclean")) == 0.0

    def test_key_metrics_include_failure_breakdown(self, server_with_mocked_dbs):
        tasks = [[self._task_result(1.0), self._task_result(0.0, failure_reason="execution_timeout")]]
        agent_metrics = server_with_mocked_dbs.compute_metrics(tasks)
        key = server_with_mocked_dbs.get_key_metrics(agent_metrics)
        assert key["pred-sql-timeout_count"] == 1 and key["unclean_count"] == 1
        assert key["pass@1[avg-of-2]/pred-sql-timeout"] == pytest.approx(50.0)

    def test_all_correct(self, server_with_mocked_dbs):
        tasks = [[self._task_result(1.0, "moderate")], [self._task_result(1.0, "moderate")]]
        metrics = server_with_mocked_dbs.compute_metrics(tasks)
        assert metrics["pass@1[avg-of-1]/accuracy"] == pytest.approx(100.0)

    def test_all_incorrect(self, server_with_mocked_dbs):
        tasks = [[self._task_result(0.0, "simple")], [self._task_result(0.0, "simple")]]
        metrics = server_with_mocked_dbs.compute_metrics(tasks)
        assert metrics["pass@1[avg-of-1]/accuracy"] == pytest.approx(0.0)

    def test_get_key_metrics_filters(self, server_with_mocked_dbs):
        agent_metrics = {
            "pass@1[avg-of-4]/accuracy": 60.0,
            "pass@4/accuracy": 80.0,
            "mean/output_tokens": 4000,
            "simple/pass@1[avg-of-4]/accuracy": 70.0,
            "challenging/pass@1[avg-of-4]/accuracy": 40.0,
            "unrelated": 0,
        }
        key = server_with_mocked_dbs.get_key_metrics(agent_metrics)
        assert "pass@1[avg-of-4]/accuracy" in key
        assert "pass@4/accuracy" in key
        assert "mean/output_tokens" in key
        assert "simple/pass@1[avg-of-4]/accuracy" in key
        assert "challenging/pass@1[avg-of-4]/accuracy" in key
        assert "unrelated" not in key


# ---------------------------------------------------------------------------
# setup_bird_sql.ensure_bird_sql
# ---------------------------------------------------------------------------


def _make_fake_bird_archive() -> bytes:
    """Build the nested zip layout BIRD publishes: dev.zip contains dev_20240627/,
    which contains dev.json + dev_databases.zip, which in turn contains
    per-db_id subdirs with <db_id>.sqlite files.
    """
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as inner:
        inner.writestr("dev_databases/TestDB/TestDB.sqlite", b"\x00SQLITE3")
        inner.writestr("dev_databases/OtherDB/OtherDB.sqlite", b"\x00SQLITE3")
    inner_bytes = inner_buf.getvalue()

    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, "w") as outer:
        outer.writestr("dev_20240627/dev.json", "[]")
        outer.writestr("dev_20240627/dev_databases.zip", inner_bytes)
    return outer_buf.getvalue()


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload
        self._offset = 0

    def read(self, n: int = -1) -> bytes:
        if n < 0 or self._offset + n >= len(self._payload):
            chunk = self._payload[self._offset :]
            self._offset = len(self._payload)
            return chunk
        chunk = self._payload[self._offset : self._offset + n]
        self._offset += n
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestEnsureBirdSql:
    def test_downloads_and_extracts(self, tmp_path, monkeypatch):
        archive = _make_fake_bird_archive()
        monkeypatch.setattr(
            "resources_servers.bird_sql.setup_bird_sql.urllib.request.urlopen",
            lambda *_a, **_kw: _FakeResponse(archive),
        )

        out = ensure_bird_sql(tmp_path)

        assert out == tmp_path / "dev_20240627" / "dev_databases"
        assert (out / "TestDB" / "TestDB.sqlite").exists()
        assert (out / "OtherDB" / "OtherDB.sqlite").exists()
        assert (tmp_path / "dev_20240627" / "dev.json").exists()

    def test_skips_download_when_already_extracted(self, tmp_path, monkeypatch):
        # Pre-create one .sqlite file — ensure_bird_sql must short-circuit.
        dbs = tmp_path / "dev_20240627" / "dev_databases" / "TestDB"
        dbs.mkdir(parents=True)
        (dbs / "TestDB.sqlite").write_bytes(b"\x00")

        def _boom(*_a, **_kw):
            raise AssertionError("should not download when already present")

        monkeypatch.setattr("resources_servers.bird_sql.setup_bird_sql.urllib.request.urlopen", _boom)
        out = ensure_bird_sql(tmp_path)
        assert out == tmp_path / "dev_20240627" / "dev_databases"

    def test_default_dir_used_when_none_passed(self, tmp_path, monkeypatch):
        from resources_servers.bird_sql import setup_bird_sql

        monkeypatch.setattr(setup_bird_sql, "_DEFAULT_DIR", tmp_path / "default")
        monkeypatch.setattr(
            setup_bird_sql.urllib.request,
            "urlopen",
            lambda *_a, **_kw: _FakeResponse(_make_fake_bird_archive()),
        )
        out = setup_bird_sql.ensure_bird_sql()
        assert out == tmp_path / "default" / "dev_20240627" / "dev_databases"

    def test_missing_inner_zip_raises(self, tmp_path, monkeypatch):
        # Outer zip with no dev_databases.zip inside → ensure_bird_sql must raise.
        bad_outer = io.BytesIO()
        with zipfile.ZipFile(bad_outer, "w") as zf:
            zf.writestr("dev_20240627/dev.json", "[]")
        monkeypatch.setattr(
            "resources_servers.bird_sql.setup_bird_sql.urllib.request.urlopen",
            lambda *_a, **_kw: _FakeResponse(bad_outer.getvalue()),
        )
        with pytest.raises(RuntimeError, match="Expected nested archive"):
            ensure_bird_sql(tmp_path)

    def test_missing_dev_databases_dir_after_extract_raises(self, tmp_path, monkeypatch):
        # Inner zip is empty of any dev_databases/ entries → post-extract check fails.
        inner_empty = io.BytesIO()
        with zipfile.ZipFile(inner_empty, "w") as zf:
            zf.writestr("stray.txt", "")
        outer = io.BytesIO()
        with zipfile.ZipFile(outer, "w") as zf:
            zf.writestr("dev_20240627/dev.json", "[]")
            zf.writestr("dev_20240627/dev_databases.zip", inner_empty.getvalue())
        monkeypatch.setattr(
            "resources_servers.bird_sql.setup_bird_sql.urllib.request.urlopen",
            lambda *_a, **_kw: _FakeResponse(outer.getvalue()),
        )
        with pytest.raises(RuntimeError, match="dev_databases directory missing"):
            ensure_bird_sql(tmp_path)


# ---------------------------------------------------------------------------
# Spark dialect
# ---------------------------------------------------------------------------


def _java_available() -> bool:
    try:
        return subprocess.run(["java", "-version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class TestSparkTableNames:
    def test_sanitizes_and_keeps_ordinary_names(self):
        from resources_servers.bird_sql.setup_bird_spark import spark_table_names

        assert spark_table_names("shop", ["t", "Sales Team", "voice-actors"]) == {
            "t": "t",
            "Sales Team": "Sales_Team",
            "voice-actors": "voice_actors",
        }

    @pytest.mark.parametrize("pair", [["Sales Team", "Sales_Team"], ["Sales Team", "sales_team"], ["a-b", "a b"]])
    def test_two_tables_loading_as_one_name_are_refused(self, pair):
        from resources_servers.bird_sql.setup_bird_spark import spark_table_names

        with pytest.raises(ValueError, match="table-name collision in 'shop'"):
            spark_table_names("shop", pair)


requires_spark = pytest.mark.skipif(
    importlib.util.find_spec("pyspark") is None
    or importlib.util.find_spec("sqlglot") is None
    or importlib.util.find_spec("pandas") is None
    or importlib.util.find_spec("pyarrow") is None
    or not _java_available(),
    reason="Spark dialect needs a JDK plus pyspark, sqlglot, pandas and pyarrow",
)


class TestNormalizeRows:
    def test_normalizes_engine_types(self):
        rows = [(decimal.Decimal("1.50"), datetime.date(2020, 1, 2), b"ab", 3, None, "x", 0.1 + 0.2)]
        assert normalize_rows(rows) == [(1.5, "2020-01-02", "ab", 3, None, "x", 0.3)]

    def test_decimal_and_float_compare_equal_after_normalizing(self):
        assert result_sets_match(normalize_rows([(decimal.Decimal("0.1"),)]), normalize_rows([(0.1,)]))


class TestExecuteSparkAsyncTimeout:
    @pytest.mark.asyncio
    async def test_timeout_cancels_spark_job_group(self, monkeypatch):
        import time

        monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_spark", lambda *_a: time.sleep(0.5))
        session = MagicMock()
        rows = await execute_spark_async(session, "SELECT 1", asyncio.Semaphore(1), timeout_s=0.05)
        assert rows is None
        session.sparkContext.cancelJobGroup.assert_called_once()

    @pytest.mark.asyncio
    async def test_compare_reports_pred_timeout_tag(self, monkeypatch):
        import time

        def fake_execute_spark(_session, sql, _job_group):
            if "SLOW" in sql:
                time.sleep(0.5)
            return [(1,)]

        monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_spark", fake_execute_spark)
        monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", lambda *_a: [(1,)])
        match, gold, pred, err = await execute_and_compare_spark(
            Path("/x.sqlite"), MagicMock(), "SELECT 1", "SELECT SLOW", asyncio.Semaphore(2), timeout_s=0.05
        )
        assert (match, gold, pred, err) == (False, [(1,)], None, "pred_sql_timeout")


@pytest.mark.asyncio
async def test_verify_spark_dialect_routes_to_spark(tmp_path, monkeypatch, tiny_db):
    sessions = {"TestDB": object()}
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: tmp_path)
    monkeypatch.setattr("resources_servers.bird_sql.setup_bird_spark.ensure_bird_spark", lambda *_a: sessions)
    seen = {}

    async def fake_spark(**kw):
        seen.update(kw)
        return True, [(1,)], [(1,)], None

    async def fail_sqlite(**_kw):
        raise AssertionError("sqlite path must not run for dialect=spark")

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare_spark", fake_spark)
    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare", fail_sqlite)
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1", port=20099, entrypoint="", bird_sql_dir=str(tmp_path), dialect="spark"
    )
    server = BirdSqlResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    resp = await server.verify(_make_verify_request("```sql\nSELECT x FROM t\n```", gt_sql="SELECT x FROM t"))
    assert resp.reward == 1.0
    assert seen["session"] is sessions["TestDB"]
    assert seen["db_path"] == tmp_path / "TestDB" / "TestDB.sqlite"  # gold runs on SQLite
    assert seen["gold_sql"] == "SELECT x FROM t"  # untouched, never transpiled


class TestSparkOutage:
    @staticmethod
    def _session(*, alive: bool):
        """A session on which the model's query fails; a trivial ``SELECT 1`` works only if ``alive``."""
        session = MagicMock()

        def sql(query):
            if query == "SELECT 1" and alive:
                return MagicMock(collect=lambda: [(1,)])
            raise RuntimeError("Py4JNetworkError: Answer from Java side is empty")

        session.sql.side_effect = sql
        return session

    def test_failing_query_on_a_live_session_is_a_wrong_answer_not_an_outage(self):
        pytest.importorskip("sqlglot")
        assert execute_spark(self._session(alive=True), "SELECT nope FROM t", "job") is None

    def test_failing_query_on_a_dead_session_raises_instead_of_returning_none(self):
        pytest.importorskip("sqlglot")
        with pytest.raises(SparkUnavailableError):
            execute_spark(self._session(alive=False), "SELECT x FROM t", "job")

    @pytest.mark.asyncio
    async def test_verify_reports_an_outage_as_a_masked_verifier_failure_not_a_scored_zero(
        self, tmp_path, monkeypatch, tiny_db
    ):
        monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: tmp_path)
        monkeypatch.setattr(
            "resources_servers.bird_sql.setup_bird_spark.ensure_bird_spark", lambda *_a: {"TestDB": object()}
        )

        async def down(**_kw):
            raise SparkUnavailableError("jvm gone")

        monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare_spark", down)
        config = BirdSqlResourcesServerConfig(
            host="127.0.0.1", port=20099, entrypoint="", bird_sql_dir=str(tmp_path), dialect="spark"
        )
        server = BirdSqlResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        resp = await server.verify(_make_verify_request("```sql\nSELECT x FROM t\n```", gt_sql="SELECT x FROM t"))

        _assert_verifier_failure(resp, FailureCode.SPARK_UNAVAILABLE, "SELECT x FROM t")


@requires_spark
class TestSqliteToParquet:
    def test_types_and_string_fallback(self, tmp_path):
        import pandas as pd

        from resources_servers.bird_sql.setup_bird_spark import sqlite_to_parquet

        db = tmp_path / "d.sqlite"
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE t (i INTEGER, r REAL, dirty INTEGER, d DATE, s TEXT)")
        conn.executemany(
            "INSERT INTO t VALUES (?, ?, ?, ?, ?)",
            [(1, 1.5, 1, "2020-01-01", "a"), (None, 2.5, "oops", "2020-01-02", None)],
        )
        conn.commit()
        conn.close()

        fallbacks = sqlite_to_parquet(db, tmp_path / "out")

        assert fallbacks == [{"db": "d", "table": "t", "column": "dirty", "type": "INTEGER"}]
        df = pd.read_parquet(tmp_path / "out" / "t" / "data.parquet")
        assert str(df["i"].dtype) == "Int64" and df["i"].isna().tolist() == [False, True]
        assert str(df["r"].dtype) == "float64"
        assert df["dirty"].tolist() == ["1", "oops"]  # fell back to string, nothing lost
        assert df["d"].tolist() == ["2020-01-01", "2020-01-02"]  # dates stay strings, as in SQLite
        assert df["s"].isna().tolist() == [False, True] and df["s"].iloc[0] == "a"  # NULL stays NULL


class _SparkEnv(dict):
    """``{db_id: SparkSession}`` plus the directory holding the SQLite files the gold SQL runs on."""

    dev_dir: Path


@pytest.fixture(scope="module")
def spark_sessions(tmp_path_factory):
    from resources_servers.bird_sql.setup_bird_spark import ensure_bird_spark

    dev = tmp_path_factory.mktemp("dev_databases")
    (dev / "TestDB").mkdir()
    conn = sqlite3.connect(str(dev / "TestDB" / "TestDB.sqlite"))
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,), (3,)])
    conn.commit()
    conn.close()
    sessions = _SparkEnv(ensure_bird_spark(dev, tmp_path_factory.mktemp("warehouse")))
    sessions.dev_dir = dev
    return sessions


@requires_spark
class TestExecuteAndCompareSpark:
    @staticmethod
    async def _compare(sessions, gold, pred):
        db_path = sessions.dev_dir / "TestDB" / "TestDB.sqlite"
        return await execute_and_compare_spark(
            db_path, sessions["TestDB"], gold, pred, asyncio.Semaphore(2), timeout_s=60
        )

    @pytest.mark.asyncio
    async def test_match_ignores_row_order(self, spark_sessions):
        match, gold, pred, err = await self._compare(
            spark_sessions, "SELECT x FROM t ORDER BY x", "SELECT x FROM t ORDER BY x DESC"
        )
        assert (match, err) == (True, None)
        assert sorted(gold) == sorted(pred) == [(1,), (2,), (3,)]

    @pytest.mark.asyncio
    async def test_gold_stays_sqlite_and_pred_is_spark(self, spark_sessions):
        # IIF() is SQLite-only and Spark has no such function; the gold is not transpiled, so each side
        # runs its own dialect and only the result sets are compared.
        match, _gold, _pred, err = await self._compare(
            spark_sessions, "SELECT IIF(x > 1, 1, 0) FROM t", "SELECT CASE WHEN x > 1 THEN 1 ELSE 0 END FROM t"
        )
        assert (match, err) == (True, None)

    @pytest.mark.asyncio
    async def test_float_noise_across_engines_is_normalized(self, spark_sessions):
        # SQLite gives 3 * 0.1 = 0.30000000000000004; Spark's x / 10 gives 0.3.
        match, _gold, _pred, err = await self._compare(spark_sessions, "SELECT x * 0.1 FROM t", "SELECT x / 10 FROM t")
        assert (match, err) == (True, None)

    @pytest.mark.asyncio
    async def test_ansi_mode_is_on_so_invalid_casts_error(self, spark_sessions):
        # With ANSI off this would return NULL and "match" a NULL gold; real Spark 4 / Databricks raise instead.
        match, _gold, pred, err = await self._compare(
            spark_sessions, "SELECT NULL FROM t", "SELECT CAST('abc' AS INT) FROM t"
        )
        assert (match, pred, err) == (False, None, "pred_sql_error")

    @pytest.mark.asyncio
    async def test_mismatch(self, spark_sessions):
        match, _gold, pred, err = await self._compare(spark_sessions, "SELECT x FROM t", "SELECT x FROM t WHERE x > 1")
        assert (match, err) == (False, None)
        assert sorted(pred) == [(2,), (3,)]

    @pytest.mark.asyncio
    async def test_trailing_semicolon_is_accepted(self, spark_sessions):
        match, _g, _p, err = await self._compare(spark_sessions, "SELECT x FROM t", "SELECT x FROM t;")
        assert (match, err) == (True, None)

    @pytest.mark.asyncio
    async def test_pred_error(self, spark_sessions):
        match, gold, pred, err = await self._compare(spark_sessions, "SELECT x FROM t", "SELECT nope FROM t")
        assert (match, pred, err) == (False, None, "pred_sql_error")
        assert gold is not None

    @pytest.mark.asyncio
    async def test_gold_error(self, spark_sessions):
        assert await self._compare(spark_sessions, "SELEC", "SELECT x FROM t") == (False, None, None, "gold_sql_error")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pred", ["DROP TABLE t", "SELECT 1; DROP TABLE t", "INSERT INTO t VALUES (9)"])
    async def test_non_query_statements_are_rejected_and_do_not_modify_data(self, spark_sessions, pred):
        _match, _gold, pred_rows, err = await self._compare(spark_sessions, "SELECT x FROM t", pred)
        assert (pred_rows, err) == (None, "pred_sql_error")
        match, *_ = await self._compare(spark_sessions, "SELECT x FROM t", "SELECT x FROM t")
        assert match is True

    @pytest.mark.asyncio
    async def test_verify_end_to_end(self, spark_sessions, tmp_path, monkeypatch):
        monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: spark_sessions.dev_dir)
        monkeypatch.setattr(
            "resources_servers.bird_sql.setup_bird_spark.ensure_bird_spark", lambda *_a: spark_sessions
        )
        config = BirdSqlResourcesServerConfig(
            host="127.0.0.1", port=20099, entrypoint="", bird_sql_dir=str(tmp_path), dialect="spark"
        )
        server = BirdSqlResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        sqlite_gold = "SELECT IIF(x > 1, 1, 0) FROM t"  # SQLite-only syntax; never transpiled
        spark_answer = "```sql\nSELECT CASE WHEN x > 1 THEN 1 ELSE 0 END FROM t\n```"
        good = await server.verify(_make_verify_request(spark_answer, gt_sql=sqlite_gold))
        bad = await server.verify(_make_verify_request("```sql\nSELECT max(x) FROM t\n```", gt_sql=sqlite_gold))
        assert (good.reward, good.failure_reason) == (1.0, FailureCode.NONE)
        assert (bad.reward, bad.execution_match) == (0.0, False)


def test_split_train_verifies_against_train_databases_dir(tmp_path, monkeypatch):
    train_dir = tmp_path / "train"
    monkeypatch.setattr(
        "resources_servers.bird_sql.app.ensure_bird_sql",
        lambda _path: pytest.fail("train split must not touch the dev downloader"),
    )
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_train", lambda _path: train_dir)
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1", port=20099, entrypoint="", bird_sql_dir=str(tmp_path), split="train"
    )
    server = BirdSqlResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    assert server._db_path("db1") == train_dir / "train_databases" / "db1" / "db1.sqlite"


def test_split_defaults_to_dev(server_with_mocked_dbs, tmp_path):
    assert server_with_mocked_dbs.config.split == "dev"
    assert server_with_mocked_dbs._db_path("db1") == tmp_path / "db1" / "db1.sqlite"
