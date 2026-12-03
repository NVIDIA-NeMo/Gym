# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import datetime
import decimal
import gc
import importlib.util
import io
import logging
import sqlite3
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from omegaconf import OmegaConf

from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServerConfig
from nemo_gym.client import ServerClient
from nemo_gym.config import AggregateMetricsRequest
from nemo_gym.core import (
    PROVIDER_UNAVAILABLE,
    VERIFIER_ERROR,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    RequestFailureLog,
)
from nemo_gym.sandbox import AsyncSandbox, SandboxAccess, SandboxSpec, resolve_provider_config
from nemo_gym.server_runtime import (
    NG_SANDBOX_ACCESS_KEY,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    SandboxGroupSpec,
    SimpleResourcesServer,
    verifier_observability,
)
from nemo_gym.trajectory import VerifierInvocation
from nemo_gym.verification import SandboxVerificationError
from resources_servers.bird_sql.app import (
    BirdSqlResourcesServer,
    BirdSqlResourcesServerConfig,
    BirdSqlVerifyRequest,
    FailureCode,
    extract_sql_from_response,
)
from resources_servers.bird_sql.eval_utils import (
    SparkUnavailableError,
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
from resources_servers.bird_sql.verifier_sandbox import SqliteGrade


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


def server_client() -> MagicMock:
    """A server client whose merged config defines no sandbox block, so an inline ``sandbox_provider`` is needed."""
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {}
    return client


def local_sandbox_settings(tmp_path: Path) -> dict:
    """Grade on the local provider with this interpreter: the runner and eval_utils run for real, on this host.

    Only tests use it; the local provider has no isolation.
    """
    return {
        "sandbox_provider": {"e2b": {}},
        "sandbox_config": {
            "python": sys.executable,
            "work_dir": str(tmp_path / "verify"),
            # RLIMIT_AS is a Linux sandbox setting; macOS rejects it.
            "memory_limit_mib": None,
            "provider_options": {},
        },
    }


@pytest.fixture
def server_with_mocked_dbs(tmp_path, monkeypatch):
    """Build a BirdSqlResourcesServer whose DB root points at tmp_path (no download).

    ``verify`` refuses to run a query without the database file, so the default ``TestDB`` gets an
    empty placeholder file; tests that mock the verifier sandbox never open it, and ``tiny_db``
    turns it into a real database, graded by the real runner on the local provider.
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
        **local_sandbox_settings(tmp_path),
    )
    server = BirdSqlResourcesServer(config=config, server_client=server_client())
    # Exercise the real runner on the fixture database without provisioning a container. The local provider ignores
    # the no-network options the server took from the configured provider.
    server._sandbox_provider = {"local": {"workspace_root": str(tmp_path / "sandboxes")}}
    return server


@pytest.mark.parametrize("provider", ["local", "enroot"])
def test_sqlite_refuses_a_provider_without_verifier_isolation(tmp_path, monkeypatch, provider):
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: tmp_path)
    config = BirdSqlResourcesServerConfig(host="127.0.0.1", port=20099, entrypoint="", sandbox_provider={provider: {}})
    with pytest.raises(ValueError, match="cannot apply network 'no_network'"):
        BirdSqlResourcesServer(config=config, server_client=server_client())


@pytest.mark.parametrize(
    ("placement", "memory_mib", "paired_with", "refused"),
    [
        ("verifier_sandbox", 3072, "bird_sql_resources_server", True),
        ("verifier_sandbox", "3072", "bird_sql_resources_server", True),
        ("sandbox_config", 2048, "bird_sql_resources_server", True),
        ("verifier_sandbox", 4096, "bird_sql_resources_server", False),
        ("verifier_sandbox", 1024, "other_resources_server", False),
    ],
    ids=[
        "verifier_sandbox_at_the_cap",
        "interpolated_text_at_the_cap",
        "agent_sandbox_below_the_cap",
        "room_above_the_cap",
        "another_server",
    ],
)
def test_startup_refuses_a_paired_verifier_group_without_memory_above_the_cap(
    tmp_path, monkeypatch, placement, memory_mib, paired_with, refused
):
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: tmp_path)
    client = server_client()
    environment = {"resources_server": {"type": "resources_servers", "name": paired_with}}
    environment[placement] = {"provider": "sandbox", "resources": {"cpu": 1, "memory_mib": memory_mib}}
    client.global_config_dict = {
        "bird_sql_environment_server": {"environment_servers": {"single_agent_turn_legacy": environment}},
        "cache_dir": str(tmp_path),
    }
    settings = local_sandbox_settings(tmp_path)
    settings["sandbox_config"]["memory_limit_mib"] = 3072
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1", port=20099, entrypoint="", name="bird_sql_resources_server", **settings
    )

    if refused:
        with pytest.raises(ValueError, match=rf"{memory_mib} MiB of memory, not above .*memory_limit_mib \(3072\)"):
            BirdSqlResourcesServer(config=config, server_client=client)
    else:
        BirdSqlResourcesServer(config=config, server_client=client)


@pytest.mark.parametrize("paired_cpu, warned", [(2, True), (1, False)], ids=["other_cpus", "same_cpus"])
def test_startup_warns_when_the_paired_verifier_group_has_other_cpus(
    tmp_path, monkeypatch, caplog, paired_cpu, warned
):
    """A query near its time limit could time out in one placement and not the other."""
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: tmp_path)
    client = server_client()
    environment = {
        "resources_server": {"type": "resources_servers", "name": "bird_sql_resources_server"},
        "verifier_sandbox": {"provider": "sandbox", "resources": {"cpu": paired_cpu, "memory_mib": 4096}},
    }
    client.global_config_dict = {
        "bird_sql_environment_server": {"environment_servers": {"single_agent_turn_legacy": environment}},
        "cache_dir": str(tmp_path),
    }
    settings = local_sandbox_settings(tmp_path)
    settings["sandbox_config"]["resources"] = {"cpu": 1, "memory_mib": 4096}
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1", port=20099, entrypoint="", name="bird_sql_resources_server", **settings
    )

    with caplog.at_level(logging.WARNING, logger="resources_servers.bird_sql.app"):
        BirdSqlResourcesServer(config=config, server_client=client)

    assert ("lends bird_sql a verifier group with" in caplog.text) is warned


@pytest.mark.parametrize("databases_dir, warned", [(None, True), ("/data/bird", False)], ids=["uploads", "mounted"])
def test_startup_warns_when_e2b_would_upload_every_database(tmp_path, monkeypatch, caplog, databases_dir, warned):
    """E2B's upload reads the whole file into memory, up to about 600 MB for each concurrent BIRD dev grade."""
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: tmp_path)
    client = server_client()
    client.global_config_dict = {"cache_dir": str(tmp_path)}
    settings = local_sandbox_settings(tmp_path)  # an inline E2B provider block
    settings["sandbox_config"]["databases_dir"] = databases_dir
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1", port=20099, entrypoint="", name="bird_sql_resources_server", **settings
    )

    with caplog.at_level(logging.WARNING, logger="resources_servers.bird_sql.app"):
        BirdSqlResourcesServer(config=config, server_client=client)

    assert ("E2B's upload reads the whole file" in caplog.text) is warned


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
        assert execute_sqlite(tiny_db, "SELEC BROKEN", timeout_s=30) is None


# ---------------------------------------------------------------------------
# execute_sqlite_async and execute_and_compare (asyncio.to_thread)
# ---------------------------------------------------------------------------


def _mock_execute_sqlite(monkeypatch, gold_result, pred_result):
    """Patch eval_utils.execute_sqlite to return canned results based on SQL string."""
    calls = []

    def fake_execute(db_path, sql, timeout_s=None, **_options):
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

    def slow_execute(db_path, sql, timeout_s=None, **_options):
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
    def slow_execute(db_path, sql, timeout_s=None, **_options):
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
    def slow_execute(db_path, sql, timeout_s=None, **_options):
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


# ---------------------------------------------------------------------------
# BirdSqlResourcesServer.verify end-to-end (mock the verifier sandbox)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_verify_gold_failure_logged_with_running_totals(server_with_mocked_dbs, monkeypatch, caplog):
    async def fake(**_kw):
        return SqliteGrade(False, "gold_sql_timeout")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fake)

    for _ in range(2):
        await server_with_mocked_dbs.verify(_make_verify_request("```sql\nSELECT 1\n```"))
    messages = [r.getMessage() for r in caplog.records if "gold-sql-timeout on" in r.getMessage()]
    assert len(messages) == 2
    assert "running totals over 2 verified" in messages[-1] and "gold-sql-timeout=2" in messages[-1]


@pytest.mark.asyncio
async def test_verify_no_codeblock_skips_execution(server_with_mocked_dbs, monkeypatch):
    """No ```sql``` block -> hard 0, no execution attempted (no query to run)."""

    async def fail_if_called(**_kw):
        raise AssertionError("the verifier sandbox should not be called when no SQL was extracted")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fail_if_called)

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
        raise AssertionError("the verifier sandbox should not be called when no SQL was extracted")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fail_if_called)

    body = _make_verify_request("")
    resp = await server_with_mocked_dbs.verify(body)
    assert resp.reward == 0.0
    assert resp.had_codeblock is False
    assert resp.extracted_sql is None
    assert resp.failure_reason == FailureCode.NO_SQL_EXTRACTED


@pytest.mark.asyncio
async def test_verify_match(server_with_mocked_dbs, monkeypatch):
    async def fake(**_kw):
        return SqliteGrade(True, None)

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fake)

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
    # Never graded, so recovery may grade the kept answer again.
    assert resp.evaluation_completed is False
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
        return SqliteGrade(False, None)

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fake)

    body = _make_verify_request("```sql\nSELECT 2\n```")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 0.0, FailureCode.RESULT_MISMATCH)
    assert resp.execution_match is False
    assert resp.had_codeblock is True


@pytest.mark.asyncio
async def test_verify_pred_sql_error_with_codeblock(server_with_mocked_dbs, monkeypatch):
    """The model's own query failing is a wrong answer (the official BIRD rule), so it stays a scored 0."""

    async def fake(**_kw):
        return SqliteGrade(False, "pred_sql_error")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fake)

    body = _make_verify_request("```sql\nBROKEN SQL\n```")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 0.0, FailureCode.EXECUTION_ERROR)


@pytest.mark.asyncio
async def test_verify_pred_sql_timeout_with_codeblock(server_with_mocked_dbs, monkeypatch):
    async def fake(**_kw):
        return SqliteGrade(False, "pred_sql_timeout")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fake)

    body = _make_verify_request("```sql\nSLOW SQL\n```")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 0.0, FailureCode.EXECUTION_TIMEOUT)


@pytest.mark.asyncio
async def test_verify_gold_sql_error_is_a_typed_verifier_failure(server_with_mocked_dbs, monkeypatch):
    """A gold query that cannot run was never the model's doing: masked and typed, never a scored 0."""

    async def fake(**_kw):
        return SqliteGrade(False, "gold_sql_error")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fake)

    body = _make_verify_request("```sql\nSELECT 1\n```")
    with RequestFailureLog.capture() as log:
        resp = await server_with_mocked_dbs.verify(body)
    _assert_verifier_failure(resp, FailureCode.GOLD_EXECUTION_ERROR, "SELECT 1")
    assert _observed_verifier_failures(log) == [("resources_server", VERIFIER_ERROR, "verify", "verification", None)]


@pytest.mark.asyncio
async def test_verify_gold_sql_timeout_is_a_typed_verifier_failure(server_with_mocked_dbs, monkeypatch):
    async def fake(**_kw):
        return SqliteGrade(False, "gold_sql_timeout")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fake)

    body = _make_verify_request("```sql\nSELECT 1\n```")
    with RequestFailureLog.capture() as log:
        resp = await server_with_mocked_dbs.verify(body)
    _assert_verifier_failure(resp, FailureCode.GOLD_EXECUTION_TIMEOUT, "SELECT 1")
    assert _observed_verifier_failures(log) == [("resources_server", VERIFIER_ERROR, "verify", "verification", None)]


@pytest.mark.asyncio
async def test_verify_crash_is_a_typed_verifier_failure(server_with_mocked_dbs, monkeypatch):
    """A crash inside the grader is reported with its cause, not scored as a wrong answer."""

    async def fake(**_kw):
        raise RuntimeError("boom")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fake)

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
        raise AssertionError("the verifier sandbox should not run without a database")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fail_if_called)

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
async def test_verify_correct_answer_against_real_database_scores_one(server_with_mocked_dbs, tiny_db):
    body = _make_verify_request("```sql\nSELECT x FROM t ORDER BY x DESC\n```", gt_sql="SELECT x FROM t")
    resp = await server_with_mocked_dbs.verify(body)
    _assert_scored(resp, 1.0, FailureCode.NONE)
    assert resp.execution_match is True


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


def _refuse_host_execution(monkeypatch) -> None:
    """Fail the test if any query runs on this host's SQLite instead of in the verifier sandbox."""

    def host_execute(*_args, **_kwargs):
        raise AssertionError("SQL ran on the Resources Server host")

    monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", host_execute)


def _request_for(placement: str, text: str = "```sql\nSELECT 1\n```") -> BirdSqlVerifyRequest:
    """A /verify body that a lent group comes with (``lent``) or that grades on a fresh sandbox (``own``)."""
    return _lent_request(text) if placement == "lent" else _make_verify_request(text)


@pytest.mark.parametrize("placement", ["own", "lent"])
@pytest.mark.asyncio
async def test_verify_sandbox_that_never_grades_is_retried_then_masked_as_incomplete(
    server_with_mocked_dbs, monkeypatch, caplog, placement
):
    """No host fallback: each attempt gets a fresh sandbox, or a new directory of the lent group on the database an
    earlier attempt of the same /verify uploaded there, and when none grades the row is masked, not scored 0."""
    lent, attempts = _LentSandbox(), []

    async def _borrow(access):
        return lent

    async def down(*_args, **kwargs):
        attempts.append(kwargs)
        raise SandboxVerificationError(PROVIDER_UNAVAILABLE, "provider refused the sandbox")

    monkeypatch.setattr("resources_servers.bird_sql.app.borrow", _borrow)
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", down)
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_lent_sandbox", down)
    _refuse_host_execution(monkeypatch)

    with RequestFailureLog.capture() as log, caplog.at_level(logging.WARNING, logger="resources_servers.bird_sql.app"):
        resp = await server_with_mocked_dbs.verify(_request_for(placement))

    assert len(attempts) == server_with_mocked_dbs.config.inconclusive_verification_retries + 1 == 3
    assert resp.reward == 0.0
    assert resp.mask_sample is True
    assert resp.evaluation_completed is False
    assert resp.failure_kind == PROVIDER_UNAVAILABLE
    assert resp.failure_reason == FailureCode.SANDBOX_ERROR
    assert resp.extracted_sql == "SELECT 1"
    assert _observed_verifier_failures(log) == [
        ("resources_server", PROVIDER_UNAVAILABLE, "verify", "verification", "SandboxVerificationError")
    ]
    # Each failed attempt is logged with the sandbox it graded in.
    failed = [record.getMessage() for record in caplog.records if "failed on id=" in record.getMessage()]
    assert len(failed) == 3 and all(f"BIRD verifier sandbox ({placement}) failed" in message for message in failed)
    if placement == "lent":
        # Every attempt borrowed the lent group, released its client, and shared the /verify's database copy.
        assert all("delivered" in kwargs for kwargs in attempts) and lent.disconnected == 3
        assert all(kwargs["delivered"] is attempts[0]["delivered"] for kwargs in attempts)
    else:
        assert all("provider" in kwargs for kwargs in attempts) and lent.disconnected == 0


@pytest.mark.parametrize("placement", ["own", "lent"])
@pytest.mark.asyncio
async def test_verify_scores_the_grade_of_a_retry_after_a_failed_sandbox(
    server_with_mocked_dbs, monkeypatch, placement
):
    outcomes = [SandboxVerificationError(VERIFIER_ERROR, "runner was killed"), SqliteGrade(True, None)]

    async def _borrow(access):
        return _LentSandbox()

    async def flaky(*_args, **_kwargs):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("resources_servers.bird_sql.app.borrow", _borrow)
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", flaky)
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_lent_sandbox", flaky)

    resp = await server_with_mocked_dbs.verify(_request_for(placement))

    _assert_scored(resp, 1.0, FailureCode.NONE)
    assert resp.evaluation_completed is True
    assert outcomes == []


@pytest.mark.asyncio
async def test_verify_sends_the_row_database_and_both_queries_to_the_sandbox(
    server_with_mocked_dbs, tiny_db, monkeypatch
):
    seen = {}

    async def grade(**kwargs):
        seen.update(kwargs)
        return SqliteGrade(False, "pred_sql_error")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", grade)

    resp = await server_with_mocked_dbs.verify(
        _make_verify_request("```sql\nSELECT nope FROM t\n```", gt_sql="SELECT x FROM t")
    )

    _assert_scored(resp, 0.0, FailureCode.EXECUTION_ERROR)
    assert (seen["database"], seen["db_id"], seen["gold_sql"], seen["pred_sql"]) == (
        tiny_db,
        "TestDB",
        "SELECT x FROM t",
        "SELECT nope FROM t",
    )
    assert seen["sql_execution_timeout_s"] == 10.0
    assert seen["metadata"] == {"db_id": "TestDB"}
    # The server's own sandbox starts with the configured provider's no_network rule.
    assert seen["config"].provider_options["network_policy"] == {"defaultAction": "deny", "egress": []}


@pytest.mark.asyncio
async def test_startup_probe_grades_on_the_smallest_database_and_reports_its_sqlite(
    server_with_mocked_dbs, tmp_path, caplog
):
    """The probe grades a known answer through the real runner (local provider here) on the smallest database."""
    big = tmp_path / "BigDB" / "BigDB.sqlite"
    big.parent.mkdir()
    big.write_bytes(b"x" * 4096)  # not a database: probing it would fail
    with caplog.at_level(logging.INFO, logger="resources_servers.bird_sql.app"):
        await server_with_mocked_dbs._probe_sandbox()
    [record] = [r for r in caplog.records if "verifier sandbox ready" in r.getMessage()]
    assert f"grades with SQLite {sqlite3.sqlite_version}" in record.getMessage()
    # A report, not a warning: a normal start logs no warning.
    assert record.levelno == logging.INFO


@pytest.mark.asyncio
async def test_server_startup_runs_the_probe_and_a_failed_probe_aborts_it(server_with_mocked_dbs, monkeypatch):
    monkeypatch.setattr(SimpleResourcesServer, "setup_webserver", lambda self: FastAPI())
    probes = []

    async def probe(self):
        probes.append(self)
        raise RuntimeError("cannot grade")

    monkeypatch.setattr(BirdSqlResourcesServer, "_probe_sandbox", probe)
    app = server_with_mocked_dbs.setup_webserver()

    with pytest.raises(RuntimeError, match="cannot grade"):
        async with app.router.lifespan_context(app):
            pass
    assert probes == [server_with_mocked_dbs]


def test_other_dialects_start_without_a_sandbox_probe(tmp_path, monkeypatch):
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: tmp_path)
    monkeypatch.setattr("resources_servers.bird_sql.setup_bird_spark.ensure_bird_spark", lambda *_a: {})
    base = FastAPI()
    parent_lifespan = base.router.lifespan_context
    monkeypatch.setattr(SimpleResourcesServer, "setup_webserver", lambda self: base)
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1", port=20099, entrypoint="", bird_sql_dir=str(tmp_path), dialect="spark"
    )
    server = BirdSqlResourcesServer(config=config, server_client=server_client())

    assert server.setup_webserver().router.lifespan_context is parent_lifespan


@pytest.mark.parametrize("databases_dir", [None, "/data/bird"])
@pytest.mark.asyncio
async def test_startup_probe_opens_every_mounted_database(
    server_with_mocked_dbs, tmp_path, monkeypatch, databases_dir
):
    """A mounted database that does not open fails startup instead of masking every row it holds."""
    (tmp_path / "OtherDB").mkdir()
    (tmp_path / "OtherDB" / "OtherDB.sqlite").write_bytes(b"x" * 4096)
    seen = {}

    async def probe(**kwargs):
        seen.update(kwargs)
        return "3.53.1"

    monkeypatch.setattr("resources_servers.bird_sql.app.probe_sandbox", probe)
    server_with_mocked_dbs.config.sandbox_config.databases_dir = databases_dir

    await server_with_mocked_dbs._probe_sandbox()

    expected = [f"/data/bird/{name}/{name}.sqlite" for name in ("OtherDB", "TestDB")] if databases_dir else []
    assert list(seen["check_databases"]) == expected


@pytest.mark.asyncio
async def test_startup_fails_when_the_verifier_sandbox_cannot_grade(server_with_mocked_dbs, monkeypatch):
    async def down(**_kwargs):
        raise SandboxVerificationError(PROVIDER_UNAVAILABLE, "cannot reach the Docker daemon")

    monkeypatch.setattr("resources_servers.bird_sql.app.probe_sandbox", down)
    with pytest.raises(RuntimeError, match="cannot grade: cannot reach the Docker daemon"):
        await server_with_mocked_dbs._probe_sandbox()


@pytest.mark.asyncio
async def test_startup_says_when_the_pinned_python_cannot_be_downloaded(server_with_mocked_dbs, monkeypatch):
    """An offline host fails startup on the runtime's download, which the error names, not on the sandbox."""

    class OfflineRuntime:
        python = "/tmp/nemo-gym-bird-sql-grader-runtime-test/python/bin/python3"

        async def is_installed(self, sandbox) -> bool:
            return False

        async def install(self, sandbox, *, timeout_s: float) -> None:
            raise OSError("Network is unreachable")

    monkeypatch.setattr("resources_servers.bird_sql.verifier_sandbox.GRADER_RUNTIME", OfflineRuntime())
    # Grade on the pinned runtime, as the shipped config does, instead of this test's interpreter.
    server = server_with_mocked_dbs
    server._sqlite_sandbox_config = server._sqlite_sandbox_config.model_copy(update={"python": None})

    with pytest.raises(RuntimeError) as raised:
        await server._probe_sandbox()

    message = str(raised.value)
    assert message.startswith("BIRD cannot grade without its pinned Python: downloading the grader's pinned Python")
    assert "Network is unreachable" in message and "cache_dir" in message and "sandbox_config.python" in message


def test_server_refuses_to_start_without_its_sandbox_block(tmp_path, monkeypatch):
    """A missing provider config fails startup instead of masking every row."""
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: tmp_path)
    config = BirdSqlResourcesServerConfig(host="127.0.0.1", port=20099, entrypoint="", bird_sql_dir=str(tmp_path))

    with pytest.raises(ValueError, match="'sandbox' is not defined"):
        BirdSqlResourcesServer(config=config, server_client=server_client())


# ---------------------------------------------------------------------------
# The verifier group an Environment Server lends /verify
# ---------------------------------------------------------------------------

_ACCESS = {
    "connection": {"kind": "direct", "provider_config_ref": "sandbox", "descriptor": {"sandbox_id": "attempt-1"}},
    "workdir": "/tmp/bird_sql",
}


def _lent_request(
    text: str = "```sql\nSELECT x FROM t\n```", access: dict = _ACCESS, **kwargs
) -> BirdSqlVerifyRequest:
    body = _make_verify_request(text, **kwargs).model_dump(mode="json")
    return BirdSqlVerifyRequest.model_validate(body | {NG_SANDBOX_ACCESS_KEY: access})


class _LentSandbox:
    """Stands in for the BorrowedSandbox that borrow() returns; records whether its client was released."""

    def __init__(self, disconnect_error: Exception | None = None) -> None:
        self.disconnected = 0
        self._disconnect_error = disconnect_error

    async def disconnect(self) -> None:
        self.disconnected += 1
        if self._disconnect_error is not None:
            raise self._disconnect_error


def _no_fresh_sandbox(monkeypatch) -> None:
    async def fresh(**_kwargs):
        raise AssertionError("a lent group was given, so no sandbox of this server's own may start")

    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fresh)


def test_the_seed_declares_a_separate_verifier_from_the_grading_image(server_with_mocked_dbs):
    """The Environment Server starts the verifier's group from whatever image and work_dir this server grades with."""
    sandbox_config = server_with_mocked_dbs.config.sandbox_config
    sandbox_config.image, sandbox_config.work_dir = "registry.example/bird-grader:1", "/srv/grade"

    declaration = server_with_mocked_dbs.sandbox_declaration(MagicMock(spec=ResourcesSeedSessionRequest))

    assert declaration == {
        "sandbox_group": SandboxGroupSpec(image="registry.example/bird-grader:1", workdir="/srv/grade"),
        "verifier_mode": "separate",
    }


def test_spark_declares_no_verifier_group(tmp_path, monkeypatch):
    """Spark (and PostgreSQL) grade on their engines in this server, so the seed asks for no sandbox."""
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", lambda _path: tmp_path)
    monkeypatch.setattr("resources_servers.bird_sql.setup_bird_spark.ensure_bird_spark", lambda *_a: {})
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1", port=20099, entrypoint="", bird_sql_dir=str(tmp_path), dialect="spark"
    )
    server = BirdSqlResourcesServer(config=config, server_client=server_client())

    declaration = server.sandbox_declaration(MagicMock(spec=ResourcesSeedSessionRequest))

    assert declaration == {"sandbox_group": None, "verifier_mode": "none"}
    # What the Environment Server reads back from the seed reply. Whether the dump keeps an explicit "none" differs
    # between base versions; the parsed placement does not.
    wire = ResourcesSeedSessionResponse(resources_session_id="s", **declaration).model_dump(mode="json")
    seen = ResourcesSeedSessionResponse.model_validate(wire)
    assert (seen.sandbox_group, seen.sandbox_access, seen.verifier_mode) == (None, None, "none")


@pytest.mark.parametrize("dialect", ["spark", "postgres"])
def test_shipped_config_launches_spark_and_postgres_without_a_sandbox_block(dialect):
    """A launch resolves an explicitly set sandbox_provider whatever the dialect (BaseServer.run_webserver), and
    benchmarks/birdbench/eval.sh composes no `sandbox` block for Spark or PostgreSQL, which grade on their engines."""
    recipe = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/bird_sql.yaml")
    grader = OmegaConf.to_container(recipe.bird_sql_resources_server.resources_servers.bird_sql)
    config = BirdSqlResourcesServerConfig(**{**grader, "dialect": dialect}, host="127.0.0.1", port=8000)
    # The launch's check, against a composition with no provider block.
    if "sandbox_provider" in config.model_fields_set:
        resolve_provider_config(config.sandbox_provider, {})


def test_shipped_pairing_allocates_only_the_grader():
    recipe = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/bird_sql.yaml")
    environment = recipe.bird_sql_environment_server.environment_servers.single_agent_turn_legacy
    config = SingleAgentTurnLegacyEnvironmentServerConfig(
        **environment, name="bird_sql_environment_server", host="127.0.0.1", port=8000
    )
    grader = recipe.bird_sql_resources_server.resources_servers.bird_sql
    assert config.sandbox_provider is None and config.sandbox_config is None
    # bird_sql's own sandboxes use the default provider; the config leaves it unset (see the launch test above).
    assert "sandbox_provider" not in grader
    assert config.verifier_sandbox.provider == BirdSqlResourcesServerConfig.model_fields["sandbox_provider"].default
    # The per-query timeouts run on the same CPU as in a fresh sandbox, and the runner's cap fits in its memory.
    assert config.verifier_sandbox.resources == grader.sandbox_config.resources
    # Both placements carry the same labels, from one copy in the config.
    assert config.verifier_sandbox.metadata == grader.sandbox_config.metadata == {"benchmark": "bird_sql"}
    assert grader.sandbox_config.memory_limit_mib < config.verifier_sandbox.resources["memory_mib"]
    # A tool grant would make the Environment Server refuse the verifier-only placement.
    assert not config.resources_tool_transports
    # Each admitted episode holds a group while its grade waits for a slot, so admission bounds the live groups.
    assert config.max_concurrent_episodes is not None
    assert config.max_concurrent_episodes <= grader.max_concurrency


@pytest.mark.asyncio
async def test_verify_grades_in_the_lent_group_with_the_real_runner(server_with_mocked_dbs, tiny_db, monkeypatch):
    """The lent group gets the runner and the database and grades both queries; this server starts no sandbox."""

    class _Held(AsyncSandbox):
        disconnected = 0

        async def disconnect(self) -> None:
            type(self).disconnected += 1

    held = _Held({"local": {}})
    await held.start(SandboxSpec())
    borrowed = []

    async def _borrow(access):
        borrowed.append(access)
        return held

    monkeypatch.setattr("resources_servers.bird_sql.app.borrow", _borrow)
    _no_fresh_sandbox(monkeypatch)
    _refuse_host_execution(monkeypatch)
    try:
        right = await server_with_mocked_dbs.verify(_lent_request(gt_sql="SELECT x FROM t ORDER BY x DESC"))
        wrong = await server_with_mocked_dbs.verify(_lent_request("```sql\nSELECT x FROM t WHERE x > 1\n```"))
        # Its owner stops it: the grades leave it running.
        assert (await held.exec("true")).return_code == 0
    finally:
        await held.stop()

    _assert_scored(right, 1.0, FailureCode.NONE)
    _assert_scored(wrong, 0.0, FailureCode.RESULT_MISMATCH)
    assert borrowed == [SandboxAccess.model_validate(_ACCESS)] * 2
    assert _Held.disconnected == 2
    assert NG_SANDBOX_ACCESS_KEY not in right.model_dump()


@pytest.mark.asyncio
async def test_a_lent_group_that_cannot_be_borrowed_is_masked_as_provider_unavailable(
    server_with_mocked_dbs, monkeypatch
):
    borrows = []

    async def _borrow(access):
        borrows.append(access)
        raise RuntimeError("provider 'docker' cannot reconnect")

    monkeypatch.setattr("resources_servers.bird_sql.app.borrow", _borrow)
    _no_fresh_sandbox(monkeypatch)

    resp = await server_with_mocked_dbs.verify(_lent_request("```sql\nSELECT 1\n```"))

    assert len(borrows) == server_with_mocked_dbs.config.inconclusive_verification_retries + 1
    assert (resp.mask_sample, resp.failure_kind, resp.failure_reason) == (
        True,
        PROVIDER_UNAVAILABLE,
        FailureCode.SANDBOX_ERROR,
    )


@pytest.mark.asyncio
async def test_a_missing_provider_sdk_fails_the_request_instead_of_masking_every_row(
    server_with_mocked_dbs, monkeypatch
):
    async def _borrow(access):
        raise ImportError("no provider SDK")

    monkeypatch.setattr("resources_servers.bird_sql.app.borrow", _borrow)
    with pytest.raises(ImportError):
        await server_with_mocked_dbs.verify(_lent_request("```sql\nSELECT 1\n```"))


@pytest.mark.asyncio
async def test_a_failed_release_keeps_the_grade(server_with_mocked_dbs, monkeypatch, caplog):
    lent = _LentSandbox(disconnect_error=TimeoutError())

    async def _borrow(access):
        return lent

    async def _grade(sandbox, **kwargs):
        return SqliteGrade(True, None)

    monkeypatch.setattr("resources_servers.bird_sql.app.borrow", _borrow)
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_lent_sandbox", _grade)

    resp = await server_with_mocked_dbs.verify(_lent_request("```sql\nSELECT 1\n```"))

    _assert_scored(resp, 1.0, FailureCode.NONE)
    assert lent.disconnected == 1
    assert "could not release its client" in caplog.text


@pytest.mark.asyncio
async def test_grades_in_one_lent_group_run_one_at_a_time(server_with_mocked_dbs, monkeypatch):
    """A /verify resent after a dropped connection must not share the group's CPU and memory with the first."""
    running, peak, overlap = {}, {}, []

    async def _borrow(access):
        sandbox = _LentSandbox()
        sandbox.sandbox_id = access.connection.descriptor["sandbox_id"]
        return sandbox

    async def _grade(sandbox, **kwargs):
        running[sandbox.sandbox_id] = running.get(sandbox.sandbox_id, 0) + 1
        peak[sandbox.sandbox_id] = max(peak.get(sandbox.sandbox_id, 0), running[sandbox.sandbox_id])
        overlap.append(sum(running.values()))
        await asyncio.sleep(0.05)
        running[sandbox.sandbox_id] -= 1
        return SqliteGrade(True, None)

    def _request(sandbox_id: str) -> BirdSqlVerifyRequest:
        access = {**_ACCESS, "connection": {**_ACCESS["connection"], "descriptor": {"sandbox_id": sandbox_id}}}
        return _lent_request("```sql\nSELECT 1\n```", access=access)

    monkeypatch.setattr("resources_servers.bird_sql.app.borrow", _borrow)
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_lent_sandbox", _grade)
    await asyncio.wait_for(
        asyncio.gather(
            *(server_with_mocked_dbs.verify(_request(name)) for name in ("attempt-1", "attempt-1", "attempt-2"))
        ),
        timeout=10,
    )

    # The two grades in attempt-1's group ran one after the other; attempt-2's did not wait for them.
    assert peak == {"attempt-1": 1, "attempt-2": 1}
    assert max(overlap) == 2
    # No lock outlives the grades that held it.
    assert len(server_with_mocked_dbs._lent_sandbox_locks) == 0


def _lent_request_in(sandbox_id: str) -> BirdSqlVerifyRequest:
    access = {**_ACCESS, "connection": {**_ACCESS["connection"], "descriptor": {"sandbox_id": sandbox_id}}}
    return _lent_request("```sql\nSELECT 1\n```", access=access)


@pytest.mark.parametrize("lent", [True, False], ids=["lent", "own"])
@pytest.mark.asyncio
async def test_max_concurrency_bounds_grades_in_lent_groups_and_own_sandboxes(
    server_with_mocked_dbs, monkeypatch, lent
):
    """Each grade uploads the row's database from this server, so max_concurrency bounds them on both paths."""
    running, peak = [0], [0]

    async def _grade(*_args, **_kwargs):
        running[0] += 1
        peak[0] = max(peak[0], running[0])
        await asyncio.sleep(0.02)
        running[0] -= 1
        return SqliteGrade(True, None)

    async def _borrow(access):
        return _LentSandbox()

    monkeypatch.setattr("resources_servers.bird_sql.app.borrow", _borrow)
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_lent_sandbox", _grade)
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", _grade)
    requests = [
        _lent_request_in(f"attempt-{i}") if lent else _make_verify_request("```sql\nSELECT 1\n```") for i in range(10)
    ]

    await asyncio.wait_for(asyncio.gather(*(server_with_mocked_dbs.verify(r) for r in requests)), timeout=10)

    assert peak[0] == server_with_mocked_dbs.config.max_concurrency == 4


@pytest.mark.asyncio
async def test_a_cancelled_lent_grade_releases_its_client_lock_and_slot(server_with_mocked_dbs, monkeypatch):
    """A /verify whose client went away releases what it held, so a resent /verify grades at once."""
    lent, started = [], asyncio.Event()

    async def _borrow(access):
        lent.append(_LentSandbox())
        return lent[-1]

    async def _stuck(*_args, **_kwargs):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr("resources_servers.bird_sql.app.borrow", _borrow)
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_lent_sandbox", _stuck)
    task = asyncio.create_task(server_with_mocked_dbs.verify(_lent_request_in("attempt-1")))
    await asyncio.wait_for(started.wait(), timeout=5)

    task.cancel()
    await asyncio.wait([task], timeout=5)

    assert task.cancelled()
    del task
    gc.collect()  # a cancelled task that is still referenced keeps its lock alive
    assert [sandbox.disconnected for sandbox in lent] == [1]
    assert server_with_mocked_dbs._semaphore._value == server_with_mocked_dbs.config.max_concurrency
    assert len(server_with_mocked_dbs._lent_sandbox_locks) == 0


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
            [r(0.0, failure_reason="unknown_error"), r(0.0)],  # a verifier crash, a wrong result
        ]
        metrics = server_with_mocked_dbs.compute_metrics(tasks)

        expected_counts = {
            "rollouts": 10,
            "no_sql": 2,
            "gold-sql-timeout": 1,
            "pred-sql-timeout": 1,
            "sql-timeout": 2,
            "gold-sql-error": 1,
            "pred-sql-error": 1,
            "sql_errors": 2,
            "unclean": 7,  # everything except the correct and the two wrong-result rollouts
        }
        assert {k: metrics[f"{k}_count"] for k in expected_counts} == expected_counts
        assert metrics["pass@1[avg-of-2]/accuracy"] == pytest.approx(100 * 1 / 10)
        assert metrics["pass@1[avg-of-2]/no_sql"] == pytest.approx(100 * 2 / 10)
        assert metrics["pass@1[avg-of-2]/unclean"] == pytest.approx(100 * 7 / 10)
        assert metrics["pass@1[avg-of-2]/sql-timeout"] == pytest.approx(100 * 2 / 10)

    @pytest.mark.asyncio
    async def test_aggregate_metrics_count_masked_rows_by_failure_reason(self, server_with_mocked_dbs):
        """Masked rows never reach compute_metrics, so a sandbox outage shows only in these counts."""

        def row(task: int, rollout: int, reward: float, reason: str, masked: bool = False) -> dict:
            return {
                "_ng_task_index": task,
                "_ng_rollout_index": rollout,
                **self._task_result(reward, failure_reason=reason),
                **({"mask_sample": True, "failure_kind": "provider_unavailable"} if masked else {}),
            }

        rows = [
            row(0, 0, 1.0, "none"),
            row(0, 1, 0.0, "result_mismatch"),
            row(1, 0, 0.0, "sandbox_error", masked=True),
            row(1, 1, 0.0, "sandbox_error", masked=True),
            row(2, 0, 0.0, "gold_execution_error", masked=True),
        ]

        metrics = await server_with_mocked_dbs.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))

        agent = metrics.agent_metrics
        assert {key: value for key, value in agent.items() if key.startswith("masked/")} == {
            "masked/gold_execution_error_count": 1,
            "masked/sandbox_error_count": 2,
        }
        assert agent["coverage/masked_rollouts"] == 3
        assert agent["rollouts_count"] == 2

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
        monkeypatch.setattr("resources_servers.bird_sql.eval_utils.execute_sqlite", lambda *_a, **_k: [(1,)])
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
    monkeypatch.setattr("resources_servers.bird_sql.app.grade_in_fresh_sandbox", fail_sqlite)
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
        host="127.0.0.1",
        port=20099,
        entrypoint="",
        bird_sql_dir=str(tmp_path),
        split="train",
        **local_sandbox_settings(tmp_path),
    )
    server = BirdSqlResourcesServer(config=config, server_client=server_client())
    assert server._db_path("db1") == train_dir / "train_databases" / "db1" / "db1.sqlite"


def test_split_defaults_to_dev(server_with_mocked_dbs, tmp_path):
    assert server_with_mocked_dbs.config.split == "dev"
    assert server_with_mocked_dbs._db_path("db1") == tmp_path / "db1" / "db1.sqlite"
