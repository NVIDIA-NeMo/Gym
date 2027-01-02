# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for running bird_sql's gold and predicted SQL in a provider sandbox."""

import asyncio
import functools
import importlib.util
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.core import PROVIDER_UNAVAILABLE, VERIFIER_ERROR
from nemo_gym.sandbox import LocalProvider, SandboxExecResult, SandboxHandle
from nemo_gym.verification import RUNNER_FILE, SandboxVerificationConfig, SandboxVerificationError
from resources_servers.bird_sql import sandbox_execution
from resources_servers.bird_sql.app import BirdSqlResourcesServer, BirdSqlResourcesServerConfig, FailureCode
from resources_servers.bird_sql.eval_utils import execute_and_compare
from resources_servers.bird_sql.gold_results import encode_rows, gold_result_path
from resources_servers.bird_sql.sandbox_execution import (
    exec_timeout_s,
    execute_and_compare_in_sandbox,
    sandbox_db_path,
    validate_sandbox_provider,
)
from resources_servers.bird_sql.tests.test_app import _make_verify_request


_SERVER_DIR = Path(__file__).parent.parent


_RUNAWAY = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c"
_GOLD = "SELECT x FROM t"


def _sql_block(sql: str) -> str:
    return f"```sql\n{sql}\n```"


@pytest.fixture
def databases_dir(tmp_path) -> Path:
    """``<dir>/TestDB/TestDB.sqlite`` with one table ``t(x)`` holding 1, 2, 3."""
    root = tmp_path / "databases"
    (root / "TestDB").mkdir(parents=True)
    conn = sqlite3.connect(str(root / "TestDB" / "TestDB.sqlite"))
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,), (3,)])
    conn.commit()
    conn.close()
    return root


class _FakeProvider:
    """Records what the sandbox path asks of a provider and returns a canned result file."""

    name = "fake"

    def __init__(self, *, result_json: str = '{"match": true, "error": null}') -> None:
        self._result_json = result_json
        self.specs = []
        self.uploads = {}
        self.execs = []
        self.closed = 0

    async def create(self, spec):
        self.specs.append(spec)
        return SandboxHandle(sandbox_id="fake-1", provider_name=self.name, raw={})

    async def upload_file(self, handle, source_path, target_path):
        self.uploads[target_path] = Path(source_path).read_text(encoding="utf-8")

    async def exec(self, handle, command, *, cwd=None, env=None, timeout_s=None, user=None):
        self.execs.append((command, timeout_s))
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    async def download_file(self, handle, source_path, target_path):
        Path(target_path).write_text(self._result_json)

    async def close(self, handle):
        self.closed += 1

    async def aclose(self):
        pass


async def _grade(provider, pred_sql: str = _GOLD, *, db_path: str = "/data/db/TestDB/TestDB.sqlite", **kwargs):
    kwargs.setdefault("config", SandboxVerificationConfig(image="bird-sql-verifier:test"))
    kwargs.setdefault("gold_sql", _GOLD)
    kwargs.setdefault("timeout_s", 30.0)
    return await execute_and_compare_in_sandbox(
        db_path=db_path, pred_sql=pred_sql, provider=provider, metadata={"benchmark": "bird-sql"}, **kwargs
    )


class TestRequest:
    async def test_uploads_request_and_deadline(self) -> None:
        provider = _FakeProvider()
        assert await _grade(provider, "SELECT x FROM t ORDER BY x") == (True, None)

        (spec,) = provider.specs
        assert spec.image == "bird-sql-verifier:test"
        assert spec.metadata == {"benchmark": "bird-sql"}
        call_dir = next(iter(provider.uploads)).removeprefix("/tmp/bird_sql_verify/").split("/")[0]
        prefix = f"/tmp/bird_sql_verify/{call_dir}"
        # Only the runner, the shared execution code and the request go in: no database, nothing else of the server.
        assert set(provider.uploads) == {
            f"{prefix}/{RUNNER_FILE}",
            f"{prefix}/eval_utils.py",
            f"{prefix}/gold_results.py",
            f"{prefix}/request.json",
        }
        assert json.loads(provider.uploads[f"{prefix}/request.json"]) == {
            "dialect": "sqlite",
            "db_path": "/data/db/TestDB/TestDB.sqlite",
            "gold_sql": _GOLD,
            "pred_sql": "SELECT x FROM t ORDER BY x",
            "timeout_s": 30.0,
            "database_read_timeout_s": 240,
        }
        (command, timeout_s), *_ = provider.execs
        assert f"{RUNNER_FILE} request.json result.json" in command
        # Reading the database file (240 s), both queries run to their backstop (30 s + 10 s each), plus the
        # runner's own overhead.
        assert timeout_s == exec_timeout_s(30.0) == 380.0
        assert provider.closed == 1

    async def test_error_tag_is_returned(self) -> None:
        provider = _FakeProvider(result_json='{"match": false, "error": "pred_sql_timeout"}')
        assert await _grade(provider) == (False, "pred_sql_timeout")

    @pytest.mark.parametrize(
        "result_json",
        ['{"match": "yes"}', '{"match": true, "error": "something_else"}', '{"error": null}', "not json"],
    )
    async def test_malformed_result_is_verifier_error(self, result_json: str) -> None:
        provider = _FakeProvider(result_json=result_json)
        with pytest.raises(SandboxVerificationError) as error:
            await _grade(provider)
        assert error.value.failure_kind == VERIFIER_ERROR
        assert provider.closed == 1


class TestSandboxDbPath:
    def test_layout(self) -> None:
        assert sandbox_db_path("/data/db/", "california_schools") == (
            "/data/db/california_schools/california_schools.sqlite"
        )
        assert sandbox_db_path("/data/db", "my db.v2") == "/data/db/my db.v2/my db.v2.sqlite"

    @pytest.mark.parametrize("db_id", ["", ".", "..", "../etc", "a/b", "a\\b", "a\x00b"])
    def test_rejects_names_that_are_not_plain(self, db_id: str) -> None:
        with pytest.raises(ValueError):
            sandbox_db_path("/data/db", db_id)


class TestLocalProvider:
    """The real runner and ``eval_utils`` through the unisolated ``local`` provider."""

    async def _grade_locally(self, tmp_path: Path, databases_dir: Path, pred_sql: str, **kwargs):
        kwargs.setdefault("timeout_s", 10.0)
        kwargs.setdefault("config", SandboxVerificationConfig(python=sys.executable))
        return await _grade(
            {"local": {}},
            pred_sql,
            db_path=kwargs.pop("db_path", sandbox_db_path(str(databases_dir), "TestDB")),
            work_dir=str(tmp_path / "work"),
            **kwargs,
        )

    async def test_matching_query(self, tmp_path, databases_dir) -> None:
        assert await self._grade_locally(tmp_path, databases_dir, "SELECT x FROM t ORDER BY x DESC") == (True, None)

    async def test_query_failures_are_results(self, tmp_path, databases_dir) -> None:
        grade = functools.partial(self._grade_locally, tmp_path, databases_dir)
        assert await grade("SELECT x FROM t WHERE x > 1") == (False, None)
        assert await grade("SELECT nope FROM t") == (False, "pred_sql_error")
        assert await grade(_RUNAWAY, timeout_s=0.3) == (False, "pred_sql_timeout")
        assert await grade(_GOLD, gold_sql="SELECT nope FROM t") == (False, "gold_sql_error")
        assert await grade(_GOLD, gold_sql=_RUNAWAY, timeout_s=0.3) == (False, "gold_sql_timeout")

    async def test_missing_database_is_reported_and_not_created(self, tmp_path, databases_dir) -> None:
        missing = sandbox_db_path(str(databases_dir), "NoSuchDB")
        assert await self._grade_locally(tmp_path, databases_dir, _GOLD, db_path=missing) == (
            False,
            "database_missing",
        )
        assert not Path(missing).exists()

    @pytest.mark.parametrize(
        "gold_sql, pred_sql, timeout_s",
        [
            ("SELECT x FROM t", "SELECT x FROM t ORDER BY x DESC", 10.0),
            ("SELECT x FROM t", "SELECT x, x FROM t", 10.0),
            ("SELECT x, x * 2 FROM t", "SELECT x * 2, x FROM t", 10.0),
            ("SELECT count(*) FROM t", "SELECT 3", 10.0),
            ("SELECT count(*) FROM t", "SELECT 3.0", 10.0),
            ("SELECT x FROM t", "SELECT x FROM t LIMIT 2", 10.0),
            ("SELECT x FROM t", "SELECT x FROM t UNION ALL SELECT x FROM t", 10.0),
            ("SELECT NULL", "SELECT NULL", 10.0),
            ("SELECT 'a'", "SELECT x'61'", 10.0),
            ("SELECT x FROM t", "SELECT x FROM t; SELECT 1", 10.0),
            ("SELECT x FROM t", "DROP TABLE t", 10.0),
            ("SELECT x FROM t WHERE x > 99", "DELETE FROM t", 10.0),
            ("SELECT x FROM t", "", 10.0),
            ("SELECT x FROM t", "SELECT nope FROM t", 10.0),
            ("SELECT nope FROM t", "SELECT x FROM t", 10.0),
            ("SELECT x FROM t", _RUNAWAY, 0.3),
        ],
    )
    async def test_same_outcome_as_on_the_host(self, tmp_path, databases_dir, gold_sql, pred_sql, timeout_s) -> None:
        db_path = Path(sandbox_db_path(str(databases_dir), "TestDB"))
        untouched = db_path.read_bytes()
        match, _gold, _pred, error = await execute_and_compare(
            db_path, gold_sql=gold_sql, pred_sql=pred_sql, semaphore=asyncio.Semaphore(1), timeout_s=timeout_s
        )
        assert await self._grade_locally(
            tmp_path, databases_dir, pred_sql, gold_sql=gold_sql, timeout_s=timeout_s
        ) == (match, error)
        assert db_path.read_bytes() == untouched

    @pytest.mark.parametrize("pred_sql", ["DROP TABLE t", "DELETE FROM t", "CREATE TABLE u AS SELECT x FROM t"])
    async def test_a_statement_that_writes_fails_and_leaves_the_database_as_it_was(
        self, tmp_path, databases_dir, pred_sql
    ) -> None:
        # The database is opened read-only, as on the host.
        db_path = Path(sandbox_db_path(str(databases_dir), "TestDB"))
        untouched = db_path.read_bytes()
        assert await self._grade_locally(tmp_path, databases_dir, pred_sql) == (False, "pred_sql_error")
        assert db_path.read_bytes() == untouched
        assert sorted(p.name for p in db_path.parent.iterdir()) == [db_path.name]  # no journal left behind

    @pytest.mark.parametrize(
        "pred_sql, expected",
        [
            ("SELECT x FROM t ORDER BY x DESC", (True, None)),
            ("SELECT x FROM t WHERE x > 1", (False, None)),
            ("SELECT nope FROM t", (False, "pred_sql_error")),
            (_RUNAWAY, (False, "pred_sql_timeout")),
        ],
    )
    async def test_a_stored_gold_result_gives_the_same_outcome_without_running_the_gold_query(
        self, tmp_path, databases_dir, pred_sql, expected
    ) -> None:
        stored = Path(gold_result_path(str(tmp_path / "gold"), "TestDB", _GOLD))
        stored.parent.mkdir(parents=True)
        stored.write_text(encode_rows([(1,), (2,), (3,)]))
        timeout_s = 0.3 if pred_sql == _RUNAWAY else 10.0
        # The gold query sent is broken: the outcome can only be right if the stored rows were used instead.
        outcome = await self._grade_locally(
            tmp_path,
            databases_dir,
            pred_sql,
            gold_sql="SELECT nope FROM t",
            timeout_s=timeout_s,
            gold_result_path=str(stored),
        )
        assert outcome == expected
        # Removed before the model's query ran: it holds this task's answer.
        assert not stored.exists()

    async def test_a_stored_result_is_not_used_for_a_gold_query_that_reads_the_clock(
        self, tmp_path, databases_dir
    ) -> None:
        gold_sql = "SELECT x, strftime('%Y', 'now') FROM t"
        stored = Path(gold_result_path(str(tmp_path / "gold"), "TestDB", gold_sql))
        stored.parent.mkdir(parents=True)
        stored.write_text(encode_rows([(1, "1999"), (2, "1999"), (3, "1999")]))  # right in 1999
        outcome = await self._grade_locally(
            tmp_path, databases_dir, gold_sql, gold_sql=gold_sql, gold_result_path=str(stored)
        )
        assert outcome == (True, None)
        assert not stored.exists()

    async def test_without_a_stored_result_the_gold_query_runs(self, tmp_path, databases_dir) -> None:
        missing = gold_result_path(str(tmp_path / "gold"), "TestDB", _GOLD)
        assert await self._grade_locally(tmp_path, databases_dir, _GOLD, gold_result_path=missing) == (True, None)
        assert await self._grade_locally(
            tmp_path, databases_dir, _GOLD, gold_sql="SELECT nope FROM t", gold_result_path=missing
        ) == (False, "gold_sql_error")

    def test_runner_reads_the_database_file_before_timing_a_query(self, tmp_path, monkeypatch) -> None:
        monkeypatch.syspath_prepend(str(_SERVER_DIR))
        spec = importlib.util.spec_from_file_location("sandbox_runner", _SERVER_DIR / "sandbox" / RUNNER_FILE)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        database = tmp_path / "big.sqlite"
        database.write_bytes(b"x" * (20 << 20))
        (tmp_path / "empty.sqlite").write_bytes(b"")
        now = runner.time.monotonic()
        runner._read_once([database, tmp_path / "empty.sqlite"], now + 60)
        runner._read_once([tmp_path / "empty.sqlite"], now - 1)  # nothing to read, so nothing is late
        # A pass that runs over its budget fails the runner: the row is then retried or masked, not scored.
        with pytest.raises(RuntimeError, match="took too long"):
            runner._read_once([database], now - 1)

    async def test_runner_fails_when_the_database_file_cannot_be_read_in_time(
        self, tmp_path, databases_dir, monkeypatch
    ) -> None:
        monkeypatch.setattr(sandbox_execution, "DATABASE_READ_S", -1)
        with pytest.raises(SandboxVerificationError) as raised:
            await self._grade_locally(tmp_path, databases_dir, _GOLD)
        assert raised.value.failure_kind == "verifier_error"
        assert "took too long" in str(raised.value)

    async def test_runner_removes_the_request_before_running_sql(self, tmp_path, databases_dir) -> None:
        request = tmp_path / "request.json"
        request.write_text(
            json.dumps(
                {
                    "dialect": "sqlite",
                    "db_path": sandbox_db_path(str(databases_dir), "TestDB"),
                    "gold_sql": _GOLD,
                    "pred_sql": _GOLD,
                    "timeout_s": 10.0,
                }
            )
        )
        bird_sql_dir = Path(sandbox_execution.__file__).parent
        subprocess.run(
            [sys.executable, str(bird_sql_dir / "sandbox" / RUNNER_FILE), str(request), str(tmp_path / "result.json")],
            check=True,
            env={"PYTHONPATH": str(bird_sql_dir)},
        )
        assert not request.exists()
        assert json.loads((tmp_path / "result.json").read_text()) == {"match": True, "error": None}

    async def test_runner_failure_is_verifier_error_with_log(self, tmp_path, databases_dir) -> None:
        with pytest.raises(SandboxVerificationError) as error:
            await self._grade_locally(
                tmp_path,
                databases_dir,
                _GOLD,
                config=SandboxVerificationConfig(python=str(tmp_path / "missing-python")),
            )
        assert error.value.failure_kind == VERIFIER_ERROR


# ---------------------------------------------------------------------------
# The server with sandbox_provider set
# ---------------------------------------------------------------------------


def _sandbox_server(tmp_path, monkeypatch, databases_dir, **config) -> BirdSqlResourcesServer:
    def no_download(_path):
        raise AssertionError("a sandboxed server must not download or open databases on its host")

    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_sql", no_download)
    monkeypatch.setattr("resources_servers.bird_sql.app.ensure_bird_train", no_download)
    # The local provider runs on this host: keep each call's files under tmp_path instead of /tmp.
    monkeypatch.setattr(
        "resources_servers.bird_sql.app.execute_and_compare_in_sandbox",
        functools.partial(execute_and_compare_in_sandbox, work_dir=str(tmp_path / "work")),
    )
    config.setdefault("sandbox_provider", {"local": {}})
    config.setdefault("sandbox_config", SandboxVerificationConfig(python=sys.executable))
    return BirdSqlResourcesServer(
        config=BirdSqlResourcesServerConfig(
            host="127.0.0.1",
            port=20099,
            entrypoint="",
            max_concurrency=4,
            sql_execution_timeout_s=10.0,
            sandbox_databases_dir=str(databases_dir),
            **config,
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def _failing_sandbox(monkeypatch, failures: int, failure_kind: str = PROVIDER_UNAVAILABLE) -> list:
    """Make the first ``failures`` sandbox calls raise; later ones report a match. Returns the list of calls."""
    calls = []

    async def fake(**kwargs):
        calls.append(kwargs)
        if len(calls) <= failures:
            raise SandboxVerificationError(failure_kind, "sandbox start failed: no capacity")
        return True, None

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare_in_sandbox", fake)
    return calls


class TestSandboxedServer:
    async def test_scores_as_the_host_path_does(self, tmp_path, monkeypatch, databases_dir) -> None:
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir)

        right = await server.verify(_make_verify_request(_sql_block("SELECT x FROM t ORDER BY x"), gt_sql=_GOLD))
        assert (right.reward, right.execution_match, right.failure_reason) == (1.0, True, FailureCode.NONE)
        assert right.mask_sample is False and right.failure_kind is None

        wrong = await server.verify(_make_verify_request(_sql_block("SELECT x FROM t WHERE x > 1"), gt_sql=_GOLD))
        assert (wrong.reward, wrong.failure_reason, wrong.mask_sample) == (0.0, FailureCode.RESULT_MISMATCH, False)

        broken = await server.verify(_make_verify_request(_sql_block("SELECT nope FROM t"), gt_sql=_GOLD))
        assert (broken.reward, broken.failure_reason, broken.mask_sample) == (0.0, FailureCode.EXECUTION_ERROR, False)

        bad_gold = await server.verify(_make_verify_request(_sql_block(_GOLD), gt_sql="SELECT nope FROM t"))
        assert (bad_gold.mask_sample, bad_gold.failure_kind) == (True, VERIFIER_ERROR)
        assert bad_gold.failure_reason == FailureCode.GOLD_EXECUTION_ERROR

    async def test_no_sql_starts_no_sandbox(self, tmp_path, monkeypatch, databases_dir) -> None:
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir)
        calls = _failing_sandbox(monkeypatch, failures=0)
        resp = await server.verify(_make_verify_request("I do not know."))
        assert (resp.reward, resp.failure_reason, resp.mask_sample) == (0.0, FailureCode.NO_SQL_EXTRACTED, False)
        assert calls == []

    @pytest.mark.parametrize(
        "config",
        [
            {"dialect": "sqlite"},
            {"dialect": "spark"},
            {"dialect": "postgres"},
            {"dialect": "postgres", "postgres_gold": True},
            {"dialect": "mysql", "mysql_gold": True},
        ],
    )
    async def test_multiple_sql_blocks_score_zero_without_sandbox(self, tmp_path, monkeypatch, databases_dir, config):
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir, **config)
        calls = _failing_sandbox(monkeypatch, failures=0)
        answer = _sql_block("SELECT 0") + "\n" + _sql_block(_GOLD)
        resp = await server.verify(_make_verify_request(answer, gt_sql=_GOLD))
        assert (resp.reward, resp.failure_reason, resp.mask_sample) == (0.0, FailureCode.MULTIPLE_SQL_BLOCKS, False)
        assert resp.failure_kind is None and resp.extracted_sql is None
        assert calls == []

    async def test_missing_database_is_masked(self, tmp_path, monkeypatch, databases_dir) -> None:
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir)
        resp = await server.verify(_make_verify_request(_sql_block(_GOLD), db_id="NoSuchDB", gt_sql=_GOLD))
        assert (resp.reward, resp.mask_sample, resp.failure_kind) == (0.0, True, VERIFIER_ERROR)
        assert resp.failure_reason == FailureCode.DATABASE_MISSING

    async def test_db_id_that_is_not_a_plain_name_is_masked(self, tmp_path, monkeypatch, databases_dir) -> None:
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir)
        calls = _failing_sandbox(monkeypatch, failures=0)
        resp = await server.verify(_make_verify_request(_sql_block(_GOLD), db_id="../TestDB", gt_sql=_GOLD))
        assert (resp.mask_sample, resp.failure_reason) == (True, FailureCode.DATABASE_MISSING)
        assert calls == []

    async def test_sandbox_failure_is_retried_in_a_new_sandbox(self, tmp_path, monkeypatch, databases_dir) -> None:
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir, sandbox_retries=2)
        calls = _failing_sandbox(monkeypatch, failures=2)
        resp = await server.verify(_make_verify_request(_sql_block(_GOLD), gt_sql=_GOLD))
        assert (resp.reward, resp.mask_sample, resp.failure_kind) == (1.0, False, None)
        assert len(calls) == 3
        assert calls[0]["db_path"] == sandbox_db_path(str(databases_dir), "TestDB")
        assert (calls[0]["gold_sql"], calls[0]["pred_sql"], calls[0]["timeout_s"]) == (_GOLD, _GOLD, 10.0)

    @pytest.mark.parametrize("failure_kind", [PROVIDER_UNAVAILABLE, VERIFIER_ERROR])
    async def test_sandbox_failure_on_every_attempt_masks_the_row(
        self, tmp_path, monkeypatch, databases_dir, failure_kind
    ) -> None:
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir, sandbox_retries=1)
        calls = _failing_sandbox(monkeypatch, failures=10, failure_kind=failure_kind)
        resp = await server.verify(_make_verify_request(_sql_block(_GOLD), gt_sql=_GOLD))
        # Never a scored zero: the model's answer was not measured.
        assert (resp.reward, resp.mask_sample, resp.failure_kind) == (0.0, True, failure_kind)
        assert resp.failure_reason == FailureCode.SANDBOX_ERROR
        assert resp.extracted_sql == _GOLD
        assert len(calls) == 2

    async def test_many_verifications_at_once(self, tmp_path, monkeypatch, databases_dir) -> None:
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir)
        queries = ["SELECT x FROM t ORDER BY x DESC", "SELECT x FROM t WHERE x > 1"] * 8
        responses = await asyncio.gather(
            *(
                server.verify(_make_verify_request(_sql_block(sql), gt_sql=_GOLD, id_=i))
                for i, sql in enumerate(queries)
            )
        )
        assert [r.reward for r in responses] == [1.0, 0.0] * 8
        assert not any(r.mask_sample for r in responses)

    @pytest.mark.parametrize("dialect", ["postgres", "spark"])
    async def test_other_dialects_start_nothing_on_the_host_and_send_their_settings(
        self, tmp_path, monkeypatch, databases_dir, dialect
    ) -> None:
        # _sandbox_server fails the test if the server downloads databases; a Spark session or a PostgreSQL pool
        # on the host would need pyspark, a JVM or a reachable server, none of which this test has.
        # A local Spark grader needs root to create the separate prediction worker; execution is mocked here.
        monkeypatch.setattr(sandbox_execution.os, "geteuid", lambda: 0)
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir, dialect=dialect)
        calls = _failing_sandbox(monkeypatch, failures=0)
        resp = await server.verify(_make_verify_request(_sql_block(_GOLD), gt_sql=_GOLD))
        assert (resp.reward, resp.mask_sample) == (1.0, False)
        (call,) = calls
        assert (call["dialect"], call["db_id"]) == (dialect, "TestDB")
        assert call["db_path"] == sandbox_db_path(str(databases_dir), "TestDB")
        assert call["spark_warehouse_dir"] == "/data/bird_sql/spark_warehouse"
        assert call["postgres_data_dir"] == "/data/bird_sql/pgdata"
        assert call["postgres_dsn"] == "postgresql://bird_reader@/bird?host=/var/run/postgresql"
        # Where the image would hold this gold query's stored result; the runner uses it only if it is there.
        assert call["gold_result_path"] == gold_result_path("/data/bird_sql/gold_results", "TestDB", _GOLD)

    @pytest.mark.parametrize(
        "config", [{"dialect": "postgres", "postgres_gold": True}, {"dialect": "mysql", "mysql_gold": True}]
    )
    async def test_a_gold_written_in_the_dialect_runs_on_the_sandbox_server(
        self, tmp_path, monkeypatch, databases_dir, config
    ) -> None:
        # No server is reachable from this test: on the host path startup would try to check one and fail.
        server = _sandbox_server(tmp_path, monkeypatch, databases_dir, **config)
        calls = _failing_sandbox(monkeypatch, failures=0)
        resp = await server.verify(_make_verify_request(_sql_block(_GOLD), gt_sql=_GOLD))
        assert (resp.reward, resp.mask_sample) == (1.0, False)
        (call,) = calls
        assert (call["dialect"], call["gold_on_server"]) == (config["dialect"], True)
        assert call["mysql_data_dir"] == "/data/bird_sql/mysql"
        assert call["mysql_dsn"] == "mysql://bird_reader@127.0.0.1:3306"


class TestOtherDialectRequests:
    async def test_postgres(self) -> None:
        provider = _FakeProvider()
        await _grade(
            provider,
            dialect="postgres",
            db_id="TestDB",
            postgres_data_dir="/data/pgdata",
            postgres_dsn="postgresql://reader@/bird",
        )
        prefix = next(iter(provider.uploads)).rsplit("/", 1)[0]
        # PostgreSQL needs no file beyond the SQLite path's: the runner starts the image's server itself.
        assert set(provider.uploads) == {
            f"{prefix}/{RUNNER_FILE}",
            f"{prefix}/eval_utils.py",
            f"{prefix}/gold_results.py",
            f"{prefix}/request.json",
        }
        assert json.loads(provider.uploads[f"{prefix}/request.json"]) == {
            "dialect": "postgres",
            "db_path": "/data/db/TestDB/TestDB.sqlite",
            "gold_sql": _GOLD,
            "pred_sql": _GOLD,
            "timeout_s": 30.0,
            "database_read_timeout_s": 240,
            "db_id": "TestDB",
            "postgres_data_dir": "/data/pgdata",
            "postgres_dsn": "postgresql://reader@/bird",
        }
        # The server's start (120 s) on top of the SQLite deadline.
        assert provider.execs[0][1] == exec_timeout_s(30.0, "postgres") == 500.0

    async def test_spark(self) -> None:
        provider = _FakeProvider()
        await _grade(provider, dialect="spark", db_id="TestDB", spark_warehouse_dir="/data/warehouse")
        prefix = next(iter(provider.uploads)).rsplit("/", 1)[0]
        assert set(provider.uploads) == {
            f"{prefix}/{RUNNER_FILE}",
            f"{prefix}/eval_utils.py",
            f"{prefix}/gold_results.py",
            f"{prefix}/setup_bird_spark.py",
            f"{prefix}/request.json",
        }
        request = json.loads(provider.uploads[f"{prefix}/request.json"])
        assert (request["dialect"], request["db_id"], request["spark_warehouse_dir"]) == (
            "spark",
            "TestDB",
            "/data/warehouse",
        )
        assert "postgres_dsn" not in request
        assert provider.execs[0][1] == exec_timeout_s(30.0, "spark") == 620.0

    async def test_mysql(self) -> None:
        provider = _FakeProvider()
        await _grade(
            provider,
            dialect="mysql",
            db_id="TestDB",
            mysql_data_dir="/data/mysql",
            mysql_dsn="mysql://reader@127.0.0.1:3306",
            gold_on_server=True,
            gold_result_path="/data/gold/TestDB/abc.json",
        )
        prefix = next(iter(provider.uploads)).split("/sandbox_runner.py")[0].rsplit("/", 1)[0]
        prefix = next(p for p in provider.uploads if p.endswith(f"/{RUNNER_FILE}")).rsplit("/", 1)[0]
        # eval_utils imports the MySQL connection helper by its package path, so it is uploaded under that path.
        assert set(provider.uploads) == {
            f"{prefix}/{RUNNER_FILE}",
            f"{prefix}/eval_utils.py",
            f"{prefix}/gold_results.py",
            f"{prefix}/resources_servers/bird_sql/setup_bird_mysql.py",
            f"{prefix}/request.json",
        }
        request = json.loads(provider.uploads[f"{prefix}/request.json"])
        assert request == {
            "dialect": "mysql",
            "db_path": "/data/db/TestDB/TestDB.sqlite",
            "gold_sql": _GOLD,
            "pred_sql": _GOLD,
            "timeout_s": 30.0,
            "database_read_timeout_s": 240,
            "db_id": "TestDB",
            "mysql_data_dir": "/data/mysql",
            "mysql_dsn": "mysql://reader@127.0.0.1:3306",
            "gold_on_server": True,
        }
        # A stored gold result is a SQLite result, so it is not offered for a gold that runs on the server.
        assert "gold_result_path" not in request
        assert provider.execs[0][1] == exec_timeout_s(30.0, "mysql") == 560.0

    async def test_gold_on_server_is_for_postgres_and_mysql(self) -> None:
        provider = _FakeProvider()
        await _grade(
            provider,
            dialect="postgres",
            db_id="TestDB",
            postgres_data_dir="/data/pgdata",
            postgres_dsn="postgresql://reader@/bird",
            gold_on_server=True,
        )
        prefix = next(p for p in provider.uploads if p.endswith(f"/{RUNNER_FILE}")).rsplit("/", 1)[0]
        assert json.loads(provider.uploads[f"{prefix}/request.json"])["gold_on_server"] is True
        with pytest.raises(ValueError, match="gold_on_server needs dialect postgres or mysql"):
            await _grade(_FakeProvider(), dialect="sqlite", gold_on_server=True)

    @pytest.mark.parametrize(
        "dialect, settings, missing",
        [
            ("spark", {"db_id": "TestDB"}, "spark_warehouse_dir"),
            ("postgres", {"db_id": "TestDB", "postgres_dsn": "postgresql://reader@/bird"}, "postgres_data_dir"),
            ("postgres", {"postgres_data_dir": "/data/pgdata"}, "db_id, postgres_dsn"),
        ],
    )
    async def test_a_dialect_without_its_settings_starts_no_sandbox(self, dialect, settings, missing) -> None:
        provider = _FakeProvider()
        with pytest.raises(ValueError, match=f"needs: {missing}"):
            await _grade(provider, dialect=dialect, **settings)
        assert provider.specs == []


def test_sandbox_provider_is_validated_at_startup(tmp_path, monkeypatch, databases_dir):
    monkeypatch.setattr("resources_servers.bird_sql.app.get_global_config_dict", lambda: {})
    with pytest.raises(ValueError):
        _sandbox_server(tmp_path, monkeypatch, databases_dir, sandbox_provider="missing-provider")


@pytest.mark.asyncio
async def test_provider_value_error_is_not_reported_as_a_missing_database(tmp_path, monkeypatch, databases_dir):
    server = _sandbox_server(tmp_path, monkeypatch, databases_dir)

    async def invalid_provider(*args):
        raise ValueError("provider configuration changed")

    monkeypatch.setattr(type(server), "_execute_and_compare_in_sandbox", invalid_provider)
    with pytest.raises(ValueError, match="provider configuration changed"):
        await server.verify(_make_verify_request(_sql_block(_GOLD)))


class TestLocalSparkStartup:
    @pytest.mark.parametrize("concrete", [False, True])
    def test_non_root_local_provider_is_rejected(self, monkeypatch, concrete):
        monkeypatch.setattr(sandbox_execution.os, "geteuid", lambda: 65532)
        provider = LocalProvider() if concrete else {"local": {}}
        with pytest.raises(ValueError, match="local provider needs a root grader"):
            validate_sandbox_provider(provider, "spark")

    def test_root_local_and_non_local_providers_are_supported(self, monkeypatch):
        monkeypatch.setattr(sandbox_execution.os, "geteuid", lambda: 0)
        validate_sandbox_provider({"local": {}}, "spark")
        validate_sandbox_provider(LocalProvider(), "spark")
        monkeypatch.setattr(sandbox_execution.os, "geteuid", lambda: 65532)
        validate_sandbox_provider(_FakeProvider(), "spark")
        validate_sandbox_provider({"docker": {}}, "spark")
        validate_sandbox_provider({"local": {}}, "sqlite")

    def test_server_rejects_non_root_local_spark_at_startup(self, tmp_path, monkeypatch, databases_dir):
        monkeypatch.setattr(sandbox_execution.os, "geteuid", lambda: 65532)
        with pytest.raises(ValueError, match="local provider needs a root grader"):
            _sandbox_server(tmp_path, monkeypatch, databases_dir, dialect="spark")

    async def test_direct_api_rejects_before_creating_a_sandbox(self, monkeypatch):
        monkeypatch.setattr(sandbox_execution.os, "geteuid", lambda: 65532)
        monkeypatch.setattr(
            sandbox_execution, "run_verification_sandbox", lambda **_kwargs: pytest.fail("sandbox was started")
        )
        with pytest.raises(ValueError, match="local provider needs a root grader"):
            await _grade({"local": {}}, dialect="spark", db_id="TestDB", spark_warehouse_dir="/data/warehouse")
