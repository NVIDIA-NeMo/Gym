# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Spark worker receives predictions only and cannot publish the trusted grade."""

import asyncio
import importlib.util
import io
import json
import sqlite3
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture
def runner(monkeypatch):
    server = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(server))
    spec = importlib.util.spec_from_file_location("bird_runner_boundary", server / "sandbox/sandbox_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_worker_has_separate_uid_and_no_gold_or_result_path(runner, tmp_path, monkeypatch):
    source = tmp_path / "trusted/sandbox_runner.py"
    source.parent.mkdir()
    source.write_text("")
    monkeypatch.setattr(runner, "__file__", str(source))
    monkeypatch.setattr(runner.os, "geteuid", lambda: 0)
    monkeypatch.setattr(runner.os, "chown", lambda *args: None)
    monkeypatch.setattr(runner.os, "chmod", lambda *args: None)
    process = AsyncMock()
    process.returncode = 0
    process.communicate.return_value = (
        b"BIRD_SPARK_RESULT=" + json.dumps({"rows": json.dumps({"rows": [[1]]}), "error": None}).encode() + b"\n",
        b"",
    )
    create = AsyncMock(return_value=process)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", create)
    request = {
        "db_id": "TestDB",
        "spark_warehouse_dir": "/data/warehouse",
        "pred_sql": "SELECT 1",
        "timeout_s": 1,
        "gold_sql": "SELECT secret",
        "gold_result_path": "/data/gold/TestDB/answer.json",
    }
    assert await runner._spark_prediction(request) == ([(1,)], None)
    sent = json.loads(process.communicate.call_args.args[0])
    assert set(sent) == {"db_id", "spark_warehouse_dir", "pred_sql", "timeout_s"}
    kwargs = create.call_args.kwargs
    assert (kwargs["user"], kwargs["group"], kwargs["extra_groups"]) == (65532, 65532, ())
    assert kwargs["start_new_session"]
    assert "gold" not in repr(sent)
    assert "result.json" not in repr(create.call_args)


@pytest.mark.asyncio
async def test_worker_failure_cannot_publish_a_grade(runner, monkeypatch):
    monkeypatch.setattr(runner.os, "geteuid", lambda: 65532)
    with pytest.raises(RuntimeError, match="root grader"):
        await runner._spark_prediction({})


def test_final_image_does_not_inherit_dataset_input_layers():
    dockerfile = (Path(__file__).parents[1] / "sandbox/Dockerfile").read_text()
    final = dockerfile.split("FROM runtime AS final\n", 1)[1]
    copies = [line for line in final.splitlines() if line.startswith("COPY ")]
    assert copies == [
        f"COPY --from=dataset /data/bird_sql/{name}/ /data/bird_sql/{name}/"
        for name in ("databases", "spark_warehouse", "pgdata", "mysql", "gold_results")
    ]
    dataset = dockerfile.split("FROM runtime AS dataset\n", 1)[1].split("FROM runtime AS final", 1)[0]
    for name in ("spark_warehouse", "pgdata", "mysql", "gold_results"):
        assert f"/data/bird_sql/{name}" in dataset.split("COPY databases/", 1)[0]
    assert "gold_queries.jsonl" not in final
    assert "dumps/" not in final
    assert "chmod -R go-rwx /data/bird_sql/gold_results" in final


@pytest.fixture
def spark_worker(runner, tmp_path, monkeypatch):
    setup = ModuleType("setup_bird_spark")
    session = SimpleNamespace(sparkContext=SimpleNamespace(setLogLevel=lambda *_: None, stop=lambda: None))
    setup.is_loaded = lambda *_: True
    setup.spark_session = lambda *_: session
    setup._register_database = lambda *_: session
    monkeypatch.setitem(__import__("sys").modules, setup.__name__, setup)
    monkeypatch.setattr(runner.os, "geteuid", lambda: 65532)
    monkeypatch.setattr(runner, "_read_once", lambda *_: None)
    request = {"spark_warehouse_dir": str(tmp_path), "db_id": "TestDB", "pred_sql": "SELECT 1 = 1", "timeout_s": 0.01}
    monkeypatch.setattr(runner.sys, "stdin", io.StringIO(json.dumps(request)))
    return runner, session


@pytest.mark.parametrize("prediction, expected_match", [(True, True), (False, False)])
def test_spark_boolean_prediction_reaches_result_comparison(
    spark_worker, monkeypatch, capsys, prediction, expected_match
):
    runner, _session = spark_worker
    import eval_utils
    from gold_results import encode_rows

    async def execute(*_args, **_kwargs):
        return [(prediction,)]

    monkeypatch.setattr(eval_utils, "execute_spark_async", execute)
    runner._spark_worker()
    payload = json.loads(capsys.readouterr().out.removeprefix("BIRD_SPARK_RESULT="))
    rows = runner.decode_rows(payload["rows"])
    assert rows == [(prediction,)]
    assert type(rows[0][0]) is bool
    assert payload["error"] is None
    assert runner.result_sets_match([(1,)], rows) is expected_match
    with pytest.raises(TypeError, match="bool"):
        encode_rows([(prediction,)])  # SQLite gold still rejects types SQLite cannot return.


def test_spark_timeout_stops_session_before_executor_shutdown(spark_worker, monkeypatch, capsys):
    runner, session = spark_worker
    import threading

    import eval_utils

    stopped = threading.Event()
    released_by_stop = []
    session.sparkContext.stop = stopped.set

    def collect():
        released_by_stop.append(stopped.wait(2))  # Safety backstop makes the old ordering fail, not hang.

    async def execute(*_args, **_kwargs):
        await asyncio.wait_for(asyncio.to_thread(collect), timeout=0.01)

    monkeypatch.setattr(eval_utils, "execute_spark_async", execute)
    runner._spark_worker()
    payload = json.loads(capsys.readouterr().out.removeprefix("BIRD_SPARK_RESULT="))
    assert payload == {"rows": None, "error": "pred_sql_timeout"}
    assert stopped.is_set()
    assert released_by_stop == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("prediction", [[1], {"x": 1}])
async def test_unsupported_spark_result_is_an_unmasked_wrong_answer(
    spark_worker, tmp_path, monkeypatch, capsys, prediction
):
    from nemo_gym.client import ServerClient
    from resources_servers.bird_sql.app import BirdSqlResourcesServer, BirdSqlResourcesServerConfig, FailureCode
    from resources_servers.bird_sql.tests.test_app import _make_verify_request

    runner, session = spark_worker
    session.sparkContext.setJobGroup = lambda *_args, **_kwargs: None
    session.sql = lambda _sql: SimpleNamespace(collect=lambda: [(prediction,)])
    worker_request = {
        "spark_warehouse_dir": str(tmp_path),
        "db_id": "TestDB",
        "pred_sql": "SELECT array(1)",
        "timeout_s": 1,
    }
    monkeypatch.setattr(runner.sys, "stdin", io.StringIO(json.dumps(worker_request)))
    await asyncio.to_thread(runner._spark_worker)
    stdout = capsys.readouterr().out.encode()
    assert json.loads(stdout.removeprefix(b"BIRD_SPARK_RESULT=")) == {"rows": None, "error": "pred_sql_error"}

    # Feed the actual worker response through the parent grader and server verification.
    process = AsyncMock()
    process.returncode = 0
    process.communicate.return_value = (stdout, b"")
    create = AsyncMock(return_value=process)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(runner.os, "geteuid", lambda: 0)
    monkeypatch.setattr(runner.os, "chown", lambda *_args: None)
    monkeypatch.setattr(runner.os, "chmod", lambda *_args: None)
    source = tmp_path / "trusted/sandbox_runner.py"
    source.parent.mkdir()
    source.touch()
    monkeypatch.setattr(runner, "__file__", str(source))
    db = tmp_path / "TestDB/TestDB.sqlite"
    db.parent.mkdir()
    sqlite3.connect(db).close()

    async def grade(**kwargs):
        outcome = await runner._grade(kwargs)
        return outcome["match"], outcome["error"]

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare_in_sandbox", grade)
    server = BirdSqlResourcesServer(
        config=BirdSqlResourcesServerConfig(
            host="127.0.0.1",
            port=20099,
            entrypoint="",
            dialect="spark",
            sandbox_provider={"local": {}},
            sandbox_databases_dir=str(tmp_path),
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    response = await server.verify(_make_verify_request("```sql\nSELECT array(1)\n```"))
    assert (response.reward, response.mask_sample, response.failure_reason) == (
        0.0,
        False,
        FailureCode.EXECUTION_ERROR,
    )
    assert create.call_count == 1  # A model result must not trigger a sandbox retry.


@pytest.mark.asyncio
async def test_sandbox_spark_shell_transform_is_an_unmasked_wrong_answer(spark_worker, tmp_path, monkeypatch, capsys):
    from nemo_gym.client import ServerClient
    from resources_servers.bird_sql.app import BirdSqlResourcesServer, BirdSqlResourcesServerConfig, FailureCode
    from resources_servers.bird_sql.tests.test_app import _make_verify_request

    runner, session = spark_worker
    session.sql = MagicMock()
    session.sparkContext.setJobGroup = MagicMock()
    sql = "SELECT TRANSFORM(1) USING 'cat' AS value"
    worker_request = {
        "spark_warehouse_dir": str(tmp_path),
        "db_id": "TestDB",
        "pred_sql": sql,
        "timeout_s": 1,
    }
    monkeypatch.setattr(runner.sys, "stdin", io.StringIO(json.dumps(worker_request)))
    await asyncio.to_thread(runner._spark_worker)
    stdout = capsys.readouterr().out.encode()
    assert json.loads(stdout.removeprefix(b"BIRD_SPARK_RESULT=")) == {"rows": None, "error": "pred_sql_error"}
    session.sql.assert_not_called()
    session.sparkContext.setJobGroup.assert_not_called()

    process = AsyncMock()
    process.returncode = 0
    process.communicate.return_value = (stdout, b"")
    create = AsyncMock(return_value=process)
    monkeypatch.setattr(runner.asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(runner.os, "geteuid", lambda: 0)
    monkeypatch.setattr(runner.os, "chown", lambda *_args: None)
    monkeypatch.setattr(runner.os, "chmod", lambda *_args: None)
    source = tmp_path / "trusted/sandbox_runner.py"
    source.parent.mkdir()
    source.touch()
    monkeypatch.setattr(runner, "__file__", str(source))
    db = tmp_path / "TestDB/TestDB.sqlite"
    db.parent.mkdir()
    sqlite3.connect(db).close()

    async def grade(**kwargs):
        outcome = await runner._grade(kwargs)
        return outcome["match"], outcome["error"]

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare_in_sandbox", grade)
    server = BirdSqlResourcesServer(
        config=BirdSqlResourcesServerConfig(
            host="127.0.0.1",
            port=20099,
            entrypoint="",
            dialect="spark",
            sandbox_provider={"local": {}},
            sandbox_databases_dir=str(tmp_path),
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    response = await server.verify(_make_verify_request(f"```sql\n{sql}\n```"))
    assert (response.reward, response.mask_sample, response.failure_reason) == (
        0.0,
        False,
        FailureCode.EXECUTION_ERROR,
    )
    assert create.call_count == 1
