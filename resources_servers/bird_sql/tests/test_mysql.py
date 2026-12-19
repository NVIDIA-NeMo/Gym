# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MySQL dialect tests.

Tests that need a server run only when ``BIRD_MYSQL_TEST_ADMIN_DSN`` points at a reachable MySQL 8 server whose user
can create databases and users, e.g. a ``mysql:8.4`` container. They load one small database (``bird_pytest_db``) and
a ``bird_pytest_reader`` user, and drop the database afterwards.
"""

import asyncio
import importlib.util
import os
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from resources_servers.bird_sql.app import BirdSqlResourcesServer, BirdSqlResourcesServerConfig, FailureCode
from resources_servers.bird_sql.tests.test_app import _make_verify_request


DB_ID = "bird_pytest_db"
ADMIN_DSN = os.environ.get("BIRD_MYSQL_TEST_ADMIN_DSN", "")
READER_DSN = os.environ.get("BIRD_MYSQL_TEST_DSN", "mysql://bird_pytest_reader:bird_pytest_reader@127.0.0.1:3306")
_HAS_DEPS = importlib.util.find_spec("pymysql") is not None
SCRIPT = """
CREATE TABLE customers (id INT PRIMARY KEY, FullName VARCHAR(50), region VARCHAR(10));
INSERT INTO customers VALUES (1, 'Ada', 'west'), (2, 'Ben', 'east'), (3, 'Cleo', 'west');
"""


def _mysql_reachable() -> bool:
    if not (_HAS_DEPS and ADMIN_DSN):
        return False
    import pymysql

    from resources_servers.bird_sql.setup_bird_mysql import connect

    try:
        connect(ADMIN_DSN, connect_timeout=2).close()
        return True
    except pymysql.err.MySQLError:
        return False


requires_mysql = pytest.mark.skipif(
    not _mysql_reachable(), reason="MySQL dialect tests need PyMySQL and a server at BIRD_MYSQL_TEST_ADMIN_DSN"
)
requires_pymysql = pytest.mark.skipif(not _HAS_DEPS, reason="needs PyMySQL")


@requires_pymysql
def test_mysql_connect_args():
    from resources_servers.bird_sql.setup_bird_mysql import mysql_connect_args

    assert mysql_connect_args("mysql://u:p%40ss@db.example:3307/x") == {  # pragma: allowlist secret
        "host": "db.example",
        "port": 3307,
        "charset": "utf8mb4",
        "user": "u",
        "password": "p@ss",
        "database": "x",
    }
    assert mysql_connect_args("mysql://reader@127.0.0.1") == {
        "host": "127.0.0.1",
        "port": 3306,
        "charset": "utf8mb4",
        "user": "reader",
    }
    with pytest.raises(ValueError):
        mysql_connect_args("postgresql://u@h/db")


def test_mysql_dialect_needs_mysql_gold(tmp_path):
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1", port=20099, entrypoint="", bird_sql_dir=str(tmp_path), dialect="mysql"
    )
    with pytest.raises(ValueError, match="mysql_gold"):
        BirdSqlResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


@pytest.mark.asyncio
async def test_verify_mysql_gold_routes_to_mysql(tmp_path, monkeypatch):
    checked = []
    # Routing does not need a driver: avoid importing the optional MySQL implementation.
    setup = ModuleType("resources_servers.bird_sql.setup_bird_mysql")
    setup.check_mysql_loaded = lambda *a: checked.append(a)
    monkeypatch.setitem(__import__("sys").modules, setup.__name__, setup)
    monkeypatch.setattr(
        "resources_servers.bird_sql.app.ensure_bird_sql", lambda _p: pytest.fail("mysql_gold must not download BIRD")
    )
    seen = {}

    async def fake_mysql(**kw):
        seen.update(kw)
        return True, [(1,)], [(1,)], None

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare_mysql", fake_mysql)
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1",
        port=20099,
        entrypoint="",
        bird_sql_dir=str(tmp_path),
        dialect="mysql",
        mysql_dsn="mysql://r@h",
        mysql_gold=True,
    )
    server = BirdSqlResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    resp = await server.verify(_make_verify_request("```sql\nSELECT x FROM t\n```", gt_sql="SELECT `x` FROM t"))
    assert resp.reward == 1.0
    assert checked == [("mysql://r@h",)]
    assert (seen["dsn"], seen["db_id"], seen["gold_on_mysql"]) == ("mysql://r@h", "TestDB", True)
    assert seen["gold_sql"] == "SELECT `x` FROM t"  # untouched, never transpiled


@pytest.fixture(scope="module")
def mysql_db():
    from resources_servers.bird_sql.setup_bird_mysql import connect, ensure_meta, ensure_reader_user, load_sql_script

    with connect(ADMIN_DSN, multi_statements=True) as conn:
        ensure_meta(conn)
        load_sql_script(conn, DB_ID, SCRIPT)
        ensure_reader_user(conn, READER_DSN, [DB_ID])
    yield
    with connect(ADMIN_DSN) as conn, conn.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS `{DB_ID}`")
        cur.execute("DELETE FROM `_bird_meta`.loaded WHERE db_id = %s", (DB_ID,))


@requires_mysql
def test_mysql_semantics_and_read_only(mysql_db):
    from resources_servers.bird_sql.eval_utils import _run_mysql

    run = lambda sql, t=5.0: _run_mysql(READER_DSN, DB_ID, sql, t)  # noqa: E731
    assert run("SELECT COUNT(*) FROM customers WHERE region = 'WEST'") == [(2,)]  # default collation ignores case
    assert run("SELECT fullname FROM customers WHERE id = 1") == [("Ada",)]  # column names ignore case
    assert run('SELECT "FullName" FROM customers WHERE id = 1') == [("FullName",)]  # a string, not a column
    assert run("SELECT 7 / 2") == [(3.5,)]
    for sql in (
        "DELETE FROM customers",
        "SELECT 1; DELETE FROM customers",
        "COMMIT",
        "DROP DATABASE bird_pytest_db",
        "SELECT * FROM mysql.user",
        "SELECT nope FROM customers",
        "SELECT 1::int",
    ):
        assert run(sql) is None, sql
    assert run("SELECT COUNT(*) FROM customers") == [(3,)]
    heavy = "SELECT SUM(a.id * b.id) FROM " + ", ".join(f"customers {x}" for x in "abcdefghijklmn")
    with pytest.raises(TimeoutError):
        run(heavy, 0.3)


@requires_pymysql
@pytest.mark.asyncio
async def test_unreachable_mysql_is_not_scored_as_a_pred_error(tmp_path, monkeypatch):
    monkeypatch.setattr("resources_servers.bird_sql.setup_bird_mysql.check_mysql_loaded", lambda *_a: None)
    config = BirdSqlResourcesServerConfig(
        host="127.0.0.1",
        port=20099,
        entrypoint="",
        bird_sql_dir=str(tmp_path),
        dialect="mysql",
        mysql_dsn="mysql://nobody@127.0.0.1:1",
        mysql_gold=True,
    )
    server = BirdSqlResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    resp = await server.verify(_make_verify_request("```sql\nSELECT 1\n```", gt_sql="SELECT 1"))
    assert (resp.reward, resp.failure_reason) == (0.0, FailureCode.UNKNOWN_ERROR)
    await asyncio.sleep(0)


# The shape of a real `mysqldump <db>` (8.4): conditional-comment SETs, DROP/CREATE, LOCK TABLES around the data.
MYSQLDUMP = """-- MySQL dump 10.13  Distrib 8.4.13, for Linux (aarch64)
/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!50503 SET NAMES utf8mb4 */;
/*!40014 SET @OLD_FOREIGN_KEY_CHECKS=@@FOREIGN_KEY_CHECKS, FOREIGN_KEY_CHECKS=0 */;
/*!40101 SET @OLD_SQL_MODE=@@SQL_MODE, SQL_MODE='NO_AUTO_VALUE_ON_ZERO' */;
DROP TABLE IF EXISTS `customers`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
CREATE TABLE `customers` (
  `id` int NOT NULL,
  `FullName` varchar(50) DEFAULT NULL,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;
LOCK TABLES `customers` WRITE;
/*!40000 ALTER TABLE `customers` DISABLE KEYS */;
INSERT INTO `customers` VALUES (1,'Ada'),(2,'Ben\\nLine');
/*!40000 ALTER TABLE `customers` ENABLE KEYS */;
UNLOCK TABLES;
/*!40101 SET SQL_MODE=@OLD_SQL_MODE */;
/*!40014 SET FOREIGN_KEY_CHECKS=@OLD_FOREIGN_KEY_CHECKS */;
"""


@requires_pymysql
@pytest.mark.parametrize("line", ["DELIMITER ;;", "USE `other`;", "CREATE DATABASE `other`;"])
def test_load_sql_script_refuses_client_commands_and_database_switches(line):
    from resources_servers.bird_sql.setup_bird_mysql import load_sql_script

    conn = MagicMock()
    with pytest.raises(ValueError, match="this loader can't run"):
        load_sql_script(conn, "t", MYSQLDUMP + line + "\n")
    conn.cursor.assert_not_called()


@requires_mysql
def test_load_sql_script_loads_a_mysqldump():
    from resources_servers.bird_sql.setup_bird_mysql import connect, ensure_meta, load_sql_script

    db_id = "bird_pytest_dump"
    with connect(ADMIN_DSN, multi_statements=True) as conn:
        ensure_meta(conn)
        try:
            load_sql_script(conn, db_id, MYSQLDUMP)
            with conn.cursor() as cur:
                cur.execute(f"SELECT id, FullName FROM `{db_id}`.customers ORDER BY id")
                assert cur.fetchall() == ((1, "Ada"), (2, "Ben\nLine"))
        finally:
            with conn.cursor() as cur:
                cur.execute(f"DROP DATABASE IF EXISTS `{db_id}`")
                cur.execute("DELETE FROM `_bird_meta`.loaded WHERE db_id = %s", (db_id,))


def _runner(monkeypatch):
    """The sandbox runner as the sandbox imports it: its helper modules are uploaded next to it, as top-level modules."""
    server_dir = Path(__file__).parent.parent
    monkeypatch.syspath_prepend(str(server_dir))
    spec = importlib.util.spec_from_file_location("sandbox_runner", server_dir / "sandbox" / "sandbox_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mysql_data(root: Path) -> Path:
    """A directory laid out like a MySQL data directory that holds the databases ``shop-a`` and ``other``."""
    data = root / "mysql"
    for name in ("mysql", "sys", "performance_schema", "_bird_meta", "#innodb_redo", "shop@002da", "other"):
        (data / name).mkdir(parents=True)
        (data / name / "t.ibd").write_text(name)
    (data / "ibdata1").write_text("system")
    return data


def test_runner_names_a_database_directory_as_mysql_does(monkeypatch) -> None:
    runner = _runner(monkeypatch)
    assert runner._mysql_directory_name("plain_1") == "plain_1"
    assert runner._mysql_directory_name("T12-L3-shop.a") == "T12@002dL3@002dshop@002ea"


def test_runner_copies_the_server_files_and_one_database(tmp_path, monkeypatch) -> None:
    runner = _runner(monkeypatch)
    monkeypatch.setattr(runner, "_MYSQL_PRIVATE_DATA", str(tmp_path / "copy"))
    monkeypatch.setattr(runner.os, "geteuid", lambda: 1000)  # no `mysql` user to hand the copy to on a test host
    data = _mysql_data(tmp_path)
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "left_over").write_text("from an earlier start")

    copy = Path(runner._private_mysql_data(str(data), "shop-a"))

    assert sorted(p.name for p in copy.iterdir()) == [
        "#innodb_redo",
        "_bird_meta",
        "ibdata1",
        "mysql",
        "performance_schema",
        "shop@002da",
        "sys",
    ]
    assert (copy / "shop@002da" / "t.ibd").read_text() == "shop@002da"
    assert (data / "other" / "t.ibd").exists()  # the image's files are left as they were


def test_runner_copies_everything_when_the_database_directory_is_not_found(tmp_path, monkeypatch) -> None:
    runner = _runner(monkeypatch)
    monkeypatch.setattr(runner, "_MYSQL_PRIVATE_DATA", str(tmp_path / "copy"))
    monkeypatch.setattr(runner.os, "geteuid", lambda: 1000)
    data = _mysql_data(tmp_path)

    copy = Path(runner._private_mysql_data(str(data), "not-in-the-image"))

    assert sorted(p.name for p in copy.iterdir()) == sorted(p.name for p in data.iterdir())


@pytest.mark.parametrize(
    "sql",
    ["SIGNAL SQLSTATE '45000' SET MYSQL_ERRNO=1037", "COMMIT", "SELECT 1; SELECT 2", "SELECT 1; -- answer\nSELECT 2"],
)
def test_non_query_mysql_predictions_never_connect(monkeypatch, sql):
    from resources_servers.bird_sql.eval_utils import _run_mysql

    assert _run_mysql("mysql://unused", "TestDB", sql, 1) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("sql", ["SIGNAL SQLSTATE '45000' SET MYSQL_ERRNO=1037", "SELECT '", "SELECT /*"])
async def test_mysql_invalid_prediction_is_an_unmasked_wrong_answer(tmp_path, monkeypatch, sql):
    from resources_servers.bird_sql.eval_utils import _run_mysql

    setup = ModuleType("resources_servers.bird_sql.setup_bird_mysql")
    setup.check_mysql_loaded = lambda *_a: None
    monkeypatch.setitem(__import__("sys").modules, setup.__name__, setup)
    server = BirdSqlResourcesServer(
        config=BirdSqlResourcesServerConfig(
            host="127.0.0.1", port=20099, entrypoint="", dialect="mysql", mysql_gold=True
        ),
        server_client=MagicMock(spec=ServerClient),
    )

    async def compare(**kwargs):
        assert _run_mysql("mysql://unused", "TestDB", kwargs["pred_sql"], 1) is None
        return False, [(1,)], None, "pred_sql_error"

    monkeypatch.setattr("resources_servers.bird_sql.app.execute_and_compare_mysql", compare)
    response = await server.verify(_make_verify_request(f"```sql\n{sql}\n```"))
    assert response.reward == 0
    assert not response.mask_sample
    assert response.failure_reason == FailureCode.EXECUTION_ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize("sql", ["SELECT " + "(" * 300 + "missing_column" + ")" * 300, "SELECT VAR_MAP(1)"])
async def test_mysql_parser_failure_is_an_unmasked_wrong_answer(monkeypatch, sql):
    setup = ModuleType("resources_servers.bird_sql.setup_bird_mysql")
    setup.check_mysql_loaded = lambda *_args: None
    cursor = MagicMock()
    cursor.description = (("value",),)
    cursor.fetchall.return_value = [(1,)]
    connection = MagicMock()
    connection.cursor.return_value.__enter__.return_value = cursor
    setup.connect = MagicMock(return_value=connection)
    monkeypatch.setitem(__import__("sys").modules, setup.__name__, setup)
    driver = ModuleType("pymysql")
    driver.err = ModuleType("pymysql.err")
    driver.err.MySQLError = type("MySQLError", (Exception,), {})
    monkeypatch.setitem(__import__("sys").modules, driver.__name__, driver)
    server = BirdSqlResourcesServer(
        config=BirdSqlResourcesServerConfig(
            host="127.0.0.1", port=20099, entrypoint="", dialect="mysql", mysql_gold=True
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    response = await server.verify(_make_verify_request(f"```sql\n{sql}\n```"))
    assert (response.reward, response.mask_sample, response.failure_reason) == (
        0.0,
        False,
        FailureCode.EXECUTION_ERROR,
    )
    # Only the valid gold query may connect; the invalid prediction is rejected by its parser.
    assert setup.connect.call_count == 1
    assert cursor.execute.call_args.args == ("SELECT 1",)


@pytest.mark.asyncio
@pytest.mark.parametrize("comment", ["-- answer", "/* answer */"])
@pytest.mark.parametrize("comment_on_gold", [False, True])
async def test_mysql_trailing_comments_preserve_correct_scores(monkeypatch, comment, comment_on_gold):
    setup = ModuleType("resources_servers.bird_sql.setup_bird_mysql")
    setup.check_mysql_loaded = lambda *_args: None
    cursor = MagicMock()
    cursor.description = (("value",),)
    cursor.fetchall.return_value = [(1,)]
    connection = MagicMock()
    connection.cursor.return_value.__enter__.return_value = cursor
    setup.connect = MagicMock(return_value=connection)
    monkeypatch.setitem(__import__("sys").modules, setup.__name__, setup)
    driver = ModuleType("pymysql")
    driver.err = ModuleType("pymysql.err")
    driver.err.MySQLError = type("MySQLError", (Exception,), {})
    monkeypatch.setitem(__import__("sys").modules, driver.__name__, driver)
    server = BirdSqlResourcesServer(
        config=BirdSqlResourcesServerConfig(
            host="127.0.0.1", port=20099, entrypoint="", dialect="mysql", mysql_gold=True
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    commented = f"SELECT 1; {comment}"
    pred_sql, gold_sql = ("SELECT 1", commented) if comment_on_gold else (commented, "SELECT 1")
    response = await server.verify(_make_verify_request(f"```sql\n{pred_sql}\n```", gt_sql=gold_sql))
    assert (response.reward, response.mask_sample, response.failure_reason) == (1.0, False, FailureCode.NONE)
    assert setup.connect.call_count == 2
    executed = [call.args[0] for call in cursor.execute.call_args_list]
    assert commented in executed
