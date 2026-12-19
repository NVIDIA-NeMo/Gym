# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``resources_servers/bird_sql``'s Snowflake and Spark setup (``setup_bird_snowflake``, ``setup_bird_spark``), here
because CI runs only ``tests/`` and the core environment has ``pandas`` and ``pyarrow`` but not ``duckdb``,
``fakesnow``, ``snowflake-connector-python`` or ``pyspark``. Those are replaced by fakes in ``sys.modules``, so these
tests check what the setup code sends to each engine (statements, parameters, order) and how it handles failures.
The tests against the real engines (fakesnow on DuckDB, Spark) are in ``resources_servers/bird_sql/tests``.
"""

import json
import sqlite3
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pyarrow as pa
import pytest

from resources_servers.bird_sql import setup_bird_snowflake as sf
from resources_servers.bird_sql import setup_bird_spark as spark


# --- shared fixtures -------------------------------------------------------------------------------------------------


def _write_school(databases_dir: Path, db_id: str = "school") -> Path:
    """A small BIRD-like database: a typed table, a table with a dirty INTEGER column, and an empty table."""
    path = databases_dir / db_id / f"{db_id}.sqlite"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute("CREATE TABLE Students (StudentID INTEGER PRIMARY KEY, Name TEXT, score REAL)")
        conn.execute("CREATE TABLE notes (StudentID INTEGER, dirty INTEGER)")
        conn.execute("CREATE TABLE empty (x INTEGER)")
        conn.execute("INSERT INTO Students VALUES (1, 'Alice', 1.5)")
        conn.execute("INSERT INTO notes VALUES (1, 'oops')")  # non-numeric data in an INTEGER column
    conn.close()
    return path


def _statements(mock: MagicMock) -> list[str]:
    """The SQL text of every ``execute`` call on ``mock``, in order."""
    return [c.args[0] for c in mock.execute.call_args_list]


class _FakeDuckdbError(Exception):
    pass


class _FakeCatalogException(_FakeDuckdbError):
    pass


@pytest.fixture
def fake_duckdb(monkeypatch) -> types.ModuleType:
    module = types.ModuleType("duckdb")
    module.Error = _FakeDuckdbError
    module.CatalogException = _FakeCatalogException
    module.connect = MagicMock(name="duckdb.connect")
    monkeypatch.setitem(sys.modules, "duckdb", module)
    return module


@pytest.fixture
def fake_connector(monkeypatch) -> types.ModuleType:
    """``snowflake.connector`` (and ``snowflake.connector.pandas_tools``) with ``connect`` and ``write_pandas`` mocked."""
    package = types.ModuleType("snowflake")
    connector = types.ModuleType("snowflake.connector")
    pandas_tools = types.ModuleType("snowflake.connector.pandas_tools")
    connector.connect = MagicMock(name="snowflake.connector.connect")
    pandas_tools.write_pandas = MagicMock(name="write_pandas")
    connector.pandas_tools = pandas_tools
    package.connector = connector
    monkeypatch.setitem(sys.modules, "snowflake", package)
    monkeypatch.setitem(sys.modules, "snowflake.connector", connector)
    monkeypatch.setitem(sys.modules, "snowflake.connector.pandas_tools", pandas_tools)
    return connector


# --- setup_bird_snowflake: DuckDB (fakesnow) load -------------------------------------------------------------------


def test_quote_doubles_embedded_double_quotes() -> None:
    assert sf._quote('Free Meal "K-12"') == '"Free Meal ""K-12"""'


def test_load_sqlite_db_rebuilds_the_schema_in_one_transaction_and_records_the_layout(tmp_path: Path) -> None:
    sqlite_path = _write_school(tmp_path)
    duck = MagicMock()

    fallbacks = sf.load_sqlite_db(duck, "school", sqlite_path)

    statements = _statements(duck)
    assert statements[:3] == [
        "BEGIN TRANSACTION",
        'DROP SCHEMA IF EXISTS BIRD."school" CASCADE',
        'CREATE SCHEMA BIRD."school"',
    ]
    assert statements[-1] == "COMMIT"
    assert 'CREATE TABLE BIRD."school"."Students" ("StudentID" BIGINT, "Name" VARCHAR, "score" DOUBLE)' in statements
    assert 'CREATE TABLE BIRD."school"."notes" ("StudentID" BIGINT, "dirty" VARCHAR)' in statements
    assert (
        'INSERT INTO BIRD."school"."Students" SELECT CAST("StudentID" AS BIGINT), CAST("Name" AS VARCHAR), '
        'CAST("score" AS DOUBLE) FROM _bird_df'
    ) in statements
    # Per table: CREATE TABLE, then register the DataFrame, INSERT from it, and unregister it.
    steps = [
        name if name != "execute" else args[0].split(" (")[0].split(" SELECT")[0]
        for name, args, _kwargs in duck.mock_calls
        if name in ("register", "unregister") or (name == "execute" and args[0].startswith(("CREATE TABLE", "INSERT")))
    ]
    for table in ("Students", "notes", "empty"):
        create = f'CREATE TABLE BIRD."school"."{table}"'
        i = steps.index(create)
        assert steps[i : i + 4] == [create, "register", f'INSERT INTO BIRD."school"."{table}"', "unregister"]
    assert fallbacks == [{"db": "school", "table": "notes", "column": "dirty", "type": "INTEGER"}]
    record = duck.execute.call_args_list[-2]
    assert record.args[0].startswith("INSERT INTO BIRD._bird_meta.loaded (db_id, fallbacks, layout)")
    assert record.args[1] == ["school", json.dumps(fallbacks), sf._LAYOUT]


@pytest.mark.parametrize("error", [RuntimeError("conversion error"), KeyboardInterrupt()])
def test_load_sqlite_db_rolls_back_and_unregisters_when_an_insert_fails(tmp_path: Path, error) -> None:
    sqlite_path = _write_school(tmp_path)
    duck = MagicMock()

    def execute(sql, *args):
        if sql.startswith('INSERT INTO BIRD."school"."notes"'):
            raise error

    duck.execute.side_effect = execute

    with pytest.raises(type(error)):  # an interrupt too: the schema is never left half-loaded
        sf.load_sqlite_db(duck, "school", sqlite_path)

    statements = _statements(duck)
    assert statements[-1] == "ROLLBACK"
    assert "COMMIT" not in statements
    # Every registered DataFrame (the failing table's included) was unregistered.
    registered = [c.args[0] for c in duck.register.call_args_list]
    assert registered and set(registered) == {"_bird_df"}
    assert [c.args for c in duck.unregister.call_args_list] == [("_bird_df",)] * len(registered)


def test_check_layout_refuses_db_ids_loaded_with_another_layout() -> None:
    sf._check_layout({"a": sf._LAYOUT, "c": None}, ["a", "b"], "here")  # current layout, or not loaded yet: fine
    with pytest.raises(RuntimeError, match=r"loaded into here with another layout .*\['c', 'd'\]"):
        sf._check_layout({"d": sf._LAYOUT + 1, "c": None, "a": sf._LAYOUT}, ["d", "a", "c"], "here")


def test_catalog_keeps_only_the_listed_db_ids_and_groups_columns_by_table() -> None:
    rows = [("school", "Students", "Name"), ("school", "Students", "StudentID"), ("other", "t", "x")]
    assert sf._catalog(rows, ["school", "empty_db"]) == {
        "school": {"Students": frozenset({"Name", "StudentID"})},
        "empty_db": {},
    }


def test_loaded_layouts_reads_the_meta_table_read_only(tmp_path: Path, fake_duckdb) -> None:
    assert sf._loaded_layouts(tmp_path / "missing.db") == {}
    fake_duckdb.connect.assert_not_called()  # a missing file is not created by opening it
    db_file = tmp_path / "BIRD.db"
    db_file.write_bytes(b"")
    duck = fake_duckdb.connect.return_value.__enter__.return_value
    duck.execute.return_value.fetchall.return_value = [("school", "1"), ("old", None)]

    assert sf._loaded_layouts(db_file) == {"school": 1, "old": None}
    fake_duckdb.connect.assert_called_with(str(db_file), read_only=True)

    duck.execute.side_effect = _FakeCatalogException("no _bird_meta yet")
    assert sf._loaded_layouts(db_file) == {}


def test_local_engine_connects_to_the_db_id_schema() -> None:
    fake_snow = MagicMock()
    engine = sf.LocalSnowflake(fake_snow=fake_snow, tables={})
    assert engine.connect("school") is fake_snow.connect.return_value
    fake_snow.connect.assert_called_once_with(database="BIRD", schema="school")


def test_local_fetch_all_keeps_same_named_columns_and_frees_only_its_own_cached_result() -> None:
    fake_snow = MagicMock()
    fake_snow.results_cache = {"mine": object(), "other": object()}
    engine = sf.LocalSnowflake(fake_snow=fake_snow, tables={})
    cur = MagicMock()
    cur.sfqid = "mine"
    cur._arrow_table = pa.Table.from_arrays([pa.array([1, 2]), pa.array(["a", "b"])], names=["name", "name"])

    assert engine.fetch_all(cur) == [(1, "a"), (2, "b")]
    assert list(fake_snow.results_cache) == ["other"]

    assert engine.fetch_all(cur, max_rows=2) == [(1, "a"), (2, "b")]

    # Too many rows: None, without converting any column, and the cached result is still freed.
    fake_snow.results_cache["mine"] = object()
    unconvertible = MagicMock(num_rows=2)
    unconvertible.columns = [MagicMock(to_pylist=MagicMock(side_effect=AssertionError("converted")))]
    cur._arrow_table = unconvertible
    assert engine.fetch_all(cur, max_rows=1) is None
    assert list(fake_snow.results_cache) == ["other"]


def test_local_interrupt_stops_the_duckdb_query_and_ignores_a_closed_connection(fake_duckdb) -> None:
    conn = MagicMock()
    sf.LocalSnowflake.interrupt(conn)
    conn._duck_conn.interrupt.assert_called_once_with()

    conn._duck_conn.interrupt.side_effect = _FakeDuckdbError("connection closed")
    sf.LocalSnowflake.interrupt(conn)  # the query finished first: nothing to stop, no error


class _FakeSnowInstances:
    """``fakesnow.instance.FakeSnow``, recording every instance and its constructor arguments."""

    def __init__(self, catalog_rows: list[tuple]) -> None:
        self.instances: list[MagicMock] = []
        self.catalog_rows = catalog_rows

    def __call__(self, **kwargs) -> MagicMock:
        instance = MagicMock(name=f"FakeSnow#{len(self.instances)}")
        instance.kwargs = kwargs
        instance.duck_conn.execute.return_value.fetchall.return_value = self.catalog_rows
        self.instances.append(instance)
        return instance


@pytest.fixture
def fake_fakesnow(monkeypatch) -> _FakeSnowInstances:
    factory = _FakeSnowInstances([("school", "Students", "Name"), ("_bird_meta", "loaded", "db_id")])
    package = types.ModuleType("fakesnow")
    instance_module = types.ModuleType("fakesnow.instance")
    instance_module.FakeSnow = factory
    package.instance = instance_module
    monkeypatch.setitem(sys.modules, "fakesnow", package)
    monkeypatch.setitem(sys.modules, "fakesnow.instance", instance_module)
    return factory


def test_ensure_bird_snowflake_loads_new_db_ids_then_serves_a_locked_read_only_copy(
    tmp_path: Path, monkeypatch, fake_duckdb, fake_fakesnow
) -> None:
    databases = tmp_path / "databases"
    _write_school(databases)
    (databases / "scratch").mkdir()
    (databases / "scratch" / ".partial.sqlite").write_bytes(b"")  # hidden: not a db_id
    monkeypatch.setattr(sf, "_loaded_layouts", lambda db_file: {})

    engine = sf.ensure_bird_snowflake(databases, tmp_path / "db")

    builder, server = fake_fakesnow.instances
    assert builder.kwargs == {"db_path": tmp_path / "db", "create_schema_on_connect": False}
    builder.connect.assert_called_once_with(database="BIRD")
    load = builder.connect.return_value._duck_conn
    load_statements = _statements(load)
    assert load_statements[0] == "CREATE SCHEMA IF NOT EXISTS BIRD._bird_meta"
    assert load_statements[1].startswith("CREATE TABLE IF NOT EXISTS BIRD._bird_meta.loaded")
    assert [s for s in load_statements if s.startswith("CREATE SCHEMA BIRD.")] == ['CREATE SCHEMA BIRD."school"']
    assert load_statements[-1] == "CHECKPOINT"
    builder.duck_conn.close.assert_called_once_with()

    assert server.kwargs == {
        "db_path": tmp_path / "db",
        "create_database_on_connect": False,
        "create_schema_on_connect": False,
    }
    serve_statements = _statements(server.duck_conn)
    assert serve_statements[:4] == [
        f"ATTACH '{tmp_path / 'db' / 'BIRD.db'}' AS BIRD (READ_ONLY)",
        "SET threads = 1",
        "SET enable_external_access = false",
        "SET lock_configuration = true",
    ]
    (catalog_query,) = [c for c in server.duck_conn.execute.call_args_list if "duckdb_columns()" in c.args[0]]
    assert catalog_query.args[1] == ["BIRD"]  # only the BIRD database's columns
    assert engine.fake_snow is server
    assert engine.tables == {"school": {"Students": frozenset({"Name"})}}


def test_ensure_bird_snowflake_skips_the_load_when_every_db_id_is_recorded(
    tmp_path: Path, monkeypatch, fake_duckdb, fake_fakesnow
) -> None:
    databases = tmp_path / "databases"
    _write_school(databases)
    monkeypatch.setattr(sf, "_loaded_layouts", lambda db_file: {"school": sf._LAYOUT})

    sf.ensure_bird_snowflake(databases, tmp_path / "db")

    assert len(fake_fakesnow.instances) == 1  # only the read-only server, no builder

    # A new db_id next to a recorded one: only the new one is loaded.
    _write_school(databases, "new_db")
    fake_fakesnow.instances.clear()
    sf.ensure_bird_snowflake(databases, tmp_path / "db")
    builder, _server = fake_fakesnow.instances
    created = [s for s in _statements(builder.connect.return_value._duck_conn) if s.startswith("CREATE SCHEMA BIRD.")]
    assert created == ['CREATE SCHEMA BIRD."new_db"']


def test_ensure_bird_snowflake_refuses_a_stale_layout_before_touching_the_file(
    tmp_path: Path, monkeypatch, fake_duckdb, fake_fakesnow
) -> None:
    databases = tmp_path / "databases"
    _write_school(databases)
    monkeypatch.setattr(sf, "_loaded_layouts", lambda db_file: {"school": sf._LAYOUT + 1})

    with pytest.raises(RuntimeError, match="another layout"):
        sf.ensure_bird_snowflake(databases, tmp_path / "db")
    assert fake_fakesnow.instances == []


def test_ensure_bird_snowflake_closes_the_builder_when_a_load_fails(
    tmp_path: Path, monkeypatch, fake_duckdb, fake_fakesnow
) -> None:
    databases = tmp_path / "databases"
    _write_school(databases)
    monkeypatch.setattr(sf, "_loaded_layouts", lambda db_file: {})
    monkeypatch.setattr(sf, "load_sqlite_db", MagicMock(side_effect=RuntimeError("disk full")))

    with pytest.raises(RuntimeError, match="disk full"):
        sf.ensure_bird_snowflake(databases, tmp_path / "db")
    (builder,) = fake_fakesnow.instances
    builder.duck_conn.close.assert_called_once_with()


# --- setup_bird_snowflake: a Snowflake account ----------------------------------------------------------------------


def test_account_connect_selects_the_schema_sets_the_timeout_and_drops_secondary_roles(fake_connector) -> None:
    conn = fake_connector.connect.return_value
    engine = sf.AccountSnowflake(connection_name="bird_ro", timeout_s=29.6, tables={})

    assert engine.connect("Free Meal") is conn
    fake_connector.connect.assert_called_once_with(
        connection_name="bird_ro",
        database="BIRD",
        schema='"Free Meal"',
        session_parameters={"STATEMENT_TIMEOUT_IN_SECONDS": 30},
    )
    conn.cursor.return_value.execute.assert_called_once_with("USE SECONDARY ROLES NONE")

    fake_connector.connect.reset_mock()
    sf.AccountSnowflake(connection_name=None, timeout_s=0.2, tables={}).connect("school")
    kwargs = fake_connector.connect.call_args.kwargs
    assert "connection_name" not in kwargs  # the connector's default connection
    assert kwargs["session_parameters"] == {"STATEMENT_TIMEOUT_IN_SECONDS": 1}  # never 0 (no limit)


def test_account_connect_closes_the_connection_if_secondary_roles_cannot_be_dropped(fake_connector) -> None:
    conn = fake_connector.connect.return_value
    conn.cursor.return_value.execute.side_effect = RuntimeError("insufficient privileges")

    with pytest.raises(RuntimeError, match="insufficient privileges"):
        sf.AccountSnowflake(connection_name=None, timeout_s=10, tables={}).connect("school")
    conn.close.assert_called_once_with()


def test_account_fetch_all_refuses_oversized_results_without_downloading_them() -> None:
    cur = MagicMock()
    cur.rowcount = 5
    assert sf.AccountSnowflake.fetch_all(cur, max_rows=4) is None
    cur.fetchall.assert_not_called()
    assert sf.AccountSnowflake.fetch_all(cur, max_rows=5) is cur.fetchall.return_value
    cur.rowcount = None  # unknown: fetched
    assert sf.AccountSnowflake.fetch_all(cur, max_rows=0) is cur.fetchall.return_value


def test_account_interrupt_leaves_the_connection_alone() -> None:
    conn = MagicMock()
    sf.AccountSnowflake.interrupt(conn)  # the server's statement timeout stops queries
    assert conn.mock_calls == []


def _account_cursor(fake_connector, loaded: list[tuple], columns: list[tuple]) -> MagicMock:
    """The verifier connection's cursor: each ``fetchall`` answers the last query it was sent, or fails."""
    cur = fake_connector.connect.return_value.cursor.return_value
    answers = {'SELECT db_id, layout FROM BIRD."_bird_meta".loaded': loaded}
    answers["SELECT table_schema, table_name, column_name FROM BIRD.information_schema.columns"] = columns
    cur.fetchall.side_effect = lambda: answers[cur.execute.call_args.args[0]]
    return cur


_SCHOOL_COLUMNS = [
    ("school", "Students", "StudentID"),
    ("school", "notes", "dirty"),
    ("school", "empty", "x"),
    ("someone_else", "t", "x"),
]


def test_check_account_returns_the_engine_with_the_readable_catalog(tmp_path: Path, fake_connector) -> None:
    _write_school(tmp_path)
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / ".partial.sqlite").write_bytes(b"")  # hidden: not a db_id, so not required
    _account_cursor(fake_connector, [("school", sf._LAYOUT)], _SCHOOL_COLUMNS)

    engine = sf.check_bird_snowflake_account(tmp_path, "bird_ro", 30.0)

    assert engine == sf.AccountSnowflake(
        connection_name="bird_ro",
        timeout_s=30.0,
        tables={
            "school": {
                "Students": frozenset({"StudentID"}),
                "notes": frozenset({"dirty"}),
                "empty": frozenset({"x"}),
            }
        },
    )
    assert fake_connector.connect.call_args.kwargs["schema"] == '"_bird_meta"'
    fake_connector.connect.return_value.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("loaded", "columns", "message"),
    [
        ([], _SCHOOL_COLUMNS, r"not loaded into the Snowflake account: \['school'\]"),
        ([("school", sf._LAYOUT + 1)], _SCHOOL_COLUMNS, "another layout"),
        ([("school", sf._LAYOUT)], _SCHOOL_COLUMNS[:1], r"can't see: \{'school': \['empty', 'notes'\]\}"),
    ],
)
def test_check_account_refuses_missing_stale_or_unreadable_db_ids(
    tmp_path: Path, fake_connector, loaded, columns, message
) -> None:
    _write_school(tmp_path)
    _account_cursor(fake_connector, loaded, columns)
    with pytest.raises(RuntimeError, match=message):
        sf.check_bird_snowflake_account(tmp_path, None, 30.0)
    fake_connector.connect.return_value.close.assert_called_once_with()


def _load_cursor(fake_connector, db_id: str, schemas: list[tuple], off_by: dict[str, int] | None = None):
    """The admin connection and its cursor. SHOW SCHEMAS lists ``schemas``. A table's COUNT(*) answers the rows
    ``write_pandas`` uploaded to it so far (plus ``off_by[table]``), so a count taken before the upload sees 0."""
    conn = MagicMock()
    cur = conn.cursor.return_value
    cur.execute.return_value = cur
    cur.description = [("created_on",), ("name",), ("comment",)]
    uploaded: dict[str, int] = {}
    fake_connector.pandas_tools.write_pandas.side_effect = lambda conn, df, table, **kwargs: uploaded.update(
        {table: len(df) + (off_by or {}).get(table, 0)}
    )

    def fetchall():
        assert cur.execute.call_args.args[0].startswith("SHOW SCHEMAS")
        return schemas

    def fetchone():
        sql = cur.execute.call_args.args[0]
        prefix = f'SELECT COUNT(*) FROM BIRD."{db_id}".'
        assert sql.startswith(prefix)
        return (uploaded.get(sql[len(prefix) :].strip('"'), 0),)

    cur.fetchall.side_effect = fetchall
    cur.fetchone.side_effect = fetchone
    return conn, cur


def test_load_account_db_creates_a_marked_schema_loads_each_table_and_records_it_last(
    tmp_path: Path, fake_connector
) -> None:
    sqlite_path = _write_school(tmp_path)
    conn, cur = _load_cursor(fake_connector, "school", [])

    fallbacks = sf._load_account_db(conn, "school", sqlite_path)

    statements = _statements(cur)
    assert cur.execute.call_args_list[0].args == ("SHOW SCHEMAS LIKE %s IN DATABASE BIRD", ("school",))
    assert cur.execute.call_args_list[1].args == ('CREATE SCHEMA BIRD."school" COMMENT = %s', (sf._LOADER_COMMENT,))
    assert (
        'CREATE TABLE BIRD."school"."Students" ("StudentID" NUMBER(38,0), "Name" VARCHAR, "score" FLOAT)' in statements
    )
    # Rows go through write_pandas, except for the empty table; every table's row count is checked after its upload.
    write_pandas = fake_connector.pandas_tools.write_pandas
    assert [c.args[2] for c in write_pandas.call_args_list] == ["Students", "notes"]
    assert write_pandas.call_args.kwargs == {"database": "BIRD", "schema": "school", "chunk_size": 200_000}
    assert sorted(s for s in statements if s.startswith("SELECT COUNT(*)")) == [
        f'SELECT COUNT(*) FROM BIRD."school"."{t}"' for t in sorted(["Students", "notes", "empty"])
    ]
    record = cur.execute.call_args_list[-1]
    assert record.args[0].startswith('INSERT INTO BIRD."_bird_meta".loaded')
    assert record.args[1] == ("school", json.dumps(fallbacks), sf._LAYOUT)
    assert fallbacks == [{"db": "school", "table": "notes", "column": "dirty", "type": "INTEGER"}]


def test_load_account_db_replaces_only_a_schema_this_loader_created(tmp_path: Path, fake_connector) -> None:
    # SHOW SCHEMAS LIKE 'card_games' also lists 'cardXgames' ('_' is a wildcard): only the exact name decides.
    sqlite_path = _write_school(tmp_path, "card_games")
    listed = [("t0", "cardXgames", "someone's schema"), ("t0", "card_games", sf._LOADER_COMMENT)]
    conn, cur = _load_cursor(fake_connector, "card_games", listed)
    sf._load_account_db(conn, "card_games", sqlite_path)
    assert cur.execute.call_args_list[1].args[0] == 'CREATE OR REPLACE SCHEMA BIRD."card_games" COMMENT = %s'

    listed = [("t0", "cardXgames", sf._LOADER_COMMENT), ("t0", "card_games", "someone's schema")]
    conn, cur = _load_cursor(fake_connector, "card_games", listed)
    with pytest.raises(RuntimeError, match="was not created by this loader"):
        sf._load_account_db(conn, "card_games", sqlite_path)
    assert _statements(cur) == ["SHOW SCHEMAS LIKE %s IN DATABASE BIRD"]  # nothing created or dropped


@pytest.mark.parametrize("off_by", [-1, 1])
def test_load_account_db_drops_the_schema_when_a_row_count_is_off(tmp_path: Path, fake_connector, off_by) -> None:
    sqlite_path = _write_school(tmp_path)
    conn, cur = _load_cursor(fake_connector, "school", [], off_by={"Students": off_by})  # 1 row in SQLite

    with pytest.raises(RuntimeError, match=f"Students: {1 + off_by} rows loaded into Snowflake, 1 in SQLite"):
        sf._load_account_db(conn, "school", sqlite_path)
    statements = _statements(cur)
    assert statements[-1] == 'DROP SCHEMA IF EXISTS BIRD."school"'
    assert not any(s.startswith('INSERT INTO BIRD."_bird_meta"') for s in statements)


def test_load_account_refuses_a_grant_role_that_is_not_a_plain_name(tmp_path: Path, fake_connector) -> None:
    with pytest.raises(ValueError, match="plain role name"):
        sf.load_bird_snowflake_account(tmp_path, None, "BIRD_RO; DROP DATABASE BIRD")
    fake_connector.connect.assert_not_called()


def test_load_account_loads_only_new_db_ids_and_grants_every_one(tmp_path: Path, monkeypatch, fake_connector) -> None:
    _write_school(tmp_path, "school")
    _write_school(tmp_path, "old")
    conn = fake_connector.connect.return_value
    cur = conn.cursor.return_value
    cur.execute.return_value.fetchall.return_value = [("old", sf._LAYOUT)]
    load = MagicMock(return_value=[{"db": "school", "table": "notes", "column": "dirty", "type": "INTEGER"}])
    monkeypatch.setattr(sf, "_load_account_db", load)

    sf.load_bird_snowflake_account(tmp_path, "bird_admin", "BIRD_RO")

    fake_connector.connect.assert_called_once_with(connection_name="bird_admin", database="BIRD")
    load.assert_called_once_with(conn, "school", tmp_path / "school" / "school.sqlite")
    grants = [s for s in _statements(cur) if s.startswith("GRANT")]
    assert grants == [
        "GRANT USAGE ON DATABASE BIRD TO ROLE BIRD_RO",
        'GRANT USAGE ON SCHEMA BIRD."_bird_meta" TO ROLE BIRD_RO',
        'GRANT SELECT ON ALL TABLES IN SCHEMA BIRD."_bird_meta" TO ROLE BIRD_RO',
        'GRANT USAGE ON SCHEMA BIRD."old" TO ROLE BIRD_RO',
        'GRANT SELECT ON ALL TABLES IN SCHEMA BIRD."old" TO ROLE BIRD_RO',
        'GRANT USAGE ON SCHEMA BIRD."school" TO ROLE BIRD_RO',
        'GRANT SELECT ON ALL TABLES IN SCHEMA BIRD."school" TO ROLE BIRD_RO',
    ]
    conn.close.assert_called_once_with()


def test_load_account_without_a_grant_role_grants_nothing_and_refuses_stale_layouts(
    tmp_path: Path, monkeypatch, fake_connector
) -> None:
    _write_school(tmp_path)
    cur = fake_connector.connect.return_value.cursor.return_value
    cur.execute.return_value.fetchall.return_value = [("school", sf._LAYOUT)]
    monkeypatch.setattr(sf, "_load_account_db", MagicMock())

    sf.load_bird_snowflake_account(tmp_path, None, None)
    assert "connection_name" not in fake_connector.connect.call_args.kwargs
    assert not any(s.startswith("GRANT") for s in _statements(cur))
    sf._load_account_db.assert_not_called()

    cur.execute.return_value.fetchall.return_value = [("school", sf._LAYOUT + 1)]
    with pytest.raises(RuntimeError, match="another layout"):
        sf.load_bird_snowflake_account(tmp_path, None, None)


# --- setup_bird_spark ------------------------------------------------------------------------------------------------


def test_spark_table_names_map_to_word_characters_and_refuse_collisions() -> None:
    assert spark.spark_table_name("Air Carriers") == "Air_Carriers"
    assert spark.spark_table_names("db", ["Air Carriers", "voice-actors"]) == {
        "Air Carriers": "Air_Carriers",
        "voice-actors": "voice_actors",
    }
    with pytest.raises(ValueError, match="collision in 'db': 'Sales Team' and 'sales_team'"):
        spark.spark_table_names("db", ["Sales Team", "sales_team"])


def test_sqlite_to_parquet_writes_one_typed_file_per_table(tmp_path: Path) -> None:
    sqlite_path = _write_school(tmp_path / "databases")

    fallbacks = spark.sqlite_to_parquet(sqlite_path, tmp_path / "out")

    students = pd.read_parquet(tmp_path / "out" / "Students" / "data.parquet")
    notes = pd.read_parquet(tmp_path / "out" / "notes" / "data.parquet")
    assert (str(students["StudentID"].dtype), str(students["score"].dtype)) == ("Int64", "float64")
    assert students["Name"].tolist() == ["Alice"] and notes["dirty"].tolist() == ["oops"]  # strings, as stored
    assert (tmp_path / "out" / "empty" / "data.parquet").exists()
    assert fallbacks == [{"db": "school", "table": "notes", "column": "dirty", "type": "INTEGER"}]


def test_spark_column_types_report_bigint_double_or_string_per_column(tmp_path: Path) -> None:
    sqlite_path = _write_school(tmp_path)
    assert spark.spark_column_types(sqlite_path) == {
        "Students": {"StudentID": "BIGINT", "Name": "STRING", "score": "DOUBLE"},
        "notes": {"StudentID": "BIGINT", "dirty": "STRING"},
        "empty": {"x": "BIGINT"},
    }


def test_integer_columns_holding_fractions_are_stored_as_double(tmp_path: Path) -> None:
    path = tmp_path / "db" / "db.sqlite"
    path.parent.mkdir()
    with sqlite3.connect(str(path)) as conn:
        conn.execute("CREATE TABLE m (whole INTEGER, mixed INTEGER)")
        conn.executemany("INSERT INTO m VALUES (?, ?)", [(1, 2.5), (2, 3)])
    conn.close()
    assert spark.spark_column_types(path) == {"m": {"whole": "BIGINT", "mixed": "DOUBLE"}}
    assert sf.snowflake_column_types(path) == {"m": {"whole": "NUMBER(38,0)", "mixed": "FLOAT"}}


def test_spark_session_is_local_on_loopback_with_ansi_sql(tmp_path: Path, monkeypatch) -> None:
    builder = MagicMock(name="builder")
    builder.master.return_value = builder
    builder.appName.return_value = builder
    builder.config.return_value = builder
    pyspark = types.ModuleType("pyspark")
    pyspark_sql = types.ModuleType("pyspark.sql")
    pyspark_sql.SparkSession = types.SimpleNamespace(builder=builder)
    pyspark.sql = pyspark_sql
    monkeypatch.setitem(sys.modules, "pyspark", pyspark)
    monkeypatch.setitem(sys.modules, "pyspark.sql", pyspark_sql)

    assert spark.spark_session(tmp_path) is builder.getOrCreate.return_value
    builder.master.assert_called_once_with("local[4]")
    config = dict(c.args for c in builder.config.call_args_list)
    assert config["spark.driver.bindAddress"] == config["spark.driver.host"] == "127.0.0.1"
    assert config["spark.sql.ansi.enabled"] == "true"
    assert config["spark.ui.enabled"] == "false"
    assert config["spark.sql.warehouse.dir"] == str(tmp_path / "spark-warehouse")


def test_ensure_bird_spark_writes_parquet_once_and_registers_tables_per_db_session(
    tmp_path: Path, monkeypatch
) -> None:
    databases = tmp_path / "databases"
    sqlite_path = _write_school(databases)
    with sqlite3.connect(str(sqlite_path)) as conn:
        conn.execute('CREATE TABLE "Air Carriers" (code TEXT)')
    conn.close()
    _write_school(databases, "club")
    spark_session = MagicMock(name="SparkSession")
    spark_session.newSession.side_effect = lambda: MagicMock(name="db session")
    monkeypatch.setattr(spark, "spark_session", lambda warehouse: spark_session)
    warehouse = tmp_path / "warehouse"

    def registered() -> list[str]:
        return [c.args[0] for c in spark_session.sql.call_args_list]

    def expected(db_id: str, tables: list[str]) -> list[str]:
        location = {t: (warehouse / db_id / t).resolve() for t in tables}
        return [f"CREATE DATABASE IF NOT EXISTS `{db_id}`"] + [
            f"CREATE TABLE IF NOT EXISTS `{db_id}`.`{spark.spark_table_name(t)}` USING parquet LOCATION '{location[t]}'"
            for t in sorted(tables)
        ]

    sessions = spark.ensure_bird_spark(databases, warehouse)

    school_tables = ["Air Carriers", "Students", "empty", "notes"]
    want = expected("club", ["Students", "empty", "notes"]) + expected("school", school_tables)
    assert registered() == want
    spark_session.sparkContext.setLogLevel.assert_called_once_with("ERROR")
    assert (warehouse / "school" / ".loaded").exists() and (warehouse / "club" / ".loaded").exists()
    # One session per db_id, each with its own database selected.
    assert list(sessions) == ["club", "school"] and sessions["club"] is not sessions["school"]
    for db_id, session in sessions.items():
        session.sql.assert_called_once_with(f"USE `{db_id}`")

    # Second start: the markers are there, so nothing is rewritten, but every table is registered again (the Spark
    # catalog is in-memory).
    rewrite = MagicMock()
    monkeypatch.setattr(spark, "sqlite_to_parquet", rewrite)
    spark_session.sql.reset_mock()
    spark.ensure_bird_spark(databases, warehouse)
    rewrite.assert_not_called()
    assert registered() == want


def test_ensure_bird_spark_refuses_colliding_table_names_before_registering(tmp_path: Path, monkeypatch) -> None:
    databases = tmp_path / "databases"
    path = databases / "db" / "db.sqlite"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute('CREATE TABLE "Sales Team" (x INTEGER)')
        conn.execute("CREATE TABLE sales_team (x INTEGER)")
    conn.close()
    session = MagicMock(name="SparkSession")
    monkeypatch.setattr(spark, "spark_session", lambda warehouse: session)

    with pytest.raises(ValueError, match="collision"):
        spark.ensure_bird_spark(databases, tmp_path / "warehouse")
    assert not any("CREATE" in c.args[0] for c in session.sql.call_args_list)
