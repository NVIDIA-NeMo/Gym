# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Security, lexical, URI, and bounded-scan regression tests for bird_sql_agentic sql_tool.py."""

import os
import sqlite3
import time
from pathlib import Path

import pytest

from resources_servers.bird_sql_agentic.sql_tool import (
    check_sql_allowed,
    format_rows,
    run_readonly_query,
)


def _create_sample_db(db_path: Path, n_rows: int = 250) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute('CREATE TABLE orders (id INTEGER PRIMARY KEY, name TEXT, "a;b" TEXT, amount REAL)')
        conn.executemany(
            'INSERT INTO orders (id, name, "a;b", amount) VALUES (?, ?, ?, ?)',
            [(i, f"item_{i}", f"val;{i}", round(i * 1.5, 2)) for i in range(1, n_rows + 1)],
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_legitimate_bird_queries_preserved(tmp_path: Path) -> None:
    db = _create_sample_db(tmp_path / "bird.sqlite", n_rows=25)

    r_sel = run_readonly_query(db, "SELECT id, name, amount FROM orders ORDER BY id LIMIT 3;", 2.0, 20, 100)
    assert r_sel["error"] is None
    assert r_sel["columns"] == ["id", "name", "amount"]
    assert len(r_sel["rows"]) == 3
    assert r_sel["total_rows"] == 3
    assert r_sel["truncated"] is False

    r_cte = run_readonly_query(
        db,
        "WITH hi AS (SELECT id, REPLACE(name, 'item_', 'sku_') AS sku FROM orders WHERE amount >= 30) "
        "SELECT COUNT(*), MIN(sku) FROM hi",
        2.0,
        20,
        100,
    )
    assert r_cte["error"] is None
    assert r_cte["rows"][0][0] == 6
    assert r_cte["rows"][0][1].startswith("sku_")

    for pragma_sql in (
        "PRAGMA table_info(orders)",
        "PRAGMA table_info('orders')",
        'PRAGMA table_info("orders")',
        "PRAGMA table_info(`orders`)",
        "PRAGMA table_info([orders])",
        "/* leading comment */ PRAGMA table_info(orders); -- trailing comment",
        "SELECT cid, name, type FROM pragma_table_info('orders') ORDER BY cid",
    ):
        r_p = run_readonly_query(db, pragma_sql, 2.0, 20, 100)
        assert r_p["error"] is None, f"Failed on {pragma_sql}: {r_p}"
        assert any(row[1] == "amount" for row in r_p["rows"])

    r_rec = run_readonly_query(
        db,
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 5) SELECT x FROM cnt",
        2.0,
        20,
        100,
    )
    assert r_rec["error"] is None
    assert [row[0] for row in r_rec["rows"]] == [1, 2, 3, 4, 5]


def test_authorizer_blocks_dangerous_functions_and_pragmas(tmp_path: Path) -> None:
    db = _create_sample_db(tmp_path / "auth.sqlite", n_rows=10)

    blocked_queries = [
        "SELECT zeroblob(100000000)",
        "SELECT randomblob(100000000)",
        "SELECT load_extension('/tmp/evil.so')",
        "SELECT * FROM pragma_database_list",
        "SELECT * FROM pragma_compile_options",
        "SELECT * FROM pragma_table_list",
        "SELECT * FROM pragma_index_list('orders')",
        "SELECT * FROM pragma_foreign_key_list('orders')",
        "SELECT * FROM dbstat",
        "PRAGMA writable_schema = ON",
        "PRAGMA query_only = OFF",
        "PRAGMA user_version = 42",
        "PRAGMA table_info(orders) = 1",
        "PRAGMA table_info",
        "PRAGMA table_info()",
        "PRAGMA main.table_info(orders)",
        "PRAGMA table_xinfo(orders)",
        "ATTACH DATABASE '/tmp/pwn.db' AS pwn",
        "WITH t AS (SELECT 1) DELETE FROM orders",
        "INSERT INTO orders VALUES (999, 'x', 'y', 1.0)",
        "UPDATE orders SET amount = 0",
        "DELETE FROM orders",
        "DROP TABLE orders",
    ]
    for sql in blocked_queries:
        res = run_readonly_query(db, sql, 2.0, 20, 100)
        assert res["error"] is not None, f"Query was not blocked: {sql}"


def test_sqlite_limit_length_blocks_oom_allocations(tmp_path: Path) -> None:
    db = _create_sample_db(tmp_path / "oom.sqlite", n_rows=10)

    if hasattr(sqlite3.Connection, "setlimit"):
        res_printf = run_readonly_query(db, "SELECT length(printf('%.*c', 5000000, 'a'))", 2.0, 20, 100)
        assert res_printf["error"] is None
        assert res_printf["rows"] == [[None]]

        res_concat = run_readonly_query(
            db,
            "WITH RECURSIVE s(x) AS (SELECT 'aaaaaaaa' UNION ALL SELECT x || x FROM s LIMIT 22) "
            "SELECT length(x) FROM s ORDER BY 1 DESC LIMIT 1",
            2.0,
            20,
            100,
        )
        assert res_concat["error"] is not None
        assert "too big" in res_concat["error"].lower()

    wide_sql = "SELECT " + ", ".join("printf('%.*c', 2000, 'x')" for _ in range(12))
    res_wide = run_readonly_query(db, wide_sql, 2.0, 5, 25)
    assert res_wide["error"] is None
    assert len(res_wide["rows"]) == 1 and len(res_wide["rows"][0]) == 12
    assert all(cell == ("x" * 25 + "...") for cell in res_wide["rows"][0])

    for bad_sql in ('SELECT "\ud800"', 'SELECT "\x00"'):
        res_bad = run_readonly_query(db, bad_sql, 2.0, 5, 50)
        assert res_bad["error"] is not None


def test_lexical_comments_quotes_and_special_char_uri(tmp_path: Path) -> None:
    assert check_sql_allowed("SELECT 1 /* unclosed") == "Unclosed block comment."

    assert check_sql_allowed("SELECT 'it''s; fine' AS note") is None
    assert check_sql_allowed("SELECT [a;b] FROM orders") is None
    assert check_sql_allowed('SELECT "a;b" FROM orders') is None
    assert check_sql_allowed("SELECT '-- not a comment', '/* unclosed inside literal'") is None

    assert check_sql_allowed("SELECT 'a''b'; DROP TABLE orders") == "Only one statement per call is allowed."
    assert check_sql_allowed("SELECT ''; DROP TABLE orders") == "Only one statement per call is allowed."
    assert check_sql_allowed("SELECT 1; /* c */ SELECT 2") == "Only one statement per call is allowed."

    special_db = _create_sample_db(tmp_path / "dir #1" / "bird?v=2 test.sqlite", n_rows=5)
    res = run_readonly_query(special_db, "SELECT [a;b] FROM orders ORDER BY id LIMIT 2", 2.0, 20, 100)
    assert res["error"] is None
    assert res["rows"] == [["val;1"], ["val;2"]]

    r_cmt = run_readonly_query(
        special_db,
        "SELECT '-- not a comment' AS c1, '/* also literal */' AS c2, '/* unclosed in str' AS c3, 'a;b--c' AS c4",
        2.0,
        10,
        100,
    )
    assert r_cmt["error"] is None
    assert r_cmt["rows"] == [["-- not a comment", "/* also literal */", "/* unclosed in str", "a;b--c"]]


def test_bounded_cursor_scan_and_timeout(tmp_path: Path) -> None:
    db = _create_sample_db(tmp_path / "big.sqlite", n_rows=300)

    exact = run_readonly_query(db, "SELECT id FROM orders", 2.0, 20, 100)
    assert exact["error"] is None
    assert len(exact["rows"]) == 20
    assert exact["total_rows"] == 300
    assert exact["truncated"] is True

    exact_large = run_readonly_query(
        db,
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 100050) SELECT x FROM c",
        2.0,
        10,
        100,
    )
    assert exact_large["error"] is None
    assert len(exact_large["rows"]) == 10
    assert exact_large["truncated"] is True
    assert exact_large["total_rows"] == 100_050

    t0 = time.monotonic()
    bounded = run_readonly_query(
        db,
        "SELECT a.id, b.id FROM orders a, orders b",
        timeout_s=2.0,
        max_rows=10,
        max_cell_chars=100,
        max_count_rows=500,
    )
    elapsed = time.monotonic() - t0
    assert bounded["error"] is None
    assert len(bounded["rows"]) == 10
    assert bounded["truncated"] is True
    assert bounded["total_rows"] == 510
    assert elapsed < 5.0

    clamped = run_readonly_query(db, "SELECT id FROM orders", 2.0, 10, 100, max_count_rows=0)
    assert clamped["error"] is None
    assert clamped["truncated"] is True
    assert clamped["total_rows"] == 11

    t1 = time.monotonic()
    timed_out = run_readonly_query(
        db,
        "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM inf) SELECT COUNT(*) FROM inf",
        timeout_s=0.15,
        max_rows=10,
        max_cell_chars=100,
    )
    assert timed_out["error"] is not None
    assert "timed out" in timed_out["error"].lower()
    assert (time.monotonic() - t1) < 5.0


def test_zero_max_rows_missing_or_unreadable_db_blobs_and_reserved_words(tmp_path: Path) -> None:
    db = _create_sample_db(tmp_path / "edge.sqlite", n_rows=5)

    r_zero = run_readonly_query(db, "SELECT id FROM orders ORDER BY id", 2.0, 0, 100)
    assert r_zero == {"columns": ["id"], "rows": [], "total_rows": 5, "truncated": True, "error": None}

    r_neg = run_readonly_query(db, "SELECT id FROM orders ORDER BY id", 2.0, -5, 100)
    assert r_neg == {"columns": ["id"], "rows": [], "total_rows": 5, "truncated": True, "error": None}

    r_zero_empty = run_readonly_query(db, "SELECT id FROM orders WHERE 1 = 0", 2.0, 0, 100)
    assert r_zero_empty == {"columns": ["id"], "rows": [], "total_rows": 0, "truncated": False, "error": None}

    assert format_rows(["id"], [(1,), (2,)], total_rows=2, max_rows=0, max_cell_chars=100) == {
        "columns": ["id"],
        "rows": [],
        "total_rows": 2,
        "truncated": True,
        "error": None,
    }

    missing_db = tmp_path / "does_not_exist.sqlite"
    r_missing = run_readonly_query(missing_db, "SELECT 1", 2.0, 10, 100)
    assert r_missing["error"] is not None and r_missing["error"].startswith("Could not open database:")
    assert not missing_db.exists()

    r_dir = run_readonly_query(tmp_path, "SELECT 1", 2.0, 10, 100)
    assert r_dir["error"] is not None and r_dir["error"].startswith("Could not open database:")

    corrupt_db = tmp_path / "corrupt.sqlite"
    corrupt_db.write_bytes(b"not a valid sqlite3 header")
    r_corrupt = run_readonly_query(corrupt_db, "SELECT * FROM sqlite_master", 2.0, 10, 100)
    assert r_corrupt["error"] is not None

    if hasattr(os, "geteuid") and os.geteuid() != 0:
        locked_db = _create_sample_db(tmp_path / "locked.sqlite", n_rows=2)
        locked_db.chmod(0)
        try:
            r_locked = run_readonly_query(locked_db, "SELECT 1", 2.0, 10, 100)
            assert r_locked["error"] is not None and r_locked["error"].startswith("Could not open database:")
        finally:
            locked_db.chmod(0o644)

    conn = sqlite3.connect(str(db))
    try:
        conn.execute("CREATE TABLE blob_cases (k INTEGER PRIMARY KEY, payload BLOB)")
        conn.executemany(
            "INSERT INTO blob_cases (k, payload) VALUES (?, ?)",
            [
                (1, b""),
                (2, b"HI"),
                (3, b"\x80\xff\x00AB"),
                (4, ("\U0001f426" * 5).encode("utf-8")),
            ],
        )
        conn.execute('CREATE TABLE "select" ("from" INTEGER PRIMARY KEY, "group" TEXT, "order;col" TEXT)')
        conn.execute("INSERT INTO \"select\" VALUES (7, 'grp_a', 'semi;val')")
        conn.execute('CREATE TABLE "order;details" (k INTEGER PRIMARY KEY, val TEXT)')
        conn.commit()
    finally:
        conn.close()

    r_blobs = run_readonly_query(db, "SELECT payload FROM blob_cases ORDER BY k", 2.0, 10, 3)
    assert r_blobs["error"] is None
    assert r_blobs["rows"][0] == [""]
    assert r_blobs["rows"][1] == ["HI"]
    assert isinstance(r_blobs["rows"][2][0], str) and r_blobs["rows"][2][0].endswith("...")
    assert r_blobs["rows"][3] == ["\U0001f426" * 3 + "..."]

    r_kw = run_readonly_query(
        db,
        'SELECT "from", [group], `order;col` FROM "select" WHERE "from" = 7',
        2.0,
        10,
        100,
    )
    assert r_kw["error"] is None
    assert r_kw["rows"] == [[7, "grp_a", "semi;val"]]

    for p_sql in (
        "PRAGMA table_info('select')",
        'PRAGMA table_info("select")',
        "PRAGMA table_info(`select`)",
        "PRAGMA table_info([select])",
        "SELECT name FROM pragma_table_info('select') ORDER BY cid",
        "PRAGMA table_info('order;details')",
        'PRAGMA table_info("order;details")',
        "PRAGMA table_info([order;details])",
    ):
        r_p = run_readonly_query(db, p_sql, 2.0, 10, 100)
        assert r_p["error"] is None, f"Failed on {p_sql}: {r_p}"
        assert len(r_p["rows"]) >= 2


@pytest.mark.parametrize(
    ("sql", "expected_error"),
    [
        ("   ;  ", "Empty query."),
        ("-- comment only\n", "Empty query."),
        ("SELECT 1; DROP TABLE orders", "Only one statement per call is allowed."),
        ('SELECT "a--b"; DROP TABLE orders', "Only one statement per call is allowed."),
        ("SELECT 1; -- hi\nDROP TABLE orders", "Only one statement per call is allowed."),
        ("DELETE FROM orders", "Only read-only SELECT, WITH, or PRAGMA table_info(...) queries are allowed."),
        ("PRAGMA writable_schema = ON", "Only read-only SELECT, WITH, or PRAGMA table_info(...) queries are allowed."),
        ("/* x */ DROP TABLE orders", "Only read-only SELECT, WITH, or PRAGMA table_info(...) queries are allowed."),
    ],
)
def test_error_message_backward_compatibility(tmp_path: Path, sql: str, expected_error: str) -> None:
    db = _create_sample_db(tmp_path / "compat.sqlite", n_rows=3)
    assert check_sql_allowed(sql) == expected_error
    assert run_readonly_query(db, sql, 2.0, 20, 100) == {"error": expected_error}

    r_bad_col = run_readonly_query(db, "SELECT nme FROM orders", 2.0, 20, 100)
    assert r_bad_col["error"] is not None
    assert r_bad_col["error"].startswith("SQL error:") and "no such column" in r_bad_col["error"]


def test_unicode_unquoted_pragma_and_sqlite_limit_int_max_clamp(tmp_path: Path) -> None:
    db = tmp_path / "unicode_and_limit.sqlite"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute('CREATE TABLE "订单" (id INTEGER PRIMARY KEY, item TEXT)')
        conn.execute('INSERT INTO "订单" VALUES (1, "widget")')
        conn.commit()
    finally:
        conn.close()

    for pragma_sql in (
        "PRAGMA table_info(订单)",
        'PRAGMA table_info("订单")',
        "PRAGMA table_info('订单')",
    ):
        res = run_readonly_query(db, pragma_sql, 2.0, 10, 100)
        assert res["error"] is None, f"Failed on {pragma_sql}: {res}"
        assert any(row[1] == "item" for row in res["rows"])

    r_bad_ident = run_readonly_query(db, "PRAGMA table_info(123bad)", 2.0, 10, 100)
    assert r_bad_ident["error"] is not None

    r_cell_overflow = run_readonly_query(db, "SELECT 1", 2.0, 10, 67_108_864)
    assert r_cell_overflow["error"] is None
    assert r_cell_overflow["rows"] == [[1]]

    r_explicit_overflow = run_readonly_query(db, "SELECT 1", 2.0, 10, 100, max_sqlite_length=2_147_483_648)
    assert r_explicit_overflow["error"] is None
    assert r_explicit_overflow["rows"] == [[1]]
