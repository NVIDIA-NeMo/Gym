# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A foreign key declared without referenced columns (``REFERENCES parent``) refers to the parent's primary key, and
SQLite's ``foreign_key_list`` reports its column as None. BIRD has such keys in dev (debit_card_specializing,
european_football_2) and train; the "#### Foreign key" section must name the parent's key column, not ``None``."""

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from benchmarks.birdbench import build_db_values, prepare


@pytest.fixture
def cur() -> Iterator[sqlite3.Cursor]:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE customers (CustomerID INTEGER PRIMARY KEY, Name TEXT);
        CREATE TABLE products (Maker TEXT, Model TEXT, Price REAL, PRIMARY KEY (Model, Maker));
        CREATE TABLE nokey (x INTEGER);
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            CustomerID INTEGER REFERENCES customers,
            buyer INTEGER REFERENCES customers (CustomerID),
            pmodel TEXT,
            pmaker TEXT,
            x INTEGER REFERENCES nokey,
            FOREIGN KEY (pmodel, pmaker) REFERENCES products
        );
        CREATE TABLE half (pmodel TEXT REFERENCES products);
        """
    )
    yield conn.cursor()
    conn.close()


def test_a_key_without_columns_names_the_parents_primary_key() -> None:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        "CREATE TABLE customers (CustomerID INTEGER PRIMARY KEY);"
        "CREATE TABLE orders (CustomerID INTEGER REFERENCES customers);"
    )
    assert build_db_values._all_foreign_keys(conn.cursor(), ["customers", "orders"]) == [
        "orders.CustomerID = customers.CustomerID"
    ]
    conn.close()


def test_explicit_implicit_and_composite_keys_and_the_unresolvable_ones(cur: sqlite3.Cursor) -> None:
    keys = build_db_values._all_foreign_keys(cur, ["customers", "products", "nokey", "orders", "half"])

    assert not any("None" in key for key in keys)
    assert sorted(keys) == sorted(
        [
            "orders.CustomerID = customers.CustomerID",  # implicit, single column
            "orders.buyer = customers.CustomerID",  # explicit, unchanged
            # implicit, composite: paired by position in the parent's key (Model, Maker), not by table order
            "orders.pmodel = products.Model",
            "orders.pmaker = products.Maker",
        ]
    )
    # Left out: orders.x (nokey has no primary key) and half.pmodel (one column against a two-column key).


def test_a_parent_name_with_a_quote_is_looked_up_safely() -> None:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """CREATE TABLE "O'Brien" (id INTEGER PRIMARY KEY);"""
        """CREATE TABLE child (a INTEGER REFERENCES "O'Brien", b INTEGER REFERENCES "Gone'Missing");"""
    )
    # The parent that exists resolves; the one that doesn't is left out rather than raising.
    assert build_db_values._all_foreign_keys(conn.cursor(), ["child"]) == ["child.a = O'Brien.id"]
    conn.close()


def test_the_dialect_column_ref_applies_to_the_resolved_column(cur: sqlite3.Cursor) -> None:
    keys = build_db_values._all_foreign_keys(cur, ["orders"], lambda t, c: f'"db"."{t}"."{c.lower()}"')
    assert '"db"."orders"."customerid" = "db"."customers"."customerid"' in keys


@pytest.mark.parametrize(
    ("name", "foreign_key"),
    [
        ("birdbench_sqlite_dev.jsonl", "orders.CustomerID = customers.{}"),
        ("birdbench_postgres_dev.jsonl", '"db"."orders"."customerid" = "db"."customers".{}'),
        ("birdbench_spark_dev.jsonl", "`db`.`orders`.`CustomerID` = `db`.`customers`.{}"),
    ],
)
def test_a_cached_file_with_a_none_column_is_prepared_again(tmp_path: Path, name: str, foreign_key: str) -> None:
    def write(column: str) -> Path:
        line = foreign_key.format(column)
        fpath = tmp_path / name
        fpath.write_text(json.dumps({"id": 0, "sql_context": f"#### Tables\n\n#### Foreign key\n- {line}"}) + "\n")
        return fpath

    quote = {"sqlite": "{}", "postgres": '"{}"', "spark": "`{}`"}[name.split("_")[1]]
    assert prepare.is_prepared_data_current(write(quote.format("None"))) is False
    assert prepare.is_prepared_data_current(write(quote.format("CustomerID"))) is True
