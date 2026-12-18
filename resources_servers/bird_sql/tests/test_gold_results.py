# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for gold results stored ahead of time: the file format and the image's build step that writes them."""

import importlib.util
import json
import math
import sqlite3
from pathlib import Path

import pytest

from resources_servers.bird_sql.eval_utils import execute_sqlite, result_sets_match
from resources_servers.bird_sql.gold_results import (
    decode_rows,
    encode_rows,
    gold_result_path,
    result_can_change,
    same_rows,
)


def _precompute():
    path = Path(__file__).parent.parent / "sandbox" / "precompute_gold_results.py"
    spec = importlib.util.spec_from_file_location("precompute_gold_results", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def databases_dir(tmp_path) -> Path:
    root = tmp_path / "databases"
    (root / "TestDB").mkdir(parents=True)
    conn = sqlite3.connect(str(root / "TestDB" / "TestDB.sqlite"))
    conn.execute("CREATE TABLE t (x INTEGER, y REAL, z TEXT, b BLOB)")
    conn.executemany("INSERT INTO t VALUES (?, ?, ?, ?)", [(1, 1.5, "a", b"\x00\xff"), (2, 2.0, None, None)])
    conn.commit()
    conn.close()
    return root


class TestFormat:
    def test_every_sqlite_value_type_reads_back_exactly(self) -> None:
        rows = [
            (None, 0, -7, 2**70, 3.0, 0.1, -0.0, 1e-320, "", "héllo   \U0001f600", b"", b"\x00\xff\x10"),
            (math.inf, -math.inf, math.nan),
        ]
        decoded = decode_rows(encode_rows(rows))
        assert same_rows(decoded, rows)
        # An int stays an int and a float a float: 3 and 3.0 are equal, but only one of them is what SQLite returned.
        assert [type(v) for v in decoded[0]] == [type(v) for v in rows[0]]
        assert all(isinstance(row, tuple) for row in decoded)

    def test_the_file_is_plain_json(self) -> None:
        assert json.loads(encode_rows([(1, "a", None)])) == {"rows": [[1, "a", None]]}
        json.loads(encode_rows([(math.nan,)]), parse_constant=pytest.fail)  # no NaN/Infinity tokens

    @pytest.mark.parametrize("value", [True, [1], {"a": 1}, (1,), 1 + 2j, bytearray(b"x")])
    def test_a_value_sqlite_never_returns_is_refused(self, value) -> None:
        with pytest.raises(TypeError):
            encode_rows([(value,)])

    def test_same_rows_tells_types_and_order_apart(self) -> None:
        assert same_rows([(math.nan,)], [(math.nan,)])
        assert not same_rows([(3,)], [(3.0,)])
        assert not same_rows([(1,), (2,)], [(2,), (1,)])

    def test_path_is_named_by_the_query_text(self) -> None:
        path = gold_result_path("/data/gold/", "movies", "SELECT 1")
        assert path.startswith("/data/gold/movies/") and path.endswith(".json") and len(Path(path).stem) == 64
        assert path != gold_result_path("/data/gold", "movies", "SELECT 1 ")
        assert path != gold_result_path("/data/gold", "shops", "SELECT 1")

    @pytest.mark.parametrize(
        "gold_sql",
        [
            "SELECT strftime('%Y', 'now') - strftime('%Y', born) FROM t",
            "SELECT STRFTIME('%Y', CURRENT_TIMESTAMP) - year FROM t",
            "SELECT julianday(DATE('now', 'localtime')) - julianday(born) FROM t",
            "SELECT x FROM t WHERE day < current_date",
            "SELECT x FROM t WHERE day < date()",
            "SELECT strftime( '%Y' ) - year FROM t",
            "SELECT x FROM t ORDER BY RANDOM() LIMIT 1",
            'SELECT datetime("now")',
        ],
    )
    def test_a_query_that_reads_the_clock_or_draws_random_numbers_can_change(self, gold_sql) -> None:
        assert result_can_change(gold_sql)

    @pytest.mark.parametrize(
        "gold_sql",
        [
            "SELECT x FROM t",
            "SELECT strftime('%Y', born), date(born), julianday(born) FROM t",
            "SELECT current_date_of_visit, randomized, nowhere FROM t",
            "SELECT time FROM t WHERE date (day) > '2020-01-01'",
        ],
    )
    def test_other_queries_do_not(self, gold_sql) -> None:
        assert not result_can_change(gold_sql)


class TestPrecompute:
    def test_stored_rows_are_the_rows_the_query_returns(self, tmp_path, databases_dir) -> None:
        gold_sql = "SELECT x, y, z, b FROM t ORDER BY x"
        gold_dir = tmp_path / "gold"
        outcome = _precompute().precompute_one(databases_dir, gold_dir, "TestDB", gold_sql, 10.0)
        assert outcome == "stored"
        stored = decode_rows(Path(gold_result_path(str(gold_dir), "TestDB", gold_sql)).read_text())
        fresh = execute_sqlite(databases_dir / "TestDB" / "TestDB.sqlite", gold_sql, 10.0)
        assert same_rows(stored, fresh)
        assert result_sets_match(stored, fresh)

    def test_queries_that_cannot_be_stored_are_counted_and_left_to_run_live(self, tmp_path, databases_dir) -> None:
        runaway = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c"
        queries = tmp_path / "queries.jsonl"
        rows = [
            {"db_id": "TestDB", "gt_sql": "SELECT x FROM t"},
            {"db_id": "TestDB", "gt_sql": "SELECT x FROM t"},  # a repeat is computed once
            {"db_id": "TestDB", "gt_sql": "SELECT nope FROM t"},
            {"db_id": "TestDB", "gt_sql": runaway},
            {"db_id": "TestDB", "gt_sql": "SELECT x, date('now') FROM t"},
            {"db_id": "NoSuchDB", "gt_sql": "SELECT 1"},
        ]
        queries.write_text("".join(json.dumps(row) + "\n" for row in rows))
        gold_dir = tmp_path / "gold"

        counts = _precompute().main(databases_dir, queries, gold_dir, 0.3)

        assert counts == {
            "queries": 5,
            "stored": 1,
            "error": 1,
            "timeout": 1,
            "result_can_change": 1,
            "database_missing": 1,
        }
        assert json.loads((gold_dir / "SUMMARY.json").read_text()) == counts
        assert len(list(gold_dir.rglob("*.json"))) == 2  # the one stored result and the summary
        assert not (databases_dir / "NoSuchDB").exists()

    def test_no_queries_is_not_an_error(self, tmp_path, databases_dir) -> None:
        queries = tmp_path / "queries.jsonl"
        queries.write_text("")
        assert _precompute().main(databases_dir, queries, tmp_path / "gold", 10.0) == {"queries": 0, "stored": 0}
