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
"""Tests for the image's build step (sandbox/load_database_copies.py) and the Spark helpers the runner uses.

The PostgreSQL load and the runner's Spark and PostgreSQL paths need those engines, so they are checked against a
built image with ``check_sandbox.py`` rather than here.
"""

import importlib.util
import sqlite3
from pathlib import Path

import pytest


pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("psycopg")

from resources_servers.bird_sql.setup_bird_spark import is_loaded, open_bird_spark_database  # noqa: E402


def _loader():
    path = Path(__file__).parent.parent / "sandbox" / "load_database_copies.py"
    spec = importlib.util.spec_from_file_location("load_database_copies", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _database(root: Path, db_id: str, *tables: str) -> None:
    (root / db_id).mkdir(parents=True)
    conn = sqlite3.connect(str(root / db_id / f"{db_id}.sqlite"))
    for table in tables:
        conn.execute(f'CREATE TABLE "{table}" (x INTEGER)')
        conn.execute(f'INSERT INTO "{table}" VALUES (1)')
    conn.commit()
    conn.close()


def test_load_spark_writes_parquet_and_marks_each_database_loaded(tmp_path) -> None:
    databases = tmp_path / "databases"
    _database(databases, "movies", "film", "voice-actors")
    _database(databases, "shops", "sale")
    warehouse = tmp_path / "warehouse"

    assert _loader().load_spark(databases, warehouse) == 2

    assert sorted(p.relative_to(warehouse).as_posix() for p in warehouse.rglob("*.parquet")) == [
        "movies/film/data.parquet",
        "movies/voice-actors/data.parquet",
        "shops/sale/data.parquet",
    ]
    assert is_loaded(warehouse, "movies") and is_loaded(warehouse, "shops")
    assert not is_loaded(warehouse, "missing")


def test_load_spark_fails_the_build_on_a_table_name_collision(tmp_path) -> None:
    databases = tmp_path / "databases"
    _database(databases, "movies", "Sales Team", "sales_team")
    with pytest.raises(ValueError, match="table-name collision"):
        _loader().load_spark(databases, tmp_path / "warehouse")
    # Not marked loaded, so a runner would report the database missing rather than grade against half of it.
    assert not is_loaded(tmp_path / "warehouse", "movies")


def test_open_bird_spark_database_refuses_a_database_that_is_not_loaded(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no loaded copy of db_id='movies'"):
        open_bird_spark_database(tmp_path, "movies")


def test_databases_marked_in_the_manifest_are_not_converted(tmp_path) -> None:
    databases = tmp_path / "databases"
    _database(databases, "movies", "film")
    _database(databases, "orders", "item")
    (databases / "MANIFEST.json").write_text(
        '{"databases": {"movies": {"copies": true}, "orders": {"copies": false}}}'
    )
    loader = _loader()
    assert [p.parent.name for p in loader.databases_to_convert(databases)] == ["movies"]
    assert loader.load_spark(databases, tmp_path / "warehouse") == 1
    assert is_loaded(tmp_path / "warehouse", "movies") and not is_loaded(tmp_path / "warehouse", "orders")
    # Without a manifest (a folder of databases used directly) everything is converted, as before.
    (databases / "MANIFEST.json").unlink()
    assert [p.parent.name for p in loader.databases_to_convert(databases)] == ["movies", "orders"]
