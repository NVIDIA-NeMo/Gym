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
"""Build a local Spark SQL copy of the BIRD dev SQLite databases.

Each SQLite table is written to Parquet (``<warehouse>/<db_id>/<table>/data.parquet``) and registered as an
external Spark table in a database named after the ``db_id``, under ``spark_table_name(table)``. Numeric columns are typed; a column whose data does
not convert cleanly (SQLite is dynamically typed) falls back to string. Date/datetime columns stay strings, as
they are in SQLite. Requires a JDK plus ``pyspark``, ``pandas`` and ``pyarrow`` (see benchmarks/birdbench/README.md).
"""

import logging
import re
import sqlite3
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pandas as pd


logger = logging.getLogger(__name__)

_LOADED_MARKER = ".loaded"
_FLOAT_TYPE_HINTS = ("REAL", "FLOA", "DOUB", "NUM", "DEC")


def spark_table_name(table: str) -> str:
    """The name ``table`` is registered under in Spark: Spark's catalog only accepts ``\\w`` characters in table names,
    so e.g. ``Air Carriers`` and ``voice-actors`` become ``Air_Carriers`` and ``voice_actors``."""
    return re.sub(r"\W", "_", table)


def spark_table_names(db_id: str, tables: List[str]) -> Dict[str, str]:
    """Map each table of ``db_id`` to its Spark name, refusing to load a database in which two tables would share
    one (Spark's catalog folds case, so ``Sales Team`` and ``sales_team`` collide too). Silently registering only
    the first would grade queries against the wrong table; no BIRD dev or train database has such a pair."""
    names: Dict[str, str] = {}
    by_key: Dict[str, str] = {}
    for table in tables:
        name = spark_table_name(table)
        other = by_key.setdefault(name.lower(), table)
        if other != table:
            raise ValueError(
                f"BIRD Spark table-name collision in {db_id!r}: {other!r} and {table!r} both load as {name!r}"
            )
        names[table] = name
    return names


def _is_null(value: object) -> bool:
    return value is None or (isinstance(value, float) and value != value)


def _coerce_column(series: pd.Series, declared_type: str) -> Optional[pd.Series]:
    """Return ``series`` as a numeric column per its declared SQLite type, or ``None`` if it is not numeric/typed."""
    declared_type = declared_type.upper()
    is_int = "INT" in declared_type
    if not is_int and not any(hint in declared_type for hint in _FLOAT_TYPE_HINTS):
        return None
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().sum() != series.isna().sum():
        return None  # some non-null value is not a number
    if is_int and (numeric.dropna() % 1 == 0).all():
        return numeric.astype("Int64")
    return numeric.astype("float64")


def _typed_tables(sqlite_path: Path) -> Iterator[Tuple[str, pd.DataFrame, List[Dict[str, str]]]]:
    """Yield ``(table, typed DataFrame, string-fallback records)`` for every table of ``sqlite_path``.

    A fallback record is produced for each column that had a numeric declared type but non-numeric data and so
    is stored as string.
    """
    conn = sqlite3.connect(str(sqlite_path))
    conn.text_factory = lambda b: b.decode(errors="ignore")
    try:
        tables = [
            name
            for (name,) in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name != 'sqlite_sequence'"
            )
        ]
        for table in tables:
            fallbacks: List[Dict[str, str]] = []
            declared = {row[1]: row[2] or "" for row in conn.execute(f"PRAGMA table_info('{table}')")}
            df = pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
            for column, declared_type in declared.items():
                typed = _coerce_column(df[column], declared_type)
                if typed is not None:
                    df[column] = typed
                    continue
                if any(hint in declared_type.upper() for hint in ("INT", *_FLOAT_TYPE_HINTS)):
                    fallbacks.append({"db": sqlite_path.stem, "table": table, "column": column, "type": declared_type})
                df[column] = df[column].map(lambda v: None if _is_null(v) else str(v)).astype(object)
            yield table, df, fallbacks
    finally:
        conn.close()


def sqlite_to_parquet(sqlite_path: Path, out_dir: Path) -> List[Dict[str, str]]:
    """Write every table of ``sqlite_path`` to ``out_dir/<table>/data.parquet``.

    Returns the string-fallback records (see ``_typed_tables``).
    """
    all_fallbacks: List[Dict[str, str]] = []
    for table, df, fallbacks in _typed_tables(sqlite_path):
        table_dir = out_dir / table
        table_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(table_dir / "data.parquet", index=False)
        all_fallbacks += fallbacks
    return all_fallbacks


def spark_column_types(sqlite_path: Path) -> Dict[str, Dict[str, str]]:
    """``{table: {column: Spark type}}`` exactly as ``sqlite_to_parquet`` would store them.

    Used to show the model the real column types, including string fallbacks for dirty numeric columns.
    """
    spark_type_by_dtype = {"Int64": "BIGINT", "float64": "DOUBLE"}
    return {
        table: {column: spark_type_by_dtype.get(str(dtype), "STRING") for column, dtype in df.dtypes.items()}
        for table, df, _fallbacks in _typed_tables(sqlite_path)
    }


def spark_session(warehouse_dir: Path):
    """Local-mode SparkSession. Bound to loopback so it does not stall on unreachable LAN/VPN addresses."""
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.master("local[4]")
        .appName("bird_sql")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.warehouse.dir", str(warehouse_dir / "spark-warehouse"))
        .config("spark.sql.shuffle.partitions", "4")
        .config(
            "spark.sql.ansi.enabled", "true"
        )  # as in Spark 4 / Databricks: invalid casts, divide-by-zero error out
        .config("spark.driver.memory", "2g")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


def _register_database(spark, db_id: str, db_dir: Path):
    """Register ``db_dir``'s Parquet tables as database ``db_id`` and return a session with it selected."""
    table_dirs = sorted(p for p in db_dir.iterdir() if p.is_dir())
    table_names = spark_table_names(db_id, [p.name for p in table_dirs])  # raises before anything is registered
    spark.sql(f"CREATE DATABASE IF NOT EXISTS `{db_id}`")
    for table_dir in table_dirs:
        spark.sql(
            f"CREATE TABLE IF NOT EXISTS `{db_id}`.`{table_names[table_dir.name]}` "
            f"USING parquet LOCATION '{table_dir.resolve()}'"
        )
    session = spark.newSession()
    session.sql(f"USE `{db_id}`")
    return session


def is_loaded(warehouse_dir: Path, db_id: str) -> bool:
    """Whether ``db_id``'s Parquet copy is complete in ``warehouse_dir``."""
    return (warehouse_dir / db_id / _LOADED_MARKER).exists()


def open_bird_spark_database(warehouse_dir: Path, db_id: str):
    """A session on one database of a warehouse ``ensure_bird_spark`` already built; nothing is converted.

    Registers only ``db_id``'s tables, so it starts in the time one database takes however many the warehouse
    holds. Raises ``FileNotFoundError`` when ``db_id`` is not loaded there.
    """
    if not is_loaded(warehouse_dir, db_id):
        raise FileNotFoundError(f"BIRD Spark warehouse {warehouse_dir} has no loaded copy of db_id={db_id!r}")
    spark = spark_session(warehouse_dir)
    spark.sparkContext.setLogLevel("ERROR")
    return _register_database(spark, db_id, warehouse_dir / db_id)


def ensure_bird_spark(dev_databases_dir: Path, warehouse_dir: Path) -> Dict[str, object]:
    """Load BIRD dev into Spark (idempotent) and return ``{db_id: SparkSession}``.

    Parquet files are written once; the Spark catalog is in-memory, so the tables are re-registered on every
    call. Each ``db_id`` gets its own ``newSession()`` with that database selected, so concurrent queries against
    different databases never fight over the session's current database.
    """
    spark = spark_session(warehouse_dir)
    spark.sparkContext.setLogLevel("ERROR")
    sessions: Dict[str, object] = {}
    for sqlite_path in sorted(dev_databases_dir.glob("*/[!.]*.sqlite")):
        db_id = sqlite_path.parent.name
        db_dir = warehouse_dir / db_id
        if not is_loaded(warehouse_dir, db_id):
            logger.info("Loading %s into Spark ...", db_id)
            fallbacks = sqlite_to_parquet(sqlite_path, db_dir)
            for record in fallbacks:
                logger.warning("BIRD Spark load: stored as string: %s", record)
            (db_dir / _LOADED_MARKER).touch()
        sessions[db_id] = _register_database(spark, db_id, db_dir)
    return sessions
