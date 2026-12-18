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
"""Load per-task databases into MySQL for ``dialect: mysql``.

In MySQL a schema is a database, so every ``db_id`` becomes a database of that name and the grader selects it per
query when it connects. Loads are recorded in ``_bird_meta.loaded``, as in ``setup_bird_postgres``. MySQL DDL commits
implicitly, so a load is not one transaction: the database is dropped and recreated, filled, and recorded last; a
load that fails part-way leaves no record and is redone on the next run.

Two loaders:
- ``load_sql_script``: a plain SQL script (``CREATE TABLE`` + ``INSERT``) with unqualified names, run inside the
  database. Needs a connection opened with ``connect(..., multi_statements=True)``.
- ``load_sqlite_db``: a SQLite file, with the column types ``setup_bird_spark`` infers (numeric when the data converts
  cleanly, else text). Text columns use ``utf8mb4_bin`` so comparison is bytewise, as in SQLite and the PostgreSQL
  loader's ``"C"`` collation.

The grader's login user (the user and password of the reader DSN) gets ``SELECT`` on the loaded databases only.
MySQL has no per-user read-only default, so the grader also opens every query in a ``READ ONLY`` transaction.
Requires ``PyMySQL`` (and ``pandas`` for ``load_sqlite_db``).
"""

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import unquote, urlsplit

import pymysql
from pymysql.constants import CLIENT


logger = logging.getLogger(__name__)

_META_DB = "_bird_meta"
_MYSQL_TYPE_BY_DTYPE = {"Int64": "BIGINT", "float64": "DOUBLE"}
_TEXT_TYPE = "LONGTEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_bin"
_INSERT_BATCH = 1000


def mysql_connect_args(dsn: str) -> Dict[str, Any]:
    """``mysql://user[:password]@host[:port][/database]`` as ``pymysql.connect`` keyword arguments."""
    u = urlsplit(dsn)
    if u.scheme not in ("mysql", "mysql+pymysql"):
        raise ValueError(f"expected a mysql:// DSN, got scheme {u.scheme!r}")
    args: Dict[str, Any] = {"host": u.hostname or "127.0.0.1", "port": u.port or 3306, "charset": "utf8mb4"}
    if u.username:
        args["user"] = unquote(u.username)
    if u.password:
        args["password"] = unquote(u.password)
    if u.path.strip("/"):
        args["database"] = unquote(u.path.strip("/"))
    return args


def connect(dsn: str, multi_statements: bool = False, **kwargs: Any) -> pymysql.connections.Connection:
    args = {**mysql_connect_args(dsn), "autocommit": True, **kwargs}
    if multi_statements:
        args["client_flag"] = CLIENT.MULTI_STATEMENTS
    return pymysql.connect(**args)


def _q(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def ensure_meta(conn: pymysql.connections.Connection) -> Dict[str, None]:
    """Create ``_bird_meta.loaded`` if needed and return the recorded db_ids."""
    with conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS {_q(_META_DB)}")
        cur.execute(
            f"CREATE TABLE IF NOT EXISTS {_q(_META_DB)}.loaded (db_id VARCHAR(255) PRIMARY KEY, fallbacks JSON,"
            " loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        cur.execute(f"SELECT db_id FROM {_q(_META_DB)}.loaded")
        return {r[0]: None for r in cur.fetchall()}


def _record_loaded(cur: Any, db_id: str, fallbacks: List[Dict[str, str]]) -> None:
    cur.execute(
        f"INSERT INTO {_q(_META_DB)}.loaded (db_id, fallbacks) VALUES (%s, %s)"
        " ON DUPLICATE KEY UPDATE fallbacks = VALUES(fallbacks), loaded_at = CURRENT_TIMESTAMP",
        (db_id, json.dumps(fallbacks)),
    )


def _recreate(cur: Any, db_id: str) -> None:
    cur.execute(f"DELETE FROM {_q(_META_DB)}.loaded WHERE db_id = %s", (db_id,))
    cur.execute(f"DROP DATABASE IF EXISTS {_q(db_id)}")
    cur.execute(f"CREATE DATABASE {_q(db_id)}")
    cur.execute(f"USE {_q(db_id)}")


# Statements a multi-statement load can't honor: DELIMITER is client-only; USE and CREATE DATABASE leave the task's
# database. mysqldump writes each statement from the start of a line and escapes newlines inside values.
_CLIENT_OR_DATABASE_SWITCH = re.compile(r"^\s*(DELIMITER|USE|CREATE\s+DATABASE)\b", re.IGNORECASE | re.MULTILINE)


def load_sql_script(conn: pymysql.connections.Connection, db_id: str, script: str) -> None:
    """(Re)create database ``db_id``, run ``script`` inside it and record it as loaded.

    ``conn`` must allow multiple statements. A plain mysqldump loads as is. One with ``DELIMITER`` lines (a client-only
    command, for routines and triggers) needs the ``mysql`` command-line client instead, and one made with
    ``--databases`` (``CREATE DATABASE``, ``USE``) would load into another database; both are refused.
    """
    if bad := _CLIENT_OR_DATABASE_SWITCH.search(script):
        raise ValueError(f"{db_id}: the script has a {bad.group(1).upper()!r} line, which this loader can't run")
    with conn.cursor() as cur:
        _recreate(cur, db_id)
        cur.execute(script)
        while cur.nextset():  # drain every statement's result; an error in any of them raises here
            pass
        _record_loaded(cur, db_id, [])


def _to_mysql(value: object) -> object:
    """``None`` for any null (``pd.NA``, NaN)."""
    import pandas as pd

    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def load_sqlite_db(conn: pymysql.connections.Connection, db_id: str, sqlite_path: Path) -> List[Dict[str, str]]:
    """(Re)create database ``db_id`` from ``sqlite_path`` and record it as loaded. Returns the string-fallback records
    (see ``setup_bird_spark._typed_tables``)."""
    from resources_servers.bird_sql.setup_bird_spark import _typed_tables

    all_fallbacks: List[Dict[str, str]] = []
    with conn.cursor() as cur:
        _recreate(cur, db_id)
        for table, df, fallbacks in _typed_tables(sqlite_path):
            column_defs = [f"{_q(c)} {_MYSQL_TYPE_BY_DTYPE.get(str(t), _TEXT_TYPE)}" for c, t in df.dtypes.items()]
            cur.execute(f"CREATE TABLE {_q(table)} ({', '.join(column_defs)})")
            insert = f"INSERT INTO {_q(table)} ({', '.join(map(_q, df.columns))}) VALUES ({', '.join(['%s'] * len(df.columns))})"
            rows = [tuple(_to_mysql(v) for v in row) for row in zip(*(df[c].tolist() for c in df.columns))]
            for i in range(0, len(rows), _INSERT_BATCH):
                cur.executemany(insert, rows[i : i + _INSERT_BATCH])
            all_fallbacks += fallbacks
        _record_loaded(cur, db_id, all_fallbacks)
    return all_fallbacks


def ensure_reader_user(conn: pymysql.connections.Connection, reader_dsn: str, db_ids: List[str]) -> None:
    """Create the grader's login user (from ``reader_dsn``) with ``SELECT`` on ``db_ids`` and ``_bird_meta`` only."""
    args = mysql_connect_args(reader_dsn)
    user, password = args.get("user"), args.get("password", "")
    with conn.cursor() as cur:
        cur.execute("SELECT SUBSTRING_INDEX(CURRENT_USER(), '@', 1)")
        if not user or user == cur.fetchone()[0]:
            logger.warning("MySQL: grader DSN uses the loader's user %r; no read-only user is enforced", user)
            return
        # '%': connections through Docker's port mapping arrive from the bridge address, not localhost.
        cur.execute("CREATE USER IF NOT EXISTS %s@'%%' IDENTIFIED BY %s", (user, password))
        cur.execute("ALTER USER %s@'%%' IDENTIFIED BY %s", (user, password))
        for db in (_META_DB, *db_ids):
            cur.execute(f"GRANT SELECT ON {_q(db)}.* TO %s@'%%'", (user,))


def check_mysql_loaded(reader_dsn: str) -> List[str]:
    """Raise unless ``_bird_meta.loaded`` lists at least one db_id. Returns them.

    For data loaded outside this module (a dataset with its own MySQL dumps).
    """
    with connect(reader_dsn) as conn, conn.cursor() as cur:
        cur.execute(f"SELECT db_id FROM {_q(_META_DB)}.loaded ORDER BY db_id")
        db_ids = [r[0] for r in cur.fetchall()]
    if not db_ids:
        raise RuntimeError("No db_ids recorded in _bird_meta.loaded; load the data first")
    logger.info("MySQL holds %d loaded db_ids", len(db_ids))
    return db_ids
