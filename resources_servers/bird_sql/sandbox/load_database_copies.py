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
"""Build step of the sandbox image: write the Spark and PostgreSQL copies of the image's SQLite databases.

Usage: ``python load_database_copies.py spark|postgres DATABASES_DIR TARGET_DIR``

Runs inside the image while it is built (see ``Dockerfile``), once per copy so each is its own image layer, with
the same loaders the server uses on its own host. A sandbox then finds every ``db_id`` already loaded and converts
nothing per verification:

- Spark: ``setup_bird_spark.sqlite_to_parquet`` writes ``<warehouse>/<db_id>/<table>/data.parquet``. Spark itself is
  not started; the runner registers one database's tables when it grades.
- PostgreSQL: a new data directory, database ``bird``, and one schema per ``db_id`` loaded by
  ``setup_bird_postgres.ensure_bird_postgres``, which also creates the read-only role ``bird_reader`` the model's
  query runs as. The server is stopped cleanly, so the runner's start needs no recovery.

The data directory is created by the image's own ``initdb`` under the image's locale, as the official ``postgres``
image does for the server the host path documents.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import psycopg

from resources_servers.bird_sql.setup_bird_postgres import ensure_bird_postgres
from resources_servers.bird_sql.setup_bird_spark import _LOADED_MARKER, spark_table_names, sqlite_to_parquet


logger = logging.getLogger("load_database_copies")

_SOCKET = "host=/var/run/postgresql"
ADMIN_USER = "bird"
DATABASE = "bird"
READER_DSN = f"postgresql://bird_reader@/{DATABASE}?{_SOCKET}"
ADMIN_DSN = f"postgresql://{ADMIN_USER}@/{DATABASE}?{_SOCKET}"


def _as_postgres(*command: str) -> None:
    """Run a server command as the image's postgres user (the server refuses to run as root)."""
    if os.geteuid() == 0:
        command = ("runuser", "--user", "postgres", "--", *command)
    subprocess.run(command, check=True)


def databases_to_convert(databases_dir: Path) -> list[Path]:
    """The SQLite files to convert: all of them, minus those the manifest marks ``"copies": false``.

    A database is marked that way when its dataset brings its own dumps for the other dialects, or is SQLite only.
    """
    manifest_path = databases_dir / "MANIFEST.json"
    entries = json.loads(manifest_path.read_text())["databases"] if manifest_path.exists() else {}
    return [
        sqlite_path
        for sqlite_path in sorted(databases_dir.glob("*/[!.]*.sqlite"))
        if entries.get(sqlite_path.parent.name, {}).get("copies", True)
    ]


def load_spark(databases_dir: Path, warehouse_dir: Path) -> int:
    count = 0
    for sqlite_path in databases_to_convert(databases_dir):
        db_id = sqlite_path.parent.name
        db_dir = warehouse_dir / db_id
        logger.info("Spark: writing %s as Parquet ...", db_id)
        for record in sqlite_to_parquet(sqlite_path, db_dir):
            logger.warning("Spark: stored as string: %s", record)
        # Fail the build, not a verification, when two tables would share a Spark name.
        spark_table_names(db_id, [p.name for p in db_dir.iterdir() if p.is_dir()])
        (db_dir / _LOADED_MARKER).touch()
        count += 1
    return count


def start_postgres(data_dir: Path) -> None:
    """Start the image's server on its local socket only, first creating the data directory and database if new."""
    new = not (data_dir / "PG_VERSION").exists()
    if new:
        data_dir.mkdir(parents=True, exist_ok=True)
        if os.geteuid() == 0:
            subprocess.run(["chown", "postgres:postgres", str(data_dir)], check=True)
        _as_postgres("initdb", "--pgdata", str(data_dir), "--username", ADMIN_USER, "--auth-local", "trust")
    log = str(data_dir / "build.log")
    _as_postgres(
        "pg_ctl", "--pgdata", str(data_dir), "--wait", "--log", log, "--options", "-c listen_addresses=''", "start"
    )
    if new:
        with psycopg.connect(f"postgresql://{ADMIN_USER}@/postgres?{_SOCKET}", autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{DATABASE}"')


def stop_postgres(data_dir: Path) -> None:
    """Stop the server cleanly, so the runner's start needs no recovery."""
    _as_postgres("pg_ctl", "--pgdata", str(data_dir), "--wait", "--mode", "fast", "stop")


def load_postgres(databases_dir: Path, data_dir: Path) -> int:
    to_convert = databases_to_convert(databases_dir)
    if not to_convert:
        return 0
    # The server's loader takes a folder and loads everything in it, so give it one that holds only these.
    selected = Path(tempfile.mkdtemp(prefix="bird_sql_convert_"))
    for sqlite_path in to_convert:
        (selected / sqlite_path.parent.name).symlink_to(sqlite_path.parent.resolve(), target_is_directory=True)
    start_postgres(data_dir)
    try:
        db_ids = ensure_bird_postgres(selected, ADMIN_DSN, READER_DSN)
        with psycopg.connect(READER_DSN) as conn:
            loaded = conn.execute('SELECT count(*) FROM "_bird_meta".loaded').fetchone()[0]
        if loaded != len(db_ids):
            raise RuntimeError(f"PostgreSQL holds {loaded} db_ids, expected {len(db_ids)}")
    finally:
        stop_postgres(data_dir)
        shutil.rmtree(selected)
    return len(db_ids)


def main(copy: str, databases_dir: Path, target_dir: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sqlite_count = len(databases_to_convert(databases_dir))
    loaders = {"spark": load_spark, "postgres": load_postgres}
    if copy not in loaders:
        raise SystemExit(f"Unknown copy {copy!r}: expected one of {sorted(loaders)}")
    loaded = loaders[copy](databases_dir, target_dir)
    if loaded != sqlite_count:
        raise SystemExit(f"The {copy} copy holds {loaded} databases, expected {sqlite_count}")
    logger.info("Loaded %d databases into the %s copy", loaded, copy)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
