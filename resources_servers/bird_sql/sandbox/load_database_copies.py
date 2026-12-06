# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build step of the sandbox image: write the Spark and PostgreSQL copies of the image's SQLite databases.

Usage: ``python load_database_copies.py DATABASES_DIR SPARK_WAREHOUSE_DIR POSTGRES_DATA_DIR``

Runs once, inside the image while it is built (see ``Dockerfile``), with the same loaders the server uses on its
own host, so a sandbox finds every ``db_id`` already loaded and converts nothing per verification:

- Spark: ``setup_bird_spark.sqlite_to_parquet`` writes ``<warehouse>/<db_id>/<table>/data.parquet``. Spark itself is
  not started; the runner registers one database's tables when it grades.
- PostgreSQL: a new data directory, database ``bird``, and one schema per ``db_id`` loaded by
  ``setup_bird_postgres.ensure_bird_postgres``, which also creates the read-only role ``bird_reader`` the model's
  query runs as. The server is stopped cleanly, so the runner's start needs no recovery.

The data directory is created by the image's own ``initdb`` under the image's locale, as the official ``postgres``
image does for the server the host path documents.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path

import psycopg

from resources_servers.bird_sql.setup_bird_postgres import ensure_bird_postgres
from resources_servers.bird_sql.setup_bird_spark import _LOADED_MARKER, spark_table_names, sqlite_to_parquet


logger = logging.getLogger("load_database_copies")

_SOCKET = "host=/var/run/postgresql"
ADMIN_USER = "bird"
DATABASE = "bird"
READER_DSN = f"postgresql://bird_reader@/{DATABASE}?{_SOCKET}"


def _as_postgres(*command: str) -> None:
    """Run a server command as the image's postgres user (the server refuses to run as root)."""
    if os.geteuid() == 0:
        command = ("runuser", "--user", "postgres", "--", *command)
    subprocess.run(command, check=True)


def load_spark(databases_dir: Path, warehouse_dir: Path) -> int:
    count = 0
    for sqlite_path in sorted(databases_dir.glob("*/[!.]*.sqlite")):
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


def load_postgres(databases_dir: Path, data_dir: Path) -> int:
    data_dir.mkdir(parents=True)
    if os.geteuid() == 0:
        subprocess.run(["chown", "postgres:postgres", str(data_dir)], check=True)
    _as_postgres("initdb", "--pgdata", str(data_dir), "--username", ADMIN_USER, "--auth-local", "trust")
    log = str(data_dir / "build.log")
    _as_postgres(
        "pg_ctl", "--pgdata", str(data_dir), "--wait", "--log", log, "--options", "-c listen_addresses=''", "start"
    )
    try:
        with psycopg.connect(f"postgresql://{ADMIN_USER}@/postgres?{_SOCKET}", autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{DATABASE}"')
        db_ids = ensure_bird_postgres(databases_dir, f"postgresql://{ADMIN_USER}@/{DATABASE}?{_SOCKET}", READER_DSN)
        with psycopg.connect(READER_DSN) as conn:
            loaded = conn.execute('SELECT count(*) FROM "_bird_meta".loaded').fetchone()[0]
        if loaded != len(db_ids):
            raise RuntimeError(f"PostgreSQL holds {loaded} db_ids, expected {len(db_ids)}")
    finally:
        _as_postgres("pg_ctl", "--pgdata", str(data_dir), "--wait", "--mode", "fast", "stop")
    return len(db_ids)


def main(databases_dir: Path, warehouse_dir: Path, data_dir: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sqlite_count = len(list(databases_dir.glob("*/[!.]*.sqlite")))
    if not sqlite_count:
        raise SystemExit(f"No <db_id>/<db_id>.sqlite under {databases_dir}")
    spark_count = load_spark(databases_dir, warehouse_dir)
    postgres_count = load_postgres(databases_dir, data_dir)
    if not sqlite_count == spark_count == postgres_count:
        raise SystemExit(f"Copies differ: {sqlite_count} SQLite, {spark_count} Spark, {postgres_count} PostgreSQL")
    logger.info("Loaded %d databases into Spark (Parquet) and PostgreSQL", sqlite_count)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
