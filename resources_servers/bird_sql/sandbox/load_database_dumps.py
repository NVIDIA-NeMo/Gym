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
"""Build step of the sandbox image: load a dataset's own PostgreSQL or MySQL dumps into the image's server.

Usage: ``python load_database_dumps.py postgres|mysql DUMPS_DIR DATA_DIR``

For a dataset whose databases and gold queries are written per dialect (``postgres_gold`` / ``mysql_gold``), so
there is nothing to convert from SQLite. ``DUMPS_DIR`` holds one plain dump per database, ``<db_id>.sql``:

- ``postgres``: a plain-format ``pg_dump``, loaded with psql into schema ``db_id`` of database ``bird``
  (``setup_bird_postgres.load_pg_dump``), in the data directory ``load_database_copies.py`` uses.
- ``mysql``: a ``mysqldump`` of one database, loaded into database ``db_id`` (``setup_bird_mysql.load_sql_script``)
  of a new data directory.

Both record every ``db_id`` in ``_bird_meta.loaded`` and create the read-only login ``bird_reader`` that the gold
and the model's queries run as. The server is stopped cleanly afterwards. With no dump in ``DUMPS_DIR`` nothing is
done. A dump that fails to load fails the build; the names of the failed ones are printed, never their content.
"""

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from load_database_copies import ADMIN_DSN, READER_DSN, start_postgres, stop_postgres


logger = logging.getLogger("load_database_dumps")

MYSQL_ADMIN_DSN = "mysql://root@127.0.0.1:3306"
MYSQL_READER_DSN = "mysql://bird_reader@127.0.0.1:3306"
_MYSQL_START_TIMEOUT_S = 120


def _dumps(dumps_dir: Path) -> list[Path]:
    return sorted(dumps_dir.glob("*.sql")) if dumps_dir.is_dir() else []


def load_postgres_dumps(dumps_dir: Path, data_dir: Path) -> int:
    import psycopg

    from resources_servers.bird_sql.setup_bird_postgres import _ensure_reader_role, ensure_meta, load_pg_dump

    dumps = _dumps(dumps_dir)
    if not dumps:
        return 0
    start_postgres(data_dir)
    try:
        failed = []
        with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
            ensure_meta(conn)
            for dump in dumps:
                if not load_pg_dump(conn, ["psql"], ADMIN_DSN, dump.stem, dump.read_text(encoding="utf-8")):
                    failed.append(dump.stem)
            if failed:
                raise SystemExit(f"psql failed on {len(failed)} of {len(dumps)} dumps, first: {failed[:5]}")
            _ensure_reader_role(conn, READER_DSN, [dump.stem for dump in dumps])
        with psycopg.connect(READER_DSN) as conn:
            loaded = {db_id for (db_id,) in conn.execute('SELECT db_id FROM "_bird_meta".loaded')}
        missing = sorted({dump.stem for dump in dumps} - loaded)
        if missing:
            raise SystemExit(f"{len(missing)} databases are not recorded as loaded, first: {missing[:5]}")
    finally:
        stop_postgres(data_dir)
    return len(dumps)


def mysqld_command(data_dir: Path) -> list[str]:
    """The server on loopback only, with its socket, pid file and log under /tmp."""
    command = [
        "mysqld",
        f"--datadir={data_dir}",
        "--bind-address=127.0.0.1",
        "--port=3306",
        "--mysqlx=OFF",
        # No file import or export: nothing here needs it, and the server-only package has no default folder for it.
        "--secure-file-priv=NULL",
        # The kernel's asynchronous I/O contexts are one pool for the whole host (fs.aio-max-nr). A server that finds
        # it used up by other containers fails to start, so the image's server never takes from it.
        "--innodb-use-native-aio=OFF",
        "--skip-log-bin",  # nothing replicates from here, and the log would add its size to the image
        "--socket=/tmp/bird_sql_mysql.sock",
        "--pid-file=/tmp/bird_sql_mysqld.pid",
        "--log-error=/tmp/bird_sql_mysqld.log",
    ]
    if os.geteuid() == 0:
        command.append("--user=mysql")  # the server refuses to run as root
    return command


def start_mysql(data_dir: Path, admin_dsn: str = MYSQL_ADMIN_DSN) -> None:
    """Start the image's MySQL server, first creating the data directory (root without a password) if new."""
    from resources_servers.bird_sql.setup_bird_mysql import connect

    if not (data_dir / "mysql").exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        if os.geteuid() == 0:
            subprocess.run(["chown", "mysql:mysql", str(data_dir)], check=True)
        subprocess.run([*mysqld_command(data_dir), "--initialize-insecure"], check=True)
    subprocess.run([*mysqld_command(data_dir), "--daemonize"], check=True)
    deadline = time.monotonic() + _MYSQL_START_TIMEOUT_S
    while True:
        try:
            connect(admin_dsn).close()
            return
        except Exception:
            if time.monotonic() > deadline:
                log = Path("/tmp/bird_sql_mysqld.log")
                tail = log.read_text(errors="replace")[-2000:] if log.exists() else ""
                raise RuntimeError(f"MySQL did not accept connections within {_MYSQL_START_TIMEOUT_S}s\n{tail}")
            time.sleep(0.5)


def stop_mysql(admin_dsn: str = MYSQL_ADMIN_DSN) -> None:
    """Shut the server down cleanly and wait until it has exited."""
    from resources_servers.bird_sql.setup_bird_mysql import connect

    with connect(admin_dsn) as conn, conn.cursor() as cur:
        cur.execute("SHUTDOWN")
    pid_file = Path("/tmp/bird_sql_mysqld.pid")
    deadline = time.monotonic() + _MYSQL_START_TIMEOUT_S
    while pid_file.exists() and time.monotonic() < deadline:
        time.sleep(0.5)
    if pid_file.exists():
        raise RuntimeError("MySQL did not shut down")
    # Not part of the image: a sandbox that fails to start its server reports this log, and must report its own.
    Path("/tmp/bird_sql_mysqld.log").unlink(missing_ok=True)


def load_mysql_dumps(dumps_dir: Path, data_dir: Path) -> int:
    from resources_servers.bird_sql.setup_bird_mysql import (
        check_mysql_loaded,
        connect,
        ensure_meta,
        ensure_reader_user,
        load_sql_script,
    )

    dumps = _dumps(dumps_dir)
    if not dumps:
        return 0
    start_mysql(data_dir)
    try:
        failed = []
        with connect(MYSQL_ADMIN_DSN, multi_statements=True) as conn:
            ensure_meta(conn)
            for dump in dumps:
                try:
                    load_sql_script(conn, dump.stem, dump.read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001 - count it, name it, and fail the build below
                    failed.append(f"{dump.stem} ({type(e).__name__})")
            if failed:
                raise SystemExit(f"{len(failed)} of {len(dumps)} dumps failed to load, first: {failed[:5]}")
            ensure_reader_user(conn, MYSQL_READER_DSN, [dump.stem for dump in dumps])
        missing = sorted({dump.stem for dump in dumps} - set(check_mysql_loaded(MYSQL_READER_DSN)))
        if missing:
            raise SystemExit(f"{len(missing)} databases are not recorded as loaded, first: {missing[:5]}")
    finally:
        stop_mysql()
    return len(dumps)


def main(engine: str, dumps_dir: Path, data_dir: Path) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    loaders = {"postgres": load_postgres_dumps, "mysql": load_mysql_dumps}
    if engine not in loaders:
        raise SystemExit(f"Unknown engine {engine!r}: expected one of {sorted(loaders)}")
    logger.info("Loaded %d %s dumps", loaders[engine](dumps_dir, data_dir), engine)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
