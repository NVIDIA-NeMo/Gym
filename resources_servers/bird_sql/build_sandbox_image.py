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
"""Build, and optionally push, the image bird_sql's sandboxes start from (see ``sandbox/Dockerfile``).

    python -m resources_servers.bird_sql.build_sandbox_image \\
        --split dev --image <registry>/bird-sql-verifier:<tag> --push

The image holds the engines and the databases, so a sandbox has them on its disk when it starts and nothing is
downloaded or converted per verification. Prompts and task rows are not part of it: the server sends each
verification its two queries.

Databases come from ``--split`` (BIRD ``dev`` or ``train``, downloaded once to ``--bird-sql-dir`` if missing) and
from ``--databases-dir`` (any folder laid out as ``<db_id>/<db_id>.sqlite``); both can be given more than once. Only
the ``.sqlite`` files are taken. They are hard-linked into a temporary build context, so staging costs no disk
space, next to a ``MANIFEST.json`` that lists every ``db_id`` with its size and SHA-256. The image holds them at
``/data/bird_sql/databases``.

While the image builds, the server's own loaders write the other dialects' copies from those SQLite files
(``sandbox/load_database_copies.py``): Parquet tables for Spark at ``/data/bird_sql/spark_warehouse`` and a loaded
PostgreSQL data directory at ``/data/bird_sql/pgdata``. ``--sqlite-only`` skips them. The image's Python packages are
pinned to this server's ``uv.lock``, so the sandbox runs the versions the host path does.

``--gold-queries`` takes task files (JSONL rows with ``db_id`` and ``gt_sql``). The image then also holds each gold
query's result at ``/data/bird_sql/gold_results``, computed while it builds, and a verification of such a row runs
only the model's query (``gold_results.py``). Only the two fields are read; prompts never enter the build context.

The context is one ordinary folder, so the legacy docker builder works as well as BuildKit. ``--dry-run`` stages
the context and prints the manifest summary and the docker commands without running them.

``--postgres-dumps-dir`` and ``--mysql-dumps-dir`` are for a dataset written per dialect (``postgres_gold`` /
``mysql_gold``): a folder with one plain dump per database, ``<db_id>.sql``. The image's PostgreSQL and MySQL servers
are loaded from them while it builds (``sandbox/load_database_dumps.py``). Give such a dataset's SQLite files with
``--sqlite-databases-dir`` instead of ``--databases-dir``: they are then put in the image as they are and not
converted, since one ``db_id`` cannot be both a converted copy and a dump in one server. One image can hold both
kinds, for example BIRD (converted) next to a dataset with its own dumps.
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Optional

from resources_servers.bird_sql.setup_bird_sql import ensure_bird_sql, ensure_bird_train


_BIRD_SQL_DIR = Path(__file__).parent
_SANDBOX_DIR = _BIRD_SQL_DIR / "sandbox"
# The folder of the build context that the Dockerfile copies into the image.
DATABASES_DIR_NAME = "databases"
# What the image's Python needs: the runner's engines (pyspark, sqlglot, psycopg and its pool) and the loaders'
# libraries (pandas, pyarrow). Each is installed at the version this server's uv.lock holds.
_IMAGE_PACKAGES = ("pyspark", "sqlglot", "psycopg", "psycopg-binary", "psycopg-pool", "pymysql", "pandas", "pyarrow")
# The server's modules that run inside the image while it builds (the scripts in sandbox/ import them).
_BUILD_MODULES = (
    "setup_bird_spark.py",
    "setup_bird_postgres.py",
    "setup_bird_mysql.py",
    "eval_utils.py",
    "gold_results.py",
)
_BUILD_SCRIPTS = ("load_database_copies.py", "load_database_dumps.py", "precompute_gold_results.py")
# Oracle's signing key for its MySQL apt repository, kept next to the Dockerfile.
_MYSQL_KEY = "mysql.asc"
GOLD_QUERIES_NAME = "gold_queries.jsonl"


def locked_requirements(lock_path: Path = _BIRD_SQL_DIR / "uv.lock") -> str:
    """``requirements.txt`` content pinning the image's packages to the versions in the server's ``uv.lock``."""
    # Local packages (this server, an editable nemo-gym) are listed without a version.
    packages = tomllib.loads(lock_path.read_text())["package"]
    versions = {package["name"]: package["version"] for package in packages if "version" in package}
    missing = sorted(set(_IMAGE_PACKAGES) - set(versions))
    if missing:
        raise ValueError(f"{lock_path} does not lock: {', '.join(missing)}")
    return "".join(f"{name}=={versions[name]}\n" for name in _IMAGE_PACKAGES)


def gold_queries(task_files: list[Path]) -> list[dict[str, str]]:
    """The distinct ``{"db_id", "gt_sql"}`` pairs of the task files, sorted; no other field of a row is read."""
    pairs = set()
    for task_file in task_files:
        for line in task_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                pairs.add((row["db_id"], row["gt_sql"]))
    return [{"db_id": db_id, "gt_sql": gt_sql} for db_id, gt_sql in sorted(pairs)]


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source.resolve(), target)
    except OSError:
        # Another filesystem (or one without hard links): copy instead.
        shutil.copyfile(source, target)


def stage_dumps(context: Path, dumps_dirs: dict[str, Optional[Path]]) -> dict[str, int]:
    """Link each engine's ``<db_id>.sql`` dumps into ``dumps/<engine>/``. Returns how many per engine.

    Every engine's folder is created, empty without dumps, so the Dockerfile's COPY works either way.
    """
    counts = {}
    for engine, dumps_dir in dumps_dirs.items():
        target = context / "dumps" / engine
        target.mkdir(parents=True)
        dumps = sorted(dumps_dir.glob("*.sql")) if dumps_dir else []
        if dumps_dir and not dumps:
            raise ValueError(f"No <db_id>.sql dump under {dumps_dir}")
        for dump in dumps:
            _link_or_copy(dump, target / dump.name)
        counts[engine] = len(dumps)
    return counts


def write_build_context(context: Path, task_files: Optional[list[Path]] = None) -> int:
    """Everything the Dockerfile copies except the databases and dumps. Returns the number of gold queries written.

    That is the Dockerfile itself, the MySQL repository key, the pinned requirements, the build scripts with the
    server modules they import, and the gold queries to precompute (an empty file without ``task_files``).
    """
    shutil.copyfile(_SANDBOX_DIR / "Dockerfile", context / "Dockerfile")
    shutil.copyfile(_SANDBOX_DIR / _MYSQL_KEY, context / _MYSQL_KEY)
    (context / "requirements.txt").write_text(locked_requirements())
    package_dir = context / "build" / "resources_servers" / "bird_sql"
    package_dir.mkdir(parents=True)
    for script in _BUILD_SCRIPTS:
        shutil.copyfile(_SANDBOX_DIR / script, context / "build" / script)
    for module in _BUILD_MODULES:
        shutil.copyfile(_BIRD_SQL_DIR / module, package_dir / module)
    queries = gold_queries(task_files or [])
    (context / GOLD_QUERIES_NAME).write_text("".join(json.dumps(query) + "\n" for query in queries))
    return len(queries)


MANIFEST_NAME = "MANIFEST.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def stage_databases(
    sources: list[Path], staging: Path, sqlite_only_sources: tuple[Path, ...] = ()
) -> dict[str, dict[str, object]]:
    """Link every ``<db_id>/<db_id>.sqlite`` under the sources into ``staging`` and write its manifest.

    Returns ``{db_id: {"bytes": ..., "sha256": ..., "copies": ...}}``. ``copies`` says whether the image's build
    converts the database to the other dialects: true for ``sources``, false for ``sqlite_only_sources``. Folders
    without their ``.sqlite`` file are skipped (BIRD's train folder holds one). Raises ``ValueError`` when two
    sources hold the same ``db_id`` or none holds a database.
    """
    manifest: dict[str, dict[str, object]] = {}
    for source in [*sources, *sqlite_only_sources]:
        for db_dir in sorted(p for p in source.iterdir() if p.is_dir()):
            db_id = db_dir.name
            sqlite_path = db_dir / f"{db_id}.sqlite"
            if not sqlite_path.is_file():
                continue
            if db_id in manifest:
                raise ValueError(f"db_id {db_id!r} is in more than one source; the image holds one database per db_id")
            target = staging / db_id / sqlite_path.name
            target.parent.mkdir(parents=True)
            _link_or_copy(sqlite_path, target)
            manifest[db_id] = {
                "bytes": target.stat().st_size,
                "sha256": _sha256(target),
                "copies": source not in sqlite_only_sources,
            }
    if (sources or sqlite_only_sources) and not manifest:
        given = ", ".join(map(str, [*sources, *sqlite_only_sources]))
        raise ValueError(f"No <db_id>/<db_id>.sqlite found under: {given}")
    (staging / MANIFEST_NAME).write_text(json.dumps({"databases": manifest}, indent=1, sort_keys=True) + "\n")
    return manifest


def docker_commands(
    image: str,
    context: Path,
    *,
    platform: str,
    push: bool,
    sqlite_only: bool = False,
    build_options: tuple[str, ...] = (),
) -> list[list[str]]:
    build = ["docker", "build", "--platform", platform, *build_options]
    if sqlite_only:
        build += ["--build-arg", "LOAD_COPIES=0"]
    commands = [[*build, "-t", image, str(context)]]
    if push:
        commands.append(["docker", "push", image])
        # The digest is what a config should name: a tag can be pushed again with other content.
        commands.append(["docker", "inspect", "--format", "{{index .RepoDigests 0}}", image])
    return commands


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", required=True, help="the image reference to build, <registry>/<name>:<tag>")
    parser.add_argument("--split", action="append", choices=("dev", "train"), default=[], help="a BIRD split")
    parser.add_argument("--databases-dir", action="append", type=Path, default=[], help="<db_id>/<db_id>.sqlite")
    parser.add_argument(
        "--sqlite-databases-dir",
        action="append",
        type=Path,
        default=[],
        help="<db_id>/<db_id>.sqlite that stay SQLite only: not converted to the other dialects",
    )
    parser.add_argument("--bird-sql-dir", type=Path, default=_BIRD_SQL_DIR / ".bird_sql", help="BIRD download folder")
    parser.add_argument("--platform", default="linux/amd64")
    parser.add_argument("--sqlite-only", action="store_true", help="skip the Spark and PostgreSQL copies")
    parser.add_argument("--postgres-dumps-dir", type=Path, default=None, help="<db_id>.sql plain pg_dump files")
    parser.add_argument("--mysql-dumps-dir", type=Path, default=None, help="<db_id>.sql mysqldump files")
    parser.add_argument("--gold-queries", action="append", type=Path, default=[], help="task JSONL to precompute")
    parser.add_argument(
        "--docker-build-option",
        action="append",
        default=[],
        help="an extra option for docker build, such as --docker-build-option=--memory=48g",
    )
    parser.add_argument("--push", action="store_true", help="push the image and print its digest reference")
    parser.add_argument("--dry-run", action="store_true", help="print the docker commands without running them")
    args = parser.parse_args(argv)

    sources = list(args.databases_dir)
    for split in args.split:
        if split == "dev":
            sources.append(ensure_bird_sql(args.bird_sql_dir))
        else:
            sources.append(ensure_bird_train(args.bird_sql_dir) / "train_databases")
    dumps_dirs = {"postgres": args.postgres_dumps_dir, "mysql": args.mysql_dumps_dir}
    given_dumps = [d for d in dumps_dirs.values() if d is not None]
    sqlite_only_sources = tuple(args.sqlite_databases_dir)
    everything = [*sources, *sqlite_only_sources, *given_dumps]
    if not everything:
        parser.error(
            "give at least one --split, --databases-dir, --sqlite-databases-dir, --postgres-dumps-dir or --mysql-dumps-dir"
        )
    for source in everything:
        if not source.is_dir():
            parser.error(f"not a folder: {source}")
    # Nothing to convert without databases that ask for it.
    sqlite_only = args.sqlite_only or not sources

    # Next to the first source, so the hard links stay on one filesystem.
    anchor = everything[0].resolve().parent
    context = Path(tempfile.mkdtemp(prefix=".sandbox_image_context_", dir=anchor))
    try:
        gold_count = write_build_context(context, args.gold_queries)
        staging = context / DATABASES_DIR_NAME
        staging.mkdir()
        manifest = stage_databases(sources, staging, sqlite_only_sources)
        total_gb = sum(int(entry["bytes"]) for entry in manifest.values()) / 1e9
        converted = sum(bool(entry["copies"]) for entry in manifest.values())
        print(
            f"Staged {len(manifest)} databases, {total_gb:.2f} GB, from {len(sources) + len(sqlite_only_sources)} "
            f"source(s); {converted} to convert to the other dialects"
        )
        print(f"Gold queries to precompute: {gold_count}")
        dump_counts = stage_dumps(context, dumps_dirs)
        print(f"Dumps to load: {dump_counts['postgres']} PostgreSQL, {dump_counts['mysql']} MySQL")
        commands = docker_commands(
            args.image,
            context,
            platform=args.platform,
            push=args.push,
            sqlite_only=sqlite_only,
            build_options=tuple(args.docker_build_option),
        )
        for command in commands:
            print("+ " + shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True)
    finally:
        shutil.rmtree(context)
    return 0


if __name__ == "__main__":
    sys.exit(main())
