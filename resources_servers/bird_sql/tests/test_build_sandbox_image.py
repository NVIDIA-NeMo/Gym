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
"""Tests for build_sandbox_image: staging the databases and the docker commands. Docker itself is never run."""

import hashlib
import json
from pathlib import Path

import pytest

from resources_servers.bird_sql import build_sandbox_image
from resources_servers.bird_sql.build_sandbox_image import (
    MANIFEST_NAME,
    docker_commands,
    locked_requirements,
    main,
    stage_databases,
)


def _databases(root: Path, **contents: bytes) -> Path:
    for db_id, content in contents.items():
        (root / db_id).mkdir(parents=True)
        (root / db_id / f"{db_id}.sqlite").write_bytes(content)
    return root


def test_stage_links_only_the_sqlite_files_and_writes_a_manifest(tmp_path) -> None:
    source = _databases(tmp_path / "dev", movies=b"movies-db", shops=b"shops-database")
    (source / "movies" / "database_description").mkdir()
    (source / "movies" / "database_description" / "notes.csv").write_text("not a database")
    (source / "not_a_database").mkdir()  # a folder without its .sqlite file is skipped
    (source / "stray.json").write_text("{}")
    staging = tmp_path / "staging"
    staging.mkdir()

    manifest = stage_databases([source], staging)

    assert sorted(p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file()) == [
        MANIFEST_NAME,
        "movies/movies.sqlite",
        "shops/shops.sqlite",
    ]
    assert manifest == {
        "movies": {"bytes": 9, "sha256": hashlib.sha256(b"movies-db").hexdigest(), "copies": True},
        "shops": {"bytes": 14, "sha256": hashlib.sha256(b"shops-database").hexdigest(), "copies": True},
    }
    assert json.loads((staging / MANIFEST_NAME).read_text()) == {"databases": manifest}
    # Hard links: staging takes no extra disk space, and the source file is still there when staging is removed.
    assert (staging / "movies" / "movies.sqlite").stat().st_ino == (source / "movies" / "movies.sqlite").stat().st_ino


def test_stage_merges_sources_and_rejects_a_db_id_in_two_of_them(tmp_path) -> None:
    dev = _databases(tmp_path / "dev", movies=b"1")
    train = _databases(tmp_path / "train", shops=b"22")
    staging = tmp_path / "staging"
    staging.mkdir()
    assert sorted(stage_databases([dev, train], staging)) == ["movies", "shops"]

    again = tmp_path / "again"
    again.mkdir()
    with pytest.raises(ValueError, match="more than one source"):
        stage_databases([dev, _databases(tmp_path / "other", movies=b"333")], again)


def test_stage_without_any_database_is_an_error(tmp_path) -> None:
    (tmp_path / "empty" / "not_a_database").mkdir(parents=True)
    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(ValueError, match="No <db_id>/<db_id>.sqlite found"):
        stage_databases([tmp_path / "empty"], staging)


def test_docker_commands(tmp_path) -> None:
    build, push, digest = docker_commands("registry/bird-sql-verifier:v1", tmp_path, platform="linux/amd64", push=True)
    # One ordinary build context and no BuildKit-only option, so the legacy builder can build it too.
    assert build == [
        "docker",
        "build",
        "--platform",
        "linux/amd64",
        "-t",
        "registry/bird-sql-verifier:v1",
        str(tmp_path),
    ]
    assert push == ["docker", "push", "registry/bird-sql-verifier:v1"]
    assert digest[:2] == ["docker", "inspect"]
    assert len(docker_commands("registry/bird-sql-verifier:v1", tmp_path, platform="linux/amd64", push=False)) == 1


def test_the_build_context_holds_the_dockerfile_and_the_databases_it_copies(tmp_path, monkeypatch) -> None:
    source = _databases(tmp_path / "databases", movies=b"movies-db")
    seen = {}

    def fake_run(command, check):
        context = Path(command[-1])
        seen["files"] = sorted(p.relative_to(context).as_posix() for p in context.rglob("*") if p.is_file())
        seen["dockerfile"] = (context / "Dockerfile").read_text()
        seen["gold_queries"] = (context / "gold_queries.jsonl").read_text()
        seen["dump_dirs"] = sorted(p.name for p in (context / "dumps").iterdir())
        seen["paths"] = {p.relative_to(context).as_posix() for p in context.rglob("*")}

    monkeypatch.setattr(build_sandbox_image.subprocess, "run", fake_run)
    assert main(["--image", "registry/bird-sql-verifier:v1", "--databases-dir", str(source)]) == 0
    assert seen["files"] == [
        "Dockerfile",
        "build/load_database_copies.py",
        "build/load_database_dumps.py",
        "build/precompute_gold_results.py",
        "build/resources_servers/bird_sql/eval_utils.py",
        "build/resources_servers/bird_sql/gold_results.py",
        "build/resources_servers/bird_sql/setup_bird_mysql.py",
        "build/resources_servers/bird_sql/setup_bird_postgres.py",
        "build/resources_servers/bird_sql/setup_bird_spark.py",
        f"databases/{MANIFEST_NAME}",
        "databases/movies/movies.sqlite",
        "gold_queries.jsonl",
        "mysql.asc",
        "requirements.txt",
    ]
    # No dumps were given: the folders are there, empty, so the Dockerfile's COPY and load steps still work.
    assert seen["dump_dirs"] == ["mysql", "postgres"]
    assert seen["gold_queries"] == ""  # no --gold-queries: an empty file, so the Dockerfile's COPY still works
    # Every path the Dockerfile copies from the context is in it, and nothing needs a BuildKit-only named context.
    for line in seen["dockerfile"].splitlines():
        if line.startswith("COPY ") and "--from=" not in line:
            assert line.split()[1].rstrip("/") in seen["paths"], line
    assert "--from=databases" not in seen["dockerfile"]


def test_requirements_pin_the_servers_locked_versions(tmp_path) -> None:
    lines = locked_requirements().splitlines()
    assert [line.split("==")[0] for line in lines] == [
        "pyspark",
        "sqlglot",
        "psycopg",
        "psycopg-binary",
        "psycopg-pool",
        "pymysql",
        "pandas",
        "pyarrow",
    ]
    assert all(line.split("==")[1][0].isdigit() for line in lines)

    lock = tmp_path / "uv.lock"
    lock.write_text('[[package]]\nname = "pandas"\nversion = "3.0.0"\n')
    with pytest.raises(ValueError, match="does not lock: psycopg"):
        locked_requirements(lock)


def test_sqlite_only_skips_the_other_copies(tmp_path) -> None:
    (build,) = docker_commands("img:v1", tmp_path, platform="linux/amd64", push=False, sqlite_only=True)
    assert build == [
        "docker",
        "build",
        "--platform",
        "linux/amd64",
        "--build-arg",
        "LOAD_COPIES=0",
        "-t",
        "img:v1",
        str(tmp_path),
    ]


def test_dry_run_prints_the_commands_runs_nothing_and_leaves_no_staging_folder(tmp_path, monkeypatch, capsys) -> None:
    source = _databases(tmp_path / "databases", movies=b"movies-db")

    def no_docker(*args, **kwargs):
        raise AssertionError("a dry run must not run docker")

    monkeypatch.setattr(build_sandbox_image.subprocess, "run", no_docker)
    assert (
        main(["--image", "registry/bird-sql-verifier:v1", "--databases-dir", str(source), "--push", "--dry-run"]) == 0
    )

    out = capsys.readouterr().out
    assert "Staged 1 databases" in out
    assert "+ docker build --platform linux/amd64 -t registry/bird-sql-verifier:v1 " in out
    assert "+ docker push registry/bird-sql-verifier:v1" in out
    assert [p.name for p in tmp_path.iterdir()] == ["databases"]
    assert (source / "movies" / "movies.sqlite").read_bytes() == b"movies-db"


def test_a_source_is_required(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["--image", "registry/bird-sql-verifier:v1"])
    assert "give at least one --split, --databases-dir" in capsys.readouterr().err


def test_gold_queries_keep_only_the_database_and_the_query(tmp_path, monkeypatch) -> None:
    source = _databases(tmp_path / "databases", movies=b"movies-db")
    tasks = tmp_path / "tasks.jsonl"
    rows = [
        {"db_id": "movies", "gt_sql": "SELECT 2", "question": "private prompt text", "id": 1},
        {"db_id": "movies", "gt_sql": "SELECT 1", "question": "another prompt", "id": 2},
        {"db_id": "movies", "gt_sql": "SELECT 2", "question": "a repeat of the first query", "id": 3},
    ]
    tasks.write_text("".join(json.dumps(row) + "\n" for row in rows))
    seen = {}
    monkeypatch.setattr(
        build_sandbox_image.subprocess,
        "run",
        lambda command, check: seen.update(text=(Path(command[-1]) / "gold_queries.jsonl").read_text()),
    )
    assert main(["--image", "img:v1", "--databases-dir", str(source), "--gold-queries", str(tasks)]) == 0
    assert [json.loads(line) for line in seen["text"].splitlines()] == [
        {"db_id": "movies", "gt_sql": "SELECT 1"},
        {"db_id": "movies", "gt_sql": "SELECT 2"},
    ]
    assert "prompt" not in seen["text"]


def test_extra_docker_build_options_are_passed_through(tmp_path) -> None:
    (build,) = docker_commands("img:v1", tmp_path, platform="linux/amd64", push=False, build_options=("--memory=48g",))
    assert build == ["docker", "build", "--platform", "linux/amd64", "--memory=48g", "-t", "img:v1", str(tmp_path)]


def test_a_dataset_with_its_own_dumps_sits_next_to_converted_databases(tmp_path, monkeypatch) -> None:
    converted = _databases(tmp_path / "bird", movies=b"movies-db")
    own = _databases(tmp_path / "own", orders=b"orders-db")
    pg = tmp_path / "pg_dumps"
    pg.mkdir()
    (pg / "orders.sql").write_text("CREATE TABLE item (x int);")
    (pg / "notes.txt").write_text("not a dump")
    my = tmp_path / "mysql_dumps"
    my.mkdir()
    (my / "orders.sql").write_text("CREATE TABLE item (x int);")
    seen = {}

    def fake_run(command, check):
        context = Path(command[-1])
        seen["command"] = command
        seen["dumps"] = sorted(p.relative_to(context / "dumps").as_posix() for p in (context / "dumps").rglob("*.sql"))
        seen["manifest"] = json.loads((context / "databases" / MANIFEST_NAME).read_text())["databases"]

    monkeypatch.setattr(build_sandbox_image.subprocess, "run", fake_run)
    dumps = ["--postgres-dumps-dir", str(pg), "--mysql-dumps-dir", str(my)]
    assert (
        main(["--image", "img:v1", "--databases-dir", str(converted), "--sqlite-databases-dir", str(own), *dumps]) == 0
    )
    assert seen["dumps"] == ["mysql/orders.sql", "postgres/orders.sql"]
    # One db_id cannot be both a converted copy and a dump in one server: the manifest tells the build which
    # databases to convert, and the dataset with its own dumps is not among them.
    assert {db_id: entry["copies"] for db_id, entry in seen["manifest"].items()} == {"movies": True, "orders": False}
    assert "LOAD_COPIES=0" not in seen["command"]

    # Without any database to convert, the conversion steps are skipped altogether.
    assert main(["--image", "img:v1", "--sqlite-databases-dir", str(own), *dumps]) == 0
    assert "LOAD_COPIES=0" in seen["command"]
    # Dumps alone are enough: an image for PostgreSQL and MySQL needs no SQLite files.
    assert main(["--image", "img:v1", "--mysql-dumps-dir", str(my)]) == 0
    assert seen["dumps"] == ["mysql/orders.sql"] and seen["manifest"] == {}


def test_an_empty_dumps_folder_is_an_error(tmp_path) -> None:
    empty = tmp_path / "dumps"
    empty.mkdir()
    with pytest.raises(ValueError, match="No <db_id>.sql dump"):
        main(["--image", "img:v1", "--postgres-dumps-dir", str(empty), "--dry-run"])
