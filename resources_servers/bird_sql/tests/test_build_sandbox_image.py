# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for build_sandbox_image: staging the databases and the docker commands. Docker itself is never run."""

import hashlib
import json
from pathlib import Path

import pytest

from resources_servers.bird_sql import build_sandbox_image
from resources_servers.bird_sql.build_sandbox_image import MANIFEST_NAME, docker_commands, main, stage_databases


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
        "movies": {"bytes": 9, "sha256": hashlib.sha256(b"movies-db").hexdigest()},
        "shops": {"bytes": 14, "sha256": hashlib.sha256(b"shops-database").hexdigest()},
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
    assert build[:4] == ["docker", "build", "--platform", "linux/amd64"]
    assert f"databases={tmp_path}" in build and build[-1].endswith("resources_servers/bird_sql/sandbox")
    assert push == ["docker", "push", "registry/bird-sql-verifier:v1"]
    assert digest[:2] == ["docker", "inspect"]
    assert len(docker_commands("registry/bird-sql-verifier:v1", tmp_path, platform="linux/amd64", push=False)) == 1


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
    assert "+ docker build --platform linux/amd64 --build-context databases=" in out
    assert "+ docker push registry/bird-sql-verifier:v1" in out
    assert [p.name for p in tmp_path.iterdir()] == ["databases"]
    assert (source / "movies" / "movies.sqlite").read_bytes() == b"movies-db"


def test_a_source_is_required(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["--image", "registry/bird-sql-verifier:v1"])
    assert "give at least one --split or --databases-dir" in capsys.readouterr().err
