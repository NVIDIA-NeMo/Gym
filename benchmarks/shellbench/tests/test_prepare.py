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
"""benchmarks.shellbench.prepare: the release is verified before use, the Compose patches are applied, and only task
folders that differ from the release are replaced."""

import hashlib
import json
import stat
from pathlib import Path

import pytest

from benchmarks.shellbench import prepare


COMPOSE = "services:\n  main:\n    networks:\n    - inner\n    ports:\n    - target: 80\n      host_ip: 127.0.0.1\n"
COMPOSE += "networks:\n  inner:\n    internal: true\n"
PATCHES = {"task-b/environment/docker-compose.yaml": (("    internal: true\n", 1), ("      host_ip: 127.0.0.1\n", 1))}


def _write_tasks(root: Path) -> Path:
    for name in ("task-a", "task-b"):
        (root / name / "tests").mkdir(parents=True)
        (root / name / "task.toml").write_text(f'title = "{name}"\n')
        (root / name / "tests" / "test.sh").write_text("#!/bin/bash\necho ok\n")
        (root / name / "tests" / "test.sh").chmod(0o755)
    (root / "task-b" / "environment").mkdir()
    (root / "task-b" / "environment" / "docker-compose.yaml").write_text(COMPOSE)
    return root


@pytest.fixture
def entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A dataset entry with its committed files, fed from a local tasks folder holding two tasks."""
    entry = tmp_path / "entry"
    entry.mkdir()
    (entry / "README.md").write_text("readme\n")
    (entry / "dataset.toml").write_text("[gym]\n")
    monkeypatch.setattr(prepare, "HARBOR_ENTRY", entry)
    monkeypatch.setattr(prepare, "GYM_ROOT", tmp_path)
    monkeypatch.setattr(prepare, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(prepare, "NUM_TASKS", 2)
    monkeypatch.setattr(prepare, "COMPOSE_PATCHES", PATCHES)
    monkeypatch.setenv("SHELLBENCH_TASKS_DIR", str(_write_tasks(tmp_path / "tasks")))
    return entry


def test_prepare_applies_compose_patches(entry: Path) -> None:
    prepare.prepare()

    compose = (entry / "task-b" / "environment" / "docker-compose.yaml").read_text()
    assert "internal: true" not in compose
    assert "host_ip" not in compose
    assert "- target: 80\n" in compose
    assert (entry / "task-a" / "tests" / "test.sh").stat().st_mode & stat.S_IXUSR


def test_prepare_keeps_unchanged_folders_and_other_entry_files(entry: Path, tmp_path: Path) -> None:
    prepare.prepare()
    records = {"manifest.toml": "# record\n", "built-images.json": "{}\n", "notes.txt": "keep\n"}
    for name, text in records.items():
        (entry / name).write_text(text)
    (entry / "local-task").mkdir()
    (entry / "local-task" / "task.toml").write_text('title = "local"\n')
    inode_a = (entry / "task-a").stat().st_ino
    inode_b = (entry / "task-b").stat().st_ino
    (tmp_path / "tasks" / "task-a" / "task.toml").write_text('title = "task-a v2"\n')

    prepare.prepare()

    assert (entry / "task-a").stat().st_ino != inode_a
    assert (entry / "task-a" / "task.toml").read_text() == 'title = "task-a v2"\n'
    # task-b differs from its release copy only by the patch, so it is already up to date.
    assert (entry / "task-b").stat().st_ino == inode_b
    assert all((entry / name).read_text() == text for name, text in records.items())
    assert (entry / "README.md").read_text() == "readme\n"
    assert (entry / "local-task" / "task.toml").is_file()


def test_prepare_restores_a_lost_executable_bit(entry: Path) -> None:
    prepare.prepare()
    (entry / "task-a" / "tests" / "test.sh").chmod(0o644)

    prepare.prepare()

    assert (entry / "task-a" / "tests" / "test.sh").stat().st_mode & stat.S_IXUSR


def test_prepare_refuses_a_release_the_patch_does_not_match(entry: Path, tmp_path: Path) -> None:
    compose = tmp_path / "tasks" / "task-b" / "environment" / "docker-compose.yaml"
    compose.write_text(COMPOSE.replace("    internal: true\n", ""))

    with pytest.raises(ValueError, match="review COMPOSE_PATCHES"):
        prepare.prepare()
    assert not (entry / "task-b").exists()


def test_compose_patches_match_the_release_file() -> None:
    """Every patched line occurs in the pinned release as often as COMPOSE_PATCHES says, once prepare has run."""
    for key, removals in prepare.COMPOSE_PATCHES.items():
        source = prepare.SOURCE_DIR / "tasks" / key
        if not source.is_file():
            pytest.skip("the release is not downloaded; run python -m benchmarks.shellbench.prepare")
        text = source.read_text()
        assert [text.count(line) for line, _ in removals] == [count for _, count in removals]


def _fake_release(root: Path, *, executable: bool) -> str:
    """Write a release snapshot with one task under ``root``; returns its manifest's SHA-256."""
    files = {"tasks/task-a/task.toml": b'title = "a"\n', "tasks/task-a/tests/test.sh": b"#!/bin/bash\n"}
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    modes = json.dumps({"task-a/tests/test.sh": executable}).encode()
    (root / "task-modes.json").write_bytes(modes)
    listed = {**files, "task-modes.json": modes}
    manifest = json.dumps({"files": {n: {"sha256": hashlib.sha256(d).hexdigest()} for n, d in listed.items()}})
    (root / "release.json").write_text(manifest)
    return hashlib.sha256(manifest.encode()).hexdigest()


def test_fetch_release_restores_modes_and_refuses_tampered_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    digest = _fake_release(source, executable=True)
    monkeypatch.setattr(prepare, "SOURCE_DIR", source)
    monkeypatch.setattr(prepare, "RELEASE_MANIFEST_SHA256", digest)
    monkeypatch.setattr(prepare, "snapshot_download", lambda **kwargs: None)

    tasks = prepare.fetch_release()
    assert (tasks / "task-a" / "tests" / "test.sh").stat().st_mode & stat.S_IXUSR

    (tasks / "task-a" / "task.toml").write_text('title = "edited"\n')
    with pytest.raises(ValueError, match="does not match its SHA-256"):
        prepare.fetch_release()

    monkeypatch.setattr(prepare, "RELEASE_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="approved ShellBench release manifest"):
        prepare.fetch_release()
