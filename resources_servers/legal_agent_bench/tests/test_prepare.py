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

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from resources_servers.legal_agent_bench import prepare


TASK_IDS = ("area/task-one", "area/task-group/scenario-01")


def test_prepared_verifier_imports_identity_correction_without_repository(monkeypatch, tmp_path: Path) -> None:
    _, tasks, _ = _build_caches(monkeypatch, tmp_path)
    task = tasks / prepare.flatten_task_id(TASK_IDS[0])
    module = task / "tests" / "lab_harbor" / "document_ids.py"
    assert module.read_bytes() == (prepare.LAB_HARBOR_SOURCE_DIR / "document_ids.py").read_bytes()
    assert not list((task / "environment").rglob("document_ids.py"))
    result = subprocess.run(
        [sys.executable, str(task / "tests" / "legal_agent_bench_verify.py"), "--help"],
        cwd=tmp_path,
        env={"PATH": str(Path(sys.executable).parent), "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--task-json" in result.stdout


def _configure_small_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(prepare, "EXPECTED_TASK_COUNT", len(TASK_IDS))
    monkeypatch.setattr(prepare, "SMOKE_TASK_IDS", TASK_IDS)
    monkeypatch.setattr(prepare, "DEFAULT_INDEX_FPATH", tmp_path / "all.jsonl")


def _write_source(root: Path, task_ids: tuple[str, ...] = TASK_IDS, *, missing_skill: str | None = None) -> Path:
    source = root / prepare.LAB_SOURCE_ARCHIVE_ROOT
    for task_id in task_ids:
        task_dir = source / "tasks" / task_id
        (task_dir / "documents").mkdir(parents=True)
        (task_dir / "documents" / "input.txt").write_text(f"document for {task_id}\n", encoding="utf-8")
        task = {
            "title": f"Task {task_id}",
            "work_type": "review",
            "instructions": "Review the provided document and write response.docx.",
            "criteria": [
                {
                    "id": "C-001",
                    "title": "Response exists",
                    "match_criteria": "PASS if response.docx exists.",
                    "deliverables": ["response.docx"],
                }
            ],
        }
        (task_dir / "task.json").write_text(json.dumps(task), encoding="utf-8")
    for skill in prepare.REQUIRED_SKILLS:
        if skill == missing_skill:
            continue
        skill_dir = source / prepare.SOURCE_SKILLS_PATH / skill
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(f"# {skill}\n", encoding="utf-8")
        (skill_dir / "helper.py").write_text("print('ok')\n", encoding="utf-8")
    return source


def _archive_source(source: Path, archive_path: Path) -> None:
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(source, arcname=source.name)


def _build_caches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path, Path]:
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "source")
    prepare._validate_source_tree(source)
    tasks = tmp_path / "tasks"
    skills = tmp_path / "skills"
    prepare._build_task_cache(source, tasks)
    prepare._build_skills_cache(source, skills)
    return source, tasks, skills


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_generated_task_cache_is_deterministic_and_credential_free(monkeypatch, tmp_path) -> None:
    source, first, _skills = _build_caches(monkeypatch, tmp_path)
    second = tmp_path / "tasks-second"

    prepare._build_task_cache(source, second)

    assert _tree_hashes(first) == _tree_hashes(second)
    prepare.validate_harbor_tasks(first)
    rows = [json.loads(line) for line in (first / prepare.INDEX_FILENAME).read_text().splitlines()]
    assert [row["instance_id"] for row in rows] == [
        "legal_agent_bench::area__task-group__scenario-01",
        "legal_agent_bench::area__task-one",
    ]
    assert all("agent_ref" not in row for row in rows)
    dockerfile = (first / "area__task-one" / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "iproute2" in dockerfile
    assert "groupadd --gid 1000660000 sandbox" in dockerfile
    assert "useradd -K UID_MAX=1000660000" in dockerfile
    assert "install -d -o sandbox -g sandbox /workspace /workspace/output /workspace/workspace" in dockerfile
    assert "install -d -o sandbox -g sandbox /tests /logs /logs/agent /logs/verifier" in dockerfile
    assert "COPY requirements.txt /opt/legal-agent-bench/requirements.txt" in dockerfile
    assert "python -m pip install -r /opt/legal-agent-bench/requirements.txt" in dockerfile
    for requirements in first.glob("*/environment/requirements.txt"):
        assert requirements.read_bytes() == prepare.BUILD_CONTEXT_FILES["requirements.txt"].read_bytes()
    for toml in first.glob("*/task.toml"):
        text = toml.read_text(encoding="utf-8")
        assert "[verifier.env]" not in text
        assert "API_KEY" not in text
        assert "docker_image" not in text


def test_changed_image_requirements_invalidate_cached_tasks(monkeypatch, tmp_path) -> None:
    source, tasks, _skills = _build_caches(monkeypatch, tmp_path)
    requirements = tmp_path / "requirements.txt"
    requirements.write_bytes(prepare.BUILD_CONTEXT_FILES["requirements.txt"].read_bytes() + b"packaging==25.0\n")
    monkeypatch.setitem(prepare.BUILD_CONTEXT_FILES, "requirements.txt", requirements)
    with pytest.raises(ValueError, match="cache marker is stale"):
        prepare.validate_harbor_tasks(tasks)
    rebuilt = tmp_path / "rebuilt"
    prepare._build_task_cache(source, rebuilt)
    prepare.validate_harbor_tasks(rebuilt)
    for task in ("area__task-one", "area__task-group__scenario-01"):
        assert (rebuilt / task / "environment/requirements.txt").read_bytes() == requirements.read_bytes()


def test_existing_valid_caches_skip_network(monkeypatch, tmp_path) -> None:
    _source, tasks, skills = _build_caches(monkeypatch, tmp_path)
    monkeypatch.setattr(
        prepare,
        "_download_source_archive",
        lambda _path: pytest.fail("valid caches must not access the network"),
    )

    result = prepare.prepare_assets("all", tasks_dir=tasks, skills_dir=skills)

    assert result == {"tasks": tasks, "skills": skills}
    assert (tmp_path / "all.jsonl").read_bytes() == (tasks / prepare.INDEX_FILENAME).read_bytes()


def test_subset_selection_reuses_full_cache_without_download_or_replacement(monkeypatch, tmp_path) -> None:
    _source, tasks, skills = _build_caches(monkeypatch, tmp_path)
    before = _tree_hashes(tasks)
    inode = (tasks / "area__task-one" / "task.json").stat().st_ino
    monkeypatch.setattr(prepare, "_download_source_archive", lambda *a, **kw: pytest.fail("cache already complete"))
    monkeypatch.setattr(prepare, "_download_selected_source", lambda *a, **kw: pytest.fail("tasks already cached"))
    monkeypatch.setattr(prepare, "_replace_directory", lambda *a, **kw: pytest.fail("must preserve existing cache"))
    for source_id in TASK_IDS:
        prepare.prepare_assets(tasks_dir=tasks, skills_dir=skills, task_ids=(prepare.flatten_task_id(source_id),))
    # Switching back to the full set also reuses that same cache.
    prepare.prepare_assets(tasks_dir=tasks, skills_dir=skills)
    assert _tree_hashes(tasks) == before
    assert (tasks / "area__task-one" / "task.json").stat().st_ino == inode


@pytest.mark.parametrize("expand_to_full", [False, True])
def test_changed_selection_downloads_only_missing_tasks_and_retains_cache(
    monkeypatch, tmp_path, local_git_source, expand_to_full
) -> None:
    downloads = []
    original_download = prepare._download_selected_source

    def download_selected(*args, **kwargs):
        downloaded = original_download(*args, **kwargs)
        downloads.append(downloaded)
        assert (
            tuple(sorted(prepare.flatten_task_id(name) for name, _ in prepare._source_task_entries(args[0])))
            == downloaded
        )
        return downloaded

    monkeypatch.setattr(prepare, "_download_selected_source", download_selected)
    monkeypatch.setattr(
        prepare, "_download_source_archive", lambda *a, **kw: pytest.fail("must fetch only missing tasks")
    )
    tasks, skills = tmp_path / "tasks", tmp_path / "skills"
    first, second = map(prepare.flatten_task_id, TASK_IDS)
    prepare.prepare_assets(tasks_dir=tasks, skills_dir=skills, task_ids=(first,))
    before = _tree_hashes(tasks / first)
    inode = (tasks / first / "task.json").stat().st_ino
    prepare.prepare_assets(tasks_dir=tasks, skills_dir=skills, task_ids=None if expand_to_full else (second,))
    assert _tree_hashes(tasks / first) == before
    assert (tasks / first / "task.json").stat().st_ino == inode
    # Once both tasks are cached, selecting either a subset or all tasks is offline.
    prepare.prepare_assets(tasks_dir=tasks, skills_dir=skills, task_ids=(second,))
    prepare.prepare_assets(tasks_dir=tasks, skills_dir=skills)
    prepare.ensure_assets(tasks_dir=tasks, skills_dir=skills, allow_download=False)
    assert downloads == [(first,), (second,)]
    assert sorted(p.name for p in tasks.iterdir() if p.is_dir()) == sorted([first, second])


@pytest.mark.parametrize("subset", [False, True])
@pytest.mark.parametrize("bad_marker", ["{broken", "[]", '{"selected_task_ids": ["../invalid"]}'])
def test_startup_repairs_invalid_marker_and_preserves_cached_selection(
    monkeypatch, tmp_path, subset, bad_marker
) -> None:
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "source", task_ids=TASK_IDS[:1] if subset else TASK_IDS)
    task_ids = (prepare.flatten_task_id(TASK_IDS[0]),) if subset else None
    tasks, skills = tmp_path / "tasks", tmp_path / "skills"
    prepare._build_task_cache(source, tasks, task_ids=task_ids)
    prepare._build_skills_cache(source, skills)
    (tasks / prepare.CACHE_MARKER).write_text(bad_marker)
    before = _tree_hashes(tasks)
    downloads = []

    def download_selected(output, selected, *, include_skills, cached_task_ids):
        assert selected == task_ids
        assert not include_skills
        assert not cached_task_ids
        downloads.append("subset")
        shutil.copytree(source, output)
        return selected

    archive = tmp_path / "source.tar.gz"
    _archive_source(source, archive)

    def download_full(output):
        assert not subset, "repair must not expand a subset to the full benchmark"
        downloads.append("full")
        output.write_bytes(archive.read_bytes())

    monkeypatch.setattr(prepare, "_download_selected_source", download_selected)
    monkeypatch.setattr(prepare, "_download_source_archive", download_full)
    with pytest.raises(ValueError):
        prepare.ensure_assets(tasks_dir=tasks, skills_dir=skills, allow_download=False)
    assert not downloads
    assert _tree_hashes(tasks) == before
    prepare.ensure_assets(tasks_dir=tasks, skills_dir=skills)
    prepare.validate_harbor_tasks(tasks)
    assert prepare._cached_task_ids(tasks) == task_ids
    assert downloads == ["subset" if subset else "full"]


def test_selection_reads_only_unique_instance_ids_without_modifying_input(tmp_path) -> None:
    source = tmp_path / "selection.jsonl"
    rows = [
        {"instance_id": "legal_agent_bench::area__task-one", "responses_create_params": {"top_p": None}},
        {"instance_id": "legal_agent_bench::area__task-group__scenario-01"},
        {"instance_id": "legal_agent_bench::area__task-one"},
    ]
    original = "\n" + "\n".join(json.dumps(row) for row in rows) + "\n"
    source.write_text(original)

    assert prepare.read_task_selection(source) == ("area__task-group__scenario-01", "area__task-one")
    assert source.read_text() == original


@pytest.mark.parametrize(
    "content",
    [
        "",
        "\n",
        "not json",
        "[]",
        "{}",
        '{"instance_id": 123}',
        '{"instance_id": "other::area__task"}',
        '{"instance_id": "legal_agent_bench::../../escape"}',
    ],
)
def test_invalid_selection_is_rejected(tmp_path, content) -> None:
    source = tmp_path / "selection.jsonl"
    source.write_text(content)
    with pytest.raises(ValueError, match="LAB"):
        prepare.read_task_selection(source)


def test_subset_preparation_and_cache_validation_preserve_selection(monkeypatch, tmp_path) -> None:
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "source", task_ids=(TASK_IDS[0],))
    selected = (prepare.flatten_task_id(TASK_IDS[0]),)
    calls = []

    def download_subset(output, task_ids, *, include_skills, cached_task_ids):
        assert not cached_task_ids
        calls.append((task_ids, include_skills))
        shutil.copytree(source, output)
        return task_ids

    monkeypatch.setattr(prepare, "_download_selected_source", download_subset)
    monkeypatch.setattr(prepare, "_download_source_archive", lambda _: pytest.fail("must not fetch full archive"))
    tasks, skills = (tmp_path / name for name in ("tasks", "skills"))
    published = tmp_path / "all.jsonl"
    published.write_text("existing full dataset\n")

    prepare.prepare_assets(tasks_dir=tasks, skills_dir=skills, task_ids=selected)
    prepare.ensure_assets(tasks_dir=tasks, skills_dir=skills, allow_download=False)

    assert calls == [(selected, True)]
    assert published.read_text() == "existing full dataset\n"
    assert [p.name for p in tasks.iterdir() if p.is_dir()] == list(selected)
    prepare.validate_harbor_tasks(tasks)
    assert "EXAMPLE" not in (tasks / selected[0] / "task.toml").read_text()

    # A full prepare must never mistake a valid subset cache for a full cache.
    with pytest.raises(ValueError, match="selection differs"):
        prepare.prepare_assets(tasks_dir=tasks, skills_dir=skills, allow_download=False)
    # Nor may a same-sized, different selection reuse the wrong tasks.
    with pytest.raises(ValueError, match="selection differs"):
        prepare.prepare_assets(
            tasks_dir=tasks, skills_dir=skills, task_ids=(prepare.flatten_task_id(TASK_IDS[1]),), allow_download=False
        )
    (tasks / selected[0]).rename(tasks / "area__wrong-task")
    with pytest.raises(ValueError, match="contents differ"):
        prepare.validate_harbor_tasks(tasks)


@pytest.fixture
def local_git_source(monkeypatch, tmp_path):
    if shutil.which("git") is None:
        pytest.skip("selective download test requires git")
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "upstream")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True, errors="replace").strip()

    git("init", "--quiet")
    git("config", "uploadpack.allowFilter", "true")
    git("add", ".")
    git(
        "-c",
        "user.name=LAB test",
        "-c",
        "user.email=lab@example.test",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "fixture",
    )
    monkeypatch.setattr(prepare, "LAB_SOURCE_REPOSITORY", source.as_uri())
    monkeypatch.setattr(prepare, "LAB_SOURCE_REVISION", git("rev-parse", "HEAD"))
    return source


@pytest.mark.parametrize("include_skills", [True, False])
def test_selective_git_download_does_not_fetch_unselected_task_blobs(
    tmp_path, local_git_source, include_skills
) -> None:
    destination = tmp_path / "download" / prepare.LAB_SOURCE_ARCHIVE_ROOT
    selected = (prepare.flatten_task_id(TASK_IDS[0]),)
    prepare._download_selected_source(destination, selected, include_skills=include_skills)

    prepare._validate_source_tree(destination, task_ids=selected, require_skills=include_skills)
    assert not (destination / "tasks" / TASK_IDS[1]).exists()
    assert (destination / prepare.SOURCE_SKILLS_PATH / "docx" / "SKILL.md").exists() == include_skills
    assert (destination / "tasks" / TASK_IDS[0] / "documents" / "input.txt").read_bytes() == (
        local_git_source / "tasks" / TASK_IDS[0] / "documents" / "input.txt"
    ).read_bytes()
    unselected_sha = subprocess.check_output(
        ["git", "hash-object", str(local_git_source / "tasks" / TASK_IDS[1] / "documents" / "input.txt")], text=True
    ).strip()
    packed_objects = "".join(
        subprocess.check_output(["git", "verify-pack", "-v", str(index)], text=True)
        for index in (destination / ".git" / "objects" / "pack").glob("*.idx")
    )
    assert unselected_sha not in packed_objects


def test_unknown_task_fails_before_checkout(tmp_path, local_git_source) -> None:
    destination = tmp_path / "download"
    with pytest.raises(ValueError, match="Unknown LAB task IDs"):
        prepare._download_selected_source(destination, ("area__unknown",), include_skills=False)
    assert not (destination / "tasks").exists()


def test_missing_skills_do_not_redownload_cached_tasks(monkeypatch, tmp_path, local_git_source) -> None:
    tasks, skills = tmp_path / "tasks", tmp_path / "skills"
    selected = (prepare.flatten_task_id(TASK_IDS[0]),)
    prepare.prepare_assets(tasks_dir=tasks, skills_dir=skills, task_ids=selected)
    before = _tree_hashes(tasks)
    shutil.rmtree(skills)
    original_download = prepare._download_selected_source
    downloads = []

    def download_selected(*args, **kwargs):
        downloaded = original_download(*args, **kwargs)
        downloads.append(downloaded)
        assert not (args[0] / "tasks").exists()
        return downloaded

    monkeypatch.setattr(prepare, "_download_selected_source", download_selected)
    prepare.ensure_assets(tasks_dir=tasks, skills_dir=skills)
    assert downloads == [()]
    assert _tree_hashes(tasks) == before
    prepare.validate_harness_skills(skills)


def test_changed_completion_params_preserve_evaluation_rows_and_reuse_assets(
    monkeypatch, tmp_path, local_git_source
) -> None:
    from benchmarks.legal_agent_bench import prepare as benchmark_prepare

    tasks, skills = tmp_path / "tasks", tmp_path / "skills"
    monkeypatch.setenv("LEGAL_AGENT_BENCH_TASK_CACHE_DIR", str(tasks))
    monkeypatch.setenv("LEGAL_AGENT_BENCH_SKILLS_DIR", str(skills))
    full_index = tmp_path / "full.jsonl"
    full_index.write_text("existing full benchmark\n")
    monkeypatch.setattr(benchmark_prepare, "OUTPUT_FPATH", full_index)
    selection = tmp_path / "selection.jsonl"
    row = {
        "instance_id": f"legal_agent_bench::{prepare.flatten_task_id(TASK_IDS[0])}",
        "responses_create_params": {"input": [], "temperature": 1.0, "top_p": 0.95, "max_output_tokens": 32768},
        "verifier_metadata": {"example": "original"},
    }
    selection.write_text(json.dumps(row) + "\n")
    from resources_servers.legal_agent_bench import environment_prepare

    monkeypatch.setattr(environment_prepare, "LAB_SOURCE_REVISION", prepare.LAB_SOURCE_REVISION)
    monkeypatch.setattr(benchmark_prepare, "get_global_config_dict", lambda: {})
    materialized = tmp_path / "canonical.jsonl"
    assert benchmark_prepare.prepare(input=selection, output=materialized, image="prepared:image") == materialized
    before = _tree_hashes(tasks)
    monkeypatch.setattr(prepare, "_download_source_archive", lambda *a, **kw: pytest.fail("only parameters changed"))
    monkeypatch.setattr(prepare, "_download_selected_source", lambda *a, **kw: pytest.fail("only parameters changed"))
    monkeypatch.setattr(prepare, "_replace_directory", lambda *a, **kw: pytest.fail("task assets must be reused"))

    row["responses_create_params"].update(temperature=0.2, top_p=None, max_output_tokens=4096)
    row["verifier_metadata"] = {"example": "updated"}
    updated_rows = json.dumps(row) + "\n"
    selection.write_text(updated_rows)
    output = benchmark_prepare.prepare(input=selection, output=materialized, image="prepared:image")

    assert selection.read_text() == updated_rows
    params = json.loads(output.read_text())["task_input"]["responses_create_params"]
    for key in ("temperature", "top_p", "max_output_tokens"):
        assert params[key] == row["responses_create_params"][key]
    assert _tree_hashes(tasks) == before
    assert full_index.read_text() == "existing full benchmark\n"


def test_legacy_harbor_index_migrates_without_network(monkeypatch, tmp_path) -> None:
    _source, tasks, _skills = _build_caches(monkeypatch, tmp_path)
    index_path = tasks / prepare.INDEX_FILENAME
    legacy_rows = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row["agent_ref"] = {
            "name": "legal_agent_bench_harbor_agent",
            "type": "responses_api_agents",
        }
        legacy_rows.append(json.dumps(row, sort_keys=True) + "\n")
    index_path.write_text("".join(legacy_rows), encoding="utf-8")
    monkeypatch.setattr(
        prepare,
        "_download_source_archive",
        lambda _path: pytest.fail("the exact legacy index must migrate without a source download"),
    )

    result = prepare.prepare_assets("tasks", tasks_dir=tasks)

    assert result == {"tasks": tasks}
    assert all("agent_ref" not in json.loads(line) for line in index_path.read_text().splitlines())
    prepare.validate_harbor_tasks(tasks)


def test_missing_assets_download_extract_and_install(monkeypatch, tmp_path) -> None:
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "source")
    archive = tmp_path / "source.tar.gz"
    _archive_source(source, archive)
    monkeypatch.setattr(prepare, "_download_source_archive", lambda output: output.write_bytes(archive.read_bytes()))

    tasks = tmp_path / "cache" / "tasks"
    skills = tmp_path / "cache" / "skills"
    result = prepare.prepare_assets("all", tasks_dir=tasks, skills_dir=skills)

    assert result == {"tasks": tasks, "skills": skills}
    assert (tmp_path / "all.jsonl").read_bytes() == (tasks / prepare.INDEX_FILENAME).read_bytes()
    assert (tasks / prepare.INDEX_FILENAME).is_file()
    assert (tasks / "area__task-one" / "documents" / "input.txt").is_file()
    assert (tasks / "area__task-group__scenario-01" / "task.toml").is_file()
    for relpath in prepare.VERIFIER_TEMPLATE_SOURCES:
        assert (tasks / "area__task-one" / relpath).is_file()
    assert sorted(path.name for path in skills.iterdir() if path.is_dir()) == list(prepare.REQUIRED_SKILLS)


def test_failed_force_refresh_does_not_replace_valid_cache(monkeypatch, tmp_path) -> None:
    _source, tasks, skills = _build_caches(monkeypatch, tmp_path)
    prepare.prepare_assets("all", tasks_dir=tasks, skills_dir=skills)
    before = _tree_hashes(tasks)
    published_before = (tmp_path / "all.jsonl").read_bytes()
    bad_source = _write_source(tmp_path / "bad-source", task_ids=(TASK_IDS[0],))
    archive = tmp_path / "bad-source.tar.gz"
    _archive_source(bad_source, archive)
    monkeypatch.setattr(prepare, "_download_source_archive", lambda output: output.write_bytes(archive.read_bytes()))

    with pytest.raises(ValueError, match="must contain 2 tasks"):
        prepare.prepare_assets("all", tasks_dir=tasks, skills_dir=skills, force=True)

    assert _tree_hashes(tasks) == before
    assert (tmp_path / "all.jsonl").read_bytes() == published_before
    prepare.validate_harbor_tasks(tasks)


def test_missing_or_modified_generated_index_invalidates_cache(monkeypatch, tmp_path) -> None:
    _source, tasks, _skills = _build_caches(monkeypatch, tmp_path)
    index_path = tasks / prepare.INDEX_FILENAME

    index_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale or non-deterministic"):
        prepare.validate_harbor_tasks(tasks)

    index_path.unlink()
    with pytest.raises(FileNotFoundError, match="task index is missing"):
        prepare.validate_harbor_tasks(tasks)


@pytest.mark.parametrize("kind", ["traversal", "link", "corrupt"])
def test_unsafe_or_corrupt_archive_is_rejected(kind, tmp_path) -> None:
    archive = tmp_path / "bad.tar.gz"
    if kind == "corrupt":
        archive.write_bytes(b"not a tar archive")
    else:
        with tarfile.open(archive, "w:gz") as tar:
            info = tarfile.TarInfo(
                f"{prepare.LAB_SOURCE_ARCHIVE_ROOT}/../../escape.txt"
                if kind == "traversal"
                else f"{prepare.LAB_SOURCE_ARCHIVE_ROOT}/link"
            )
            if kind == "link":
                info.type = tarfile.SYMTYPE
                info.linkname = "/tmp/target"
                tar.addfile(info)
            else:
                payload = b"bad"
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))

    with pytest.raises(ValueError):
        prepare._safe_extract_archive(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_directory_replacement_is_serialized_across_concurrent_publishers(monkeypatch, tmp_path) -> None:
    target = tmp_path / "runtime"
    target.mkdir()
    (target / "value").write_text("old")
    sources = []
    for value in ("first", "second"):
        source = tmp_path / value
        source.mkdir()
        (source / "value").write_text(value)
        sources.append(source)

    original_rename = Path.rename
    active_renames = 0
    maximum_active_renames = 0
    counter_lock = threading.Lock()

    def slow_rename(path: Path, destination: Path) -> Path:
        nonlocal active_renames, maximum_active_renames
        with counter_lock:
            active_renames += 1
            maximum_active_renames = max(maximum_active_renames, active_renames)
        try:
            time.sleep(0.02)
            return original_rename(path, destination)
        finally:
            with counter_lock:
                active_renames -= 1

    monkeypatch.setattr(Path, "rename", slow_rename)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda source: prepare._replace_directory(source, target), sources))

    assert maximum_active_renames == 1
    assert (target / "value").read_text() in {"first", "second"}
    assert not target.with_name(".runtime.backup").exists()


def test_concurrent_processes_preserve_both_prepared_subsets(monkeypatch, tmp_path) -> None:
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "source")
    script = r"""
import shutil, sys, time
from pathlib import Path
from resources_servers.legal_agent_bench import prepare
root, source, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
prepare.EXPECTED_TASK_COUNT = 2
original = prepare._prepare_assets

def entered(*args, **kwargs):
    (root / (name + '-entered')).touch()
    return original(*args, **kwargs)

prepare._prepare_assets = entered

def download(destination, ids, **kwargs):
    shutil.copytree(source, destination)
    if name == 'first':
        (root / 'first-downloading').touch()
        deadline = time.monotonic() + 15
        while not (root / 'release').exists():
            if time.monotonic() > deadline:
                raise TimeoutError('test did not release preparation')
            time.sleep(0.01)
    return tuple(sorted(set(ids) - set(kwargs.get('cached_task_ids', ()))))

prepare._download_selected_source = download
(root / (name + '-ready')).touch()
prepare.prepare_assets('tasks', tasks_dir=root / 'tasks', task_ids=(sys.argv[4],))
"""
    processes = []

    def wait_for(name: str) -> None:
        deadline = time.monotonic() + 10
        while not (tmp_path / name).exists():
            assert time.monotonic() < deadline, f"worker did not create {name}"
            time.sleep(0.01)

    try:
        for name, task_id in zip(("first", "second"), TASK_IDS, strict=True):
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-c", script, str(tmp_path), str(source), name, prepare.flatten_task_id(task_id)],
                    env={**os.environ, "PYTHONPATH": str(prepare.NEMO_GYM_ROOT)},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    errors="replace",
                )
            )
            wait_for(f"{name}-ready")
            if name == "first":
                wait_for("first-downloading")
        # The second process must wait before inspecting the first one's cache.
        time.sleep(0.2)
        assert not (tmp_path / "second-entered").exists()
    finally:
        (tmp_path / "release").touch()
        for process in processes:
            try:
                stdout, stderr = process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
            assert process.returncode == 0, stdout + stderr
    prepare.validate_harbor_tasks(tmp_path / "tasks")
    assert prepare._cached_task_ids(tmp_path / "tasks") == tuple(sorted(map(prepare.flatten_task_id, TASK_IDS)))
    for task_id in TASK_IDS:
        assert (tmp_path / "tasks" / prepare.flatten_task_id(task_id) / "documents/input.txt").read_text() == (
            source / "tasks" / task_id / "documents/input.txt"
        ).read_text()


def test_directory_replacement_restores_stale_backup_before_failed_publish(monkeypatch, tmp_path) -> None:
    target = tmp_path / "runtime"
    backup = tmp_path / ".runtime.backup"
    source = tmp_path / "new"
    backup.mkdir()
    source.mkdir()
    (backup / "value").write_text("preserved")

    original_rename = Path.rename

    def fail_new_publish(path: Path, destination: Path) -> Path:
        if path == source:
            raise OSError("publish failed")
        return original_rename(path, destination)

    monkeypatch.setattr(Path, "rename", fail_new_publish)
    with pytest.raises(OSError, match="publish failed"):
        prepare._replace_directory(source, target)

    assert (target / "value").read_text() == "preserved"
    assert not backup.exists()


def test_missing_public_skill_fails_clearly(monkeypatch, tmp_path) -> None:
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "source", missing_skill="pptx")

    with pytest.raises(ValueError, match="pptx/SKILL.md"):
        prepare._validate_source_tree(source)


class _FakeResponse:
    def __init__(
        self,
        chunks: list[bytes],
        *,
        error: Exception | None = None,
        stream_error: Exception | None = None,
    ) -> None:
        self.chunks = chunks
        self.error = error
        self.stream_error = stream_error
        self.headers = {"content-length": str(sum(len(chunk) for chunk in chunks))}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def raise_for_status(self) -> None:
        if self.error:
            raise self.error

    def iter_content(self, chunk_size: int):
        del chunk_size
        for chunk in self.chunks:
            yield chunk
        if self.stream_error:
            raise self.stream_error


class _FakeSession:
    def __init__(self, response: _FakeResponse) -> None:
        self.response = response

    def mount(self, *_args) -> None:
        pass

    def get(self, *_args, **_kwargs) -> _FakeResponse:
        return self.response

    def close(self) -> None:
        pass


def test_downloader_verifies_exact_bytes_and_checksum(monkeypatch, tmp_path) -> None:
    requests = pytest.importorskip("requests")
    payload = b"\x00\xff\x80public-binary\x00"
    response = _FakeResponse([payload[:5], payload[5:]])
    monkeypatch.setattr(requests, "Session", lambda: _FakeSession(response))
    monkeypatch.setattr(prepare, "LAB_SOURCE_ARCHIVE_SHA256", hashlib.sha256(payload).hexdigest())
    output = tmp_path / "archive.tar.gz"

    prepare._download_source_archive(output)

    assert output.read_bytes() == payload
    assert not output.with_suffix(output.suffix + ".part").exists()


def test_downloader_failure_leaves_no_completed_file(monkeypatch, tmp_path) -> None:
    requests = pytest.importorskip("requests")
    response = _FakeResponse([], error=RuntimeError("HTTP 503"))
    monkeypatch.setattr(requests, "Session", lambda: _FakeSession(response))
    monkeypatch.setattr(prepare.time, "sleep", lambda _seconds: None)
    output = tmp_path / "archive.tar.gz"

    with pytest.raises(RuntimeError, match="503"):
        prepare._download_source_archive(output)

    assert not output.exists()
    assert not output.with_suffix(output.suffix + ".part").exists()


@pytest.mark.parametrize(
    "response, expected_error",
    [
        (_FakeResponse([b"wrong bytes"]), "checksum mismatch"),
        (_FakeResponse([b"partial"], stream_error=OSError("connection reset")), "connection reset"),
    ],
)
def test_checksum_or_interrupted_download_leaves_no_output(monkeypatch, tmp_path, response, expected_error) -> None:
    requests = pytest.importorskip("requests")
    monkeypatch.setattr(requests, "Session", lambda: _FakeSession(response))
    monkeypatch.setattr(prepare.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(prepare, "LAB_SOURCE_ARCHIVE_SHA256", hashlib.sha256(b"expected").hexdigest())
    output = tmp_path / "archive.tar.gz"

    with pytest.raises((ValueError, OSError), match=expected_error):
        prepare._download_source_archive(output)

    assert not output.exists()
    assert not output.with_suffix(output.suffix + ".part").exists()


def test_shared_corpus_is_cached_once_and_survives_hydration(monkeypatch, tmp_path) -> None:
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "source")
    corpus = source / "tasks" / "area" / "dms"
    corpus.mkdir()
    (corpus / "shared.txt").write_text("shared source document")
    for task_id in TASK_IDS:
        task = source / "tasks" / task_id
        config = json.loads((task / "task.json").read_text())
        config["docs_dir"] = __import__("os").path.relpath(corpus, task)
        (task / "task.json").write_text(json.dumps(config))
        shutil.rmtree(task / "documents")
    cache = tmp_path / "cache"
    prepare._build_task_cache(source, cache)
    prepare.validate_harbor_tasks(cache)
    corpus_files = list((cache / prepare.CORPORA_DIRNAME).rglob("shared.txt"))
    assert len(corpus_files) == 1
    for task_id in TASK_IDS:
        task = cache / prepare.flatten_task_id(task_id)
        config = json.loads((task / "task.json").read_text())
        assert prepare.task_documents_dir(task, config, root=cache) / "shared.txt" == corpus_files[0]


@pytest.mark.parametrize("reference", ["/etc", "../../../../outside"])
def test_shared_corpus_cannot_escape_pinned_tree(monkeypatch, tmp_path, reference) -> None:
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "source")
    task = source / "tasks" / TASK_IDS[0]
    config = json.loads((task / "task.json").read_text())
    config["docs_dir"] = reference
    (task / "task.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="escapes"):
        prepare._source_task_entries(source)


def test_instruction_file_fallback_is_preserved_in_generated_task(monkeypatch, tmp_path) -> None:
    _configure_small_snapshot(monkeypatch, tmp_path)
    source = _write_source(tmp_path / "source")
    task = source / "tasks" / TASK_IDS[0]
    config = json.loads((task / "task.json").read_text())
    config.pop("instructions")
    (task / "instructions.md").write_text("Read the shared documents and write response.docx.")
    (task / "task.json").write_text(json.dumps(config))
    cache = tmp_path / "cache"
    prepare._build_task_cache(source, cache)
    prepared = json.loads((cache / prepare.flatten_task_id(TASK_IDS[0]) / "task.json").read_text())
    assert prepared["instructions"] == (task / "instructions.md").read_text()


def test_generated_task_rows_leave_sampling_to_model_configuration() -> None:
    from resources_servers.legal_agent_bench.prepare import _render_task_index

    rows = [json.loads(line) for line in _render_task_index(["domain/task"]).splitlines()]
    assert rows == [{"instance_id": "legal_agent_bench::domain__task", "responses_create_params": {"input": []}}]
