# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Taskset indexing, run provenance and compatibility with unregistered Harbor folders."""

import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from nemo_gym.cli.main import main
from nemo_gym.data.tasks.harbor import entries
from nemo_gym.data.tasks.harbor.dataset_config import TASKSET_INDEX_FILE, read_dataset_config
from nemo_gym.data.tasks.harbor.hub import canonical_reference
from nemo_gym.data.tasks.harbor.manifest import Manifest, dataset_digest, dataset_files_digest, dataset_toml_digest
from nemo_gym.data.tasks.harbor.parameterized import is_template_folder
from nemo_gym.data.tasks.harbor.prepare import prepare_target, resolve_agent
from nemo_gym.data.tasks.harbor.run_summary import build_run_summary
from nemo_gym.data.tasks.harbor.task import iter_task_folders, task_digest
from nemo_gym.data.tasks.harbor.taskset import read_taskset
from nemo_gym.environment.registry import _taskset_entries
from nemo_gym.environment.taskset_index import index_taskset
from tests.helpers.harbor_taskset import write_taskset
from tests.unit_tests.data.tasks.harbor.test_harbor_tasks import write_task


ROOT = Path(__file__).resolve().parents[3]


def _catalog(folder: Path, version: str = "2.0.0") -> None:
    write_taskset(folder, name="examples/greetings", version=version)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    folder = shutil.copytree(ROOT / "environments/hello_dataset", tmp_path / "greetings")
    _catalog(folder)
    return folder


def test_index_roundtrip_and_verifier_change(dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "version.json"
    command = ["gym", "dataset", "index", str(dataset), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", command)
    main()
    saved = output.read_bytes()
    first = json.loads(saved)
    assert first["taskset_id"] == "examples/greetings"
    assert first["taskset_version"] == "2.0.0"
    assert [(row["task_id"], row["folder"], row["task_version"]) for row in first["tasks"]] == [
        ("nemo-gym/hello-dataset-goodbye", "goodbye", "1.0.0"),
        ("nemo-gym/hello-dataset-hello", "hello", "1.0.0"),
    ]
    with pytest.raises(SystemExit, match="2"):
        main()
    monkeypatch.setattr(sys, "argv", [*command, "--check"])
    main()
    moved = dataset.rename(tmp_path / "moved")
    index_taskset(moved, output, check=True)
    (moved / "hello/tests/test.sh").write_text("exit 1\n")
    with pytest.raises(ValueError, match="differs"):
        index_taskset(moved, output, check=True)
    assert output.read_bytes() == saved
    _catalog(moved, "2.0.1")
    updated = tmp_path / "updated.json"
    index_taskset(moved, updated)
    second = json.loads(updated.read_text())
    assert second["taskset_version"] == "2.0.1"
    assert second["dataset_digest"] != first["dataset_digest"]
    assert first["tasks"][0] == second["tasks"][0]
    assert first["tasks"][1]["digest"] != second["tasks"][1]["digest"]


@pytest.mark.parametrize("example", ["hello_dataset", "hello_parameterized_tasks"])
def test_prepared_rows_match_the_full_version(example: str, tmp_path: Path) -> None:
    folder = shutil.copytree(ROOT / "environments" / example, tmp_path / "environments" / "local")
    _catalog(folder)
    if example == "hello_parameterized_tasks":
        path = folder / "dataset.toml"
        path.write_text(path.read_text().replace("\n[gym]", '\n[gym]\ntype = "benchmark"'))
    output = folder / "taskset-index.json"
    index_taskset(folder, output)
    index = json.loads(output.read_text())
    tasks = {task["task_id"]: task for task in index["tasks"]}
    assert all("gym_task_id" not in task for task in index["tasks"])
    assert len(tasks) == 2
    if example == "hello_parameterized_tasks":
        assert index["harbor_dataset"] == {"name": "nemo-gym/hello-parameterized-tasks", "version": "1.0.0"}
        assert "folder" not in tasks["addition"]
        assert "task_version" not in tasks["addition"]
        assert len(tasks["addition"]["digest"]) == 64
    assert _check_checkout_indexes(tmp_path) == [output]
    prepared = prepare_target(str(folder), output_root=tmp_path / "results", only=[next(iter(tasks))])
    [row] = [json.loads(line) for line in prepared.rows_path.read_text().splitlines()]
    assert row["task_id"] == {"taskset": "examples/greetings", "task_id": next(iter(tasks))}
    data = row["task_input"]["task_data"]
    assert "_ng_taskset_id" not in data
    assert data["_ng_taskset_version"] == index["taskset_version"] == "2.0.0"
    assert data["_ng_dataset_digest"] == index["dataset_digest"]
    assert data["_ng_digest"] == tasks[row["task_id"]["task_id"]]["digest"]
    summary = build_run_summary(
        prepared.output_dir / "rollouts.jsonl",
        command="gym eval run",
        target=str(folder),
        prepared=prepared,
        agent=resolve_agent("hermes_agent"),
        run_config=None,
        expected=None,
    )
    assert summary["taskset"] == index["taskset_id"]
    assert summary["taskset_version"] == index["taskset_version"]

    instruction = folder / ("hello/instruction.md" if example == "hello_dataset" else "instruction.template.md")
    instruction.write_text(instruction.read_text() + "\nChange the answer.\n")
    with pytest.raises(ValueError, match="differs"):
        _check_checkout_indexes(tmp_path)


def test_first_override_and_its_removal_only_change_the_target_task(dataset: Path, tmp_path: Path) -> None:
    before = tmp_path / "before.json"
    index_taskset(dataset, before)
    original = json.loads(before.read_text())

    config = dataset / "dataset.toml"
    config.write_text('[gym.tasks."hello".verifier]\ntimeout_sec = 30\n')
    _catalog(dataset, "2.0.1")
    after = tmp_path / "after.json"
    index_taskset(dataset, after)
    edited = json.loads(after.read_text())
    assert edited["dataset_digest"] != original["dataset_digest"]
    previous = {row["folder"]: row for row in original["tasks"]}
    current = {row["folder"]: row for row in edited["tasks"]}
    assert current["goodbye"] == previous["goodbye"]
    assert current["hello"]["folder_digest"] == previous["hello"]["folder_digest"]
    assert current["hello"]["digest"] != previous["hello"]["digest"]

    prepared = prepare_target(str(dataset), output_root=tmp_path / "results")
    assert {task.task_id: task.digest for task in prepared.tasks} == {
        row["task_id"]: row["digest"] for row in edited["tasks"]
    }
    config.unlink()
    _catalog(dataset, "2.0.2")
    restored = tmp_path / "restored.json"
    index_taskset(dataset, restored)
    assert json.loads(restored.read_text())["tasks"] == original["tasks"]


def test_index_after_removing_a_prepared_local_task(dataset: Path, tmp_path: Path) -> None:
    prepare_target(str(dataset), output_root=tmp_path / "results")
    record = dataset / "manifest.toml"
    previous = record.read_bytes()
    shutil.rmtree(dataset / "hello")
    _catalog(dataset, "2.0.1")
    output = tmp_path / "updated.json"
    index_taskset(dataset, output)
    index_taskset(dataset, output, check=True)
    updated = json.loads(output.read_text())
    assert updated["taskset_version"] == "2.0.1"
    assert [row["task_id"] for row in updated["tasks"]] == ["nemo-gym/hello-dataset-goodbye"]
    assert updated["dataset_digest"] == Manifest.build(dataset, source="local").digest
    assert record.read_bytes() == previous


def test_index_still_rejects_a_missing_fetched_task(dataset: Path, tmp_path: Path) -> None:
    Manifest.build(dataset, source="harbor-package-store").write(dataset)
    shutil.rmtree(dataset / "hello")
    _catalog(dataset, "2.0.1")
    output = tmp_path / "updated.json"
    with pytest.raises(ValueError, match="missing: hello"):
        index_taskset(dataset, output)
    assert not output.exists()


def test_shared_verifier_digest_matches_rows(dataset: Path, tmp_path: Path) -> None:
    shutil.rmtree(dataset / "hello/tests")
    (dataset / "verifier.py").write_text("def verify():\n    return 1.0\n")
    output = tmp_path / "version.json"
    index_taskset(dataset, output)
    index = json.loads(output.read_text())
    prepared = prepare_target(str(dataset), output_root=tmp_path / "results")
    assert {task.task_id: task.digest for task in prepared.tasks} == {
        row["task_id"]: row["digest"] for row in index["tasks"]
    }
    goodbye, hello = index["tasks"]
    assert hello["digest"] != hello["folder_digest"]
    assert goodbye["digest"] == goodbye["folder_digest"]


def test_pulled_data_uses_entry_metadata_and_checks_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "environments/harbor/example"
    folder.mkdir(parents=True)
    monkeypatch.setattr(entries, "_roots", lambda: [tmp_path])
    monkeypatch.setenv("NEMO_GYM_DATASETS_DIR", str(tmp_path / "pulls"))
    source = "harbor:org/demo@v1"
    (folder / "dataset.toml").write_text(f'[gym]\nsource = "{source}"\n')
    _catalog(folder)
    destination = entries.prepare_destination(entries.find_entry("example"))
    write_task(destination / "hello")
    output = folder / TASKSET_INDEX_FILE
    with pytest.raises(ValueError, match="no fetch record"):
        index_taskset(folder, output)
    with pytest.raises(ValueError, match="no fetch record"):
        prepare_target(str(destination), output_root=tmp_path / "results")
    Manifest.build(destination, source="harbor-package-store", ref=source).write(destination)
    index_taskset(folder, output)
    index = json.loads(output.read_text())
    assert index["source"] == source
    assert _check_checkout_indexes(tmp_path) == [output]
    stale = {**index["tasks"][0], "digest": "0" * 64}
    output.write_text(json.dumps({**index, "tasks": [stale]}))
    with pytest.raises(AssertionError, match="task digest"):
        _check_checkout_indexes(tmp_path)
    output.write_text(json.dumps(index))
    prepared = prepare_target("example", output_root=tmp_path / "results")
    assert prepared.folder == destination
    assert prepared.taskset == index["taskset_id"]
    assert prepared.dataset_digest == index["dataset_digest"]
    table = folder / "dataset.toml"
    original = table.read_bytes()
    table.write_bytes(original + b"# changed\n")
    with pytest.raises(AssertionError, match="dataset_digest"):
        _check_checkout_indexes(tmp_path)
    with pytest.raises(ValueError, match="entry files differ"):
        index_taskset(folder, output, check=True)
    assert (destination / "dataset.toml").read_bytes() == original
    table.write_bytes(original)
    (destination / "hello/instruction.md").write_text("edited")
    with pytest.raises(ValueError, match="hello"):
        index_taskset(folder, output, check=True)


def test_index_rejects_ambiguous_tasks_or_output_inside_inputs(dataset: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside"):
        index_taskset(dataset, dataset / "hello/version.json")
    shutil.copyfile(dataset / "hello/task.toml", dataset / "goodbye/task.toml")
    output = tmp_path / "version.json"
    with pytest.raises(ValueError, match="duplicate Harbor task ID"):
        index_taskset(dataset, output)
    assert not output.exists()


def test_plain_folder_has_no_version_and_invalid_metadata_is_refused(dataset: Path, tmp_path: Path) -> None:
    path = dataset / "taskset.yaml"
    path.unlink()
    prepared = prepare_target(str(dataset), output_root=tmp_path / "results")
    assert prepared.taskset_version is None
    for line in prepared.rows_path.read_text().splitlines():
        assert not {"_ng_taskset_id", "_ng_taskset_version"} & json.loads(line)["task_input"]["task_data"].keys()
    path.write_text("name: demo\nversion: one\nversion: two\n")
    with pytest.raises(ValueError, match="duplicate field"):
        prepare_target(str(dataset), output_root=tmp_path / "results")


def test_check_is_read_only_and_detects_executable_changes(dataset: Path) -> None:
    output = dataset / "taskset-index.json"
    index_taskset(dataset, output)
    record = dataset / "manifest.toml"
    assert not record.exists()
    index_taskset(dataset, output, check=True)
    assert not record.exists()
    script = dataset / "hello/tests/test.sh"
    script.chmod(script.stat().st_mode ^ 0o100)
    with pytest.raises(ValueError, match="differs"):
        index_taskset(dataset, output, check=True)
    assert not record.exists()


def test_original_id_exceptions_are_explicit_and_one_to_one(dataset: Path) -> None:
    path = dataset / "taskset.yaml"
    fields = yaml.safe_load(path.read_text())
    output = dataset / "taskset-index.json"
    for mapping in ({"hello": "goodbye"}, {"missing": "unmapped"}):
        path.write_text(yaml.safe_dump(fields | {"original_task_ids": mapping}))
        with pytest.raises(ValueError, match="original_task_ids"):
            index_taskset(dataset, output)
    path.write_text(yaml.safe_dump(fields | {"original_task_ids": {"hello": "suite/hello"}}))
    index_taskset(dataset, output)
    goodbye, hello = json.loads(output.read_text())["tasks"]
    assert "original_task_id" not in goodbye
    assert (hello["folder"], hello["original_task_id"]) == ("hello", "suite/hello")


def _check_checkout_indexes(root: Path) -> list[Path]:
    """Check the inputs a clean checkout provides without downloading or generating external datasets."""
    checked = []
    for entry in _taskset_entries(root):
        folder = entry.path
        index = folder / TASKSET_INDEX_FILE
        saved = json.loads(index.read_text(encoding="utf-8"))
        assert (saved["taskset_id"], saved["taskset_version"]) == (entry.name, entry.taskset_version), index
        config = read_dataset_config(folder)
        if not config.source and (is_template_folder(folder) or iter_task_folders(folder)):
            index_taskset(folder, index, check=True)
        else:
            # Git has the settings and shared code. Use the recorded folder checksums until the tasks are available.
            metadata = read_taskset(folder)
            if config.source:
                assert saved["source"] == canonical_reference(config.source), index
            assert saved.get("source_revision") == metadata.source_revision, index
            tasks = saved["tasks"]
            assert tasks and len({row["task_id"] for row in tasks}) == len(tasks), index
            digests = {}
            for row in tasks:
                name = row.get("folder", row["task_id"])
                digests[name] = row["folder_digest"]
                assert row.get("original_task_id") == metadata.original_task_ids.get(name), index
                # Only the task files tell us which tasks use a shared verifier.
                if not (folder / "verifier.py").exists():
                    expected = task_digest(row["folder_digest"], config, name)
                    assert row["digest"] == expected, f"{index}: stale task digest for {name}"
            assert len(digests) == len(tasks), index
            expected = dataset_digest(digests, dataset_toml_digest(folder), dataset_files_digest(folder))
            assert saved["dataset_digest"] == expected, f"{index}: stale dataset_digest"
        checked.append(index)
    return checked


def test_repository_taskset_indexes() -> None:
    _check_checkout_indexes(ROOT)
