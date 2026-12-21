# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check version changes against staged entries locally and against the base revision in CI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


SCRIPT = Path(__file__).resolve().parents[3] / "scripts/check_taskset_versions.py"
ENTRY = Path("environments/harbor/demo")
CONFIG = '[gym]\nsource = "harbor:org/demo@v1"\n[dataset]\nname = "org/demo"\nversion = "1"\n'
FIELDS = {"name": "examples/demo", "version": "1", "source_revision": "a" * 40}


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


@pytest.fixture(autouse=True)
def _repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
    _git("init", "-q")
    _git("config", "user.email", "gym@example.org")
    _git("config", "user.name", "Gym")
    _git("config", "commit.gpgSign", "false")
    ENTRY.mkdir(parents=True)
    (ENTRY / "taskset.yaml").write_text(yaml.safe_dump(FIELDS))
    (ENTRY / "dataset.toml").write_text(CONFIG)
    _write_index()
    _git("add", "environments")
    _git("commit", "-qm", "Add taskset")


def _write_index(version: str = "1", folder: Path = ENTRY) -> None:
    index = {
        "taskset_id": FIELDS["name"],
        "taskset_version": version,
        "dataset_digest": "a" * 64,
        "tasks": [{"task_id": "org/one", "folder": "one"}, {"task_id": "two"}],
    }
    (folder / "taskset-index.json").write_text(json.dumps(index))


def _check(error: str | None = None, *, stage: bool = True) -> None:
    if stage:
        _git("add", "-A", "environments")
    result = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
    if error:
        assert result.returncode == 1 and error in result.stderr, result.stderr
    else:
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("change", ["source", "upstream", "revision", "original_ids"])
def test_pin_requires_a_version_change_after_a_move(change: str) -> None:
    moved = ENTRY.rename("environments/example")
    config = CONFIG
    _check()
    fields = {**FIELDS, "version": " 1 "}
    if change == "revision":
        fields["source_revision"] = "b" * 40
    elif change == "original_ids":
        fields["original_task_ids"] = {"example": "original/example"}
    elif change == "source":
        config = config.replace("@v1", "@v2")
    else:
        config = config.replace('version = "1"', 'version = "2"')
    (moved / "dataset.toml").write_text(config)
    (moved / "taskset.yaml").write_text(yaml.safe_dump(fields))
    _check("Set a new taskset version")
    (moved / "taskset.yaml").write_text(yaml.safe_dump({**fields, "version": "2"}))
    _write_index("2", moved)
    _check()


@pytest.mark.parametrize("existing", [False, True])
def test_index_must_be_staged_for_new_and_existing_entries(existing: bool) -> None:
    _git("rm", "--cached", str(ENTRY / "taskset-index.json"))
    if not existing:
        _git("rm", "--cached", str(ENTRY / "taskset.yaml"))
    _git("commit", "-qm", "Simulate a base without an index")
    if not existing:
        _check(stage=False)
        _git("add", str(ENTRY / "taskset.yaml"))
    _check("taskset-index.json", stage=False)
    _check()


def test_index_cannot_be_dropped_on_version_change() -> None:
    (ENTRY / "taskset-index.json").unlink()
    (ENTRY / "taskset.yaml").write_text(yaml.safe_dump({**FIELDS, "version": "2"}))
    _check("taskset-index.json")


def test_index_must_match_the_version_and_stay_fixed() -> None:
    path = ENTRY / "taskset-index.json"
    index = json.loads(path.read_text())
    path.write_text(json.dumps(index, indent=2))
    _check()
    path.write_text(json.dumps({**index, "dataset_digest": "b" * 64}))
    _check("Set a new taskset version")
    (ENTRY / "taskset.yaml").write_text(yaml.safe_dump({**FIELDS, "version": "2"}))
    _check("different name or version")
    path.write_text(json.dumps({**index, "taskset_version": "2", "dataset_digest": "b" * 64}))
    _check()


@pytest.mark.parametrize("kind", ["pull_request", "merge_group"])
def test_ci_checks_already_committed_changes_against_the_base(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _git("rev-parse", "HEAD")
    (ENTRY / "dataset.toml").write_text(CONFIG.replace("@v1", "@v2"))
    _git("commit", "-qam", "Change source only")
    event = Path("event.json")
    event.write_text(json.dumps({kind: {"base": {"sha": base}} if kind == "pull_request" else {"base_sha": base}}))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    _check("Set a new taskset version")


@pytest.mark.parametrize(
    "setting",
    [
        "[gym.defaults]\nverifier_timeout_multiplier = 2.0",
        "[gym.tasks.example.environment]\nmemory_mb = 4096",
        "[gym.tasks.example.verifier]\ntimeout_sec = 240",
    ],
)
def test_gym_overrides_require_a_version_change(setting: str) -> None:
    config = ENTRY / "dataset.toml"
    config.write_text(CONFIG + setting + "\n")
    _check("Set a new taskset version")
    (ENTRY / "taskset.yaml").write_text(yaml.safe_dump({**FIELDS, "version": "2"}))
    _write_index("2")
    _check()


def test_catalog_edits_do_not_change_the_index_but_toml_bytes_do() -> None:
    (ENTRY / "taskset.yaml").write_text(yaml.safe_dump({**FIELDS, "description": "Updated description"}))
    _check()
    (ENTRY / "dataset.toml").write_text(CONFIG + "# comment only\n")
    _check("Set a new taskset version")


@pytest.mark.parametrize("filename", ["verifier.py", "task_data.py"])
def test_dataset_files_require_a_version_change_for_add_edit_and_delete(filename: str) -> None:
    path = ENTRY / filename
    path.write_text("SCORE = 1\n")
    _check("Set a new taskset version")
    (ENTRY / "taskset.yaml").write_text(yaml.safe_dump({**FIELDS, "version": "2"}))
    _write_index("2")
    _check()
    _git("commit", "-qm", "Add dataset file")
    path.write_text("SCORE = 0\n")
    _check("Set a new taskset version")
    path.unlink()
    _check("Set a new taskset version")


@pytest.mark.parametrize(
    "filename",
    [
        "group/one/instruction.md",
        "group/one/tests/test.sh",
        "tasks.jsonl",
        "instruction.template.md",
        "tests/verifier.py",
    ],
)
def test_tracked_task_and_template_edits_require_a_version_even_if_the_index_is_unchanged(filename: str) -> None:
    (ENTRY / "dataset.toml").unlink()
    template = not filename.startswith("group/")
    task = ENTRY if template else ENTRY / "group/one"
    task.mkdir(parents=True, exist_ok=True)
    (task / "task.toml").write_text("[task]\nname = 'org/one'\n")
    rows = ENTRY / "tasks.jsonl"
    if template:
        rows.write_text('{"task_id":"one","answer":1}\n')
    path = ENTRY / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if path != rows:
        path.write_text("before\n")
    _git("add", "environments")
    _git("commit", "-qm", "Track task inputs")

    (ENTRY / "README.md").write_text("Documentation only")
    _check()
    path.write_text('{"task_id":"one","answer":2}\n' if path == rows else "after\n")
    _check(stage=False)
    _check("Set a new taskset version")
    (ENTRY / "taskset.yaml").write_text(yaml.safe_dump({**FIELDS, "version": "2"}))
    _write_index("2")
    _check()
    _git("commit", "-qm", "Update the taskset version")
    path.unlink()
    _check("Set a new taskset version")


def test_untracked_downloads_are_ignored_but_tracked_executable_changes_count() -> None:
    task = ENTRY / "one"
    task.mkdir()
    (task / "task.toml").write_text("[task]\nname = 'org/one'\n")
    script = task / "tests/test.sh"
    script.parent.mkdir()
    script.write_text("exit 0\n")
    _check(stage=False)
    _git("add", "environments")
    _git("commit", "-qm", "Track the task")
    _git("update-index", "--chmod=+x", str(script))
    _check("Set a new taskset version", stage=False)


def _update_tasks(tasks: list[dict[str, str]], **fields: object) -> None:
    (ENTRY / "taskset.yaml").write_text(yaml.safe_dump({**FIELDS, "version": "2", **fields}))
    path = ENTRY / "taskset-index.json"
    index = json.loads(path.read_text())
    path.write_text(json.dumps({**index, "taskset_version": "2", "tasks": tasks}))


def test_task_edits_moves_and_additions_keep_existing_ids() -> None:
    _update_tasks(
        [{"task_id": "org/one", "folder": "moved", "digest": "b" * 64}, {"task_id": "two"}, {"task_id": "three"}]
    )
    _check()


def test_version_bump_cannot_hide_rename_and_removal() -> None:
    tasks = [{"task_id": "org/replacement", "folder": "one"}]
    _update_tasks(tasks)
    _check("possible rename to 'org/replacement' in one/")
    reasons = {"org/one": "The upstream package was replaced."}
    _update_tasks(tasks, removed_task_ids=reasons)
    _check("task IDs disappeared: 'two'")
    _update_tasks(tasks, removed_task_ids={**reasons, "two": "  "})
    _check("nonempty reasons")
    _update_tasks(tasks, removed_task_ids={**reasons, "two": "The upstream verifier is broken."})
    _check()


def test_active_task_cannot_be_preapproved_for_removal() -> None:
    _update_tasks([{"task_id": "org/one"}, {"task_id": "two"}], removed_task_ids={"two": "Retire later."})
    _check("remove active IDs")


def test_task_removal_is_checked_against_pr_base_after_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    base = _git("rev-parse", "HEAD")
    _update_tasks([{"task_id": "two"}])
    _git("commit", "-qam", "Remove one task")
    event = Path("event.json")
    event.write_text(json.dumps({"pull_request": {"base": {"sha": base}}}))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    _check("task IDs disappeared: 'org/one'")


@pytest.mark.parametrize("tasks", [[], [{"task_id": "two"}, {"task_id": "two"}], [{}]])
def test_invalid_index_cannot_mask_removals(tasks: list[dict[str, str]]) -> None:
    _update_tasks(tasks)
    _check("nonempty task list" if not tasks else "missing or duplicate task ID")
