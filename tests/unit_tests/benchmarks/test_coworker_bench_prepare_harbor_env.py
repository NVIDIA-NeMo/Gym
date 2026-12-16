# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract checks for writing the pinned CoworkerBench tasks into the `harbor` environment server's dataset entry."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

import benchmarks.coworker_bench.prepare_harbor_env as prepare_module
from benchmarks.coworker_bench.prepare_harbor_env import ENTRY_DIR, REPO_ID, REVISION, prepare, write_entry
from nemo_gym.data.tasks.harbor.dataset_config import read_dataset_config
from nemo_gym.data.tasks.harbor.entries import find_entry


def _write_task(root: Path, name: str, task_toml: str) -> None:
    (root / name / "tests").mkdir(parents=True)
    (root / name / "task.toml").write_text(task_toml)
    (root / name / "tests" / "test.sh").write_text("exit 0\n")


def test_write_entry_copies_tasks_and_keeps_committed_files(tmp_path: Path) -> None:
    source, entry = tmp_path / "tasks", tmp_path / "entry"
    _write_task(source, "b-task", "b")
    _write_task(source, "a-task", "a")
    (source / "notes").mkdir()
    (entry / "a-task").mkdir(parents=True)
    (entry / "a-task" / "stale.txt").write_text("from an earlier copy")
    (entry / "dataset.toml").write_text("[gym]\n")

    assert write_entry(source, entry) == ["a-task", "b-task"]
    assert (entry / "a-task" / "task.toml").read_text() == "a"
    assert (entry / "b-task" / "tests" / "test.sh").read_text() == "exit 0\n"
    # An earlier copy of a task is replaced, not merged, and a folder without a task.toml is not a task.
    assert not (entry / "a-task" / "stale.txt").exists()
    assert not (entry / "notes").exists()
    assert (entry / "dataset.toml").read_text() == "[gym]\n"


def test_write_entry_refuses_a_folder_without_tasks(tmp_path: Path) -> None:
    (tmp_path / "notes").mkdir()
    with pytest.raises(FileNotFoundError, match="task.toml"):
        write_entry(tmp_path, tmp_path / "entry")


def test_prepare_reads_the_pinned_dataset_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []

    def fake_snapshot_download(repo_id: str, **kwargs: object) -> str:
        requests.append((repo_id, kwargs))
        _write_task(tmp_path / "snapshot" / "tasks", "a-task", "a")
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(prepare_module, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(prepare_module, "ENTRY_DIR", tmp_path / "entry")

    assert prepare() == tmp_path / "entry"
    assert requests == [(REPO_ID, {"repo_type": "dataset", "revision": REVISION, "allow_patterns": ["tasks/**"]})]
    assert (tmp_path / "entry" / "a-task" / "task.toml").read_text() == "a"


def test_committed_entry_resolves_by_name() -> None:
    # `gym eval run coworker_bench ...` finds the entry this repository commits; its tasks are prepared into it.
    entry = find_entry("coworker_bench")
    assert entry is not None and entry.source is None
    assert entry.folder == ENTRY_DIR.resolve()
    config = read_dataset_config(entry.folder)
    assert config.type == "benchmark"
    assert config.license == "Apache 2.0"
    assert config.defaults.num_repeats == 3


def test_overlay_deadline_covers_the_longest_episode() -> None:
    harbor = OmegaConf.load(ENTRY_DIR / "harbor_opensandbox.yaml").harbor_environment_server.environment_servers.harbor
    start = harbor.sandbox_ready_timeout_s
    # Before the task's own deadline opens, three tries of the sandbox start (two image pull retries, 75 s create
    # grace each). Then the server's 300 s harness setup, the pinned tasks' budgets (agent 7500 s, snapshot hook
    # 1125 s, verifier 16200 s) with 30 s grace after the hook and the verifier, and the separate verifier's start.
    episode = 3 * (start + 75) + 300 + 7500 + (1125 + 30) + (16200 + 30) + start
    assert harbor.default_episode_timeout_seconds >= episode
