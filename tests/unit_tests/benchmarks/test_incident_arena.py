# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract checks for the Incident Arena dataset entry, its fetch script and its leaderboard scorer."""

import subprocess
from pathlib import Path

import pytest

import benchmarks.incident_arena.prepare_harbor_env as prepare_module
from benchmarks.incident_arena.prepare_harbor_env import (
    ENTRY_DIR,
    EXPECTED_TASKS,
    REPO_URL,
    REVISION,
    prepare,
    write_entry,
)
from benchmarks.incident_arena.score import compare, score, task_ci
from nemo_gym.data.tasks.harbor.dataset_config import read_dataset_config
from nemo_gym.data.tasks.harbor.entries import find_entry


# Published settings (incident-arena.com leaderboard, 2026-11-09): successes per task out of 7, score, 95% CI.
PUBLISHED = {
    "GLM-5.3|high": (
        [4, 0, 1, 0, 0, 2, 0, 5, 6, 3, 2, 1, 5, 7, 1, 1, 3, 1, 0, 0],
        30.0,
        (17.142857142857142, 44.285714285714285),
    ),
    "GPT-6 Astra|xhigh": (
        [7, 5, 6, 0, 6, 5, 0, 7, 7, 7, 0, 0, 0, 7, 0, 7, 5, 7, 7, 7],
        64.28571428571429,
        (45.0, 82.14285714285714),
    ),
    "Grok 4.7|medium": (
        [5, 1, 5, 0, 5, 1, 0, 5, 5, 0, 0, 0, 0, 2, 0, 0, 0, 1, 3, 0],
        23.57142857142857,
        (11.428571428571429, 37.142857142857146),
    ),
}


def _row(task: str, reward: float | None = None, return_code: int = 0, masked: bool = False) -> dict:
    """A rollout row as the `harbor` environment server writes it: a verifier that left no reward file has no
    `verifier_rewards` and is measured 0, a Gym-side failure is masked."""
    row = {
        "_ng_task_id": {"taskset": "incident_arena", "task_id": task},
        "reward": reward or 0.0,
        "mask_sample": masked,
    }
    if reward is not None and not masked:
        row |= {"verifier_rewards": {"reward": reward}, "verifier_return_code": return_code}
    return row


def _rows_from_successes(successes: list[int]) -> list[dict]:
    return [_row(f"t{i:03d}", float(k < s)) for i, s in enumerate(successes) for k in range(7)]


@pytest.mark.parametrize("setting", sorted(PUBLISHED))
def test_score_reproduces_published_interval(setting: str) -> None:
    successes, published_score, published_ci = PUBLISHED[setting]
    result = score(_rows_from_successes(successes))
    assert result["score"] == pytest.approx(published_score)
    assert result["ci"] == pytest.approx(published_ci)
    assert (result["n"], result["successes"]) == (140, sum(successes))


def test_trials_without_a_reward_are_omitted_and_aborts_counted() -> None:
    rows = [_row("a", 1.0), _row("a", 0.0, return_code=1), _row("a"), _row("a", masked=True), _row("b", 1.0)]
    result = score(rows)
    assert result["task_means"] == {"a": 0.5, "b": 1.0}
    assert result["score"] == pytest.approx(75.0)
    assert (result["n"], result["missing"], result["aborted"]) == (3, 2, 1)
    assert result["aborted_by_task"] == {"a": 1}


def test_task_without_scored_trial_is_an_error() -> None:
    with pytest.raises(ValueError, match="no scored trial"):
        score([_row("a", 1.0), _row("b")])


def test_compare_against_published_setting() -> None:
    successes, published_score, published_ci = PUBLISHED["GLM-5.3|high"]
    published = {
        "score": published_score,
        "ci": list(published_ci),
        "taskMeans": {f"t{i:03d}": s / 7 for i, s in enumerate(successes)},
    }
    same = compare(score(_rows_from_successes(successes)), published)
    assert same["diff"] == pytest.approx(0.0) and same["reproduced"]
    assert same["diff_ci"] == pytest.approx((0.0, 0.0))

    none_solved = compare(score(_rows_from_successes([0] * 20)), published)
    assert not none_solved["reproduced"]
    assert none_solved["diff_ci"][1] < 0

    with pytest.raises(ValueError, match="Task sets differ"):
        compare(score(_rows_from_successes(successes[:19])), published)


def test_task_ci_is_deterministic() -> None:
    assert task_ci([0.0, 0.5, 1.0]) == task_ci([0.0, 0.5, 1.0])


def _write_tasks(root: Path, count: int) -> None:
    for i in range(count):
        (root / f"{i:03d}--app--incident" / "tests").mkdir(parents=True)
        (root / f"{i:03d}--app--incident" / "task.toml").write_text(f"# {i}\n")


def test_write_entry_copies_the_tasks_and_refuses_a_partial_tree(tmp_path: Path) -> None:
    source, entry = tmp_path / "tasks", tmp_path / "entry"
    _write_tasks(source, EXPECTED_TASKS)
    (source / "manifest.json").write_text("{}")
    (entry / "000--app--incident").mkdir(parents=True)
    (entry / "000--app--incident" / "stale.txt").write_text("from an earlier copy")
    (entry / "dataset.toml").write_text("[gym]\n")

    names = write_entry(source, entry)
    assert len(names) == EXPECTED_TASKS and names[0] == "000--app--incident"
    assert (entry / "019--app--incident" / "task.toml").read_text() == "# 19\n"
    # An earlier copy of a task is replaced, not merged, and only task folders are copied.
    assert not (entry / "000--app--incident" / "stale.txt").exists()
    assert not (entry / "manifest.json").exists()
    assert (entry / "dataset.toml").read_text() == "[gym]\n"

    (source / "000--app--incident" / "task.toml").unlink()
    with pytest.raises(RuntimeError, match="Expected 20 task folders"):
        write_entry(source, entry)


def test_prepare_checks_out_the_pinned_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = []

    def fake_run(command: list[str], check: bool) -> None:
        commands.append(command)
        if command[1] == "clone":
            _write_tasks(Path(command[-1]) / "tasks", EXPECTED_TASKS)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(prepare_module, "ENTRY_DIR", tmp_path / "entry")

    assert prepare() == tmp_path / "entry"
    assert commands[0][:6] == ["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", REPO_URL]
    assert commands[1][-1] == REVISION
    assert len(list((tmp_path / "entry").iterdir())) == EXPECTED_TASKS


def test_committed_entry_resolves_by_name() -> None:
    # `gym eval run incident_arena ...` finds the entry this repository commits; its tasks are prepared into it.
    entry = find_entry("incident_arena")
    assert entry is not None and entry.source is None
    assert entry.folder == ENTRY_DIR.resolve()
    config = read_dataset_config(entry.folder)
    assert config.type == "benchmark"
    assert config.license == "Apache 2.0"
    assert config.defaults.num_repeats == 7
