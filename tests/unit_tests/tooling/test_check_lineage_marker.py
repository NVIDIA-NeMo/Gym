# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pre-commit hook that rejects history containing the ``.lineage`` marker."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
HOOK_PATH = REPO_ROOT / "scripts" / "check_lineage_marker.py"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(repo: Path, name: str, *, delete: bool = False) -> None:
    path = repo / name
    if delete:
        _git(repo, "rm", "-q", name)
    else:
        path.write_text(name)
        _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", f"touch {name}")


def _run(repo: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(HOOK_PATH)],
        cwd=repo,
        env={"PATH": "/usr/bin:/bin", **env},
        capture_output=True,
        text=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q", "-b", "main")
    _commit(tmp_path, "README.md")
    return tmp_path


GITHUB_ACTIONS = {"GITHUB_ACTIONS": "true"}
PUSH_GITHUB = {"PRE_COMMIT_REMOTE_URL": "git@github.com:someone/Gym.git"}
PUSH_OTHER = {"PRE_COMMIT_REMOTE_URL": "https://example.com/Gym.git"}


def test_default_install_includes_pre_push(repo: Path) -> None:
    shutil.copy(REPO_ROOT / ".pre-commit-config.yaml", repo)
    subprocess.run(
        [sys.executable, "-m", "pre_commit", "install"],
        cwd=repo,
        env={**os.environ, "PRE_COMMIT_HOME": str(repo / "hook-cache")},
        check=True,
        capture_output=True,
        timeout=30,
    )
    for hook in ("pre-commit", "pre-push"):
        assert os.access(repo / ".git" / "hooks" / hook, os.X_OK)


def test_first_push_checks_outgoing_branch_when_head_is_clean(repo: Path) -> None:
    _git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, ".lineage")
    _git(repo, "checkout", "-q", "main")
    result = _run(repo, {**PUSH_GITHUB, "PRE_COMMIT_LOCAL_BRANCH": "refs/heads/side"})
    assert result.returncode == 1
    assert "touch .lineage" in result.stderr


def test_push_checks_exact_outgoing_commit_when_branch_has_advanced(repo: Path) -> None:
    clean = _git(repo, "rev-parse", "HEAD")
    _commit(repo, ".lineage")
    result = _run(repo, {**PUSH_GITHUB, "PRE_COMMIT_LOCAL_BRANCH": "refs/heads/main", "PRE_COMMIT_TO_REF": clean})
    assert result.returncode == 0


@pytest.mark.parametrize("env", [GITHUB_ACTIONS, PUSH_GITHUB, PUSH_OTHER, {}])
def test_clean_history_passes(repo, env):
    assert _run(repo, env).returncode == 0


@pytest.mark.parametrize("env", [GITHUB_ACTIONS, PUSH_GITHUB, {"PRE_COMMIT_REMOTE_URL": "https://GitHub.com/u/Gym"}])
def test_marker_added_then_deleted_is_rejected_for_github(repo, env):
    _commit(repo, ".lineage")
    _commit(repo, ".lineage", delete=True)
    result = _run(repo, env)
    assert result.returncode == 1
    assert "touch .lineage" in result.stderr


@pytest.mark.parametrize("env", [PUSH_OTHER, {}])
def test_marker_passes_off_github(repo, env):
    _commit(repo, ".lineage")
    assert _run(repo, env).returncode == 0


def test_marker_hidden_behind_merge_is_rejected(repo):
    _git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, ".lineage")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "other.txt")
    _git(repo, "merge", "-q", "--no-commit", "side")
    _git(repo, "rm", "-qf", ".lineage")
    _git(repo, "commit", "-q", "-m", "merge")
    assert _run(repo, GITHUB_ACTIONS).returncode == 1


def test_shallow_clone_is_rejected_for_github(repo, tmp_path_factory):
    _commit(repo, "second.txt")
    clone = tmp_path_factory.mktemp("shallow") / "clone"
    _git(repo, "clone", "-q", "--depth", "1", f"file://{repo}", str(clone))
    result = _run(clone, GITHUB_ACTIONS)
    assert result.returncode == 1
    assert "shallow" in result.stderr
