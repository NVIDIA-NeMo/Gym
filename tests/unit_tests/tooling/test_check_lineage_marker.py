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
"""The pre-commit hook that rejects history containing the ``.lineage`` marker."""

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


@pytest.mark.parametrize("env", [GITHUB_ACTIONS, PUSH_GITHUB, PUSH_OTHER, {}])
def test_clean_history_passes(repo, env):
    assert _run(repo, env).returncode == 0


@pytest.mark.parametrize("env", [GITHUB_ACTIONS, PUSH_GITHUB])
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
