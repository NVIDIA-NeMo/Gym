# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

import pytest
from scripts.ci.check_health_version import REPORT, check_health_version


CHECK = Path("nemo_gym/rollouts/health/checks.py")


def _tree() -> str:
    subprocess.run(["git", "add", "-A"], check=True)
    return subprocess.check_output(["git", "write-tree"], text=True).strip()


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    CHECK.parent.mkdir(parents=True)
    CHECK.write_text("pass\n")
    Path(REPORT).write_text('HEALTH_CHECK_VERSION = "1.9"\n')
    return _tree()


@pytest.mark.parametrize("version", ['"1.10"', '"2.0"', '"1.8"', '"1.09"', "1.10", '"1.9.1"', "None"])
def test_health_version_compares_components_numerically(base, version):
    Path(REPORT).write_text(f"HEALTH_CHECK_VERSION = {version}\n")
    if version in {'"1.10"', '"2.0"'}:
        check_health_version(base, _tree())
    else:
        with pytest.raises(SystemExit, match="cannot decrease|major.minor"):
            check_health_version(base, _tree())


def test_first_version_is_allowed_but_removing_it_fails(base):
    Path(REPORT).write_text("pass\n")
    unversioned = _tree()
    check_health_version(unversioned, base)
    with pytest.raises(SystemExit, match="Missing HEALTH_CHECK_VERSION"):
        check_health_version(base, unversioned)


def test_health_version_ignores_tests_docs_and_unrelated_rollout_code(base):
    for name in (
        "tests/test_health.py",
        "docs/health.mdx",
        "nemo_gym/rollouts/health/info.md",
        "nemo_gym/rollouts/a.py",
    ):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("changed\n")
    check_health_version(base, _tree())


@pytest.mark.parametrize("change", ["edit", "nested", "move", "delete", "report"])
def test_only_the_exact_label_allows_unchanged_health_version(base, change, tmp_path, monkeypatch):
    if change == "edit":
        CHECK.write_text("changed = True\n")
    elif change == "nested":
        nested = CHECK.parent / "extra/check.py"
        nested.parent.mkdir()
        nested.write_text("pass\n")
    elif change == "move":
        CHECK.rename("moved.py")
    elif change == "delete":
        CHECK.unlink()
    else:
        Path(REPORT).write_text(Path(REPORT).read_text() + "# Refactor\n")
    head = _tree()
    gh = tmp_path / "gh"
    gh.write_text('#!/bin/sh\n[ "$2" = "repos/example/gym/pulls/42" ] || exit 1\necho "$LABEL"\n')
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/gym")
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("LABEL", "health-version-skip-other")
    with pytest.raises(SystemExit, match="Bump HEALTH_CHECK_VERSION"):
        check_health_version(base, head)

    monkeypatch.setenv("LABEL", "health-version-skip")
    check_health_version(base, head)
    monkeypatch.setenv("PR_NUMBER", "")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/gh-readonly-queue/main/pr-42-abcd")
    check_health_version(base, head)
