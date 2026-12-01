# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Guardwords workflow steps with local mirror and queue fixtures."""

import os
import subprocess
from itertools import product
from pathlib import Path

import pytest
import yaml


WORKFLOW = Path(__file__).resolve().parents[3] / ".github/workflows/guardwords-check.yml"
JOBS = yaml.safe_load(WORKFLOW.read_text())["jobs"]
HEAD, BASE, QUEUE_HEAD, QUEUE_BASE = (char * 40 for char in "abcd")


@pytest.mark.parametrize(
    ("queue", "override", "expected"),
    [
        (False, {}, f"base_sha={BASE}\npr_number=42\n"),
        (True, {}, f"base_sha={QUEUE_BASE}\npr_number=0\n"),
        (False, {"GITHUB_SHA": QUEUE_HEAD}, ""),
        (True, {"APPROVED_HEAD": BASE}, ""),
        (True, {"PR_TARGET": "release"}, ""),
        (True, {"QUEUE_BASE_SHA": ""}, ""),
        (True, {"QUEUE_HEAD_SHA": HEAD}, ""),
        (True, {"GITHUB_REF_NAME": "other-branch"}, ""),
    ],
)
def test_verified_range(tmp_path: Path, queue: bool, override: dict[str, str], expected: str) -> None:
    """Only a verified mirror or merge-group event can supply a scan range."""
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/bin/sh\n"
        'case "$2" in\n'
        '  repos/NVIDIA-NeMo/Gym/pulls/42) printf "%s\\t%s\\t%s\\n" "$PR_TARGET" "$PR_BASE" "$PR_HEAD" ;;\n'
        '  repos/NVIDIA-NeMo/Gym/git/ref/heads/pull-request/42) echo "$APPROVED_HEAD" ;;\n'
        "  *) exit 1 ;;\nesac\n"
    )
    gh.chmod(0o755)
    output = tmp_path / "outputs"
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.defpath}",
        "GITHUB_REPOSITORY": "NVIDIA-NeMo/Gym",
        "GITHUB_EVENT_NAME": "merge_group" if queue else "push",
        "GITHUB_REF_NAME": f"gh-readonly-queue/main/pr-42-{QUEUE_BASE}" if queue else "pull-request/42",
        "GITHUB_SHA": QUEUE_HEAD if queue else HEAD,
        "GITHUB_OUTPUT": str(output),
        "QUEUE_BASE_REF": "refs/heads/main",
        "QUEUE_BASE_SHA": QUEUE_BASE,
        "QUEUE_HEAD_SHA": QUEUE_HEAD,
        "PR_TARGET": "main",
        "PR_BASE": BASE,
        "PR_HEAD": HEAD,
        "APPROVED_HEAD": HEAD,
        **override,
    }
    script = JOBS["pr_info"]["steps"][0]["run"]
    result = subprocess.run(["bash", "-eo", "pipefail", "-c", script], env=env, capture_output=True, text=True)
    assert (result.returncode == 0) == bool(expected), result.stderr
    assert (output.read_text() if output.exists() else "") == expected


@pytest.mark.parametrize(("verification", "scan"), product(("success", "failure", "skipped", "cancelled"), repeat=2))
def test_required_result(verification: str, scan: str) -> None:
    """The required job runs after any conclusion and passes only two successes."""
    job = JOBS["guardwords-required"]
    assert job["needs"] == ["pr_info", "guardwords-check"]
    assert job["if"] == "${{ always() }}"
    result = subprocess.run(
        ["bash", "-e", "-c", job["steps"][0]["run"]], env={"VERIFICATION": verification, "SCAN": scan}
    )
    assert (result.returncode == 0) == (verification == scan == "success")
