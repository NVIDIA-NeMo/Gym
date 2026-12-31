# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report the dispatched Fern docs preview on the pull request commit it built."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
HEAD_SHA = "a" * 40


def preview_jobs() -> dict:
    """Return the jobs of the Fern docs preview workflow."""
    return yaml.safe_load((ROOT / ".github/workflows/fern-docs-preview.yml").read_text())["jobs"]


def run_step(tmp_path: Path, step: dict, env: dict[str, str]) -> tuple[subprocess.CompletedProcess, str, str]:
    """Run one workflow step against a gh stub that records its arguments; return the result, outputs and calls."""
    gh = tmp_path / "gh"
    gh.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$GH_CALLS"\n')
    gh.chmod(0o755)
    output = tmp_path / "output"
    calls = tmp_path / "calls"
    output.touch()
    calls.touch()
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "GH_CALLS": str(calls),
            "GITHUB_OUTPUT": str(output),
            **env,
        },
        capture_output=True,
        text=True,
    )
    return result, output.read_text(), calls.read_text()


def test_report_job_posts_one_status_on_the_validated_commit():
    jobs = preview_jobs()
    report = jobs["report"]
    assert report["needs"] == ["changed-files", "preview"]
    assert report["if"] == "always() && needs.changed-files.outputs.inputs-valid == 'true'"
    assert report["permissions"] == {"statuses": "write"}
    assert jobs["changed-files"]["outputs"]["inputs-valid"] == "${{ steps.inputs.outputs.valid }}"
    (step,) = report["steps"]
    assert step["env"]["HEAD_SHA"] == "${{ inputs.sha }}"
    assert step["env"]["CONTEXT"] == "${{ github.workflow }}"
    assert " ".join(step["env"]["STATE"].split()) == (
        "${{ contains(needs.*.result, 'cancelled') && 'error' "
        "|| contains(needs.*.result, 'failure') && 'failure' || 'success' }}"
    )
    assert "${{" not in step["run"]
    changed = next(s for s in jobs["changed-files"]["steps"] if s.get("id") == "changed-files")
    assert ".github/workflows/fern-docs-preview.yml" not in changed["with"]["files_yaml"]


@pytest.mark.parametrize(
    ("pr_number", "sha", "valid"),
    [("7747", HEAD_SHA, True), ("0", HEAD_SHA, False), ("7747", "A" * 40, False), ("7747", "a" * 39, False)],
)
def test_only_validated_inputs_enable_the_report(tmp_path, pr_number, sha, valid):
    validate = next(s for s in preview_jobs()["changed-files"]["steps"] if s.get("id") == "inputs")
    result, output, _ = run_step(tmp_path, validate, {"PR_NUMBER": pr_number, "HEAD_SHA": sha})

    assert (result.returncode == 0) == valid
    assert output == ("valid=true\n" if valid else "")


@pytest.mark.parametrize("state", ["success", "failure", "error"])
def test_report_posts_the_state_to_the_commit_status_api(tmp_path, state):
    (step,) = preview_jobs()["report"]["steps"]
    result, _, calls = run_step(
        tmp_path,
        step,
        {
            "GH_TOKEN": "token",
            "HEAD_SHA": HEAD_SHA,
            "CONTEXT": "Preview Fern Docs",
            "STATE": state,
            "GITHUB_REPOSITORY": "NVIDIA-NeMo/Gym",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_RUN_ID": "42",
        },
    )

    assert result.returncode == 0, result.stderr
    assert calls == (
        f"api --silent repos/NVIDIA-NeMo/Gym/statuses/{HEAD_SHA} -f state={state} -f context=Preview Fern Docs "
        "-f target_url=https://github.com/NVIDIA-NeMo/Gym/actions/runs/42\n"
    )
