# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the Cookbook recipes workflow: no GitHub token where pull-request code can read it, and a non-blocking gate."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github/workflows/cookbook.yml"
README = ROOT / "cookbook/README.md"
# GitHub runs `shell: bash` steps with these options.
BASH = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]


def test_every_checkout_drops_its_credentials() -> None:
    # The jobs run pull-request code (setup scripts, recipe tests, gym servers) after checkout, so a token that
    # actions/checkout persisted in .git/config would be readable by that code.
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    checkouts = [
        (name, step)
        for name, job in jobs.items()
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert checkouts, f"{WORKFLOW.name} has no checkout step"
    persisting = [name for name, step in checkouts if (step.get("with") or {}).get("persist-credentials") is not False]
    assert not persisting, f"{WORKFLOW.name} jobs keep checkout credentials: {persisting}"


def test_pull_request_checks_say_they_are_non_blocking() -> None:
    # A red cookbook check must not read as a merge blocker, so every job a pull request runs carries the label.
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    unlabelled = [
        name for name, job in jobs.items() if name != "notify-failure" and "(non-blocking)" not in job["name"]
    ]
    assert not unlabelled, f"{WORKFLOW.name} jobs without '(non-blocking)' in their name: {unlabelled}"


@pytest.mark.parametrize(
    ("changes", "validate", "passes"),
    [
        ("success", "success", True),
        ("success", "skipped", True),
        ("success", "failure", False),
        ("success", "cancelled", False),
        ("failure", "skipped", False),
        ("cancelled", "skipped", False),
    ],
)
def test_cookbook_gate_passes_only_when_recipes_passed_or_did_not_run(
    changes: str, validate: str, passes: bool
) -> None:
    gate = yaml.safe_load(WORKFLOW.read_text())["jobs"]["cookbook-gate"]
    (step,) = gate["steps"]
    result = subprocess.run(
        [*BASH, step["run"]],
        capture_output=True,
        text=True,
        env={**os.environ, "CHANGES": changes, "VALIDATE": validate},
    )

    assert (result.returncode == 0) is passes, (result.stdout, result.stderr)


def test_cookbook_gate_runs_after_both_jobs_whatever_their_result() -> None:
    # Without always(), GitHub skips the gate when validate fails or is skipped, and a skipped gate reads as passing.
    gate = yaml.safe_load(WORKFLOW.read_text())["jobs"]["cookbook-gate"]
    (step,) = gate["steps"]
    assert set(gate["needs"]) == {"changes", "validate"}
    assert gate["if"] == "always() && !cancelled()"
    assert step["env"] == {"CHANGES": "${{ needs.changes.result }}", "VALIDATE": "${{ needs.validate.result }}"}


def test_recipe_steps_time_out_before_the_job_does() -> None:
    # A step timeout fails the job and names the step; the job timeout only cancels it.
    validate = yaml.safe_load(WORKFLOW.read_text())["jobs"]["validate"]
    limits = {step["name"]: step.get("timeout-minutes") for step in validate["steps"]}
    solutions, tests = limits["Play reference solutions"], limits["Run recipe tests"]
    assert solutions and tests
    assert solutions + tests < validate["timeout-minutes"]
    readme = README.read_text()
    assert f"a {tests}-minute limit" in readme and f"a {solutions}-minute limit" in readme


def test_readme_names_every_pull_request_check() -> None:
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    readme = README.read_text()
    missing = [job["name"] for name, job in jobs.items() if name != "notify-failure" and job["name"] not in readme]
    assert not missing, f"{README.name} does not name these cookbook checks: {missing}"


@pytest.mark.parametrize(
    ("recipes", "failing"),
    [
        ({}, []),
        # Two files with the same name: one pytest run for both stops with "import file mismatch".
        ({"a/one": "assert True", "b/two": "assert True"}, []),
        (
            {"a/one": "assert True", "a/two": "assert False", "b/three": "assert True"},
            ["cookbook/a/two/test_recipe.py"],
        ),
    ],
)
def test_recipe_tests_step_runs_each_file_and_names_failures(
    tmp_path: Path, recipes: dict[str, str], failing: list[str]
) -> None:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["validate"]["steps"]
    (step,) = (step for step in steps if step.get("name") == "Run recipe tests")
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "activate").write_text("")
    for recipe, body in recipes.items():
        folder = tmp_path / "cookbook" / recipe
        folder.mkdir(parents=True)
        (folder / "test_recipe.py").write_text(f"def test_recipe():\n    {body}\n")

    result = subprocess.run(
        [*BASH, step["run"]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"},
    )

    assert (result.returncode == 0) is (not failing), (result.stdout, result.stderr)
    assert "import file mismatch" not in result.stdout + result.stderr
    for path in failing:
        assert f"::error::Recipe tests failed: {path}" in result.stdout


def test_only_the_nightly_run_gets_the_hosted_model_key() -> None:
    # A pull-request run executes pull-request code, so no step may hand it the key.
    workflow = WORKFLOW.read_text()
    steps = yaml.safe_load(workflow)["jobs"]["validate"]["steps"]
    (step,) = (step for step in steps if step.get("name") == "Run recipe tests")
    for name in ("NVIDIA_INFERENCE_KEY", "NVIDIA_INFERENCE_URL"):
        assert step["env"][name] == f"${{{{ github.event_name == 'schedule' && secrets.{name} || '' }}}}"
        assert workflow.count(f"secrets.{name}") == 1
