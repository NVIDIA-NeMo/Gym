# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the Cookbook recipes workflow: credentials, the non-blocking gate, the recipe-test step, time limits, and
that the cookbook README matches."""

import os
import shutil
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
PASSES = "def test_recipe():\n    assert True\n"
FAILS = "def test_recipe():\n    assert False\n"
# The skip the README shows for a recipe that calls a hosted model.
SKIPS_WITHOUT_KEY = (
    "import os\n\nimport pytest\n\n"
    'pytestmark = pytest.mark.skipif(not os.environ.get("NVIDIA_INFERENCE_KEY"), reason="needs a hosted-model key")\n\n\n'
    "def test_recipe():\n    assert False\n"
)


def _jobs() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def _step(job: str, name: str) -> dict:
    (step,) = (step for step in _jobs()[job]["steps"] if step.get("name") == name)
    return step


def _pull_request_check_names() -> list[str]:
    return [job["name"] for name, job in _jobs().items() if name != "notify-failure"]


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
    unlabelled = [name for name in _pull_request_check_names() if "(non-blocking)" not in name]
    assert not unlabelled, f"{WORKFLOW.name} checks without '(non-blocking)' in their name: {unlabelled}"


def test_readme_names_every_pull_request_check() -> None:
    readme = README.read_text()
    missing = [name for name in _pull_request_check_names() if name not in readme]
    assert not missing, f"{README.name} does not name these cookbook checks: {missing}"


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
    (step,) = _jobs()["cookbook-gate"]["steps"]
    result = subprocess.run(
        [*BASH, step["run"]],
        capture_output=True,
        text=True,
        env={**os.environ, "CHANGES": changes, "VALIDATE": validate},
    )

    assert (result.returncode == 0) is passes, (result.stdout, result.stderr)


def test_cookbook_gate_runs_after_both_jobs_whatever_their_result() -> None:
    # Without always(), GitHub skips the gate when validate fails or is skipped, and a skipped gate reads as passing.
    gate = _jobs()["cookbook-gate"]
    (step,) = gate["steps"]
    assert set(gate["needs"]) == {"changes", "validate"}
    assert gate["if"] == "always() && !cancelled()"
    assert step["env"] == {"CHANGES": "${{ needs.changes.result }}", "VALIDATE": "${{ needs.validate.result }}"}


def test_validate_steps_time_out_before_the_job_does() -> None:
    # A step timeout fails the job and names the step; the job timeout only cancels it.
    validate = _jobs()["validate"]
    limits = {step["name"]: step.get("timeout-minutes") for step in validate["steps"] if "run" in step}
    unbounded = [name for name, limit in limits.items() if not limit]
    assert not unbounded, f"validate steps without timeout-minutes: {unbounded}"
    assert sum(limits.values()) < validate["timeout-minutes"], limits


def test_readme_states_the_recipe_time_limits() -> None:
    readme = README.read_text()
    tests = _step("validate", "Run recipe tests")
    solutions = _step("validate", "Play reference solutions")
    expected = [
        f"all recipe tests share a {tests['timeout-minutes']}-minute limit",
        f"all task recipes a {solutions['timeout-minutes']}-minute limit",
    ]
    assert 'timeout 5m pytest "$test"' in tests["run"]
    expected.append("each recipe test has a 5-minute limit")
    missing = [phrase for phrase in expected if phrase not in readme]
    assert not missing, f"{README.name} does not state: {missing}"


def test_only_the_nightly_run_gets_the_hosted_model_key() -> None:
    # A pull-request run executes pull-request code, so no step may hand it the key.
    workflow = WORKFLOW.read_text()
    step = _step("validate", "Run recipe tests")
    for name in ("NVIDIA_INFERENCE_KEY", "NVIDIA_INFERENCE_URL"):
        assert step["env"][name] == f"${{{{ github.event_name == 'schedule' && secrets.{name} || '' }}}}"
        assert workflow.count(f"secrets.{name}") == 1


@pytest.mark.skipif(shutil.which("timeout") is None, reason="the step uses coreutils timeout")
@pytest.mark.parametrize(
    ("recipes", "failing"),
    [
        ({}, []),
        # Two files with the same name: one pytest run for both stops with "import file mismatch".
        ({"a/one": PASSES, "b/two": PASSES}, []),
        # A pull request run has no hosted-model key, so the README's skip must count as a pass.
        ({"a/one": SKIPS_WITHOUT_KEY}, []),
        # Every failure is named, and the recipes after a failure still run.
        (
            {"a/one": FAILS, "a/two": PASSES, "b/three": FAILS},
            ["cookbook/a/one/test_recipe.py", "cookbook/b/three/test_recipe.py"],
        ),
    ],
)
def test_recipe_tests_step_runs_each_file_and_names_failures(
    tmp_path: Path, recipes: dict[str, str], failing: list[str]
) -> None:
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "activate").write_text("")
    # Its own pytest.ini and no inherited options, so the inner runs do not depend on how this run was started.
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    for recipe, content in recipes.items():
        folder = tmp_path / "cookbook" / recipe
        folder.mkdir(parents=True)
        (folder / "test_recipe.py").write_text(content)
    env = {key: value for key, value in os.environ.items() if key not in ("PYTEST_ADDOPTS", "NVIDIA_INFERENCE_KEY")}
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"

    result = subprocess.run(
        [*BASH, _step("validate", "Run recipe tests")["run"]], cwd=tmp_path, capture_output=True, text=True, env=env
    )

    assert (result.returncode == 0) is (not failing), (result.stdout, result.stderr)
    # One pytest session per recipe: the files after a failure still ran.
    assert result.stdout.count("test session starts") == len(recipes)
    if failing:
        assert f"::error::Recipe tests failed: {' '.join(failing)}" in result.stdout
