# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the Cookbook recipes workflow: no GitHub token where pull-request code can read it, and a non-blocking gate."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github/workflows/cookbook.yml"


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
    ],
)
def test_cookbook_gate_passes_only_when_recipes_passed_or_did_not_run(
    changes: str, validate: str, passes: bool
) -> None:
    gate = yaml.safe_load(WORKFLOW.read_text())["jobs"]["cookbook-gate"]
    (step,) = gate["steps"]
    result = subprocess.run(
        ["bash", "-c", step["run"]],
        capture_output=True,
        text=True,
        env={**os.environ, "CHANGES": changes, "VALIDATE": validate},
    )

    assert set(gate["needs"]) == {"changes", "validate"}
    assert (result.returncode == 0) is passes, (result.stdout, result.stderr)
