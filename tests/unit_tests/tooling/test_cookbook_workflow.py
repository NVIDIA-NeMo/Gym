# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that the Cookbook recipes workflow leaves no GitHub token where pull-request code can read it."""

from pathlib import Path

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
