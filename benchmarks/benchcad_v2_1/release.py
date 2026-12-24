# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Release identity and input selection for BenchCAD 2.1 with OpenCode."""

import json
import re
import subprocess
from collections import Counter
from pathlib import Path


# The publisher fixed large customized verifier records after tagging 2.1.
REVISION = "e23766bdd033c802a5bb15eb972064d663ef726e"
DATA_REVISIONS = {
    "core": "4b6fe17f63ef46090e372120d5863bcb91bef9de",
    "public": "1ef73a9bb7410977c40bebf182c6016127982b3c",
}
SCORER_DIGEST = "c4799cc240612b038362efc5f649fc05e4bf1ce33babec46f1237092a9a7137d"
CASE_ID = re.compile(r"task[1-6]/case[0-9]+")


def checkout_revision(checkout: Path) -> str:
    """Return the exact publisher revision for the run's resume identity."""
    return subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()


def check_checkout(checkout: Path) -> Path:
    """Require a supported publisher checkout before executing its harness."""
    checkout = checkout.resolve()
    head = checkout_revision(checkout)
    if head != REVISION:
        raise ValueError(f"BenchCAD 2.1 requires {REVISION}, found {head} in {checkout}")
    status = subprocess.check_output(
        [
            "git",
            "-C",
            checkout,
            "status",
            "--porcelain",
            "--",
            "harness",
            "envs",
            "tools",
            "own_agent",
            "sandbox",
            "examples",
            "releases",
            "uv.lock",
            "pyproject.toml",
        ],
        text=True,
    )
    if status.strip():
        raise ValueError(f"BenchCAD release files have local changes in {checkout}")
    return checkout


def case_directory(root: Path, case_id: str) -> Path:
    """Return the publisher's directory for a task and case ID."""
    if not CASE_ID.fullmatch(case_id):
        raise ValueError(f"Invalid BenchCAD case ID: {case_id!r}")
    task, case = case_id.split("/")
    return root / task / "cases" / case


def cases_in(root: Path, *, split: str) -> list[str]:
    """Discover examples or validate the complete inventory of a released dataset."""
    ids = sorted(f"{path.parents[2].name}/{path.parent.name}" for path in root.glob("task*/cases/*/case.json"))
    if not ids or any(not CASE_ID.fullmatch(case) for case in ids):
        raise ValueError(f"No valid BenchCAD dataset in {root}")
    if split == "examples":
        if len(ids) != 9 or len({case.split("/")[0] for case in ids}) != 6:
            raise ValueError("Expected all nine shipped examples across six tasks")
        return ids
    if split not in DATA_REVISIONS:
        raise ValueError(f"Unknown BenchCAD split: {split}")
    info = json.loads((root / "dataset.json").read_text())
    if (info.get("name"), info.get("version"), info.get("scorer_digest")) != (
        f"benchcad-2.0-{split}",
        "1.0",
        SCORER_DIGEST,
    ):
        raise ValueError(f"Dataset identity or 2.1 scorer digest mismatch in {root}")
    counts = Counter(case.split("/")[0] for case in ids)
    if info.get("n_cases") != 100 or len(ids) != 100 or counts != info.get("case_counts"):
        raise ValueError(f"Incomplete {split} inventory: {len(ids)} cases in {root}")
    return ids


def example_pcb_score(*, split: str, status: str, reason: str, scorer: dict) -> float | None:
    """Expose the scorer's diagnostic for shipped PCB examples that predate Core's position-mode rule."""
    if (
        split == "examples"
        and status == "pending"
        and reason.startswith("T6 not in position mode")
        and scorer.get("correspondence_mode") == "legacy"
        and scorer.get("status") == "ok"
        and isinstance(scorer.get("score"), (float, int))
    ):
        return float(scorer["score"])
    return None
