# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the rollout health version without importing Gym or installing its dependencies."""

import ast
import os
import re
import subprocess


REPORT = "nemo_gym/rollouts/rollout_health.py"
CHECKS = ":(glob)nemo_gym/rollouts/health/**/*.py"
SKIP_LABEL = "health-version-skip"


def _version(revision: str) -> tuple[int, int] | None:
    source = subprocess.check_output(["git", "show", f"{revision}:{REPORT}"])
    values = [
        node.value
        for node in ast.parse(source).body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name) and target.id == "HEALTH_CHECK_VERSION"
    ]
    if not values:
        return None
    match values:
        case [ast.Constant(value=str(version))] if re.fullmatch(r"[1-9][0-9]*\.(0|[1-9][0-9]*)", version):
            major, minor = version.split(".")
            return int(major), int(minor)
    raise SystemExit(f'{REPORT} must define HEALTH_CHECK_VERSION once as a major.minor string, e.g. "1.0".')


def _skip_requested() -> bool:
    # Read live labels on reruns too. A merge group has no pull_request payload.
    number = os.environ.get("PR_NUMBER")
    if not number:
        match = re.search(r"/pr-([0-9]+)-", os.environ["GITHUB_REF"])
        if not match:
            raise SystemExit("Cannot identify the queued PR to check its health version label.")
        number = match[1]
    labels = subprocess.check_output(
        ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/pulls/{number}", "--jq", ".labels[].name"],
        text=True,
    )
    return SKIP_LABEL in labels.splitlines()


def check_health_version(base: str, head: str) -> None:
    """Require a numeric increase for changes to health implementation files, including moves and deletions."""
    changed = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", base, head, "--", REPORT, CHECKS])
    if not changed:
        return
    before, after = _version(base), _version(head)
    if after is None:
        raise SystemExit(f"Missing HEALTH_CHECK_VERSION in {REPORT}.")
    if before is None or after > before:
        return
    current = f"{before[0]}.{before[1]}"
    if after < before:
        raise SystemExit(f"HEALTH_CHECK_VERSION cannot decrease from {current}.")
    if not _skip_requested():
        raise SystemExit(
            f"Rollout health changed. Bump HEALTH_CHECK_VERSION above {current} in {REPORT}. "
            f"For a refactor that preserves results, apply the {SKIP_LABEL} label."
        )
    print(f"Keeping health check version {current} under {SKIP_LABEL}.")


if __name__ == "__main__":
    # Compare the tested merge with its first parent, including only this PR's contribution in the queue.
    check_health_version("HEAD^1", "HEAD")
