# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep the ui_generation_agentic stack lockfiles in step with the manifests embedded in their Dockerfiles."""

import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
DOCKER = ROOT / "resources_servers" / "ui_generation_agentic" / "docker"
# The manifest only exists as a heredoc in docker/<stack>.Dockerfile; docker/regen_locks.sh derives the lock from it.
HEREDOC = re.compile(r"<<'EOF' /app/package\.json\n(.*?)\nEOF\n", re.S)


def _in_caret_range(spec: str, version: str) -> bool:
    """Whether ``version`` satisfies the npm caret range ``spec`` (``^x.y.z``)."""
    floor = tuple(map(int, spec[1:].split(".")))
    resolved = tuple(map(int, version.split(".")))
    # Caret semantics: everything left of the first non-zero part of the floor must stay the same.
    fixed = next((i for i, part in enumerate(floor) if part), len(floor) - 1) + 1
    return resolved >= floor and resolved[:fixed] == floor[:fixed]


@pytest.mark.parametrize("stack", ["ui-next", "ui-vite"])
def test_lock_mirrors_dockerfile_manifest(stack: str) -> None:
    match = HEREDOC.search((DOCKER / f"{stack}.Dockerfile").read_text())
    assert match, f"{stack}.Dockerfile has no package.json heredoc"
    manifest = json.loads(match.group(1))
    lock = json.loads((DOCKER / stack / "package-lock.json").read_text())

    assert lock["lockfileVersion"] == 3
    assert lock["packages"][""]["dependencies"] == manifest["dependencies"]
    # Direct dependencies are caret floors; the lock pins the exact tree, so each hoisted copy must satisfy its floor.
    for name, spec in manifest["dependencies"].items():
        assert re.fullmatch(r"\^\d+\.\d+\.\d+", spec), f"{name} should be a caret floor, got {spec}"
        resolved = lock["packages"][f"node_modules/{name}"]["version"]
        assert _in_caret_range(spec, resolved), f"{name} resolved {resolved} outside {spec}"
    # npm does not record overrides in the lock root, so check their effect: exactly one copy of each overridden package.
    # An exact override pins that version, a caret override is a floor for a transitive dependency, and "$name" ties
    # the override to the direct dependency's floor.
    for name, version in manifest.get("overrides", {}).items():
        copies = {
            path: entry["version"]
            for path, entry in lock["packages"].items()
            if path == f"node_modules/{name}" or path.endswith(f"/node_modules/{name}")
        }
        assert list(copies) == [f"node_modules/{name}"], f"override {name} not applied: {copies}"
        resolved = copies[f"node_modules/{name}"]
        if version.startswith("^"):
            assert _in_caret_range(version, resolved), f"override {name}={version} not applied: {copies}"
        elif not version.startswith("$"):
            assert resolved == version, f"override {name}={version} not applied: {copies}"
