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
MOTION_FAMILY = ("framer-motion", "motion-dom", "motion-utils")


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
    # npm does not record overrides in the lock root, so check their effect: exactly one copy of each overridden
    # package.
    # An exact override pins that version, a caret override is a floor for a transitive dependency, and "$name" ties
    # the override to that direct dependency.
    for name, version in manifest.get("overrides", {}).items():
        assert isinstance(version, str), f"unsupported override spec {name}={version!r}"
        copies = {
            path: entry["version"]
            for path, entry in lock["packages"].items()
            if path == f"node_modules/{name}" or path.endswith(f"/node_modules/{name}")
        }
        assert list(copies) == [f"node_modules/{name}"], f"override {name} not applied: {copies}"
        resolved = copies[f"node_modules/{name}"]
        if version.startswith("$"):
            assert version[1:] in manifest["dependencies"], f"override {name}={version} names no direct dependency"
        elif version.startswith("^"):
            assert _in_caret_range(version, resolved), f"override {name}={version} not applied: {copies}"
        else:
            assert resolved == version, f"override {name}={version} not applied: {copies}"
    # framer-motion requires motion-dom and motion-utils at its own version; the overrides must not fall behind it.
    motion = {name: lock["packages"][f"node_modules/{name}"]["version"] for name in MOTION_FAMILY}
    assert len(set(motion.values())) == 1, f"motion packages out of step: {motion}"
    # The image build runs npm ci against the public registry only.
    hosts = {entry["resolved"].split("/")[2] for entry in lock["packages"].values() if "resolved" in entry}
    assert hosts == {"registry.npmjs.org"}, f"lock resolves from {hosts}"


@pytest.mark.parametrize(
    ("spec", "version", "expected"),
    [
        ("^1.2.3", "1.2.3", True),
        ("^1.2.3", "1.9.0", True),
        ("^1.2.3", "1.2.2", False),
        ("^1.2.3", "2.0.0", False),
        ("^0.534.0", "0.534.2", True),
        ("^0.534.0", "0.535.0", False),
        ("^0.0.3", "0.0.3", True),
        ("^0.0.3", "0.0.4", False),
    ],
)
def test_in_caret_range(spec: str, version: str, expected: bool) -> None:
    assert _in_caret_range(spec, version) is expected
