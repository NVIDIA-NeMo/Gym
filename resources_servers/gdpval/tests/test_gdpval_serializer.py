# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both image builds and their verifiers must agree on the serializer substitution."""

import importlib.util
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[3]
DEFINITIONS = [
    ROOT / "resources_servers/gdpval/containers/Dockerfile",
    ROOT / "nemotron_recipes/lightning-3.5/instruct/gym/gdpval/sandbox/gdpval.def",
]


@pytest.fixture(params=DEFINITIONS, ids=["docker", "apptainer"])
def definition(request: pytest.FixtureRequest) -> Path:
    return request.param


@pytest.fixture(params=["amd64", "arm64"])
def manifests(
    definition: Path, request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ModuleType, dict[str, str]]:
    for original, staged in (
        ("gdpval_aa_v2_python_requirements.txt", "aa_v2_python_requirements.txt"),
        ("gdpval_aa_v2_arm64_exclusions.txt", "aa_v2_arm64_exclusions.txt"),
    ):
        shutil.copyfile(definition.parent / original, tmp_path / staged)

    # Run the actual build's filtering commands, stopping before package installation.
    text = definition.read_text()
    start = text.index('ARCH="$(dpkg --print-architecture)"')
    end = text.index('$PIP --no-deps -r "$EFFECTIVE"', start)
    script = (
        text[start:end]
        .replace("$(dpkg --print-architecture)", request.param)
        .replace("/opt/gdpval", str(tmp_path))
        .replace("/tmp/excl_names", str(tmp_path / "excl_names"))
        .replace("/tmp/gdpval_requirements.txt", str(tmp_path / "filtered.txt"))
    )
    subprocess.run(["bash", "-eu", "-c", script], check=True, capture_output=True, text=True)

    path = definition.parent / "verify_gdpval_sandbox.py"
    spec = importlib.util.spec_from_file_location("gdpval_verifier", path)
    assert spec is not None and spec.loader is not None
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    for name, filename in (
        ("PY_MANIFEST", "aa_v2_python_requirements.txt"),
        ("EFFECTIVE_MANIFEST", "effective_requirements.txt"),
        ("EXCLUDED_MANIFEST", "excluded_requirements.txt"),
        ("ARM64_EXCLUSIONS", "aa_v2_arm64_exclusions.txt"),
    ):
        monkeypatch.setattr(verifier, name, tmp_path / filename)
    versions = dict(pin.split("==", 1) for pin in verifier._read_pins(verifier.EFFECTIVE_MANIFEST))

    def installed_version(name: str) -> str:
        if name not in versions:
            raise PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(verifier, "version", installed_version)
    return verifier, versions


def test_built_manifests_pass_verification_without_upstream_orjson(
    manifests: tuple[ModuleType, dict[str, str]],
) -> None:
    verifier, versions = manifests
    assert "orjson" not in versions
    assert versions["meteorjson"] == "3.13.0"
    assert versions["meteorjson-orjson"] == "0.1.0"
    report = verifier.Report()
    verifier.check_pins(report)
    assert not report.failures


@pytest.mark.parametrize(
    "broken",
    ["missing-replacement", "wrong-version", "upstream-installed", "missing-exclusion", "unrelated-exclusion"],
)
def test_verifier_rejects_incomplete_or_unsafe_substitution(
    manifests: tuple[ModuleType, dict[str, str]], broken: str
) -> None:
    verifier, versions = manifests
    if broken == "missing-replacement":
        path = verifier.EFFECTIVE_MANIFEST
        path.write_text(path.read_text().replace("meteorjson-orjson==0.1.0\n", ""))
    elif broken == "wrong-version":
        versions["meteorjson"] = "3.12.0"
    elif broken == "upstream-installed":
        versions["orjson"] = "3.11.8"
    elif broken == "missing-exclusion":
        path = verifier.EXCLUDED_MANIFEST
        path.write_text(path.read_text().replace("orjson==3.11.8\n", ""))
    else:
        path = verifier.EXCLUDED_MANIFEST
        path.write_text(path.read_text() + "numpy==2.4.4\n")
    report = verifier.Report()
    verifier.check_pins(report)
    assert report.failures, f"verifier accepted {broken}"
