# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both image builds and their verifiers must agree on the serializer substitution."""

import importlib.util
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distributions
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from packaging.markers import default_environment


ROOT = Path(__file__).resolve().parents[3]
DEFINITIONS = [
    ROOT / "resources_servers/gdpval/containers/Dockerfile",
    ROOT / "nemotron_recipes/lightning-3.5/instruct/gym/gdpval/sandbox/gdpval.def",
]


@pytest.fixture(params=DEFINITIONS, ids=["docker", "apptainer"])
def definition(request: pytest.FixtureRequest) -> Path:
    return request.param


@pytest.fixture
def verifier(definition: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("gdpval_verifier", definition.parent / "verify_gdpval_sandbox.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["amd64", "arm64"])
def manifests(
    definition: Path,
    verifier: ModuleType,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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


def _install_metadata(path: Path, name: str, *, version: str = "1.0", requires: tuple[str, ...] = ()) -> None:
    directory = path / f"{name}-{version}.dist-info"
    directory.mkdir()
    (directory / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        + "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    )


@pytest.fixture
def installed_metadata(verifier: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(verifier, "distributions", lambda: distributions(path=[str(tmp_path)]))
    monkeypatch.setattr(verifier, "PYTHON_OVERRIDES", tmp_path / "python_overrides.txt")
    return tmp_path


@pytest.mark.parametrize(
    "problem", [None, "missing-dependency", "wrong-version", "missing-shim", "inactive-shim", "upstream-installed"]
)
def test_dependency_check_only_allows_the_active_serializer_substitution(
    verifier: ModuleType, installed_metadata: Path, monkeypatch: pytest.MonkeyPatch, problem: str | None
) -> None:
    requirements = ("orjson>=3.11.6", "present-package>=2")
    if problem in {"missing-dependency", "wrong-version"}:
        requirements += ("other-package>=2",)
    _install_metadata(installed_metadata, "consumer", requires=requirements)
    _install_metadata(installed_metadata, "present_package", version="2.0")
    _install_metadata(installed_metadata, "meteorjson", version="3.13.0")
    if problem != "missing-shim":
        _install_metadata(installed_metadata, "meteorjson-orjson", version="0.1.0")
    if problem == "wrong-version":
        _install_metadata(installed_metadata, "other_package", version="1.0")
    if problem == "inactive-shim":
        monkeypatch.setitem(sys.modules, "orjson", SimpleNamespace(dumps=None))
    if problem == "upstream-installed":
        _install_metadata(installed_metadata, "orjson", version="3.13.0")

    monkeypatch.setattr(sys, "argv", [verifier.__file__, "--dependencies-only"])
    assert verifier.main() == (0 if problem is None else 1)


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_dependency_check_evaluates_the_build_architectures_markers(
    verifier: ModuleType, installed_metadata: Path, monkeypatch: pytest.MonkeyPatch, machine: str
) -> None:
    _install_metadata(installed_metadata, "consumer", requires=('arm-only; platform_machine == "aarch64"',))
    environment = default_environment() | {"platform_machine": machine}
    monkeypatch.setattr("packaging.markers.default_environment", lambda: environment)

    report = verifier.Report()
    verifier.check_dependencies(report)
    assert bool(report.failures) == (machine == "aarch64"), report.failures


def test_both_builds_run_dependency_validation_after_installation(definition: Path) -> None:
    text = definition.read_text()
    install = text.index('$PIP --no-deps -r "$EFFECTIVE"')
    check = text.index("python /opt/gdpval/verify_gdpval_sandbox.py --dependencies-only")
    assert install < check


def test_dependency_check_uses_the_first_distribution_on_the_search_path(
    verifier: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preferred, fallback = tmp_path / "preferred", tmp_path / "fallback"
    preferred.mkdir()
    fallback.mkdir()
    _install_metadata(preferred, "consumer", requires=("other-package>=2",))
    _install_metadata(preferred, "other_package", version="2.0")
    _install_metadata(fallback, "other_package", version="1.0")
    monkeypatch.setattr(verifier, "distributions", lambda: distributions(path=[str(preferred), str(fallback)]))

    report = verifier.Report()
    verifier.check_dependencies(report)
    assert not report.failures


@pytest.mark.parametrize(
    ("consumer", "consumer_version", "pillow_version", "override", "accepted"),
    [
        ("moviepy", "2.2.1", "13.0.0", "pillow==13.0.0", True),
        ("moviepy", "2.2.1", "13.0.0", None, False),
        ("moviepy", "2.2.1", "13.0.0", "pillow==12.3.0", False),
        ("moviepy", "2.2.1", "13.1.0", "pillow==13.0.0", False),
        ("moviepy", "2.3.0", "13.0.0", "pillow==13.0.0", False),
        ("other-consumer", "2.2.1", "13.0.0", "pillow==13.0.0", False),
    ],
)
def test_dependency_check_limits_the_pillow_override(
    verifier: ModuleType,
    installed_metadata: Path,
    consumer: str,
    consumer_version: str,
    pillow_version: str,
    override: str | None,
    accepted: bool,
) -> None:
    _install_metadata(installed_metadata, consumer, version=consumer_version, requires=("pillow>=9.2.0,<12.0",))
    _install_metadata(installed_metadata, "pillow", version=pillow_version)
    if override is not None:
        verifier.PYTHON_OVERRIDES.write_text(override + "\n")

    report = verifier.Report()
    verifier.check_dependencies(report)
    assert bool(report.failures) == (not accepted), report.failures
    if accepted:
        assert any("MoviePy 2.2.1" in warning for warning in report.warnings)


def test_dependency_check_rejects_a_different_moviepy_pillow_constraint(
    verifier: ModuleType, installed_metadata: Path
) -> None:
    _install_metadata(installed_metadata, "moviepy", version="2.2.1", requires=("pillow>=14",))
    _install_metadata(installed_metadata, "pillow", version="13.0.0")
    verifier.PYTHON_OVERRIDES.write_text("pillow==13.0.0\n")

    report = verifier.Report()
    verifier.check_dependencies(report)
    assert report.failures
