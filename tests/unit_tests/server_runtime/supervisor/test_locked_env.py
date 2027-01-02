# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import configparser
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from email.message import Message
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import Mock

import pytest

from nemo_gym.cli import _locked_env


def _distribution(
    version: str, *, source: dict | None = None, extras: tuple[str, ...] = (), requires: tuple[str, ...] = ()
) -> Mock:
    metadata = Message()
    for extra in extras:
        metadata["Provides-Extra"] = extra
    return Mock(
        version=version,
        metadata=metadata,
        requires=requires,
        read_text=lambda _: json.dumps(source) if source else None,
    )


@pytest.fixture
def component_subprocess_coverage(tmp_path, monkeypatch):
    """Keep the core coverage policy when uv starts build workers in a component directory."""
    sources = os.environ.get("COV_CORE_SOURCE")
    if sources is None:
        return
    root = Path(__file__).resolve().parents[4]
    # pytest-cov passes relative --cov entries and a config-search sentinel to children.
    # A build worker changes cwd, so both sources and omit patterns need the parent's root.
    if sources != os.pathsep:
        monkeypatch.setenv(
            "COV_CORE_SOURCE",
            os.pathsep.join(
                str(Path(value).resolve()) if Path(value).is_dir() else value for value in sources.split(os.pathsep)
            ),
        )
    settings = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["coverage"]
    run = settings["run"]
    for option in ("omit", "include"):
        if option in run:
            run[option] = [str(root / value) if not value.startswith(("*", "?")) else value for value in run[option]]
    config = configparser.ConfigParser(interpolation=None)
    for section, options in settings.items():
        config[section] = {
            key: "\n".join(map(str, value)) if isinstance(value, list) else str(value)
            for key, value in options.items()
        }
    path = tmp_path / "subprocess.coveragerc"
    with path.open("w") as stream:
        config.write(stream)
    monkeypatch.setenv("COV_CORE_CONFIG", str(path))


@pytest.mark.parametrize("mirror", [False, True])
def test_real_component_parent_resolution_preserves_lock_and_manual_packages(
    tmp_path, monkeypatch, capsys, mirror, component_subprocess_coverage
):
    """Exercise actual compatibility installs and mirror URLs against Simple Agent."""
    project = Path(__file__).resolve().parents[4] / "responses_api_agents/simple_agent"
    original = (project / "uv.lock").read_bytes()
    wheel = tmp_path / "nemo_gym_lock_provider-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("lock_provider.py", "value = 42\n")
        metadata = "nemo_gym_lock_provider-1.0.dist-info/"
        archive.writestr(metadata + "METADATA", "Metadata-Version: 2.1\nName: nemo-gym-lock-provider\nVersion: 1.0\n")
        archive.writestr(metadata + "WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(metadata + "RECORD", "")
    server = ThreadingHTTPServer(("localhost", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    if mirror:
        # Use the endpoint the fixture actually bound, never a fixed port or a
        # second host declaration that could drift from the listening server.
        host, port = server.server_address
        monkeypatch.setenv("UV_INDEX_URL", f"http://{host}:{port}/")
        monkeypatch.setenv("UV_EXTRA_INDEX_URL", "https://pypi.org/simple/")
    venv = tmp_path / "component-venv"
    requirements = [f"nemo-gym-lock-provider @ {wheel.as_uri()}"]
    try:
        _locked_env.sync_environment(project, venv, sys.executable, requirements, [])
        manual = next((venv / "lib").glob("python*/site-packages")) / "manual_helper.py"
        manual.write_text("value = 7\n")
        _locked_env.sync_environment(project, venv, sys.executable, requirements, [])
        output = subprocess.check_output(
            [
                str(venv / "bin/python"),
                "-c",
                "import lock_provider, manual_helper; print(lock_provider.value, manual_helper.value)",
            ],
            text=True,
        )
        assert output.strip() == "42 7"
        assert (project / "uv.lock").read_bytes() == original
        assert (
            capsys.readouterr().err.count("Resolving component dependencies with inherited parent requirements.") == 1
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_parent_requirement_and_constraint_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    installed = {"openai": _distribution("2.44.0")}

    def distribution(name: str) -> Mock:
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(importlib.metadata, "distribution", distribution)
    _locked_env.check_parent_requirements(["openai==2.44.0"], ["ray==2.58.0"])
    with pytest.raises(RuntimeError, match="absent from the component lock"):
        _locked_env.check_parent_requirements(["missing==1"], [])
    with pytest.raises(RuntimeError, match="Parent requires openai==2.43.0"):
        _locked_env.check_parent_requirements(["openai==2.43.0"], [])
    installed["ray"] = _distribution("2.59.0")
    with pytest.raises(RuntimeError, match="Parent requires ray==2.58.0"):
        _locked_env.check_parent_requirements([], ["ray==2.58.0"])


def test_parent_source_and_extras_are_verified(monkeypatch: pytest.MonkeyPatch) -> None:
    source = {"url": "https://github.com/example/plugin.git", "vcs_info": {"commit_id": "abc123"}}
    installed = {
        "plugin": _distribution("1", source=source, extras=("sdk",), requires=('transport==2; extra == "sdk"',)),
        "transport": _distribution("1"),
    }
    monkeypatch.setattr(importlib.metadata, "distribution", installed.__getitem__)
    with pytest.raises(RuntimeError, match="Parent requires transport==2"):
        _locked_env.check_parent_requirements(["plugin[sdk] @ git+https://github.com/example/plugin.git@abc123"], [])
    installed["transport"] = _distribution("2")
    _locked_env.check_parent_requirements(["plugin[sdk] @ git+https://github.com/example/plugin.git@abc123"], [])
    with pytest.raises(RuntimeError, match="Parent source"):
        _locked_env.check_parent_requirements(["plugin @ git+https://github.com/example/plugin.git@other"], [])


def test_sync_uses_locked_project_and_exact_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "resources_servers/sample"
    project.mkdir(parents=True)
    (project / "pyproject.toml").write_text(
        '[project]\nname="sample"\nversion="0"\n[project.optional-dependencies]\ntelemetry=[]\n'
    )
    (project / "uv.lock").touch()
    venv = tmp_path / "external venv"
    run = Mock()
    monkeypatch.setattr(_locked_env.subprocess, "run", run)
    _locked_env.sync_environment(project, venv, "3.13", ["nemo-lens==1"], ["ray==2"], verbose=True)
    first, second = run.call_args_list
    assert first.args[0] == [
        "uv",
        "sync",
        "--locked",
        "--project",
        str(project),
        "--python",
        "3.13",
        "--no-dev",
        "--inexact",
        "--extra",
        "telemetry",
        "--verbose",
    ]
    assert first.kwargs["env"]["UV_PROJECT_ENVIRONMENT"] == str(venv)
    assert first.kwargs["check"] is True
    assert second.args[0][0] == str(venv / "bin/python")
    assert second.args[0][-4:] == ["--requirement", "nemo-lens==1", "--constraint", "ray==2"]
    assert second.kwargs["check"] is True


def test_sync_forwards_selected_component_extras(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="sample"\nversion="0"\n')
    (tmp_path / "uv.lock").touch()
    run = Mock()
    monkeypatch.setattr(_locked_env.subprocess, "run", run)
    _locked_env.sync_environment(tmp_path, tmp_path / ".venv", "3.13", [], [], extras=("lexmount",))
    assert run.call_args_list[0].args[0][-2:] == ["--extra", "lexmount"]
    assert "--inexact" in run.call_args_list[0].args[0]


def test_sync_failure_never_runs_parent_check_or_unlocked_fallback(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="sample"\nversion="0"\n')
    (tmp_path / "uv.lock").touch()
    run = Mock(side_effect=_locked_env.subprocess.CalledProcessError(1, ["uv", "sync"]))
    monkeypatch.setattr(_locked_env.subprocess, "run", run)
    with pytest.raises(_locked_env.subprocess.CalledProcessError):
        _locked_env.sync_environment(tmp_path, tmp_path / ".venv", "3.13", [], [])
    assert run.call_count == 2


def test_sync_retries_a_failed_locked_sync_once(tmp_path: Path, monkeypatch, capsys) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="sample"\nversion="0"\n')
    (tmp_path / "uv.lock").touch()
    for name in _locked_env.INDEX_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    run = Mock(side_effect=[_locked_env.subprocess.CalledProcessError(2, ["uv", "sync"]), Mock(), Mock()])
    monkeypatch.setattr(_locked_env.subprocess, "run", run)
    _locked_env.sync_environment(tmp_path, tmp_path / ".venv", "3.13", [], [])
    first, second, check = run.call_args_list
    assert first == second
    assert first.args[0][:3] == ["uv", "sync", "--locked"]
    assert first.kwargs["check"] is True
    assert check.args[0][-1] == "--check"
    assert "retrying once" in capsys.readouterr().err


def test_sync_retries_a_failed_mirror_sync_once(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="sample"\nversion="0"\n')
    (tmp_path / "uv.lock").touch()
    monkeypatch.setenv("UV_DEFAULT_INDEX", "https://mirror.example/simple")
    mirror = Mock(side_effect=[_locked_env.subprocess.CalledProcessError(2, ["uv", "venv"]), None])
    monkeypatch.setattr(_locked_env, "_sync_from_mirror", mirror)
    run = Mock()
    monkeypatch.setattr(_locked_env.subprocess, "run", run)
    _locked_env.sync_environment(tmp_path, tmp_path / ".venv", "3.13", [], [])
    assert mirror.call_count == 2
    assert mirror.call_args_list[0] == mirror.call_args_list[1]
    assert run.call_args.args[0][-1] == "--check"


@pytest.mark.parametrize("relative", ["resources_servers/sample", "benchmarks/indic/sample"])
@pytest.mark.parametrize("external", [False, True])
def test_wheel_project_restores_metadata_without_modifying_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str, external: bool
) -> None:
    import nemo_gym

    installed = tmp_path / "site-packages"
    package = installed / "nemo_gym"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    snapshot = package / "resources/locked_project"
    snapshot.mkdir(parents=True)
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        (snapshot / name).write_text(name)
    component_root = tmp_path / "plugins" if external else installed
    project = component_root / relative
    project.mkdir(parents=True)
    source = "/".join([".."] * len(Path(relative).parts))
    metadata = f'[tool.uv.sources]\n"nemo-gym" = {{path = "{source}", editable = true}}\n'
    (project / "pyproject.toml").write_text(metadata)
    for name in ("uv.lock", "app.py"):
        (project / name).write_text(name)
    monkeypatch.setattr(nemo_gym, "__file__", str(package / "__init__.py"))
    venv = tmp_path / "writable/sample/.venv"
    restored = _locked_env._wheel_project(project, venv)
    root = restored.parents[len(Path(relative).parts) - 1]
    assert (root / "pyproject.toml").read_text() == "pyproject.toml"
    assert (root / "nemo_gym").resolve() == package
    assert (restored / "uv.lock").read_bytes() == (project / "uv.lock").read_bytes()
    assert (restored / "app.py").resolve() == project / "app.py"
    assert not (installed / "pyproject.toml").exists()
    timestamps = {path: path.stat().st_mtime_ns for path in (root / "pyproject.toml", restored / "uv.lock")}
    assert _locked_env._wheel_project(project, venv) == restored
    assert timestamps == {path: path.stat().st_mtime_ns for path in timestamps}
    (project / "uv.lock").write_text("updated lock")
    _locked_env._wheel_project(project, venv)
    assert (restored / "uv.lock").read_text() == "updated lock"

    # Reusing the venv with a different installation must not retain links to the old one.
    replacement = tmp_path / "new-site-packages"
    shutil.copytree(installed, replacement)
    monkeypatch.setattr(nemo_gym, "__file__", str(replacement / "nemo_gym/__init__.py"))
    new_project = project if external else replacement / relative
    rebuilt = _locked_env._wheel_project(new_project, venv)
    assert (root / "nemo_gym").resolve() == replacement / "nemo_gym"
    assert (rebuilt / "app.py").resolve() == new_project / "app.py"
    assert (rebuilt / "pyproject.toml").read_text() == metadata


def test_real_uv_locked_sync_and_stale_lock_rejection(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    project = tmp_path / "project"
    project.mkdir()
    manifest = project / "pyproject.toml"
    manifest.write_text(
        '[project]\nname="locked-smoke"\nversion="0"\nrequires-python=">=3.13"\ndependencies=[]\n[tool.uv]\npackage=false\n[tool.uv.workspace]\nmembers=[]\n'
    )
    subprocess.run(["uv", "lock", "--project", str(project), "--python", sys.executable, "--offline"], check=True)
    lock_bytes = (project / "uv.lock").read_bytes()
    venv = tmp_path / "custom venv"
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "wrong-environment"))
    subprocess.run(
        ["uv", "sync", "--locked", "--offline", "--project", str(project), "--python", sys.executable],
        env=os.environ | {"UV_PROJECT_ENVIRONMENT": str(venv)},
        check=True,
    )
    assert (venv / "bin/python").exists()
    assert not (tmp_path / "wrong-environment").exists()
    assert not (project / ".venv").exists()
    assert (project / "uv.lock").read_bytes() == lock_bytes
    manifest.write_text(manifest.read_text().replace("dependencies=[]", 'dependencies=["nemo-gym-lock-missing==1"]'))
    result = subprocess.run(
        ["uv", "sync", "--locked", "--offline", "--project", str(project), "--python", sys.executable],
        env=os.environ | {"UV_PROJECT_ENVIRONMENT": str(venv)},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert (project / "uv.lock").read_bytes() == lock_bytes


def test_bixbench_mcp_uses_its_lock_without_mutating_scientific_kernels():
    root = Path(__file__).resolve().parents[4] / "benchmarks/bixbench_hypothesis"
    dockerfile = (root / "Dockerfile").read_text()
    assert "UV_PROJECT_ENVIRONMENT=/opt/envs/bbh-mcp uv sync --locked" in dockerfile
    assert "COPY pkgs/bbh-mcp /opt/bbh-mcp" in dockerfile
    assert 'uv pip install -p "${KERNEL_ENV_PATH}/bin/python" /pkgs/bbh-mcp' not in dockerfile
    setup = (root / "harbor/task-template/steps/rollout/workdir/setup.sh").read_text()
    assert '"${BBH_MCP_PYTHON}" -m bbh_mcp.server' in setup
    assert 'nohup env PATH="$(dirname "${BBH_MCP_PYTHON}"):${PATH}"' in setup


@pytest.mark.parametrize("failed_stage", ["sync", "parent_check"])
def test_main_preserves_command_failure_without_prescribing_a_lock_update(tmp_path, monkeypatch, capsys, failed_stage):
    project = tmp_path / "component"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname="sample"\nversion="0"\n')
    (project / "uv.lock").write_text("unchanged lock")
    venv = tmp_path / "venv"
    monkeypatch.setattr(
        _locked_env.sys,
        "argv",
        ["locked-env", "--project", str(project), "--venv", str(venv), "--python", "3.13"],
    )
    error = _locked_env.subprocess.CalledProcessError(1, ["uv", "sync", "--locked"])
    run = Mock(side_effect=[error, error] if failed_stage == "sync" else [Mock(), error])
    monkeypatch.setattr(_locked_env.subprocess, "run", run)

    with pytest.raises(SystemExit) as result:
        _locked_env.main()

    assert result.value.code == 1
    diagnostic = capsys.readouterr().err
    assert "Locked environment command failed:" in diagnostic
    assert "dependency access, cache, build, or lock errors" in diagnostic
    assert "only an inherited parent mismatch permits compatibility resolution" in diagnostic
    assert "Update and commit" not in diagnostic
    assert run.call_count == 2
    assert (project / "uv.lock").read_text() == "unchanged lock"


def test_main_parent_contract_failure_signals_compatibility_resolution(monkeypatch, capsys):
    monkeypatch.setattr(_locked_env.sys, "argv", ["locked-env", "--check", "--requirement", "openai==0"])
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _: _distribution("1"))

    with pytest.raises(SystemExit) as result:
        _locked_env.main()

    assert result.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "Parent requires openai==0, but the component installed openai==1" in diagnostic
    assert "Component requires parent compatibility resolution" in diagnostic
    assert "Update and commit" not in diagnostic


@pytest.mark.parametrize("url", ["file:///opt/source%20tree", "https://example.invalid/source.tar.gz"])
def test_source_matching_honors_pep610_subdirectory(url):
    metadata = {"url": url.replace("%20", " "), "subdirectory": "python/sdk"}
    assert _locked_env._source_matches(url + "#subdirectory=python%2Fsdk", metadata)
    assert not _locked_env._source_matches(url + "#subdirectory=other", metadata)
    assert not _locked_env._source_matches(url, metadata)
    assert not _locked_env._source_matches(url + "#subdirectory=python/sdk", {"url": metadata["url"]})
    assert _locked_env._source_matches(url, {"url": metadata["url"]})


@pytest.mark.parametrize("scheme", ["file", "https"])
def test_parent_source_checks_accept_matching_non_git_subdirectory_and_reject_skew(monkeypatch, scheme):
    url = "file:///opt/plugin" if scheme == "file" else "https://example.invalid/plugin.tar.gz"
    metadata = {"url": url, "subdirectory": "python"}
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _: _distribution("1", source=metadata))
    _locked_env.check_parent_requirements(["plugin @ " + url + "#subdirectory=python"], [])
    with pytest.raises(RuntimeError, match="Parent source"):
        _locked_env.check_parent_requirements(["plugin @ " + url + "#subdirectory=other"], [])


def test_git_source_subdirectory_matching_retains_exact_revision_checks():
    metadata = {
        "url": "https://github.com/example/plugin",
        "vcs_info": {"commit_id": "abc123"},
        "subdirectory": "python/sdk",
    }
    url = "git+https://github.com/example/plugin.git@abc123#subdirectory=python%2Fsdk"
    assert _locked_env._source_matches(url, metadata)
    assert not _locked_env._source_matches(url.replace("abc123", "other"), metadata)
    assert not _locked_env._source_matches(url.replace("python%2Fsdk", "other"), metadata)


def test_osworld_ray_lock_matches_parent_process_constraint() -> None:
    root = Path(__file__).resolve().parents[4]
    project = root / "responses_api_agents/osworld_agent"
    parent = tomllib.loads((root / "uv.lock").read_text())
    lock = tomllib.loads((project / "uv.lock").read_text())
    versions = {package["version"] for package in parent["package"] if package["name"] == "ray"}
    assert versions
    assert {package["version"] for package in lock["package"] if package["name"] == "ray"} == versions
    constraint = f"ray=={next(iter(versions))}"
    manifest = tomllib.loads((project / "pyproject.toml").read_text())
    config = tomllib.loads((project / "uv.toml").read_text())
    assert constraint not in manifest["tool"]["uv"]["constraint-dependencies"]
    assert constraint not in config["constraint-dependencies"]


@pytest.mark.parametrize("version", ["1.1.dev1", "1.1rc1"])
def test_parent_source_accepts_installed_prerelease_without_relaxing_bounds(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    source = {"url": "https://github.com/example/plugin.git", "vcs_info": {"commit_id": "abc123"}}
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _: _distribution(version, source=source))
    _locked_env.check_parent_requirements(["plugin @ git+https://github.com/example/plugin.git@abc123"], [])
    _locked_env.check_parent_requirements(["plugin>=1,<2"], [])
    with pytest.raises(RuntimeError, match="Parent source"):
        _locked_env.check_parent_requirements(["plugin @ git+https://github.com/example/plugin.git@other"], [])
    with pytest.raises(RuntimeError, match="Parent requires plugin>=2"):
        _locked_env.check_parent_requirements(["plugin>=2"], [])


def test_sibling_venvs_keep_independent_wheel_projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import nemo_gym

    restored = []
    for name in ("first", "second"):
        package = tmp_path / name / "site-packages/nemo_gym"
        snapshot = package / "resources/locked_project"
        snapshot.mkdir(parents=True)
        (package / "__init__.py").write_text(name)
        for filename in ("pyproject.toml", "README.md", "LICENSE"):
            (snapshot / filename).write_text(name)
        project = tmp_path / name / "plugins/resources_servers/sample"
        project.mkdir(parents=True)
        (project / "pyproject.toml").write_text('[tool.uv.sources]\n"nemo-gym" = {path = "../..", editable = true}\n')
        (project / "uv.lock").write_text(name)
        (project / "app.py").write_text(name)
        monkeypatch.setattr(nemo_gym, "__file__", str(package / "__init__.py"))
        destination = _locked_env._wheel_project(project, tmp_path / "cache" / name)
        restored.append((destination, package, name))

    for destination, package, name in restored:
        assert (destination / "uv.lock").read_text() == name
        assert (destination / "app.py").read_text() == name
        root = destination.parents[1]
        assert (root / "pyproject.toml").read_text() == name
        assert (root / "nemo_gym").resolve() == package
        assert (root / "nemo_gym/__init__.py").read_text() == name
    assert restored[0][0] != restored[1][0]


def test_environment_servers_retain_locked_local_gym_dependencies() -> None:
    root = Path(__file__).resolve().parents[4]
    servers = sorted((root / "environment_servers").glob("*/app.py"))
    assert servers
    for app in servers:
        project = app.parent
        manifest = tomllib.loads((project / "pyproject.toml").read_text())
        lock = tomllib.loads((project / "uv.lock").read_text())
        source = manifest["tool"]["uv"]["sources"]["nemo-gym"]
        assert source["editable"]
        assert (project / source["path"]).resolve() == root
        assert not (project / "requirements.txt").exists()
        packages = {package["name"]: package for package in lock["package"]}
        component = packages[manifest["project"]["name"]]
        assert component["source"] == {"virtual": "."}
        gym = next(dependency for dependency in component["dependencies"] if dependency["name"] == "nemo-gym")
        assert "dev" in gym["extra"]
        if project.name in ("harbor", "swe_together"):
            assert "sandbox" in gym["extra"]
            assert {"tenacity", "opensandbox", "daytona", "e2b", "boto3"} <= packages.keys()


@pytest.mark.parametrize(
    "component,extra,dependency,version",
    [
        ("resources_servers/genrm_eval", "dev", "json-repair==0.30.3", "0.30.3"),
        ("resources_servers/partner_if", "sandbox", "markdown-it-py>=3,<4", "3"),
        ("responses_api_agents/partner_if_dispatcher", "dev", None, None),
    ],
)
def test_imported_components_retain_managed_dependency_contracts(component, extra, dependency, version):
    root = Path(__file__).resolve().parents[4]
    project = root / component
    manifest = tomllib.loads((project / "pyproject.toml").read_text())
    lock = tomllib.loads((project / "uv.lock").read_text())
    source = manifest["tool"]["uv"]["sources"]["nemo-gym"]
    assert source["editable"]
    assert (project / source["path"]).resolve() == root
    assert not (project / "requirements.txt").exists()
    packages = {package["name"]: package for package in lock["package"]}
    component_package = packages[manifest["project"]["name"]]
    assert component_package["source"] == {"virtual": "."}
    gym = next(dependency for dependency in component_package["dependencies"] if dependency["name"] == "nemo-gym")
    assert "dev" in gym["extra"]
    assert extra in gym["extra"]
    if dependency is not None:
        assert dependency in manifest["project"]["dependencies"]
        package_name = "json-repair" if project.name == "genrm_eval" else "markdown-it-py"
        locked_version = packages[package_name]["version"]
        if package_name == "json-repair":
            assert locked_version == version
        else:
            assert locked_version.split(".")[0] == version
    if extra == "sandbox":
        assert {"tenacity", "opensandbox", "daytona", "e2b", "boto3"} <= packages.keys()


def test_mirror_sync_installs_index_pinned_packages_from_their_index(tmp_path, monkeypatch):
    """A package pinned to an explicit index installs from it while the caller sets a mirror index."""
    for index, name, version in [
        ("mirror", "nemo-gym-mirror-plain", "1.0"),
        ("mirror", "nemo-gym-mirror-pinned", "1.0"),
        ("cpu", "nemo-gym-mirror-pinned", "1.0+cpu"),
    ]:
        directory = tmp_path / index / name
        directory.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(directory / f"{name.replace('-', '_')}-{version}-py3-none-any.whl", "w") as archive:
            metadata = f"{name.replace('-', '_')}-{version}.dist-info/"
            archive.writestr(metadata + "METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
            archive.writestr(metadata + "WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            archive.writestr(metadata + "RECORD", "")
    server = ThreadingHTTPServer(("localhost", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname="mirror-smoke"\nversion="0"\nrequires-python=">=3.13"\ndependencies=["nemo-gym-mirror-plain", "nemo-gym-mirror-pinned", "packaging"]\n'
        "[tool.uv]\npackage=false\n"
        f'[[tool.uv.index]]\nname="mirror"\nurl="http://{host}:{port}/mirror/"\n'
        f'[[tool.uv.index]]\nname="cpu"\nurl="http://{host}:{port}/cpu/"\nexplicit=true\n'
        '[tool.uv.sources]\nnemo-gym-mirror-pinned={index="cpu"}\n'
    )
    venv = tmp_path / "venv"
    try:
        subprocess.run(["uv", "lock", "--project", str(project), "--python", sys.executable], check=True)
        # PyPI provides only pip for the venv seed and packaging for the parent-requirement check.
        monkeypatch.setenv("UV_INDEX_URL", f"http://{host}:{port}/mirror/")
        monkeypatch.setenv("UV_EXTRA_INDEX_URL", "https://pypi.org/simple/")
        _locked_env.sync_environment(project, venv, sys.executable, [], [])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    versions = subprocess.check_output(
        [
            str(venv / "bin/python"),
            "-c",
            "import importlib.metadata as m; print(*map(m.version, ['nemo-gym-mirror-plain', 'nemo-gym-mirror-pinned']))",
        ],
        text=True,
    )
    assert versions.split() == ["1.0", "1.0+cpu"]


@pytest.mark.parametrize("variable", ["UV_CONSTRAINT", "UV_OVERRIDE"])
def test_mirror_sync_installs_the_lock_despite_caller_constraints(tmp_path, monkeypatch, variable):
    """A caller's uv constraint or override file cannot move a lock installed through a mirror, as with uv sync."""
    directory = tmp_path / "mirror" / "nemo-gym-mirror-plain"
    directory.mkdir(parents=True)
    for version in ("1.0", "2.0"):
        with zipfile.ZipFile(directory / f"nemo_gym_mirror_plain-{version}-py3-none-any.whl", "w") as archive:
            metadata = f"nemo_gym_mirror_plain-{version}.dist-info/"
            archive.writestr(
                metadata + "METADATA", f"Metadata-Version: 2.1\nName: nemo-gym-mirror-plain\nVersion: {version}\n"
            )
            archive.writestr(metadata + "WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            archive.writestr(metadata + "RECORD", "")
    server = ThreadingHTTPServer(("localhost", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname="mirror-smoke"\nversion="0"\nrequires-python=">=3.13"\ndependencies=["nemo-gym-mirror-plain==1.0", "packaging"]\n'
        f'[tool.uv]\npackage=false\n[[tool.uv.index]]\nname="mirror"\nurl="http://{host}:{port}/mirror/"\n'
    )
    pin = tmp_path / "pin.txt"
    pin.write_text("nemo-gym-mirror-plain==2.0\n")
    venv = tmp_path / "venv"
    try:
        subprocess.run(["uv", "lock", "--project", str(project), "--python", sys.executable], check=True)
        monkeypatch.setenv("UV_INDEX_URL", f"http://{host}:{port}/mirror/")
        monkeypatch.setenv("UV_EXTRA_INDEX_URL", "https://pypi.org/simple/")
        monkeypatch.setenv(variable, str(pin))
        _locked_env.sync_environment(project, venv, sys.executable, [], [])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    version = subprocess.check_output(
        [str(venv / "bin/python"), "-c", "import importlib.metadata as m; print(m.version('nemo-gym-mirror-plain'))"],
        text=True,
    )
    assert version.strip() == "1.0"
