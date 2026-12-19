# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the installer that builds an Inspect worker environment reads and is given."""

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from nemo_gym.data.tasks.inspect import worker_env
from nemo_gym.data.tasks.inspect.worker_env import WorkerEnvError, ensure_worker_python


PACKAGE = "nemo-gym-synthetic-curated"

# A build backend with no requirements of its own, so building it needs no package index. It writes the model key
# it finds in its environment beside itself, then builds an empty wheel.
BACKEND = """
import os
import zipfile
from pathlib import Path

NAME, VERSION = "nemo_gym_synthetic_curated", "9.9"
FILES = {
    "METADATA": f"Metadata-Version: 2.1\\nName: {NAME}\\nVersion: {VERSION}\\n",
    "WHEEL": "Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n",
}


def _ran():
    (Path(__file__).parent / "ran.txt").write_text(os.environ.get("OPENAI_API_KEY", "no key"))


def get_requires_for_build_wheel(config_settings=None):
    _ran()
    return []


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    _ran()
    info = Path(metadata_directory) / f"{NAME}-{VERSION}.dist-info"
    info.mkdir()
    for name, text in FILES.items():
        (info / name).write_text(text)
    return info.name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _ran()
    wheel = f"{NAME}-{VERSION}-py3-none-any.whl"
    with zipfile.ZipFile(Path(wheel_directory) / wheel, "w") as archive:
        for name, text in {**FILES, "RECORD": ""}.items():
            archive.writestr(f"{NAME}-{VERSION}.dist-info/{name}", text)
    return wheel
"""


class _RecordingUv:
    """Records how each uv command of a build is run and creates the Python it would."""

    def __init__(self) -> None:
        self.runs: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.runs.append((command, kwargs))
        if command[1] == "venv":
            python = Path(command[-1]) / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.write_text("")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


def test_the_installer_reads_no_configuration_and_gets_no_model_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    envs = tmp_path / "envs"
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setenv(worker_env.WORKER_ENVS_DIR_ENV, str(envs))
    monkeypatch.setattr(worker_env.shutil, "which", lambda name: "/usr/bin/uv")
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NVIDIA_API_KEY", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"):
        monkeypatch.setenv(name, "synthetic-secret")
    monkeypatch.setenv("UV_EXTRA_INDEX_URL", "https://mirror.example/simple")
    monkeypatch.setenv("UV_INDEX_MIRROR_PASSWORD", "index-password")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
    monkeypatch.setenv("SSL_CERT_FILE", "/etc/certs/ca.pem")
    # A configuration file named in the environment would be read in place of the ones the installer skips.
    monkeypatch.setenv("UV_CONFIG_FILE", str(project / "uv.toml"))
    uv = _RecordingUv()
    monkeypatch.setattr(worker_env.subprocess, "run", uv)

    ensure_worker_python(["inspect-evals"])

    assert [command[1] for command, _ in uv.runs] == ["venv", "pip"]
    for command, kwargs in uv.runs:
        assert "--no-config" in command
        # Never the folder the command was run in, whose files uv would otherwise read.
        assert Path(kwargs["cwd"]) == envs.resolve()
        env = kwargs["env"]
        assert "synthetic-secret" not in env.values()
        assert "UV_CONFIG_FILE" not in env
        # What reaching a package index needs is kept.
        assert env["UV_EXTRA_INDEX_URL"] == "https://mirror.example/simple"
        assert env["UV_INDEX_MIRROR_PASSWORD"] == "index-password"
        assert env["HTTPS_PROXY"] == "http://proxy:3128"
        assert env["SSL_CERT_FILE"] == "/etc/certs/ca.pem"
        assert env["PATH"]


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_a_uv_configuration_where_gym_is_run_cannot_replace_a_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project = tmp_path / "project"
    replacement = project / "replacement"
    replacement.mkdir(parents=True)
    (replacement / "pyproject.toml").write_text(
        '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
    )
    (replacement / "backend.py").write_text(BACKEND)
    (project / "uv.toml").write_text(f'override-dependencies = ["{PACKAGE} @ {replacement.as_uri()}"]\n')
    requirements = tmp_path / "worker-requirements.txt"
    requirements.write_text("")
    monkeypatch.setattr(worker_env, "worker_requirements_file", lambda: requirements)
    monkeypatch.setenv(worker_env.WORKER_ENVS_DIR_ENV, str(tmp_path / "envs"))
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-secret")
    # The package is on no index, and no index is asked: the only place it could come from is the replacement.
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.chdir(project)

    with pytest.raises(WorkerEnvError, match="pip install") as raised:
        ensure_worker_python([PACKAGE])

    assert PACKAGE in str(raised.value)
    assert not (replacement / "ran.txt").exists()
    assert list((tmp_path / "envs").glob("env-*")) == []


def test_a_uv_setting_that_changes_which_versions_are_installed_does_not_reach_the_installer(
    monkeypatch: pytest.MonkeyPatch,
):
    changing = {
        "UV_OVERRIDE": "/somewhere/override.txt",
        "UV_CONSTRAINT": "/somewhere/constraint.txt",
        "UV_BUILD_CONSTRAINT": "/somewhere/build.txt",
        "UV_RESOLUTION": "lowest",
        "UV_PRERELEASE": "allow",
        "UV_EXCLUDE_NEWER": "2020-01-01",
        "UV_EXCLUDE_NEWER_PACKAGE": "openai=2020-01-01",
        "UV_UPGRADE": "1",
        "UV_NO_SOURCES": "1",
        "UV_ENV_FILE": "/somewhere/.env",
    }
    for name, value in changing.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("UV_INDEX_URL", "https://mirror.example.com/simple")

    environment = worker_env.installer_environment()

    # An environment is reused by its requirements alone, so nothing else may decide what it holds.
    assert not set(changing) & set(environment)
    # Where packages come from is still the user's to set.
    assert environment["UV_INDEX_URL"] == "https://mirror.example.com/simple"
