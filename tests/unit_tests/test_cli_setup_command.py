# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import importlib.metadata
import json
import os
import select
import shlex
import shutil
import signal
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
from pytest import MonkeyPatch, raises

import nemo_gym.cli._venv_setup
import nemo_gym.cli.setup_command
from nemo_gym.cli._venv_setup import SETUP_COMPLETE_MARKER, setup_environment
from nemo_gym.cli.setup_command import (
    _get_nemo_gym_git_spec,
    _get_nemo_gym_install_flags,
    _get_nemo_gym_version_spec,
    get_venv_path,
    run_command,
    setup_env_command,
)
from nemo_gym.global_config import UV_VENV_DIR_KEY_NAME
from tests.unit_tests.test_global_config import TestGlobalConfig as _TestGlobalConfig


class TestCLISetupCommandSetupEnvCommand:
    @pytest.fixture(autouse=True)
    def _index_parent(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(nemo_gym.cli.setup_command, "_get_nemo_gym_git_spec", lambda: None)

    def _installation_command(self, command: str) -> str:
        # Keep the dependency-command assertions independent of the shell quoting
        # used to pass that command as one argument to the setup runner.
        args = shlex.split(command)
        command = f"cd {args[1]} && {args[args.index('--command') + 1]}"
        exclusion = "--excludes <(printf '%s\\n' orjson) "
        assert command.count(f"uv pip install {exclusion}") == command.count("uv pip install ")
        return command.replace(exclusion, "")

    def _setup_server_dir(self, tmp_path: Path) -> Path:
        server_dir = tmp_path / "first_level" / "second_level"
        server_dir.mkdir(parents=True)
        (server_dir / "requirements.txt").write_text("pytest\n")
        (tmp_path / "pyproject.toml").write_text("")

        return server_dir.absolute()

    def _debug_global_config_dict(self, tmp_path: Path) -> dict:
        return _TestGlobalConfig._default_global_config_dict_values.fget(None) | {UV_VENV_DIR_KEY_NAME: str(tmp_path)}

    def test_sanity(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)

        actual_command = setup_env_command(
            dir_path=server_dir,
            global_config_dict=self._debug_global_config_dict(tmp_path),
            prefix="my server name",
        )
        expected_command = f"cd {server_dir} && uv venv --seed --allow-existing --python 'test python version' {server_dir}/.venv > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2) && source {server_dir}/.venv/bin/activate && uv pip install -r requirements.txt ray[default]==test ray version openai==test openai version > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2)"
        assert expected_command == self._installation_command(actual_command)

    def test_requirements_uses_server_local_overrides(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)
        (server_dir / "overrides.txt").write_text("dependency==2\n")

        actual_command = setup_env_command(
            dir_path=server_dir,
            global_config_dict=self._debug_global_config_dict(tmp_path),
            prefix="my server name",
        )

        assert "uv pip install --override overrides.txt -r requirements.txt" in self._installation_command(
            actual_command
        )

    @pytest.mark.parametrize("has_marker", [False, True])
    def test_existing_venv_skips_setup(self, tmp_path: Path, has_marker: bool) -> None:
        server_dir = self._setup_server_dir(tmp_path)
        config = self._debug_global_config_dict(tmp_path) | {"skip_venv_if_present": True}
        before = setup_env_command(server_dir, config, "policy")

        (server_dir / ".venv/bin").mkdir(parents=True)
        (server_dir / ".venv/bin/python").touch()
        (server_dir / ".venv/bin/activate").touch()
        if has_marker:
            (server_dir / ".venv" / SETUP_COMPLETE_MARKER).touch()

        assert setup_env_command(server_dir, config, "policy") == (
            f"cd {server_dir} && source {server_dir}/.venv/bin/activate"
        )
        assert "--skip-if-ready" in shlex.split(before)
        assert "uv pip install" in self._installation_command(before)

    def test_head_server_deps(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)

        actual_command = setup_env_command(
            dir_path=server_dir,
            global_config_dict=self._debug_global_config_dict(tmp_path) | {"head_server_deps": ["dep 1", "dep 2"]},
            prefix="my server name",
        )
        expected_command = f"cd {server_dir} && uv venv --seed --allow-existing --python 'test python version' {server_dir}/.venv > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2) && source {server_dir}/.venv/bin/activate && uv pip install -r requirements.txt dep 1 dep 2 > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2)"
        assert expected_command == self._installation_command(actual_command)

    def test_python_version(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)

        actual_command = setup_env_command(
            dir_path=server_dir,
            global_config_dict=self._debug_global_config_dict(tmp_path) | {"python_version": "my python version"},
            prefix="my server name",
        )
        expected_command = f"cd {server_dir} && uv venv --seed --allow-existing --python 'my python version' {server_dir}/.venv > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2) && source {server_dir}/.venv/bin/activate && uv pip install -r requirements.txt ray[default]==test ray version openai==test openai version > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2)"
        assert expected_command == self._installation_command(actual_command)

    def test_uv_pip_set_python(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)

        actual_command = setup_env_command(
            dir_path=server_dir,
            global_config_dict=self._debug_global_config_dict(tmp_path) | {"uv_pip_set_python": True},
            prefix="my server name",
        )
        expected_command = f"cd {server_dir} && uv venv --seed --allow-existing --python 'test python version' {server_dir}/.venv > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2) && source {server_dir}/.venv/bin/activate && uv pip install --python {server_dir}/.venv/bin/python -r requirements.txt ray[default]==test ray version openai==test openai version > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2)"
        assert expected_command == self._installation_command(actual_command)

    def test_pip_install_verbose(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)

        actual_command = setup_env_command(
            dir_path=server_dir,
            global_config_dict=self._debug_global_config_dict(tmp_path) | {"pip_install_verbose": True},
            prefix="my server name",
        )
        expected_command = f"cd {server_dir} && uv venv --seed --allow-existing --python 'test python version' {server_dir}/.venv > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2) && source {server_dir}/.venv/bin/activate && uv pip install -v -r requirements.txt ray[default]==test ray version openai==test openai version > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2)"
        assert expected_command == self._installation_command(actual_command)

    def test_pyproject_requirements_raises_error(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)
        (server_dir / "pyproject.toml").write_text("")

        with raises(RuntimeError, match="Found both pyproject.toml and requirements.txt"):
            setup_env_command(
                dir_path=server_dir,
                global_config_dict=self._debug_global_config_dict(tmp_path),
                prefix="my server name",
            )

    def test_missing_pyproject_requirements_raises_error(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)
        (server_dir / "requirements.txt").unlink()

        with raises(RuntimeError, match="Missing pyproject.toml or requirements.txt"):
            setup_env_command(
                dir_path=server_dir,
                global_config_dict=self._debug_global_config_dict(tmp_path),
                prefix="my server name",
            )

    def test_pyproject(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)
        (server_dir / "pyproject.toml").write_text("")
        (server_dir / "requirements.txt").unlink()

        actual_command = setup_env_command(
            dir_path=server_dir,
            global_config_dict=self._debug_global_config_dict(tmp_path),
            prefix="my server name",
        )
        expected_command = f"cd {server_dir} && uv venv --seed --allow-existing --python 'test python version' {server_dir}/.venv > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2) && source {server_dir}/.venv/bin/activate && uv pip install '-e .' ray[default]==test ray version openai==test openai version > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2)"
        assert expected_command == self._installation_command(actual_command)

    def test_uv_venv_dir_with_install(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)

        uv_venv_dir = tmp_path / "uv_venv_dir"

        actual_command = setup_env_command(
            dir_path=server_dir,
            global_config_dict=self._debug_global_config_dict(tmp_path) | {"uv_venv_dir": str(uv_venv_dir)},
            prefix="my server name",
        )
        expected_command = f"cd {server_dir} && uv venv --seed --allow-existing --python 'test python version' {uv_venv_dir}/first_level/second_level/.venv > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2) && source {uv_venv_dir}/first_level/second_level/.venv/bin/activate && uv pip install -r requirements.txt ray[default]==test ray version openai==test openai version > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2)"
        assert expected_command == self._installation_command(actual_command)

    def test_uv_venv_dir_path_is_shared_with_cleanup(self, tmp_path: Path) -> None:
        server_dir = self._setup_server_dir(tmp_path)
        uv_venv_dir = tmp_path / "uv_venv_dir"

        actual_path = get_venv_path(
            server_dir,
            self._debug_global_config_dict(tmp_path) | {"uv_venv_dir": str(uv_venv_dir)},
        )

        assert actual_path == uv_venv_dir / "first_level/second_level/.venv"

    @pytest.mark.parametrize("version", ["0.3.0", "0.3.0rc0", "1.0.0", "2.1.3rc1"])
    def test_installs_from_pypi_when_not_editable(
        self, tmp_path: Path, version: str, monkeypatch: MonkeyPatch
    ) -> None:
        server_dir = (tmp_path / "first_level" / "second_level").absolute()
        server_dir.mkdir(parents=True)
        (server_dir / "requirements.txt").write_text("pytest\n")
        monkeypatch.delenv("NEMO_GYM_ALLOW_PRERELEASE", raising=False)
        monkeypatch.delenv("UV_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_EXTRA_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_INDEX_STRATEGY", raising=False)

        with patch("importlib.metadata.version", return_value=version):
            actual_command = setup_env_command(
                dir_path=server_dir,
                global_config_dict=self._debug_global_config_dict(tmp_path),
                prefix="my server name",
            )
        expected_command = f"cd {server_dir} && uv venv --seed --allow-existing --python 'test python version' {server_dir}/.venv > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2) && source {server_dir}/.venv/bin/activate && (echo 'nemo-gym=={version}' && grep -v -F '../..' requirements.txt) | uv pip install -r /dev/stdin ray[default]==test ray version openai==test openai version > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2)"
        assert expected_command == self._installation_command(actual_command)

    @pytest.mark.parametrize("version", ["0.3.0", "0.3.0rc0", "1.0.0", "2.1.3rc1"])
    def test_installs_from_pypi_when_not_editable_pyproject(
        self, tmp_path: Path, version: str, monkeypatch: MonkeyPatch
    ) -> None:
        server_dir = (tmp_path / "first_level" / "second_level").absolute()
        server_dir.mkdir(parents=True)
        (server_dir / "pyproject.toml").write_text("")
        monkeypatch.delenv("NEMO_GYM_ALLOW_PRERELEASE", raising=False)
        monkeypatch.delenv("UV_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_EXTRA_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_INDEX_STRATEGY", raising=False)

        with patch("importlib.metadata.version", return_value=version):
            actual_command = setup_env_command(
                dir_path=server_dir,
                global_config_dict=self._debug_global_config_dict(tmp_path),
                prefix="my server name",
            )
        expected_command = f"cd {server_dir} && uv venv --seed --allow-existing --python 'test python version' {server_dir}/.venv > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2) && source {server_dir}/.venv/bin/activate && uv pip install nemo-gym=={version} && uv pip install --no-sources '-e .' ray[default]==test ray version openai==test openai version > >(sed 's/^/(my server name) /') 2> >(sed 's/^/(my server name) /' >&2)"
        assert expected_command == self._installation_command(actual_command)


@pytest.fixture
def setup_component(tmp_path: Path) -> tuple[Path, dict, Path]:
    server_dir = tmp_path / "source with spaces" / "models" / "example"
    server_dir.mkdir(parents=True)
    (server_dir.parent.parent / "pyproject.toml").touch()
    (server_dir / "requirements.txt").touch()
    config = _TestGlobalConfig._default_global_config_dict_values.fget(None) | {
        "uv_venv_dir": str(tmp_path / "venvs with spaces"),
        "skip_venv_if_present": True,
    }
    venv = get_venv_path(server_dir, config)
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").touch()
    (venv / "bin/activate").write_text("export SETUP_TEST_ACTIVATED=1\n")
    return server_dir, config, venv


def _install_command(venv: Path) -> str:
    return f"cd {shlex.quote(str(venv))} && touch bin/python bin/activate && echo install >> attempts"


def _runner_command(venv: Path, command: str) -> list[str]:
    return [
        sys.executable,
        nemo_gym.cli._venv_setup.__file__,
        "--venv",
        str(venv),
        "--command",
        command,
        "--skip-if-ready",
    ]


@contextmanager
def _setup_process(command: str | list[str]):
    process = subprocess.Popen(
        ["/bin/bash", "-c", command] if isinstance(command, str) else command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        yield process
    finally:
        # Include surviving installers when a test kills their wrapper.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate(timeout=10)


def _expect_output(process: subprocess.Popen, text: str) -> None:
    assert select.select([process.stdout], [], [], 10)[0], f"process did not report {text!r}"
    assert text in process.stdout.readline()


def _expect_success(process: subprocess.Popen) -> None:
    output, _ = process.communicate(timeout=10)
    assert process.returncode == 0, output


@pytest.mark.parametrize("interrupt", [False, True])
def test_shared_venv_waits_for_installer_even_if_wrapper_dies(setup_component, interrupt: bool) -> None:
    _, _, venv = setup_component
    marker = venv / SETUP_COMPLETE_MARKER
    command = _install_command(venv)
    # bin/python and bin/activate already exist, as they do during uv pip install.
    with _setup_process(_runner_command(venv, f"echo INSTALLING; read -r release; {command}")) as first:
        _expect_output(first, "INSTALLING")
        assert not marker.exists()
        if interrupt:
            first.kill()
            assert first.wait(timeout=10) == -signal.SIGKILL
        with _setup_process(_runner_command(venv, command)) as second:
            _expect_output(second, "Waiting for virtual environment setup:")
            assert second.poll() is None
            assert not marker.exists()
            first.stdin.write("continue\n")
            first.stdin.flush()
            _expect_success(second)
        if not interrupt:
            _expect_success(first)
    assert (venv / "attempts").read_text() == "install\n" * (2 if interrupt else 1)
    assert marker.is_file()


@pytest.mark.parametrize("command,code", [("exit 7", 7), ("kill -TERM $$", 128 + signal.SIGTERM)])
def test_failed_forced_setup_invalidates_marker_and_can_retry(setup_component, command: str, code: int) -> None:
    _, _, venv = setup_component
    marker = venv / SETUP_COMPLETE_MARKER
    marker.touch()
    assert setup_environment(venv, command, skip_if_ready=False) == code
    assert not marker.exists()
    assert setup_environment(venv, _install_command(venv), skip_if_ready=True) == 0
    assert marker.is_file()


@pytest.mark.parametrize("has_marker", [False, True])
@pytest.mark.parametrize("manifest", ["missing", "conflicting"])
def test_existing_venv_activates_without_setup_or_manifest_validation(setup_component, has_marker, manifest) -> None:
    server_dir, config, venv = setup_component
    if manifest == "missing":
        (server_dir / "requirements.txt").unlink()
    else:
        (server_dir / "pyproject.toml").touch()
    marker = venv / SETUP_COMPLETE_MARKER
    if has_marker:
        marker.touch()
    command = setup_env_command(server_dir, config, "server") + ' && test "$SETUP_TEST_ACTIVATED" = 1 && echo STARTED'
    with _setup_process(command) as process:
        output, _ = process.communicate(timeout=10)
        assert process.returncode == 0, output
        assert "STARTED" in output
    assert marker.exists() == has_marker
    assert not venv.with_name(f"{venv.name}.setup.lock").exists()


@pytest.mark.parametrize("missing_file", [None, "python", "activate"])
def test_generated_setup_installs_and_activates_before_starting_server(setup_component, missing_file) -> None:
    server_dir, config, venv = setup_component
    if missing_file:
        (venv / "bin" / missing_file).unlink()
    else:
        config["skip_venv_if_present"] = False
    # Substitute only the dependency installer; execute the generated setup and activation.
    activate = shlex.quote(str(venv / "bin/activate"))
    uv = (
        f'uv() {{ if [ "$1" = venv ]; then echo "export SETUP_TEST_ACTIVATED=1" > {activate}; '
        f"else {_install_command(venv)}; fi; }}; export -f uv; "
    )
    command = uv + setup_env_command(server_dir, config, "server")
    command += f' && test "$SETUP_TEST_ACTIVATED" = 1 && test -f {shlex.quote(str(venv / "attempts"))} && echo STARTED'
    with _setup_process(command) as process:
        _expect_success(process)
    assert (venv / "attempts").read_text() == "install\n"
    assert (venv / SETUP_COMPLETE_MARKER).is_file()


class TestCLISetupCommandRunCommand:
    def _setup(self, monkeypatch: MonkeyPatch) -> tuple[MagicMock, MagicMock]:
        Popen_mock = MagicMock()
        monkeypatch.setattr(nemo_gym.cli.setup_command, "Popen", Popen_mock)

        get_global_config_dict_mock = MagicMock(return_value={"uv_cache_dir": "default uv cache dir"})
        monkeypatch.setattr(nemo_gym.cli.setup_command, "get_global_config_dict", get_global_config_dict_mock)

        monkeypatch.setattr(nemo_gym.cli.setup_command, "environ", dict())

        monkeypatch.setattr(nemo_gym.cli.setup_command, "stdout", "stdout")
        monkeypatch.setattr(nemo_gym.cli.setup_command, "stderr", "stderr")

        return Popen_mock, get_global_config_dict_mock

    def test_sanity(self, monkeypatch: MonkeyPatch) -> None:
        Popen_mock, get_global_config_dict_mock = self._setup(monkeypatch)

        run_command(
            command="my command",
            working_dir_path=Path("/my path"),
        )

        expected_args = call(
            "my command",
            executable="/bin/bash",
            shell=True,
            # Default (no project_root): only the server dir is on PYTHONPATH.
            env={"PYTHONPATH": "/my path", "UV_CACHE_DIR": "default uv cache dir"},
            stdout="stdout",
            stderr="stderr",
        )
        actual_args = Popen_mock.call_args
        assert expected_args == actual_args

    def test_custom_pythonpath(self, monkeypatch: MonkeyPatch) -> None:
        Popen_mock, get_global_config_dict_mock = self._setup(monkeypatch)
        monkeypatch.setattr(nemo_gym.cli.setup_command, "environ", {"PYTHONPATH": "existing pythonpath"})

        run_command(
            command="my command",
            working_dir_path=Path("/my path"),
        )

        expected_args = call(
            "my command",
            executable="/bin/bash",
            shell=True,
            env={"PYTHONPATH": "/my path:existing pythonpath", "UV_CACHE_DIR": "default uv cache dir"},
            stdout="stdout",
            stderr="stderr",
        )
        actual_args = Popen_mock.call_args
        assert expected_args == actual_args

    def test_project_root_added_to_pythonpath(self, monkeypatch: MonkeyPatch) -> None:
        # Opt-in: callers that need `resources_servers.<name>`-style imports (e.g. gym env test) pass
        # the project root, which is appended after the server dir.
        Popen_mock, get_global_config_dict_mock = self._setup(monkeypatch)

        run_command(
            command="my command",
            working_dir_path=Path("/root/resources_servers/my_server"),
            project_root=Path("/root"),
        )

        expected_args = call(
            "my command",
            executable="/bin/bash",
            shell=True,
            env={"PYTHONPATH": "/root/resources_servers/my_server:/root", "UV_CACHE_DIR": "default uv cache dir"},
            stdout="stdout",
            stderr="stderr",
        )
        actual_args = Popen_mock.call_args
        assert expected_args == actual_args

    def test_custom_uv_cache_dir(self, monkeypatch: MonkeyPatch) -> None:
        Popen_mock, get_global_config_dict_mock = self._setup(monkeypatch)

        get_global_config_dict_mock.return_value = {"uv_cache_dir": "my uv cache dir"}

        run_command(
            command="my command",
            working_dir_path=Path("/my path"),
        )

        expected_args = call(
            "my command",
            executable="/bin/bash",
            shell=True,
            env={"PYTHONPATH": "/my path", "UV_CACHE_DIR": "my uv cache dir"},
            stdout="stdout",
            stderr="stderr",
        )
        actual_args = Popen_mock.call_args
        assert expected_args == actual_args

    def test_supplied_config_and_streams_avoid_global_config(self, monkeypatch: MonkeyPatch) -> None:
        popen, get_global_config = self._setup(monkeypatch)

        run_command(
            command="my command",
            working_dir_path=Path("/my path"),
            global_config_dict={"uv_cache_dir": "isolated cache"},
            stdout_target="isolated stdout",
            stderr_target="isolated stderr",
        )

        get_global_config.assert_not_called()
        assert popen.call_args.kwargs["env"]["UV_CACHE_DIR"] == "isolated cache"
        assert popen.call_args.kwargs["stdout"] == "isolated stdout"
        assert popen.call_args.kwargs["stderr"] == "isolated stderr"

    def test_uv_lock_timeout_is_propagated_to_server_processes(self, monkeypatch: MonkeyPatch) -> None:
        popen, _ = self._setup(monkeypatch)

        run_command(
            command="my command",
            working_dir_path=Path("/my path"),
            global_config_dict={"uv_cache_dir": "shared cache", "uv_lock_timeout_seconds": 1800},
        )

        assert popen.call_args.kwargs["env"]["UV_LOCK_TIMEOUT"] == "1800"

    def test_uv_lock_timeout_absent_when_unconfigured(self, monkeypatch: MonkeyPatch) -> None:
        popen, _ = self._setup(monkeypatch)

        run_command(
            command="my command",
            working_dir_path=Path("/my path"),
            global_config_dict={"uv_cache_dir": "shared cache"},
        )

        assert "UV_LOCK_TIMEOUT" not in popen.call_args.kwargs["env"]

    def test_extra_env_passed_to_process_environment(self, monkeypatch: MonkeyPatch) -> None:
        Popen_mock, _ = self._setup(monkeypatch)

        run_command(
            command="my command",
            working_dir_path=Path("/my path"),
            extra_env={"SECRET_KEY": "supersecret", "NEMO_GYM_CONFIG_PATH": "my_path"},
        )

        env = Popen_mock.call_args.kwargs["env"]
        assert env["SECRET_KEY"] == "supersecret"
        assert env["NEMO_GYM_CONFIG_PATH"] == "my_path"
        assert env["PYTHONPATH"] == "/my path"


class TestGetNemoGymInstallFlags:
    """Test _get_nemo_gym_install_flags helper function."""

    def test_no_env_vars_returns_empty(self, monkeypatch: MonkeyPatch) -> None:
        """When no env vars are set, should return empty string."""
        monkeypatch.delenv("NEMO_GYM_ALLOW_PRERELEASE", raising=False)
        monkeypatch.delenv("UV_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_EXTRA_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_INDEX_STRATEGY", raising=False)

        flags = _get_nemo_gym_install_flags()
        assert flags == ""

    def test_prerelease_flag(self, monkeypatch: MonkeyPatch) -> None:
        """When NEMO_GYM_ALLOW_PRERELEASE=true, should add --pre and --index-strategy."""
        monkeypatch.setenv("NEMO_GYM_ALLOW_PRERELEASE", "true")
        monkeypatch.delenv("UV_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_EXTRA_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_INDEX_STRATEGY", raising=False)

        flags = _get_nemo_gym_install_flags()
        assert flags == "--pre --index-strategy unsafe-best-match 'fastapi<1.0' "

    def test_prerelease_false(self, monkeypatch: MonkeyPatch) -> None:
        """When NEMO_GYM_ALLOW_PRERELEASE=false, should not add flags."""
        monkeypatch.setenv("NEMO_GYM_ALLOW_PRERELEASE", "false")
        monkeypatch.delenv("UV_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_EXTRA_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_INDEX_STRATEGY", raising=False)

        flags = _get_nemo_gym_install_flags()
        assert flags == ""

    def test_index_url(self, monkeypatch: MonkeyPatch) -> None:
        """Should include UV_INDEX_URL if set."""
        monkeypatch.delenv("NEMO_GYM_ALLOW_PRERELEASE", raising=False)
        monkeypatch.setenv("UV_INDEX_URL", "https://test.pypi.org/simple/")
        monkeypatch.delenv("UV_EXTRA_INDEX_URL", raising=False)
        monkeypatch.delenv("UV_INDEX_STRATEGY", raising=False)

        flags = _get_nemo_gym_install_flags()
        assert flags == "--index-url https://test.pypi.org/simple/ "

    def test_extra_index_url(self, monkeypatch: MonkeyPatch) -> None:
        """Should include UV_EXTRA_INDEX_URL if set."""
        monkeypatch.delenv("NEMO_GYM_ALLOW_PRERELEASE", raising=False)
        monkeypatch.delenv("UV_INDEX_URL", raising=False)
        monkeypatch.setenv("UV_EXTRA_INDEX_URL", "https://pypi.org/simple/")
        monkeypatch.delenv("UV_INDEX_STRATEGY", raising=False)

        flags = _get_nemo_gym_install_flags()
        assert flags == "--extra-index-url https://pypi.org/simple/ "

    def test_explicit_index_strategy(self, monkeypatch: MonkeyPatch) -> None:
        """Explicit UV_INDEX_STRATEGY should override auto-set from prerelease."""
        monkeypatch.setenv("NEMO_GYM_ALLOW_PRERELEASE", "true")
        monkeypatch.setenv("UV_INDEX_STRATEGY", "first-match")

        flags = _get_nemo_gym_install_flags()
        # Should have --pre but use explicit strategy, not auto-set unsafe-best-match
        assert flags == "--pre 'fastapi<1.0' --index-strategy first-match "

    def test_all_flags_combined(self, monkeypatch: MonkeyPatch) -> None:
        """Test all flags together."""
        monkeypatch.setenv("NEMO_GYM_ALLOW_PRERELEASE", "true")
        monkeypatch.setenv("UV_INDEX_URL", "https://test.pypi.org/simple/")
        monkeypatch.setenv("UV_EXTRA_INDEX_URL", "https://pypi.org/simple/")
        monkeypatch.setenv("UV_INDEX_STRATEGY", "unsafe-best-match")

        flags = _get_nemo_gym_install_flags()
        assert (
            flags
            == "--pre 'fastapi<1.0' --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ --index-strategy unsafe-best-match "
        )


class TestGetNemoGymVersionSpec:
    """Test _get_nemo_gym_version_spec helper function."""

    def test_editable_install_returns_empty(self) -> None:
        """For editable installs, should return empty string (no version pinning)."""
        version_spec = _get_nemo_gym_version_spec(is_editable_install=True)
        assert version_spec == ""

    def test_non_editable_detects_version(self) -> None:
        """For non-editable installs, should detect and pin to parent version."""
        with patch("importlib.metadata.version", return_value="0.2.1rc0"):
            version_spec = _get_nemo_gym_version_spec(is_editable_install=False)
            assert version_spec == "==0.2.1rc0"

    def test_non_editable_stable_version(self) -> None:
        """Should work with stable versions too."""
        with patch("importlib.metadata.version", return_value="0.2.0"):
            version_spec = _get_nemo_gym_version_spec(is_editable_install=False)
            assert version_spec == "==0.2.0"

    def test_package_not_found_returns_empty(self) -> None:
        """If nemo-gym is not installed, should return empty string gracefully."""
        with patch("importlib.metadata.version", side_effect=importlib.metadata.PackageNotFoundError):
            version_spec = _get_nemo_gym_version_spec(is_editable_install=False)
            assert version_spec == ""


class TestCLISetupCommandRunCommandTeeLog(TestCLISetupCommandRunCommand):
    def test_tee_logs_with_server_name(self, monkeypatch: MonkeyPatch) -> None:
        Popen_mock, get_global_config_dict_mock = self._setup(monkeypatch)

        get_global_config_dict_mock.return_value = {
            "uv_cache_dir": "default uv cache dir",
            "nemo_gym_log_dir": "/tmp/gym_logs",
        }

        run_command(
            command="my command",
            working_dir_path=Path("/root/resources_servers/my_server"),
            server_name="my_resources/my_server",
        )

        expected_args = call(
            "set -o pipefail; (my command) 2>&1 | tee -a /tmp/gym_logs/my_resources_my_server.log",
            executable="/bin/bash",
            shell=True,
            env={"PYTHONPATH": "/root/resources_servers/my_server", "UV_CACHE_DIR": "default uv cache dir"},
            stdout="stdout",
            stderr="stderr",
        )
        actual_args = Popen_mock.call_args
        assert expected_args == actual_args

    def test_tee_logs_falls_back_to_dir_name(self, monkeypatch: MonkeyPatch) -> None:
        Popen_mock, get_global_config_dict_mock = self._setup(monkeypatch)

        get_global_config_dict_mock.return_value = {
            "uv_cache_dir": "default uv cache dir",
            "nemo_gym_log_dir": "/tmp/gym_logs",
        }

        run_command(
            command="my command",
            working_dir_path=Path("/root/resources_servers/my_server"),
        )

        expected_args = call(
            "set -o pipefail; (my command) 2>&1 | tee -a /tmp/gym_logs/my_server.log",
            executable="/bin/bash",
            shell=True,
            env={"PYTHONPATH": "/root/resources_servers/my_server", "UV_CACHE_DIR": "default uv cache dir"},
            stdout="stdout",
            stderr="stderr",
        )
        actual_args = Popen_mock.call_args
        assert expected_args == actual_args


def _wheel(directory: Path, name: str, version: str, requires: tuple[str, ...] = ()) -> Path:
    stem = name.replace("-", "_")
    info = f"{stem}-{version}.dist-info"
    path = directory / f"{stem}-{version}-py3-none-any.whl"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    metadata += "".join(f"Requires-Dist: {value}\n" for value in requires)
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr(f"{stem}.py", f"VERSION = {version!r}\n")
        wheel.writestr(f"{info}/METADATA", metadata)
        wheel.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        wheel.writestr(f"{info}/RECORD", "")
    return path


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv resolves the isolated environment")
@pytest.mark.parametrize("manifest", ["requirements.txt", "pyproject.toml"])
def test_component_install_excludes_upstream_orjson(tmp_path: Path, monkeypatch: MonkeyPatch, manifest: str) -> None:
    server = tmp_path / "components" / "sample"
    server.mkdir(parents=True)
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    gym = _wheel(wheels, "nemo-gym", "1", ("meteorjson-orjson",))
    _wheel(wheels, "meteorjson-orjson", "0.1.0", ("meteorjson>=3.13.0",))
    _wheel(wheels, "meteorjson", "3.13.0")
    _wheel(wheels, "legacy-client", "1", ("orjson>=3.11.6",))
    if manifest == "requirements.txt":
        (server / manifest).write_text("nemo-gym\nlegacy-client\n")
    else:
        (server / manifest).write_text(
            '[project]\nname = "sample"\nversion = "1"\ndependencies = ["nemo-gym", "legacy-client"]\n'
            "[tool.uv]\npackage = false\nexclude-dependencies = []\n"
        )
    monkeypatch.setattr(nemo_gym.cli.setup_command, "_get_nemo_gym_git_spec", lambda: f" @ {gym.as_uri()}")
    monkeypatch.setattr(nemo_gym.cli.setup_command, "_get_nemo_gym_version_spec", lambda _: "==1")
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("UV_FIND_LINKS", str(wheels))
    extra_exclusion = tmp_path / "user-exclusions.txt"
    extra_exclusion.write_text("unrelated-package\n")
    monkeypatch.setenv("UV_EXCLUDE", str(extra_exclusion))
    config = _TestGlobalConfig._default_global_config_dict_values.fget(None) | {
        "head_server_deps": [],
        "uv_pip_set_python": True,
        UV_VENV_DIR_KEY_NAME: str(tmp_path),
    }
    command = shlex.split(setup_env_command(server, config, "sample"))
    install = command[command.index("--command") + 1]
    venv = get_venv_path(server, config)
    install = install.split(f" && source {shlex.quote(str(venv / 'bin/activate'))} && ", 1)[1]
    assert f"--excludes={extra_exclusion}" in install
    subprocess.run(["uv", "venv", "--python", sys.executable, str(venv)], check=True, cwd=server)
    subprocess.run(["bash", "-o", "pipefail", "-c", install], check=True, cwd=server)
    names = subprocess.check_output(
        [
            str(venv / "bin/python"),
            "-c",
            "import importlib.metadata as m; print(sorted(d.metadata['Name'] for d in m.distributions()))",
        ],
        text=True,
    )
    assert "'orjson'" not in names
    assert "'legacy-client'" in names and "'meteorjson-orjson'" in names and "'meteorjson'" in names


class TestGitInstalledParent:
    @staticmethod
    def _install_command(server_dir: Path, tmp_path: Path) -> str:
        config = _TestGlobalConfig._default_global_config_dict_values.fget(None) | {
            "head_server_deps": [],
            UV_VENV_DIR_KEY_NAME: str(tmp_path),
        }
        command = shlex.split(setup_env_command(server_dir, config, "sample"))
        return command[command.index("--command") + 1]

    @staticmethod
    def _piped_requirements(command: str, server_dir: Path) -> list[str]:
        requirements_command = command.rsplit(" | uv pip install", 1)[0].rsplit(" && (", 1)[1]
        return subprocess.check_output(
            ["bash", "-c", "set -o pipefail; (" + requirements_command], cwd=server_dir, text=True
        ).splitlines()

    @pytest.mark.parametrize("manifest", ["requirements.txt", "pyproject.toml"])
    def test_an_external_server_uses_the_parents_git_commit(
        self, tmp_path: Path, monkeypatch: MonkeyPatch, manifest: str
    ) -> None:
        server_dir = tmp_path / "resources_servers" / "sample"
        server_dir.mkdir(parents=True)
        if manifest == "requirements.txt":
            (server_dir / manifest).write_text("nemo-gym[sandbox]==0.7.0\n-e ../..\n")
            (server_dir / "overrides.txt").write_text("pytest==9.0.0\n")
        else:
            (server_dir / manifest).write_text(
                '[project]\nname = "sample"\nversion = "1"\ndependencies = ["nemo-gym[sandbox]==0.7.0"]\n'
            )
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "external-project"\nversion = "1"\n')
        url = "ssh://git@github.com/example/Gym.git"
        commit = "1" * 40
        source = {
            "url": url,
            "vcs_info": {"vcs": "git", "requested_revision": "main", "commit_id": commit},
            "subdirectory": "gym+subdir",
        }
        with (
            patch("importlib.metadata.distribution") as distribution,
            patch("importlib.metadata.version", return_value="0.7.0rc0"),
        ):
            distribution.return_value.read_text.return_value = json.dumps(source)
            command = self._install_command(server_dir, tmp_path)
        requirement = f"nemo-gym[sandbox] @ git+{url}@{commit}#subdirectory=gym+subdir"
        if manifest == "requirements.txt":
            assert self._piped_requirements(command, server_dir) == [requirement, "-e ../.."]
            assert "--override overrides.txt" in command
        else:
            quoted = shlex.quote(requirement)
            constraint = shlex.quote(requirement.replace("[sandbox]", "", 1))
            assert f"{quoted} && uv pip install" in command
            assert (
                "--no-sources-package nemo-gym --overrides <(printf '%s\\n' 'nemo-gym[sandbox]==0.7.0rc0')" in command
            )
            assert f"--constraint <(printf '%s\\n' {constraint}) '-e .'" in command

    @pytest.mark.skipif(not shutil.which("uv") or not shutil.which("git"), reason="needs uv and git")
    @pytest.mark.parametrize("constrained", [False, True])
    def test_git_parent_respects_server_url_override_and_user_constraints(
        self, tmp_path: Path, monkeypatch: MonkeyPatch, constrained: bool
    ) -> None:
        server_dir = tmp_path / "resources_servers" / "sample"
        server_dir.mkdir(parents=True)
        helper = _wheel(tmp_path, "helper", "1")
        override = _wheel(tmp_path, "nemo-gym", "0.7.0rc0")
        git_source = tmp_path / "gym"
        git_source.mkdir()
        gym_wheel = _wheel(git_source, "nemo-gym", "0.7.0rc0")
        (git_source / "pyproject.toml").write_text(
            '[project]\nname = "nemo-gym"\nversion = "0.7.0rc0"\n'
            '[build-system]\nrequires = []\nbackend-path = ["."]\nbuild-backend = "backend"\n'
        )
        (git_source / "backend.py").write_text(
            "from pathlib import Path\nfrom shutil import copyfile\n"
            "def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):\n"
            f"    filename = {gym_wheel.name!r}\n"
            "    copyfile(Path(__file__).with_name(filename), Path(wheel_directory) / filename)\n"
            "    return filename\n"
        )
        subprocess.run(["git", "init", "-q", str(git_source)], check=True)
        subprocess.run(["git", "add", "."], cwd=git_source, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Gym Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "Gym source",
            ],
            cwd=git_source,
            check=True,
        )
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=git_source, text=True).strip()
        (server_dir / "pyproject.toml").write_text(
            '[project]\nname = "sample"\nversion = "1"\n'
            f'dependencies = ["nemo-gym==0.7.0", "helper @ {helper.as_uri()}"]\n'
            f'[tool.uv]\npackage = false\noverride-dependencies = ["nemo-gym @ {override.as_uri()}"]\n'
        )
        constraints = tmp_path / "constraints.txt"
        constraints.write_text("helper==2\n" if constrained else "")
        monkeypatch.setenv("UV_CONSTRAINT", str(constraints))
        monkeypatch.setenv("UV_NO_INDEX", "1")
        source = {
            "url": git_source.as_uri(),
            "vcs_info": {"vcs": "git", "commit_id": commit},
        }
        config = _TestGlobalConfig._default_global_config_dict_values.fget(None) | {
            "head_server_deps": [],
            UV_VENV_DIR_KEY_NAME: str(tmp_path),
        }
        with (
            patch("importlib.metadata.distribution") as distribution,
            patch("importlib.metadata.version", return_value="0.7.0rc0"),
        ):
            distribution.return_value.read_text.return_value = json.dumps(source)
            command = shlex.split(setup_env_command(server_dir, config, "sample"))
        install = command[command.index("--command") + 1].rsplit(" && uv pip install ", 1)[1]
        venv = tmp_path / "venv"
        subprocess.run(["uv", "venv", "--python", sys.executable, str(venv)], cwd=server_dir, check=True)
        result = subprocess.run(
            ["bash", "-c", f"uv pip install --python {shlex.quote(str(venv / 'bin/python'))} {install}"],
            cwd=server_dir,
            capture_output=True,
            text=True,
        )
        if constrained:
            assert result.returncode != 0
            assert "helper==2" in result.stderr
        else:
            assert result.returncode == 0, result.stderr
            [provenance] = venv.glob("lib/python*/site-packages/nemo_gym-*.dist-info/direct_url.json")
            assert json.loads(provenance.read_text())["url"] == override.as_uri()


class TestGetNemoGymGitSpec:
    def test_recorded_commit_without_subdirectory(self) -> None:
        source = {
            "url": "https://github.com/example/Gym.git",
            "vcs_info": {"vcs": "git", "commit_id": "1" * 40},
        }
        with patch("importlib.metadata.distribution") as distribution:
            distribution.return_value.read_text.return_value = json.dumps(source)
            assert _get_nemo_gym_git_spec() == f" @ git+{source['url']}@{'1' * 40}"

    @pytest.mark.parametrize(
        "source",
        [
            None,
            "invalid JSON",
            "[]",
            "null",
            json.dumps({"url": "file:///checkout", "dir_info": {"editable": True}}),
            json.dumps({"url": "https://example.com/Gym.git", "vcs_info": {"vcs": "hg", "commit_id": "abc"}}),
            json.dumps({"url": "https://example.com/Gym.git", "vcs_info": {"vcs": "git"}}),
        ],
    )
    def test_missing_or_non_git_metadata_falls_back(self, source: str | None) -> None:
        with patch("importlib.metadata.distribution") as distribution:
            distribution.return_value.read_text.return_value = source
            assert _get_nemo_gym_git_spec() is None

    @pytest.mark.parametrize("error", [importlib.metadata.PackageNotFoundError, OSError])
    def test_unavailable_metadata_falls_back(self, error: type[Exception]) -> None:
        with patch("importlib.metadata.distribution", side_effect=error):
            assert _get_nemo_gym_git_spec() is None
