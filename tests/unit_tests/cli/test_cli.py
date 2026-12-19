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
import errno
import functools
import io
import json
import logging
import os
import shlex
import signal
import sys
import time
import tomllib
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from subprocess import TimeoutExpired
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import rich
from omegaconf import DictConfig, OmegaConf
from pytest import MonkeyPatch, raises
from rich.console import Console

import nemo_gym.cli.dataset
import nemo_gym.cli.env
import nemo_gym.config.global_config
import nemo_gym.server_runtime.supervisor.server_supervisor
from nemo_gym import NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, PARENT_DIR
from nemo_gym.cli.env import (
    RunConfig,
    _delete_server_venv,
    _select_shard,
    _test_single,
    dump_config,
    init_environment,
    init_resources_server,
    list_environments,
    pip_list,
    run,
    status,
    validate,
)
from nemo_gym.cli.env import (
    TestConfig as EnvironmentTestConfig,
)
from nemo_gym.cli.env import (
    test_environment_manifest as run_manifest_test,
)
from nemo_gym.cli.utils import exit_cleanly_on_config_error
from nemo_gym.config.config_types import (
    ConfigError,
    ConfigPathNotFoundError,
    NoServerInstancesError,
    ResourcesServerInstanceConfig,
)
from nemo_gym.config.global_config import (
    NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME,
    NEMO_GYM_CONFIG_PATH_ENV_VAR_NAME,
    GlobalConfigDictParser,
    GlobalConfigDictParserConfig,
)
from nemo_gym.environment.registry import EnvironmentCatalogEntry
from nemo_gym.environment.scaffold import ScaffoldError
from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError
from nemo_gym.server_runtime.supervisor.server_supervisor import (
    _FORCE_KILL_REAP_TIMEOUT_SEC,
    _GRACEFUL_SHUTDOWN_TIMEOUT_SEC,
    ServerStartFailedError,
    ServerSupervisor,
    _resolve_server_dir,
)


@pytest.fixture(autouse=True)
def mock_server_process_groups(monkeypatch):
    signal_group = nemo_gym.server_runtime.supervisor.server_supervisor._signal_server_group
    group_exists = nemo_gym.server_runtime.supervisor.server_supervisor._server_group_exists

    def send(process, number):
        if isinstance(process, MagicMock):
            if number == nemo_gym.server_runtime.supervisor.server_supervisor.SIGINT:
                process.send_signal(number)
            else:
                process.kill()
        else:
            signal_group(process, number)

    monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "_signal_server_group", send)
    monkeypatch.setattr(
        nemo_gym.server_runtime.supervisor.server_supervisor,
        "_server_group_exists",
        lambda process: bool(process.wait.side_effect) if isinstance(process, MagicMock) else group_exists(process),
    )


class TestSelectShard:
    def test_no_sharding_returns_all(self) -> None:
        paths = [Path(f"resources_servers/s{i}") for i in range(5)]
        assert _select_shard(paths, shard_index=0, num_shards=1) == paths

    def test_round_robin_partition_is_complete_and_disjoint(self) -> None:
        paths = [Path(f"resources_servers/s{i:02d}") for i in range(10)]
        num_shards = 4
        shards = [_select_shard(paths, i, num_shards) for i in range(num_shards)]
        # Every module appears in exactly one shard, and the union is the full sorted set.
        flattened = [p for shard in shards for p in shard]
        assert sorted(flattened, key=str) == sorted(paths, key=str)
        assert len(flattened) == len(set(flattened)) == len(paths)
        # Round-robin stride: shard 0 gets indices 0,4,8 of the sorted list.
        assert shards[0] == [
            Path("resources_servers/s00"),
            Path("resources_servers/s04"),
            Path("resources_servers/s08"),
        ]

    def test_balanced_sizes(self) -> None:
        paths = [Path(f"resources_servers/s{i:02d}") for i in range(10)]
        sizes = sorted(len(_select_shard(paths, i, 4)) for i in range(4))
        # 10 across 4 shards -> sizes differ by at most 1.
        assert sizes[-1] - sizes[0] <= 1

    def test_shard_index_out_of_range_raises(self) -> None:
        paths = [Path("resources_servers/s0")]
        with raises(AssertionError):
            _select_shard(paths, shard_index=4, num_shards=4)


class TestServerJunitReports:
    def test_disabled_by_default(self, monkeypatch: MonkeyPatch) -> None:
        test_config = MagicMock(entrypoint="resources_servers/example")
        test_config.resolved_dir_path = Path("/tmp/example")
        run = MagicMock()
        monkeypatch.delenv("GYM_CI_JUNIT_DIR", raising=False)
        monkeypatch.setattr(nemo_gym.cli.env, "setup_env_command", lambda *_: "setup")
        monkeypatch.setattr(nemo_gym.cli.env, "run_command", run)

        _test_single(test_config, OmegaConf.create({}))

        assert run.call_args.args[0] == "setup && pytest"

    def test_uses_unique_module_path_and_prefix(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        test_config = MagicMock(entrypoint="responses_api_agents/example")
        test_config.resolved_dir_path = Path("/tmp/example")
        run = MagicMock()
        monkeypatch.setenv("GYM_CI_JUNIT_DIR", str(tmp_path / "reports"))
        monkeypatch.setattr(nemo_gym.cli.env, "setup_env_command", lambda *_: "setup")
        monkeypatch.setattr(nemo_gym.cli.env, "run_command", run)

        _test_single(test_config, OmegaConf.create({}))

        command = run.call_args.args[0]
        assert f"--junitxml={tmp_path}/reports/responses_api_agents__example.xml" in command
        assert "--junit-prefix=responses_api_agents.example" in command
        assert (tmp_path / "reports").is_dir()


@pytest.mark.parametrize("internal_error", [True, False])
@pytest.mark.parametrize("metadata_present", [True, False])
def test_server_suite_exit_status(
    tmp_path: Path, monkeypatch: MonkeyPatch, capfd, internal_error: bool, metadata_present: bool
) -> None:
    """Packaging metadata must not change shard ownership or bypass the completeness gate."""
    servers = [tmp_path / "responses_api_models" / name for name in ("first", "second")]
    for server in servers:
        server.mkdir(parents=True)
        (server / "README.md").touch()
        (server / "pyproject.toml").touch()
        (server / "uv.lock").touch()
        (server / "test_app.py").write_text("from pathlib import Path\n\ndef test_runs():\n    Path('ran').touch()\n")
    if metadata_present:
        for suffix in (".egg-info", ".dist-info"):
            (servers[0].parent / f"first{suffix}").mkdir()
    if internal_error:
        (servers[0] / "conftest.py").write_text(
            "def pytest_configure(config):\n    raise RuntimeError('server setup failed')\n"
        )

    config = OmegaConf.create({"uv_cache_dir": str(tmp_path / "uv-cache"), "fail_on_total_and_test_mismatch": True})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nemo_gym.cli.env, "get_global_config_dict", lambda: config)
    monkeypatch.setattr("nemo_gym.server_runtime.supervisor.server_venv.get_global_config_dict", lambda: config)
    monkeypatch.setattr("nemo_gym.server_runtime.supervisor.server_venv.stdout", sys.stdout)
    monkeypatch.setattr("nemo_gym.server_runtime.supervisor.server_venv.stderr", sys.stderr)
    monkeypatch.setattr(nemo_gym.cli.env, "component_search_roots", lambda: [tmp_path])
    # Reuse this interpreter's pytest instead of installing a venv for each synthetic server.
    monkeypatch.setattr(
        nemo_gym.cli.env,
        "setup_env_command",
        lambda directory, *_: (
            f"cd {shlex.quote(str(directory))} && export PATH={shlex.quote(str(Path(sys.executable).parent))}:$PATH"
        ),
    )
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("GYM_CI_JUNIT_DIR", raising=False)

    if internal_error:
        with raises(SystemExit) as exc:
            nemo_gym.cli.env.test_all()
        assert exc.value.code == 1
    else:
        nemo_gym.cli.env.test_all()

    assert (servers[1] / "ran").exists(), "The suite must still run the later server."
    output = capfd.readouterr()
    if internal_error:
        assert "RuntimeError: server setup failed" in output.err
        assert "Tests that returned unrecognized exit codes 1 / 2" in output.out
    else:
        assert (servers[0] / "ran").exists()
        assert "Tests passed 2 / 2" in output.out


def test_server_suite_setup_only_installs_every_venv_without_running_tests(
    tmp_path: Path, monkeypatch: MonkeyPatch, capfd
) -> None:
    """`setup_only` installs each server venv the suite would build, runs no pytest, and reports every failure.

    The container build relies on this to seed its uv cache for offline server tests, so a server whose
    venv cannot be installed must fail the run without hiding the servers after it.
    """
    servers = [tmp_path / "resources_servers" / name for name in ("broken", "first", "second")]
    for server in servers:
        server.mkdir(parents=True)
        (server / "README.md").touch()
        (server / "pyproject.toml").touch()
        (server / "uv.lock").touch()
        (server / "test_app.py").write_text("from pathlib import Path\n\ndef test_runs():\n    Path('ran').touch()\n")
    venv_root = tmp_path / "venvs"
    config = OmegaConf.create(
        {
            "uv_cache_dir": str(tmp_path / "uv-cache"),
            "uv_venv_dir": str(venv_root),
            "setup_only": True,
            "delete_venvs_after_each_test": True,
        }
    )

    def fake_setup(directory: Path, *_) -> str:
        if directory.name == "broken":
            return "exit 3"
        venv = venv_root / "resources_servers" / directory.name / ".venv"
        return f"cd {shlex.quote(str(directory))} && mkdir -p {shlex.quote(str(venv))} && touch set-up"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nemo_gym.cli.env, "get_global_config_dict", lambda: config)
    monkeypatch.setattr("nemo_gym.server_runtime.supervisor.server_venv.get_global_config_dict", lambda: config)
    monkeypatch.setattr("nemo_gym.server_runtime.supervisor.server_venv.stdout", sys.stdout)
    monkeypatch.setattr("nemo_gym.server_runtime.supervisor.server_venv.stderr", sys.stderr)
    monkeypatch.setattr(nemo_gym.cli.env, "component_search_roots", lambda: [tmp_path])
    monkeypatch.setattr(nemo_gym.cli.env, "setup_env_command", fake_setup)

    with raises(SystemExit) as exc:
        nemo_gym.cli.env.test_all()

    assert exc.value.code == 1
    assert [(server / "set-up").exists() for server in servers] == [False, True, True]
    assert not any((server / "ran").exists() for server in servers)
    assert not any(venv_root.glob("resources_servers/*/.venv"))
    output = capfd.readouterr().out
    assert "Server venvs set up 2 / 3" in output
    assert "Server venv setup failed 1 / 3 (33.33%):\n- resources_servers/broken\n" in output
    assert "Tests passed" not in output


def test_server_venv_cleanup_uses_configured_root(tmp_path: Path) -> None:
    server_dir = tmp_path / "checkout" / "resources_servers" / "example"
    source_venv = server_dir / ".venv"
    custom_root = tmp_path / "node-local"
    configured_venv = custom_root / "resources_servers" / "example" / ".venv"
    source_venv.mkdir(parents=True)
    configured_venv.mkdir(parents=True)

    _delete_server_venv(server_dir, OmegaConf.create({"uv_venv_dir": str(custom_root)}))

    assert source_venv.is_dir()
    assert not configured_venv.exists()


# TODO: Eventually we want to add more tests to ensure that the CLI flows do not break
class TestCLI:
    def test_sanity(self) -> None:
        RunConfig(entrypoint="", name="")

    def test_pyproject_scripts_are_importable(self) -> None:
        """Every console-script entry point must resolve to an importable callable."""
        pyproject_path = PARENT_DIR / "pyproject.toml"
        with pyproject_path.open("rb") as f:
            pyproject_data = tomllib.load(f)

        for script_name, import_path in pyproject_data["project"]["scripts"].items():
            module, fn = import_path.split(":")
            target = getattr(import_module(module), fn)
            assert callable(target), f"{script_name} -> {import_path} is not callable"

    def test_init_resources_server_includes_domain(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        server_name = "test_cli_server"
        server_path = tmp_path / "resources_servers" / server_name
        monkeypatch.setattr(
            nemo_gym.config.global_config,
            "_GLOBAL_CONFIG_DICT",
            OmegaConf.create({"entrypoint": str(server_path)}),
        )

        init_resources_server()

        config_file = server_path / "configs" / f"{server_name}.yaml"
        config_dict = OmegaConf.load(config_file)
        resources_server_key = f"{server_name}_resources_server"
        server_config = config_dict[resources_server_key]["resources_servers"][server_name]
        assert server_config["domain"] == "other"
        assert server_config["verified"] is False

        config_text = config_file.read_text()
        assert "# Resources server:" in config_text
        assert config_text.count("#") >= 10
        from scripts.add_verified_flag import ensure_verified_flag

        assert ensure_verified_flag(config_file) is False
        assert config_file.read_text() == config_text

        full_config_dict = OmegaConf.create(
            {
                "name": resources_server_key,
                "server_type_config_dict": config_dict[resources_server_key],
                **OmegaConf.to_container(config_dict[resources_server_key]),
            }
        )
        assert ResourcesServerInstanceConfig.model_validate(full_config_dict) is not None
        assert "source:" in config_text
        assert "gitlab_identifier" not in config_text
        assert "huggingface_identifier" not in config_text

    def test_init_resources_server_preserves_existing_directory(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, capsys
    ) -> None:
        server_path = tmp_path / "resources_servers" / "existing"
        server_path.mkdir(parents=True)
        sentinel = server_path / "sentinel.txt"
        sentinel.write_text("keep\n", encoding="utf-8")
        monkeypatch.setattr(
            nemo_gym.config.global_config,
            "_GLOBAL_CONFIG_DICT",
            OmegaConf.create({"entrypoint": str(server_path)}),
        )

        with pytest.raises(SystemExit):
            init_resources_server()

        assert capsys.readouterr().out == f"Folder already exists: {server_path}. Exiting init.\n"
        assert list(server_path.iterdir()) == [sentinel]

    def test_init_resources_server_rejects_an_invalid_python_name(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        server_path = tmp_path / "resources_servers" / "invalid-name"
        monkeypatch.setattr(
            nemo_gym.config.global_config,
            "_GLOBAL_CONFIG_DICT",
            OmegaConf.create({"entrypoint": str(server_path)}),
        )

        with pytest.raises(ScaffoldError, match="Python identifier"):
            init_resources_server()

        assert not server_path.exists()

    def test_server_supervisor_prefers_cwd_server_over_install(self, tmp_path: Path) -> None:
        """ng_run should use a local CWD server dir instead of the installed one."""
        # Create a fake local server dir in tmp_path (simulates user's own resources_servers/)
        local_server = tmp_path / "resources_servers" / "my_server"
        local_server.mkdir(parents=True)
        (local_server / "pyproject.toml").touch()
        (local_server / "uv.lock").touch()

        with patch.object(Path, "cwd", return_value=tmp_path):
            _cwd_path = Path.cwd() / Path("resources_servers", "my_server")
            dir_path = _cwd_path if _cwd_path.exists() else PARENT_DIR / Path("resources_servers", "my_server")

        assert dir_path == local_server

    def test_server_supervisor_falls_back_to_install_when_not_in_cwd(self, tmp_path: Path) -> None:
        """ng_run should fall back to PARENT_DIR when the server doesn't exist in CWD."""
        with patch.object(Path, "cwd", return_value=tmp_path):
            _cwd_path = Path.cwd() / Path("resources_servers", "arc_agi")
            dir_path = _cwd_path if _cwd_path.exists() else PARENT_DIR / Path("resources_servers", "arc_agi")

        assert dir_path == PARENT_DIR / "resources_servers" / "arc_agi"


class TestResolveServerDir:
    """`_resolve_server_dir` resolves a relative server dir against cwd first, then the install root."""

    def test_prefers_local_server_in_cwd(self, tmp_path: Path, monkeypatch) -> None:
        local = tmp_path / "resources_servers" / "my_server"
        local.mkdir(parents=True)
        (local / "pyproject.toml").touch()
        (local / "uv.lock").touch()
        monkeypatch.chdir(tmp_path)
        assert _resolve_server_dir(Path("resources_servers/my_server")) == local

    def test_falls_back_to_install_root(self, tmp_path: Path, monkeypatch) -> None:
        # Empty cwd (no local server) -> the built-in resolves under the install root.
        monkeypatch.chdir(tmp_path)
        rel = Path("resources_servers/arc_agi")
        assert _resolve_server_dir(rel) == PARENT_DIR / rel

    def test_refuses_a_local_server_without_install_marker_that_an_installed_one_would_replace(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        # NVIDIA-NeMo/Gym#4725: a local server dir without requirements.txt silently resolved to the installed one.
        local = tmp_path / "resources_servers" / "arc_agi"
        local.mkdir(parents=True)
        (local / "app.py").write_text("", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(
            ConfigError, match=r"contains server code but no requirements.txt or pyproject.toml, so Gym would use"
        ):
            _resolve_server_dir(Path("resources_servers/arc_agi"))

    def test_a_local_data_copy_without_server_code_still_resolves_to_the_installed_server(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        # Data paths such as resources_servers/<env>/data/example.jsonl resolve by name, so a local data copy
        # beside a built-in server name is legitimate and must not be mistaken for a server.
        data = tmp_path / "resources_servers" / "arc_agi" / "data"
        data.mkdir(parents=True)
        (data / "example.jsonl").write_text("{}\n", encoding="utf-8")
        # A helper script or package marker beside the data is not a server entrypoint.
        (data.parent / "__init__.py").write_text("", encoding="utf-8")
        (data.parent / "prepare_data.py").write_text("", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        rel = Path("resources_servers/arc_agi")
        assert _resolve_server_dir(rel) == PARENT_DIR / rel

    def test_a_local_server_without_install_marker_and_no_installed_one_resolves_locally(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        local = tmp_path / "resources_servers" / "only_here"
        local.mkdir(parents=True)
        (local / "app.py").write_text("", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        assert _resolve_server_dir(Path("resources_servers/only_here")) == local

    def test_refuses_a_search_dir_server_without_install_marker_that_an_installed_one_would_replace(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        # --search-dir and NEMO_GYM_EXTRA_ROOTS roots outrank cwd and the install root, so they get the same check.
        search_dir = tmp_path / "search"
        local = search_dir / "resources_servers" / "arc_agi"
        local.mkdir(parents=True)
        (local / "app.py").write_text("", encoding="utf-8")
        monkeypatch.setenv(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, str(search_dir))
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ConfigError, match="contains server code") as error:
            _resolve_server_dir(Path("resources_servers/arc_agi"))
        assert f"Server directory {local} contains" in str(error.value)

    def test_test_config_resolved_dir_path_uses_install_root(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = EnvironmentTestConfig(entrypoint="resources_servers/arc_agi")
        assert cfg.resolved_dir_path == PARENT_DIR / "resources_servers" / "arc_agi"


class TestServerSupervisorDryRunSpinup:
    """A dry run that fails to build a venv must not report success.

    uv creates the venv before installing into it, so a failed install still leaves an interpreter
    and an activate script behind.
    That venv satisfies skip_venv_if_present on the next run, so a swallowed exit code here shows up
    much later as an ImportError from a server.
    """

    def _supervisor(self, processes: dict) -> ServerSupervisor:
        supervisor = ServerSupervisor()
        supervisor._processes = processes
        return supervisor

    @pytest.mark.parametrize("source_checkout", [True, False], ids=["source-checkout", "wheel-install"])
    def test_server_process_uses_resolved_component_root(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, source_checkout: bool
    ) -> None:
        server_dir = tmp_path / "responses_api_agents" / "example"
        server_dir.mkdir(parents=True)
        (server_dir / "requirements.txt").write_text("nemo-gym\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        # A source checkout has pyproject.toml beside nemo_gym/; a wheel install's PARENT_DIR is
        # site-packages, whose component root must not be put ahead of a server venv's own packages.
        parent_dir = tmp_path / "gym-install"
        parent_dir.mkdir()
        if source_checkout:
            (parent_dir / "pyproject.toml").write_text("[project]\nname = 'nemo-gym'\n", encoding="utf-8")
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "PARENT_DIR", parent_dir)

        process = MagicMock(pid=123)
        process.poll.return_value = 0
        run = MagicMock(return_value=process)
        server_client = MagicMock()
        server_client.poll_for_status.return_value = "success"
        server_client_cls = MagicMock(return_value=server_client)
        server_client_cls.load_head_server_config.return_value = MagicMock()
        config = OmegaConf.create(
            {
                "example": {
                    "responses_api_agents": {
                        "example": {
                            "entrypoint": "app.py",
                            "host": "127.0.0.1",
                            "port": 5001,
                        }
                    }
                },
                "dry_run": True,
                "uv_venv_dir": str(tmp_path),
            }
        )
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "run_command", run)
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "setup_env_command", lambda *_: "setup"
        )
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor,
            "get_global_config_dict",
            MagicMock(return_value=config),
        )
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "initialize_ray", MagicMock())
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "ServerClient", server_client_cls)
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor.HeadServer,
            "run_webserver",
            MagicMock(return_value=(MagicMock(), MagicMock(), MagicMock())),
        )

        supervisor = ServerSupervisor()
        supervisor.start(MagicMock())

        assert run.call_args.kwargs["project_root"] == (tmp_path if source_checkout else None)
        extra_env = run.call_args.kwargs["extra_env"]
        assert extra_env[NEMO_GYM_CONFIG_PATH_ENV_VAR_NAME] == "example"
        assert OmegaConf.create(extra_env[NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME]) == config

    def _process(self, returncodes: list) -> MagicMock:
        process = MagicMock()
        process.poll.side_effect = returncodes
        return process

    def test_returns_when_every_process_succeeds(self) -> None:
        supervisor = self._supervisor({"a": self._process([0]), "b": self._process([None, 0])})

        supervisor.wait_for_dry_run_spinup()

    def test_raises_naming_each_failed_server(self) -> None:
        supervisor = self._supervisor(
            {"good": self._process([0]), "bad": self._process([1]), "worse": self._process([None, 2])}
        )

        with raises(RuntimeError) as excinfo:
            supervisor.wait_for_dry_run_spinup()

        message = str(excinfo.value)
        assert "`bad` exited with 1" in message
        assert "`worse` exited with 2" in message
        assert "good" not in message
        assert "2 servers" in message

    def test_a_single_failure_reads_as_one_server(self) -> None:
        supervisor = self._supervisor({"only": self._process([3])})

        with raises(RuntimeError, match="1 server"):
            supervisor.wait_for_dry_run_spinup()


class TestServerSupervisorLaunchEnvironment:
    """ServerSupervisor.start must pass config dict and path via process environment rather than command line."""

    def test_secrets_passed_in_env_not_command_line(self, monkeypatch: MonkeyPatch) -> None:
        from nemo_gym.config.global_config import (
            NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME,
            NEMO_GYM_CONFIG_PATH_ENV_VAR_NAME,
        )

        cfg = OmegaConf.create(
            {
                "dry_run": True,
                "verbose": False,
                "uv_venv_dir": str(PARENT_DIR),
                "test_server": {
                    "resources_servers": {
                        "dummy": {
                            "entrypoint": "app.py",
                            "domain": "other",
                            "host": "127.0.0.1",
                            "port": 8000,
                            "secret_token": "sk-super-secret-12345",
                        }
                    }
                },
            }
        )
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "get_global_config_dict", lambda **kwargs: cfg
        )
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "configure_telemetry_env", MagicMock()
        )
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "init_telemetry", MagicMock())
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "initialize_ray", MagicMock())
        mock_head_instance = MagicMock()
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor.HeadServer,
            "run_webserver",
            MagicMock(return_value=(MagicMock(), MagicMock(), mock_head_instance)),
        )
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor,
            "_resolve_server_dir",
            lambda p: Path("/mock/server/dir"),
        )
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "setup_env_command", lambda *args: "echo setup"
        )
        mock_client = MagicMock()
        mock_client.poll_for_status.return_value = "success"
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "ServerClient", MagicMock(return_value=mock_client)
        )

        captured_calls = []

        def mock_run_command(cmd, dir_path, server_name="", extra_env=None, **kwargs):
            mock_proc = MagicMock()
            mock_proc.pid = 12345
            captured_calls.append((cmd, extra_env))
            return mock_proc

        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "run_command", mock_run_command)
        supervisor = ServerSupervisor()
        supervisor.wait_for_dry_run_spinup = MagicMock()
        supervisor.start(MagicMock())

        assert len(captured_calls) == 1
        cmd, extra_env = captured_calls[0]
        # Command line must NOT contain the sensitive config dict or secret token
        assert "NEMO_GYM_CONFIG_DICT=" not in cmd
        assert "sk-super-secret-12345" not in cmd
        # Process environment block MUST contain the config dict with the secret
        assert extra_env is not None
        assert "sk-super-secret-12345" in extra_env[NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME]
        assert extra_env[NEMO_GYM_CONFIG_PATH_ENV_VAR_NAME] == "test_server"


class TestServerSupervisorH2PingSidecar:
    """ServerSupervisor starts the sidecar before the servers, stops it after them, and skips it in a dry run."""

    def _patch_launch(self, monkeypatch: MonkeyPatch, cfg, events: list) -> None:
        monkeypatch.setattr(nemo_gym.cli.env, "get_global_config_dict", lambda **kwargs: cfg)
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "get_global_config_dict", lambda **kwargs: cfg
        )
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "configure_telemetry_env", MagicMock()
        )
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "init_telemetry", MagicMock())
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "initialize_ray", MagicMock())
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor.HeadServer,
            "run_webserver",
            MagicMock(return_value=(MagicMock(), MagicMock(), MagicMock())),
        )
        monkeypatch.setattr(nemo_gym.cli.env, "_resolve_server_dir", lambda p: Path("/mock/server/dir"))
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor,
            "_resolve_server_dir",
            lambda p: Path("/mock/server/dir"),
        )
        monkeypatch.setattr(nemo_gym.cli.env, "setup_env_command", lambda *args: "echo setup")
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "setup_env_command", lambda *args: "echo setup"
        )
        mock_client = MagicMock()
        mock_client.poll_for_status.return_value = "success"
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "ServerClient", MagicMock(return_value=mock_client)
        )

        def mock_run_command(cmd, dir_path, server_name="", extra_env=None, **kwargs):
            events.append(("server", extra_env))
            return MagicMock(pid=1, **{"poll.return_value": None})

        monkeypatch.setattr(nemo_gym.cli.env, "run_command", mock_run_command)
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "run_command", mock_run_command)

    def _config(self, dry_run: bool):
        return OmegaConf.create(
            {
                "dry_run": dry_run,
                "verbose": False,
                "uv_venv_dir": str(PARENT_DIR),
                "policy_base_url": "https://abc.invocation.api.nvcf.nvidia.com/v1",
                "test_server": {
                    "resources_servers": {
                        "dummy": {"entrypoint": "app.py", "domain": "other", "host": "127.0.0.1", "port": 8000}
                    }
                },
            }
        )

    def test_starts_before_servers_and_stops_after(self, monkeypatch: MonkeyPatch) -> None:
        from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME

        cfg = self._config(dry_run=False)
        events: list = []
        self._patch_launch(monkeypatch, cfg, events)
        manager = MagicMock()
        manager.stop.side_effect = lambda: events.append("sidecar stopped")

        def fake_start(global_config_dict):
            events.append("sidecar started")
            global_config_dict["policy_base_url"] = "http://127.0.0.1:1250/v1"
            return manager

        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "start_h2_ping_sidecar", fake_start)
        supervisor = ServerSupervisor()
        supervisor.wait_for_server_readiness = MagicMock()
        supervisor.start(MagicMock())

        assert events[0] == "sidecar started"
        _, extra_env = events[1]
        # The servers learn their URLs from the serialized config, so it must carry the rewritten one.
        assert "http://127.0.0.1:1250/v1" in extra_env[NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME]

        supervisor.poll = ServerSupervisor.poll.__get__(supervisor)
        supervisor._head_server_thread = MagicMock(is_alive=lambda: True)
        supervisor.poll()
        manager.check.assert_called_once()

        supervisor.shutdown()
        assert events[-1] == "sidecar stopped"
        manager.stop.assert_called_once()
        assert supervisor._h2_ping_sidecar is None

    def test_failed_sidecar_start_aborts_before_any_server(self, monkeypatch: MonkeyPatch) -> None:
        events: list = []
        self._patch_launch(monkeypatch, self._config(dry_run=False), events)
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor,
            "start_h2_ping_sidecar",
            MagicMock(side_effect=RuntimeError("no port")),
        )
        supervisor = ServerSupervisor()

        with raises(RuntimeError, match="no port"):
            supervisor.start(MagicMock())

        assert events == []

    def test_dry_run_starts_no_sidecar(self, monkeypatch: MonkeyPatch) -> None:
        events: list = []
        self._patch_launch(monkeypatch, self._config(dry_run=True), events)
        start = MagicMock()
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "start_h2_ping_sidecar", start)
        supervisor = ServerSupervisor()
        supervisor.wait_for_dry_run_spinup = MagicMock()
        supervisor.start(MagicMock())
        start.assert_not_called()


class TestServerSupervisorFreshPortRetry:
    def test_default_start_moves_to_a_fresh_port_after_a_port_clash(self) -> None:
        supervisor = ServerSupervisor()
        starts: list[int] = []

        def start(_config) -> None:
            starts.append(1)
            if len(starts) == 1:
                supervisor._head_server = MagicMock()
                supervisor._head_server_thread = MagicMock()
                raise ServerStartFailedError("in use", server_name="head_server", errno=errno.EADDRINUSE)

        supervisor._start = start
        supervisor._move_to_a_fresh_port = MagicMock(return_value=True)

        supervisor.start(MagicMock())

        assert len(starts) == 2
        supervisor._move_to_a_fresh_port.assert_called_once()


class TestServerSupervisorRayStartup:
    """ServerSupervisor.start starts or joins Ray only when a configured server may use it."""

    def _start(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, *, ray_enabled: bool | None, ray_installed: bool
    ) -> tuple[MagicMock, MagicMock]:
        declaration = "" if ray_enabled is None else f"    ray_enabled = {ray_enabled}\n"
        (tmp_path / "app.py").write_text(f"class Server:\n{declaration}    pass\nServer.run_webserver()\n")
        cfg = OmegaConf.create(
            {
                "dry_run": True,
                "verbose": False,
                "uv_venv_dir": str(PARENT_DIR),
                "test_server": {
                    "resources_servers": {
                        "dummy": {"entrypoint": "app.py", "domain": "other", "host": "127.0.0.1", "port": 8000}
                    }
                },
            }
        )
        monkeypatch.setattr(nemo_gym.cli.env, "get_global_config_dict", lambda **kwargs: cfg)
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "get_global_config_dict", lambda **kwargs: cfg
        )
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "configure_telemetry_env", MagicMock()
        )
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "init_telemetry", MagicMock())
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "ray_is_installed", lambda: ray_installed
        )
        initialize_ray = MagicMock()
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "initialize_ray", initialize_ray)
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor.HeadServer,
            "run_webserver",
            MagicMock(return_value=(MagicMock(), MagicMock(), MagicMock())),
        )
        monkeypatch.setattr(nemo_gym.cli.env, "_resolve_server_dir", lambda p: tmp_path)
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "_resolve_server_dir", lambda p: tmp_path
        )
        monkeypatch.setattr(nemo_gym.cli.env, "setup_env_command", lambda *args: "echo setup")
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "setup_env_command", lambda *args: "echo setup"
        )
        mock_client = MagicMock()
        mock_client.poll_for_status.return_value = "success"
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "ServerClient", MagicMock(return_value=mock_client)
        )
        run_command = MagicMock(return_value=MagicMock(pid=12345))
        monkeypatch.setattr(nemo_gym.cli.env, "run_command", run_command)
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "run_command", run_command)

        supervisor = ServerSupervisor()
        supervisor.wait_for_dry_run_spinup = MagicMock()
        supervisor.start(MagicMock())
        return initialize_ray, run_command

    @pytest.mark.parametrize(
        ("ray_enabled", "ray_installed", "expect_ray"),
        [
            (False, True, False),
            (True, True, True),
            (None, True, False),
            (False, False, False),
            (None, False, False),
        ],
    )
    def test_ray_follows_configured_server_declarations(
        self,
        monkeypatch: MonkeyPatch,
        tmp_path: Path,
        ray_enabled: bool | None,
        ray_installed: bool,
        expect_ray: bool,
    ) -> None:
        initialize_ray, run_command = self._start(
            monkeypatch, tmp_path, ray_enabled=ray_enabled, ray_installed=ray_installed
        )

        assert initialize_ray.called is expect_ray
        run_command.assert_called_once()
        # Servers that don't declare Ray can't quietly start a private cluster on their first Ray call.
        auto_connect = run_command.call_args.kwargs["extra_env"].get("RAY_ENABLE_AUTO_CONNECT")
        assert auto_connect == (None if expect_ray else "0")

    def test_ray_server_without_ray_installed_fails_before_launching_anything(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        with raises(ConfigError, match=r"test_server(.|\n)*nemo-gym\[ray\]"):
            self._start(monkeypatch, tmp_path, ray_enabled=True, ray_installed=False)


class TestServerSupervisorServerReadiness:
    def test_marks_head_ready_only_after_servers_and_model_endpoints(self) -> None:
        supervisor = ServerSupervisor()
        supervisor._head_server_instance = MagicMock()
        events = []
        supervisor.wait_for_spinup = MagicMock(side_effect=lambda: events.append("servers"))
        supervisor._start_memory_profiler = MagicMock(side_effect=lambda: events.append("memory"))
        supervisor.wait_for_model_endpoints = MagicMock(side_effect=lambda _config: events.append("models"))
        supervisor._head_server_instance.mark_ready.side_effect = lambda: events.append("head")
        config = OmegaConf.create({})

        supervisor.wait_for_server_readiness(config)

        assert events == ["servers", "memory", "models", "head"]
        supervisor.wait_for_model_endpoints.assert_called_once_with(config)

    def test_memory_profiler_uses_spawned_server_metadata(self, monkeypatch: MonkeyPatch) -> None:
        from nemo_gym.telemetry.config import MemoryProfilingConfig

        profiler = MagicMock()
        profiler_type = MagicMock(return_value=profiler)
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "MemoryProfiler", profiler_type)
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor,
            "get_telemetry",
            MagicMock(return_value=SimpleNamespace(is_exporting=True)),
        )
        supervisor = ServerSupervisor()
        supervisor._memory_profiling_config = MemoryProfilingConfig(enabled=True, interval_seconds=2.5)
        supervisor._telemetry_metrics_enabled = True
        supervisor._server_instance_display_configs = [
            SimpleNamespace(process_name="weather", server_type="resources_servers", pid=123)
        ]

        supervisor._start_memory_profiler()

        targets = profiler_type.call_args.args[0]
        assert [(target.name, target.server_type, target.pid) for target in targets] == [
            ("weather", "resources_servers", 123)
        ]
        assert profiler_type.call_args.kwargs["interval_seconds"] == 2.5
        profiler.start.assert_called_once_with()

    @pytest.mark.parametrize("failing_method", ["wait_for_spinup", "wait_for_model_endpoints"])
    def test_readiness_failure_leaves_head_health_unready(self, failing_method: str) -> None:
        from fastapi.testclient import TestClient

        from nemo_gym.config.config_types import BaseServerConfig
        from nemo_gym.server_runtime.registry_server import HeadServer

        supervisor = ServerSupervisor()
        supervisor._head_server_instance = HeadServer(config=BaseServerConfig(host="", port=0))
        supervisor.wait_for_spinup = MagicMock()
        supervisor.wait_for_model_endpoints = MagicMock()
        getattr(supervisor, failing_method).side_effect = RuntimeError("readiness failed")

        with TestClient(supervisor._head_server_instance.setup_webserver()) as client:
            with raises(RuntimeError, match="readiness failed"):
                supervisor.wait_for_server_readiness(OmegaConf.create({}))

            response = client.get("/health")
            assert response.status_code == 503
            assert response.json() == {"status": "starting"}

    def test_server_spinup_timeout_names_waiting_servers(self, monkeypatch: MonkeyPatch) -> None:
        supervisor = ServerSupervisor()
        supervisor._server_spinup_timeout_seconds = 1.0
        supervisor._server_instance_display_configs = [SimpleNamespace(process_name="broken")]
        supervisor.poll = MagicMock()
        supervisor.check_http_server_statuses = MagicMock(return_value=[("broken", "connection_error")])
        monotonic_mock = MagicMock(side_effect=[0.0, 2.0])
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "monotonic", monotonic_mock)

        with raises(RuntimeError, match="Timed out after 1s.*broken") as excinfo:
            supervisor.wait_for_spinup()

        assert "`++server_spinup_timeout_seconds=<seconds>`" in str(excinfo.value)
        assert "set it to 0" in str(excinfo.value)
        supervisor.poll.assert_called_once_with()

    def test_server_spinup_deadline_bounds_multiple_stalled_servers(self) -> None:
        """Each probe used to wait its full 5s, so the deadline was checked only after every server had been tried."""
        import socket

        from nemo_gym.client.server_client import ServerClient
        from nemo_gym.config.config_types import BaseServerConfig

        # A listening socket that never accepts completes the TCP handshake and then never answers.
        stalled_sockets = []
        servers = {}
        for name in ["stalled_a", "stalled_b"]:
            stalled_socket = socket.socket()
            stalled_socket.bind(("127.0.0.1", 0))
            stalled_socket.listen()
            stalled_sockets.append(stalled_socket)
            servers[name] = {
                "resources_servers": {name: {"host": "127.0.0.1", "port": stalled_socket.getsockname()[1]}}
            }

        supervisor = ServerSupervisor()
        supervisor._server_spinup_timeout_seconds = 1.0
        supervisor._server_client = ServerClient(
            head_server_config=BaseServerConfig(host="127.0.0.1", port=0),
            global_config_dict=OmegaConf.create(servers),
        )
        supervisor._server_instance_display_configs = [
            SimpleNamespace(process_name=name, config_path=name) for name in servers
        ]
        supervisor.poll = MagicMock()

        started_at = nemo_gym.server_runtime.supervisor.server_supervisor.monotonic()
        try:
            with raises(RuntimeError, match="stalled_a, stalled_b"):
                supervisor.wait_for_spinup()
        finally:
            for stalled_socket in stalled_sockets:
                stalled_socket.close()

        assert nemo_gym.server_runtime.supervisor.server_supervisor.monotonic() - started_at < 3.0

    def test_zero_server_spinup_timeout_waits_without_a_deadline(self, monkeypatch: MonkeyPatch) -> None:
        supervisor = ServerSupervisor()
        supervisor._server_spinup_timeout_seconds = 0.0
        supervisor._server_instance_display_configs = [SimpleNamespace(process_name="slow")]
        supervisor.poll = MagicMock()
        supervisor.display_server_instance_info = MagicMock()
        supervisor.check_http_server_statuses = MagicMock(
            side_effect=[[("slow", "connection_error")]] * 3 + [[("slow", "success")]]
        )
        # A clock that has run far past the default budget must not end the wait.
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "monotonic", MagicMock(return_value=1e9)
        )
        sleep_mock = MagicMock()
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "sleep", sleep_mock)

        supervisor.wait_for_spinup()

        assert supervisor.check_http_server_statuses.call_count == 4
        for call in supervisor.check_http_server_statuses.call_args_list:
            assert call.kwargs == {"deadline": None}
        assert [call.args for call in sleep_mock.call_args_list] == [(3,)] * 3


class TestServerSpinupTimeoutFromConfig:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [(1, 1.0), (2.5, 2.5), ("600", 600.0), (0, 0.0), (None, 600.0)],
        ids=["int", "float", "numeric_string", "zero", "null"],
    )
    def test_normalizes_numeric_values(self, value: object, expected: float) -> None:
        config = OmegaConf.create({nemo_gym.config.global_config.SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME: value})

        assert nemo_gym.server_runtime.supervisor.server_supervisor._server_spinup_timeout_seconds(config) == expected

    def test_absent_key_uses_the_config_parser_default(self) -> None:
        assert (
            nemo_gym.server_runtime.supervisor.server_supervisor._server_spinup_timeout_seconds(OmegaConf.create({}))
            == 600.0
        )

    def test_environment_interpolation_yields_a_number(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("GYM_STARTUP_TIMEOUT", "900")
        config = OmegaConf.create(
            {nemo_gym.config.global_config.SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME: "${oc.env:GYM_STARTUP_TIMEOUT}"}
        )

        assert nemo_gym.server_runtime.supervisor.server_supervisor._server_spinup_timeout_seconds(config) == 900.0

    @pytest.mark.parametrize("value", ["ten minutes", [600]])
    def test_malformed_value_is_a_config_error(self, value: object) -> None:
        config = OmegaConf.create({nemo_gym.config.global_config.SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME: value})

        with raises(ConfigError, match="server_spinup_timeout_seconds` must be a number of seconds"):
            nemo_gym.server_runtime.supervisor.server_supervisor._server_spinup_timeout_seconds(config)


class TestServerSupervisorStartUnwind:
    """Every caller calls start() outside its own try, so start() must release what it acquired."""

    @pytest.mark.parametrize(
        "error",
        [
            RuntimeError("Process `broken` finished unexpectedly!"),
            ConfigError("model endpoint never answered"),
            KeyboardInterrupt(),
        ],
        ids=["server_crash", "endpoint_timeout", "interrupt"],
    )
    def test_startup_failure_shuts_down_and_reraises(self, error: BaseException) -> None:
        supervisor = ServerSupervisor()
        supervisor._start = MagicMock(side_effect=error)
        supervisor.shutdown = MagicMock()

        with raises(type(error)) as excinfo:
            supervisor.start(None)

        assert excinfo.value is error
        supervisor.shutdown.assert_called_once_with()

    def test_successful_start_leaves_servers_running(self) -> None:
        supervisor = ServerSupervisor()
        supervisor._start = MagicMock()
        supervisor.shutdown = MagicMock()

        supervisor.start(None)

        supervisor.shutdown.assert_not_called()

    def test_invalid_timeout_fails_before_anything_starts(self, monkeypatch: MonkeyPatch) -> None:
        """Runs the real start() and shutdown(), so cleanup state must already exist at the earliest failure."""
        config = OmegaConf.create(
            {nemo_gym.config.global_config.SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME: "ten minutes"}
        )
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor,
            "get_global_config_dict",
            MagicMock(return_value=config),
        )
        monkeypatch.setattr(nemo_gym.cli.env.GlobalConfigDictParser, "raise_on_no_server_instances", MagicMock())
        initialize_ray = MagicMock()
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "initialize_ray", initialize_ray)
        run_command = MagicMock()
        monkeypatch.setattr(nemo_gym.cli.env, "run_command", run_command)

        supervisor = ServerSupervisor()
        with raises(ConfigError, match="server_spinup_timeout_seconds"):
            supervisor.start(None)

        initialize_ray.assert_not_called()
        run_command.assert_not_called()
        assert supervisor._processes == {}
        assert supervisor._head_server is None

    def test_failure_after_spawning_stops_the_spawned_server_with_real_shutdown(self) -> None:
        supervisor = ServerSupervisor()
        process = MagicMock()
        process.wait.return_value = 0
        error = RuntimeError("Process `broken` finished unexpectedly!")

        def spawn_then_fail(_config: object) -> None:
            supervisor._processes["healthy"] = process
            raise error

        supervisor._start = MagicMock(side_effect=spawn_then_fail)

        with raises(RuntimeError) as excinfo:
            supervisor.start(None)

        assert excinfo.value is error
        process.send_signal.assert_called_once()
        assert supervisor._processes == {}


class TestServerSupervisorShutdownReap:
    """ServerSupervisor.shutdown must reap every server subprocess on every exit path."""

    def _make_supervisor_with_processes(self, processes: dict) -> ServerSupervisor:
        supervisor = ServerSupervisor()
        supervisor._processes = processes
        supervisor._head_server = MagicMock()
        supervisor._head_server_thread = MagicMock()
        return supervisor

    def test_kill_is_followed_by_reap_wait(self) -> None:
        good = MagicMock()
        good.wait.return_value = 0
        bad = MagicMock()
        bad.wait.side_effect = [TimeoutExpired(cmd="bad", timeout=_GRACEFUL_SHUTDOWN_TIMEOUT_SEC), 0]

        supervisor = self._make_supervisor_with_processes({"good_server": good, "bad_server": bad})
        supervisor.shutdown()

        good.send_signal.assert_called_once()
        bad.send_signal.assert_called_once()
        good.kill.assert_not_called()
        bad.kill.assert_called_once()
        assert good.wait.call_count == 1
        assert bad.wait.call_count == 2
        assert supervisor._processes == {}

    def test_unreaped_server_after_sigkill_is_warned(self, capsys) -> None:
        zombie = MagicMock()
        zombie.wait.side_effect = TimeoutExpired(cmd="zombie", timeout=_GRACEFUL_SHUTDOWN_TIMEOUT_SEC)

        supervisor = self._make_supervisor_with_processes({"zombie_server": zombie})
        supervisor.shutdown()

        zombie.kill.assert_called_once()
        assert zombie.wait.call_count == 2
        out: str = capsys.readouterr().out
        assert "zombie_server" in out
        assert f"{_GRACEFUL_SHUTDOWN_TIMEOUT_SEC}s timeout" in out
        assert f"{_FORCE_KILL_REAP_TIMEOUT_SEC}s after SIGKILL" in out

    def test_shutdown_message_matches_actual_timeout(self, capsys) -> None:
        bad = MagicMock()
        bad.wait.side_effect = [TimeoutExpired(cmd="bad", timeout=_GRACEFUL_SHUTDOWN_TIMEOUT_SEC), 0]
        supervisor = self._make_supervisor_with_processes({"bad": bad})
        supervisor.shutdown()

        out: str = capsys.readouterr().out
        assert f"{_GRACEFUL_SHUTDOWN_TIMEOUT_SEC}s timeout" in out

    def test_graceful_termination_does_not_kill(self) -> None:
        a = MagicMock()
        a.wait.return_value = 0
        b = MagicMock()
        b.wait.return_value = 0
        supervisor = self._make_supervisor_with_processes({"a": a, "b": b})
        supervisor.shutdown()

        a.kill.assert_not_called()
        b.kill.assert_not_called()
        assert a.wait.call_count == 1
        assert b.wait.call_count == 1
        assert supervisor._processes == {}

    def test_memory_profiler_stops_before_servers(self) -> None:
        profiler = MagicMock()
        process = MagicMock()
        process.wait.return_value = 0
        process.send_signal.side_effect = lambda _signal: profiler.stop.assert_called_once_with()
        supervisor = self._make_supervisor_with_processes({"server": process})
        supervisor._memory_profiler = profiler

        supervisor.shutdown()

        profiler.stop.assert_called_once_with()
        assert supervisor._memory_profiler is None

    def test_second_shutdown_does_not_repeat_teardown(self) -> None:
        process = MagicMock()
        process.wait.return_value = 0
        supervisor = self._make_supervisor_with_processes({"server": process})
        head_server_thread = supervisor._head_server_thread

        supervisor.shutdown()
        supervisor.shutdown()

        process.send_signal.assert_called_once()
        head_server_thread.join.assert_called_once_with()
        assert supervisor._head_server is None

    def test_shutdown_before_head_server_started(self) -> None:
        supervisor = ServerSupervisor()
        supervisor._processes = {}
        supervisor._head_server = None

        supervisor.shutdown()

        assert supervisor._processes == {}


class TestExitCleanlyOnConfigError:
    """The CLI decorator turns ConfigError into a clean message + non-zero exit, not a traceback."""

    # Every CLI entrypoint that must carry the clean-error contract (each calls get_global_config_dict
    # and wears @exit_cleanly_on_config_error). Keep this list in sync when decorating new commands —
    # it's the single place that asserts each one actually exits cleanly on a config error.
    DECORATED_COMMANDS = [
        run,
        validate,
        init_environment,
        run_manifest_test,
        dump_config,
        status,
        pip_list,
    ]
    # The `gym dataset` entrypoints read the config through their own module's `get_global_config_dict`, so they are
    # listed (and patched) separately.
    DECORATED_DATASET_COMMANDS = [
        nemo_gym.cli.dataset.upload_jsonl_dataset_cli,
        nemo_gym.cli.dataset.download_jsonl_dataset_cli,
        nemo_gym.cli.dataset.upload_jsonl_dataset_to_hf_cli,
        nemo_gym.cli.dataset.download_jsonl_dataset_from_hf_cli,
        nemo_gym.cli.dataset.delete_jsonl_dataset_from_gitlab_cli,
        nemo_gym.cli.dataset.upload_jsonl_dataset_to_hf_and_delete_gitlab_cli,
        nemo_gym.cli.dataset.materialize_prompts_cli,
        nemo_gym.cli.dataset.prepare_data,
    ]

    def test_config_error_becomes_clean_exit(self) -> None:
        @exit_cleanly_on_config_error
        def boom():
            raise NoServerInstancesError("nothing to run")

        with raises(SystemExit) as exc_info:
            boom()
        assert exc_info.value.code == 1

    @pytest.mark.parametrize("error_kind", ["config", "incomplete", "stopped"])
    def test_long_override_stays_on_one_line(self, monkeypatch: MonkeyPatch, error_kind: str) -> None:
        # Each message the decorator prints can carry an override to copy, such as the one the missing-value error
        # prints: a key longer than the console must come out whole on one line, not broken at the console width.
        key = "gsm8k_math_with_judge_claude_code_agent.responses_api_agents.claude_code_agent.sandbox_config.image"
        out = io.StringIO()
        # A color terminal, so styling inside the override would show up as escape codes.
        console = Console(file=out, width=40, force_terminal=True, color_system="standard")
        monkeypatch.setattr(rich, "get_console", lambda: console)

        class _StopError(RuntimeError):
            stop_exit_code = 76

        @exit_cleanly_on_config_error
        def boom() -> None:
            if error_kind == "config":
                config = OmegaConf.from_dotlist([f"{key}=???"])
                GlobalConfigDictParser().raise_on_missing_values(config)
            message = f"Retry with [x]:\n  ++{key}=<value>"
            raise IncompleteEvaluationError(message) if error_kind == "incomplete" else _StopError(message)

        with raises(SystemExit) as exc_info:
            boom()
        assert (
            exc_info.value.code
            == {"config": 1, "incomplete": IncompleteEvaluationError.exit_code, "stopped": 76}[error_kind]
        )
        lines = out.getvalue().splitlines()
        assert f"  ++{key}=<value>" in lines
        if error_kind == "config":
            assert f"  - {key}" in lines
        else:
            # The message is escaped, so '[x]' is printed, not read as rich markup.
            assert "Retry with [x]:" in lines[0]

    def test_non_config_error_propagates(self) -> None:
        # The decorator must catch ONLY ConfigError. A non-ConfigError propagates unchanged — same
        # type and message, as a normal traceback — and is NOT converted to SystemExit (contrast
        # with test_config_error_becomes_clean_exit); requiring RuntimeError here, not SystemExit,
        # is what asserts the error type is left untouched.
        @exit_cleanly_on_config_error
        def boom():
            raise RuntimeError("unexpected")

        with raises(RuntimeError, match="unexpected"):
            boom()

    def test_success_passes_through(self) -> None:
        @exit_cleanly_on_config_error
        def ok():
            return 42

        assert ok() == 42

    def test_config_error_base_catches_subclasses(self) -> None:
        assert issubclass(NoServerInstancesError, ConfigError)

    @pytest.mark.parametrize("command", DECORATED_COMMANDS)
    def test_command_exits_cleanly_on_config_error(self, monkeypatch: MonkeyPatch, command) -> None:
        # A ConfigError surfacing from config parsing becomes exit(1), not a traceback. Without the
        # decorator the ConfigError would propagate as itself, so asserting SystemExit is exactly what
        # proves each command is decorated.
        def _raise(*args, **kwargs):
            raise NoServerInstancesError("nothing configured to run")

        monkeypatch.setattr(nemo_gym.cli.env, "get_global_config_dict", _raise)
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "get_global_config_dict", _raise)
        monkeypatch.setattr(nemo_gym.cli.env, "_command_overrides", _raise)

        with raises(SystemExit) as exc_info:
            command()
        assert exc_info.value.code == 1

    @pytest.mark.parametrize("command", DECORATED_COMMANDS)
    def test_command_propagates_non_config_error(self, monkeypatch: MonkeyPatch, command) -> None:
        # The decorator must only swallow ConfigError; an unexpected error must surface unchanged.
        def _raise(*args, **kwargs):
            raise RuntimeError("unexpected")

        monkeypatch.setattr(nemo_gym.cli.env, "get_global_config_dict", _raise)
        monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "get_global_config_dict", _raise)
        monkeypatch.setattr(nemo_gym.cli.env, "_command_overrides", _raise)

        with raises(RuntimeError, match="unexpected"):
            command()

    @pytest.mark.parametrize("command", DECORATED_DATASET_COMMANDS)
    def test_dataset_command_exits_cleanly_on_config_error(self, monkeypatch: MonkeyPatch, command) -> None:
        def _raise(*args, **kwargs):
            raise ConfigPathNotFoundError("config_paths entry 'missing.yaml' was not found.")

        monkeypatch.setattr(nemo_gym.cli.dataset, "get_global_config_dict", _raise)

        with raises(SystemExit) as exc_info:
            command()
        assert exc_info.value.code == 1

    @pytest.mark.parametrize("command", DECORATED_DATASET_COMMANDS)
    def test_dataset_command_propagates_non_config_error(self, monkeypatch: MonkeyPatch, command) -> None:
        def _raise(*args, **kwargs):
            raise RuntimeError("unexpected")

        monkeypatch.setattr(nemo_gym.cli.dataset, "get_global_config_dict", _raise)

        with raises(RuntimeError, match="unexpected"):
            command()


class TestValidate:
    def _validate_config(self, monkeypatch: MonkeyPatch, tmp_path: Path, config_yaml: str) -> None:
        """Run the real `validate()` against a config file (no mocking of the parse path)."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(config_yaml)
        # chdir to a clean dir so a repo-local env.yaml isn't picked up; clear the parse cache.
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["gym", f"+config_paths=[{config_file}]"])
        monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", None)
        validate()

    def test_valid_config_passes(self, monkeypatch: MonkeyPatch, tmp_path, capsys) -> None:
        # A well-formed config (real parse, real checks) -> "valid".
        self._validate_config(
            monkeypatch,
            tmp_path,
            "my_server:\n  resources_servers:\n    my_server:\n      entrypoint: app.py\n      domain: other\n",
        )
        assert "valid" in capsys.readouterr().out.lower()

    def test_incomplete_config_warning_prints_error_verbatim(
        self, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # The warning repeats the composition error as plain text: '[...]' in it is not read as markup, and on a
        # color terminal no part of it is styled.
        # A color terminal for the console the warning builds, so styling would show up as escape codes. Patching
        # it, not FORCE_COLOR, keeps rich's global console (used by the "valid" line) uncolored for later tests.
        monkeypatch.setattr(
            nemo_gym.cli.env, "Console", functools.partial(Console, force_terminal=True, color_system="standard")
        )
        message = "Pass ++a.b[0]=<value>, not [bold]x[/bold] or [/oops]: 'quoted' 123"
        calls: list[dict] = []

        def _compose(**kwargs: object) -> DictConfig:
            calls.append(kwargs)
            if len(calls) == 1:
                raise ConfigError(message)
            return OmegaConf.create({})

        monkeypatch.setattr(nemo_gym.cli.env, "get_global_config_dict", _compose)
        monkeypatch.setattr(sys, "argv", ["gym"])

        validate()

        assert len(calls) == 2
        assert (
            calls[1]["global_config_dict_parser_config"].initial_global_config_dict
            == GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT
        )
        assert message in capsys.readouterr().err.splitlines()

    def test_incomplete_config_warning_keeps_lines_whole(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Without --strict, a config that only lacks the policy model warns with the composition error, which names
        # a long config key. Each of its lines reaches stderr whole, however narrow the console. Narrowing only the
        # console the warning builds, not COLUMNS, leaves rich's global console at its usual width for later tests.
        monkeypatch.setattr(nemo_gym.cli.env, "Console", functools.partial(Console, width=40))
        server = "a_resources_server_instance_with_a_long_name"
        self._validate_config(
            monkeypatch,
            tmp_path,
            f"{server}:\n  resources_servers:\n    my_server:\n      entrypoint: app.py\n      domain: other\n"
            "      judge_base_url: ${policy_base_url}\n",
        )
        captured = capsys.readouterr()
        assert "valid" in captured.out.lower()
        assert (
            f"Config value '{server}.resources_servers.my_server.judge_base_url' references 'policy_base_url', "
            "which is not set after merging."
        ) in captured.err.splitlines()

    @pytest.mark.parametrize("command", [validate, dump_config])
    @pytest.mark.parametrize(
        "override,options",
        [("+sampling_options={}", {}), ("+sampling_options.generation={}", {"generation": {}})],
    )
    def test_offline_commands_ignore_non_server_mappings(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, capsys, command, override: str, options: dict[str, object]
    ) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "my_server:\n  resources_servers:\n    my_server:\n      entrypoint: app.py\n      domain: other\n"
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["gym", f"+config_paths=[{config_file}]", override])
        monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", None)

        command()

        captured = capsys.readouterr()
        assert "Could not check" not in captured.err
        if command is validate:
            assert "Config is valid" in captured.out
        else:
            resolved = OmegaConf.create(captured.out)
            assert OmegaConf.to_container(resolved.sampling_options) == options
            assert resolved.my_server.resources_servers.my_server.entrypoint == "app.py"

    def test_unknown_cross_reference_exits_nonzero(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        # An agent referencing a resources server that isn't defined -> ServerRefNotFoundError ->
        # clean exit(1) (real cross-reference validation, not a mock).
        bad = (
            "my_agent:\n"
            "  responses_api_agents:\n"
            "    a:\n"
            "      entrypoint: app.py\n"
            "      resources_server:\n        type: resources_servers\n        name: does_not_exist\n"
            "      model_server:\n        type: responses_api_models\n        name: policy_model\n"
        )
        with raises(SystemExit) as exc_info:
            self._validate_config(monkeypatch, tmp_path, bad)
        assert exc_info.value.code == 1

    @staticmethod
    def _environment_server_config(environment_server_block: str) -> str:
        """A resources server and an agent fronted by `my_env`, whose server type and fields the block gives."""
        return (
            "my_resources:\n  resources_servers:\n    my_resources:\n      entrypoint: app.py\n      domain: other\n"
            "my_agent:\n"
            "  responses_api_agents:\n"
            "    simple_agent:\n"
            "      entrypoint: app.py\n"
            "      resources_server:\n        type: resources_servers\n        name: my_resources\n"
            "      model_server:\n        type: responses_api_models\n        name: policy_model\n"
            "my_env:\n  environment_servers:\n" + environment_server_block
        )

    _SINGLE_AGENT_TURN_LEGACY = (
        "    single_agent_turn_legacy:\n"
        "      entrypoint: app.py\n"
        "      resources_server:\n        type: resources_servers\n        name: my_resources\n"
        "      agent_server:\n        type: responses_api_agents\n        name: my_agent\n"
    )

    def test_environment_server_block_is_checked_against_its_server_config(
        self, monkeypatch: MonkeyPatch, tmp_path, capsys
    ) -> None:
        # The block passes every type-level check, so validation used to print "valid" and only `gym env start`
        # failed, when single_agent_turn_legacy launched and validated it against its own config class.
        monkeypatch.setenv("COLUMNS", "1000")  # rich soft-wraps at 80 columns off-TTY, splitting the paths
        block = self._SINGLE_AGENT_TURN_LEGACY + "      resources_tool_transport: [direct_http]\n"

        with raises(SystemExit) as exc_info:
            self._validate_config(monkeypatch, tmp_path, self._environment_server_config(block))

        assert exc_info.value.code == 1
        out = capsys.readouterr().out
        assert (
            "'my_env' (environment_servers/single_agent_turn_legacy/app.py) does not match "
            "SingleAgentTurnLegacyEnvironmentServerConfig:" in out
        )
        block_path = "my_env.environment_servers.single_agent_turn_legacy"
        assert f"{block_path}.resources_tool_transport: Extra inputs are not permitted" in out
        assert "Config is valid" not in out

    def test_complete_environment_server_block_passes(self, monkeypatch: MonkeyPatch, tmp_path, capsys) -> None:
        block = self._SINGLE_AGENT_TURN_LEGACY + "      cleanup_timeout_seconds: 180\n"

        self._validate_config(monkeypatch, tmp_path, self._environment_server_config(block))

        assert "Config is valid" in capsys.readouterr().out

    def test_environment_server_that_does_not_import_is_left_to_its_launch(
        self, monkeypatch: MonkeyPatch, tmp_path, capsys
    ) -> None:
        # A server in the working directory whose own venv has a package this one lacks.
        server_dir = tmp_path / "environment_servers" / "needs_its_venv"
        server_dir.mkdir(parents=True)
        (server_dir / "requirements.txt").write_text("package_only_in_its_venv\n")
        (server_dir / "app.py").write_text("import package_only_in_its_venv\n")
        monkeypatch.setenv("COLUMNS", "1000")
        block = (
            "    needs_its_venv:\n"
            "      entrypoint: app.py\n"
            "      agent_server:\n        type: responses_api_agents\n        name: my_agent\n"
        )

        self._validate_config(monkeypatch, tmp_path, self._environment_server_config(block))

        captured = capsys.readouterr()
        assert "Config is valid" in captured.out
        assert "Could not check Environment Server 'my_env' before launch" in captured.err
        assert (
            "Loading environment_servers/needs_its_venv/app.py here failed: "
            "ModuleNotFoundError: No module named 'package_only_in_its_venv'" in captured.err
        )


class TestOnboardingCommandAdapters:
    _ENTRY = EnvironmentCatalogEntry(
        name="alpha",
        kind="environment",
        status="experimental",
        path=Path("environments/alpha"),
        config_path=Path("environments/alpha/config.yaml"),
        manifest_path=Path("environments/alpha/manifest.yaml"),
    )

    def test_init_environment_forwards_typed_scaffold_options(self, monkeypatch: MonkeyPatch, capsys) -> None:
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "_command_overrides",
            lambda: OmegaConf.create(
                {
                    "scaffold_kind": "benchmark",
                    "scaffold_name": "sample",
                    "profile": "custom-gym-verifier",
                    "reuse_verifier": "shared",
                    "reward_range": [-1, 1],
                    "higher_is_better": False,
                }
            ),
        )
        scaffold = MagicMock(
            return_value=MagicMock(
                asset_dir=Path("benchmarks/sample"),
                created=(Path("benchmarks/sample/manifest.yaml"),),
            )
        )
        monkeypatch.setattr(nemo_gym.cli.env, "scaffold_environment", scaffold)

        init_environment()

        options = scaffold.call_args.kwargs
        assert options == {
            "kind": "benchmark",
            "name": "sample",
            "profile": "custom-gym-verifier",
            "reuse_verifier": "shared",
            "reward_range": (-1.0, 1.0),
            "higher_is_better": False,
        }
        assert "Created benchmarks/sample" in capsys.readouterr().out

    def test_validate_manifest_by_catalog_name(self, monkeypatch: MonkeyPatch, capsys) -> None:
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "_command_overrides",
            lambda: OmegaConf.create(
                {"onboarding_name": "alpha", "catalog_kind": "environment", "sync": True, "json": True}
            ),
        )
        resolver = MagicMock(return_value=self._ENTRY)
        report = MagicMock()
        report.to_dict.return_value = {"name": "alpha", "kind": "environment"}
        validator = MagicMock(return_value=report)
        monkeypatch.setattr(nemo_gym.cli.env, "resolve_catalog_entry", resolver)
        monkeypatch.setattr(nemo_gym.cli.env, "validate_environment", validator)

        validate()

        assert resolver.call_args.args[0] == "alpha"
        assert resolver.call_args.args[1].value == "environment"
        validator.assert_called_once_with(self._ENTRY.manifest_path, self._ENTRY.config_path, sync=True)
        assert json.loads(capsys.readouterr().out) == {"name": "alpha", "kind": "environment"}

    def test_validation_human_report(self, capsys) -> None:
        report = SimpleNamespace(
            name="alpha",
            version="1.0.0",
            kind="environment",
            declared_profile="custom-gym-verifier",
            inferred_profile="custom-gym-verifier",
            profile_evidence="simple_agent",
            components=(
                SimpleNamespace(
                    role="agent_server",
                    name="alpha_agent",
                    implementation="simple_agent",
                    boundary="responses_api_agents",
                ),
            ),
            datasets=(SimpleNamespace(name="example", rows=1, type="example"),),
            synchronized_fields=("datasets",),
            warnings=("check this",),
        )

        nemo_gym.cli.env._print_validation_report(report, json_output=False)

        captured = capsys.readouterr()
        assert "Manifest: alpha 1.0.0" in captured.out
        assert "alpha_agent -> simple_agent" in captured.out
        assert "example: 1 rows" in captured.out
        assert "Synchronized: datasets" in captured.out
        assert "check this" in captured.err

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ({"onboarding_name": "alpha", "manifest_path": "manifest.yaml"}, "catalog name or --manifest"),
            ({"manifest_path": "manifest.yaml", "catalog_kind": "environment"}, "--kind"),
        ],
    )
    def test_manifest_selector_rejects_conflicting_options(self, values: dict, message: str) -> None:
        config = nemo_gym.cli.env.ManifestCommandConfig.model_validate(values)

        with raises(ConfigError, match=message):
            nemo_gym.cli.env._manifest_entry(config)

    def test_manifest_commands_reject_runtime_overrides(self) -> None:
        with raises(ConfigError, match="runtime config overrides"):
            nemo_gym.cli.env._reject_manifest_command_extras(
                OmegaConf.create({"onboarding_name": "alpha", "temperature": 0.5}),
                nemo_gym.cli.env._MANIFEST_VALIDATE_KEYS,
            )

    def test_manifest_test_forwards_update_expected(self, monkeypatch: MonkeyPatch, capsys) -> None:
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "_command_overrides",
            lambda: OmegaConf.create({"onboarding_name": "alpha", "update_expected": True, "json": True}),
        )
        monkeypatch.setattr(nemo_gym.cli.env, "resolve_catalog_entry", MagicMock(return_value=self._ENTRY))
        report = MagicMock()
        report.to_dict.return_value = {"name": "alpha", "cases": []}
        verify = MagicMock(return_value=report)
        monkeypatch.setattr(nemo_gym.cli.env, "_run_manifest_verifier", verify)

        run_manifest_test()

        verify.assert_called_once_with(self._ENTRY, update_expected=True)
        assert json.loads(capsys.readouterr().out) == {"name": "alpha", "cases": []}

    def test_manifest_test_human_output(self, monkeypatch: MonkeyPatch, capsys) -> None:
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "_command_overrides",
            lambda: OmegaConf.create({"onboarding_name": "alpha"}),
        )
        monkeypatch.setattr(nemo_gym.cli.env, "resolve_catalog_entry", MagicMock(return_value=self._ENTRY))
        report = SimpleNamespace(name="alpha", resources_server="alpha", cases=(object(), object(), object()))
        monkeypatch.setattr(nemo_gym.cli.env, "_run_manifest_verifier", MagicMock(return_value=report))

        run_manifest_test()

        assert "Verifier: alpha (alpha) 3 cases passed" in capsys.readouterr().out

    def test_publish_runs_validation_fixture_and_catalog_finalization(self, monkeypatch: MonkeyPatch, capsys) -> None:
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "_command_overrides",
            lambda: OmegaConf.create({"onboarding_name": "alpha", "json": True}),
        )
        monkeypatch.setattr(nemo_gym.cli.env, "resolve_catalog_entry", MagicMock(return_value=self._ENTRY))
        validation = MagicMock()
        verifier = MagicMock()
        validator = MagicMock(return_value=validation)
        runner = MagicMock(return_value=verifier)
        publication = MagicMock()
        publication.to_dict.return_value = {
            "name": "alpha",
            "version": "1.0.0",
            "kind": "environment",
            "status": "experimental",
            "manifest_path": "environments/alpha/manifest.yaml",
            "verifier_cases": 3,
        }
        finalizer = MagicMock(return_value=publication)
        monkeypatch.setattr(nemo_gym.cli.env, "validate_environment", validator)
        monkeypatch.setattr(nemo_gym.cli.env, "_run_manifest_verifier", runner)
        monkeypatch.setattr(nemo_gym.cli.env, "finalize_publication", finalizer)

        nemo_gym.cli.env.publish_environment_manifest()

        validator.assert_called_once_with(self._ENTRY.manifest_path, self._ENTRY.config_path)
        runner.assert_called_once_with(self._ENTRY, update_expected=False, validation=validation)
        finalizer.assert_called_once_with(self._ENTRY, validation, verifier)
        assert json.loads(capsys.readouterr().out)["status"] == "experimental"

    @pytest.mark.parametrize("status", ["experimental", None])
    def test_publish_human_output(self, monkeypatch: MonkeyPatch, capsys, status: str | None) -> None:
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "_command_overrides",
            lambda: OmegaConf.create({"onboarding_name": "alpha"}),
        )
        monkeypatch.setattr(nemo_gym.cli.env, "resolve_catalog_entry", MagicMock(return_value=self._ENTRY))
        monkeypatch.setattr(nemo_gym.cli.env, "validate_environment", MagicMock())
        monkeypatch.setattr(nemo_gym.cli.env, "_run_manifest_verifier", MagicMock())
        report = SimpleNamespace(
            kind="environment",
            name="alpha",
            version="1.0.0",
            status=status,
            verifier_cases=3,
        )
        monkeypatch.setattr(nemo_gym.cli.env, "finalize_publication", MagicMock(return_value=report))

        nemo_gym.cli.env.publish_environment_manifest()

        out = " ".join(capsys.readouterr().out.split())
        assert "Publication checks passed for environment alpha 1.0.0" in out
        assert ("catalog status=" in out) is (status is not None)
        assert "None" not in out

    @pytest.mark.parametrize("editable_install", [True, False])
    def test_manifest_fixture_runs_in_the_server_environment(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, editable_install: bool
    ) -> None:
        install_root = nemo_gym.cli.env.PARENT_DIR if editable_install else tmp_path / "site-packages"
        monkeypatch.setattr(nemo_gym.cli.env, "PARENT_DIR", install_root)
        spec = MagicMock(
            resources_server="alpha",
            server_dir=str(tmp_path / "resources_servers/alpha"),
        )
        spec.to_dict.return_value = {"name": "alpha"}
        monkeypatch.setattr(nemo_gym.cli.env, "prepare_verifier_run", MagicMock(return_value=spec))
        parser = MagicMock()
        setup_config = OmegaConf.create({})
        parser.parse.return_value = setup_config
        monkeypatch.setattr(nemo_gym.cli.env, "GlobalConfigDictParser", MagicMock(return_value=parser))
        monkeypatch.setattr(nemo_gym.cli.env, "setup_env_command", lambda *args: "setup")
        monkeypatch.setattr(nemo_gym.cli.env, "get_venv_path", lambda *args: tmp_path / ".venv")

        def run_command(command: str, *args, **kwargs):
            result_path = Path(shlex.split(command)[-1])
            result_path.write_text(
                json.dumps(
                    {
                        "ok": True,
                        "report": {
                            "name": "alpha",
                            "kind": "environment",
                            "resources_server": "alpha",
                            "manifest_path": "manifest.yaml",
                            "fixture_path": "cases.jsonl",
                            "cases": [],
                        },
                    }
                ),
                encoding="utf-8",
            )
            return MagicMock(wait=MagicMock(return_value=0))

        runner = MagicMock(side_effect=run_command)
        monkeypatch.setattr(nemo_gym.cli.env, "run_command", runner)

        report = nemo_gym.cli.env._run_manifest_verifier(self._ENTRY, update_expected=True)

        assert report.name == "alpha"
        assert parser.parse.call_args.args[0].offline is True
        assert "nemo_gym.environment._verifier_runner" in runner.call_args.args[0]
        assert runner.call_args.kwargs["global_config_dict"] is setup_config
        assert runner.call_args.kwargs["stdout_target"] is sys.stderr
        assert runner.call_args.kwargs["project_root"] == (install_root if editable_install else None)


class TestListEnvironments:
    _ALPHA = EnvironmentCatalogEntry(
        name="alpha",
        config_path=Path("environments/alpha/config.yaml"),
        path=Path("environments/alpha"),
        description="Alpha env",
        domain="agent",
        kind="environment",
        status="experimental",
        manifest_path=Path("environments/alpha/manifest.yaml"),
        version="1.2.3",
        integration_profile="custom-gym-verifier",
        modality=("text", "image"),
        licensing="Apache-2.0",
        lifecycle="active",
        resources_server="alpha",
        agent_server="simple_agent",
    )
    _BETA = EnvironmentCatalogEntry(
        name="beta",
        config_path=Path("benchmarks/beta/config.yaml"),
        path=Path("benchmarks/beta"),
        description="Beta benchmark",
        domain="math",
        kind="benchmark",
    )

    def _mock_catalog(
        self,
        monkeypatch: MonkeyPatch,
        *,
        overrides: dict | None = None,
        entries: tuple[EnvironmentCatalogEntry, ...] | None = None,
    ) -> None:
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "_command_overrides",
            lambda: OmegaConf.create(overrides or {}),
        )
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "discover_environment_catalog",
            lambda: (self._ALPHA, self._BETA) if entries is None else entries,
        )

    def test_lists_discovered_environments(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_catalog(monkeypatch)

        list_environments()

        out = capsys.readouterr().out
        assert "alpha" in out and "environment" in out and "experimental" in out
        assert "beta" in out and "benchmark" in out and "no-manifest" in out
        assert "manifests 1/2" in out

    def test_no_environments(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_catalog(monkeypatch, entries=())

        list_environments()

        assert "No environments found" in capsys.readouterr().out

    def test_json_output(self, monkeypatch: MonkeyPatch, capsys, tmp_path: Path) -> None:
        monkeypatch.chdir(tmp_path)
        self._mock_catalog(monkeypatch, overrides={"json": True}, entries=(self._ALPHA,))

        list_environments()

        assert json.loads(capsys.readouterr().out) == [
            {
                "name": "alpha",
                "kind": "environment",
                "status": "experimental",
                "domain": "agent",
                "description": "Alpha env",
                "version": "1.2.3",
                "integration_profile": "custom-gym-verifier",
                "modality": ["text", "image"],
                "licensing": "Apache-2.0",
                "lifecycle": "active",
                "path": str(tmp_path.resolve() / "environments/alpha"),
                "config_path": str(tmp_path.resolve() / "environments/alpha/config.yaml"),
                "manifest_path": str(tmp_path.resolve() / "environments/alpha/manifest.yaml"),
                "resources_server": "alpha",
                "agent_server": "simple_agent",
            }
        ]

    def test_json_output_reads_servers_from_the_config_only_without_a_manifest(
        self, monkeypatch: MonkeyPatch, capsys
    ) -> None:
        resolved = []

        def resolve(config_path: Path) -> tuple[str, str]:
            resolved.append(config_path)
            return "beta", "simple_agent"

        monkeypatch.setattr(nemo_gym.cli.env, "resolve_config_servers", resolve)
        self._mock_catalog(monkeypatch, overrides={"json": True})

        list_environments()

        payloads = {payload["name"]: payload for payload in json.loads(capsys.readouterr().out)}
        assert resolved == [self._BETA.config_path]
        assert (payloads["beta"]["resources_server"], payloads["beta"]["agent_server"]) == ("beta", "simple_agent")
        assert (payloads["alpha"]["resources_server"], payloads["alpha"]["agent_server"]) == ("alpha", "simple_agent")

    @pytest.mark.parametrize(
        ("agents", "expected_agent"),
        [
            (["simple_agent"], "simple_agent"),
            (["simple_agent", "simple_agent"], "simple_agent"),
            # Two different agents: the file alone does not say which one runs.
            (["simple_agent", "harness_agent"], None),
        ],
    )
    @pytest.mark.parametrize(
        ("resources", "expected_resources"),
        [(["beta"], "beta"), (["beta", "beta"], "beta"), (["beta", "other"], None)],
    )
    def test_servers_fall_back_to_the_names_a_config_file_states(
        self,
        monkeypatch: MonkeyPatch,
        capsys,
        tmp_path: Path,
        agents: list[str],
        expected_agent: str | None,
        resources: list[str],
        expected_resources: str | None,
    ) -> None:
        config_path = tmp_path / "config.yaml"
        config = {f"beta_resources_{index}": {"resources_servers": {name: {}}} for index, name in enumerate(resources)}
        for index, agent in enumerate(agents):
            config[f"beta_agent_{index}"] = {"responses_api_agents": {agent: {}}}
        config_path.write_text(json.dumps(config))
        monkeypatch.setattr(nemo_gym.cli.env, "resolve_config_servers", lambda config_path: None)
        self._mock_catalog(
            monkeypatch, overrides={"json": True}, entries=(replace(self._BETA, config_path=config_path),)
        )

        list_environments()

        [payload] = json.loads(capsys.readouterr().out)
        assert (payload["resources_server"], payload["agent_server"]) == (expected_resources, expected_agent)
        self._mock_catalog(
            monkeypatch,
            overrides={"json": True, "component_name": "beta"},
            entries=(replace(self._BETA, config_path=config_path),),
        )
        list_environments()
        details = json.loads(capsys.readouterr().out)["details"]
        assert details.get("resources servers") == expected_resources
        assert details.get("agent") == expected_agent

    def test_inspect_shows_resolved_servers_the_config_file_does_not_state(
        self, monkeypatch: MonkeyPatch, capsys
    ) -> None:
        # Like benchmarks/aime24: the file inherits its resources server from a config it loads.
        self._mock_catalog(monkeypatch, overrides={"component_name": "beta"})
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "read_environment_details",
            lambda cfg: {
                "domain": "math",
                "description": "Beta benchmark",
                "value": None,
                "resources_servers": [],
                "agents": ["simple_agent"],
                "datasets": ["beta"],
            },
        )
        monkeypatch.setattr(
            nemo_gym.cli.env, "resolve_config_servers", lambda config_path: ("math_with_judge", "simple_agent")
        )

        list_environments()

        out = capsys.readouterr().out
        assert "resources servers: math_with_judge" in out and "agent: simple_agent" in out

    def test_list_and_inspect_survive_configs_gym_cannot_resolve(
        self, monkeypatch: MonkeyPatch, capsys, tmp_path: Path
    ) -> None:
        # A benchmark whose data already exists may omit prepare_script: Gym runs it, though a manifest would not
        # accept it. A malformed config is still discovered by its location, whether its syntax is broken or a
        # field has the wrong type.
        for name, preamble, datasets in (
            ("paths_not_a_list", "config_paths: 1\n", "[]"),
            ("datasets_not_a_list", "", "1"),
            ("policy_model_port", "policy_model: {port: 12345}\n", "[]"),
            ("recursive_alias", "recursive: &loop {child: *loop}\n", "[]"),
        ):
            config = tmp_path / "environments" / name / "config.yaml"
            config.parent.mkdir(parents=True)
            config.write_text(
                f"{preamble}"
                f"{name}_resources:\n"
                "  resources_servers:\n"
                f"    {name}:\n"
                "      entrypoint: app.py\n"
                f"{name}_agent:\n"
                "  responses_api_agents:\n"
                "    simple_agent:\n"
                "      entrypoint: app.py\n"
                f"      resources_server: {{type: resources_servers, name: {name}_resources}}\n"
                "      model_server: {type: responses_api_models, name: policy_model}\n"
                f"      datasets: {datasets}\n",
                encoding="utf-8",
            )
        benchmark = tmp_path / "benchmarks" / "no_prepare" / "config.yaml"
        benchmark.parent.mkdir(parents=True)
        benchmark.write_text(
            "no_prepare_resources:\n"
            "  resources_servers:\n"
            "    no_prepare:\n"
            "      entrypoint: app.py\n"
            "      domain: math\n"
            "no_prepare_agent:\n"
            "  responses_api_agents:\n"
            "    simple_agent:\n"
            "      entrypoint: app.py\n"
            "      resources_server: {type: resources_servers, name: no_prepare_resources}\n"
            "      model_server: {type: responses_api_models, name: policy_model}\n"
            "      datasets:\n"
            "      - {name: no_prepare, type: benchmark, jsonl_fpath: benchmarks/no_prepare/data.jsonl}\n",
            encoding="utf-8",
        )
        malformed = tmp_path / "environments" / "malformed" / "config.yaml"
        malformed.parent.mkdir(parents=True)
        malformed.write_text("malformed: ${unclosed\n", encoding="utf-8")
        # Discovery reads resources-server configs for datasets; this one's is not a list, so it is not an entry.
        not_runnable = tmp_path / "resources_servers" / "not_runnable" / "configs" / "not_runnable.yaml"
        not_runnable.parent.mkdir(parents=True)
        not_runnable.write_text(
            "rs:\n  resources_servers:\n    not_runnable: {entrypoint: app.py}\n"
            "agent:\n  responses_api_agents:\n    simple_agent: {datasets: 1}\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("nemo_gym.environment.registry.component_search_roots", lambda: [tmp_path])

        monkeypatch.setattr(nemo_gym.cli.env, "_command_overrides", lambda: OmegaConf.create({"json": True}))
        list_environments()
        servers = {
            payload["name"]: (payload["resources_server"], payload["agent_server"])
            for payload in json.loads(capsys.readouterr().out)
        }
        assert servers == {
            "no_prepare": ("no_prepare", "simple_agent"),
            "malformed": (None, None),
            # Gym cannot resolve these, so the names the file states are shown.
            "paths_not_a_list": ("paths_not_a_list", "simple_agent"),
            "datasets_not_a_list": ("datasets_not_a_list", "simple_agent"),
            "policy_model_port": ("policy_model_port", "simple_agent"),
            "recursive_alias": (None, None),
        }

        for name in servers:
            monkeypatch.setattr(
                nemo_gym.cli.env, "_command_overrides", lambda name=name: OmegaConf.create({"component_name": name})
            )
            list_environments()
        out = capsys.readouterr().out
        assert "The no_prepare benchmark" in out and "resources servers: no_prepare" in out
        assert "The malformed environment" in out
        assert "resources servers: paths_not_a_list" in out
        assert "resources servers: datasets_not_a_list" in out
        assert "resources servers: policy_model_port" in out
        assert "The recursive_alias environment" in out

    @pytest.mark.parametrize("case", ["environment_only", "stale_agent_binding", "ambiguous"])
    def test_catalog_views_follow_environment_resources(
        self, tmp_path: Path, monkeypatch: MonkeyPatch, capsys, case: str
    ) -> None:
        agent = {
            "entrypoint": "app.py",
            "model_server": {"type": "responses_api_models", "name": "policy_model"},
            "datasets": [{"name": "example", "type": "example", "jsonl_fpath": "unused.jsonl"}],
        }
        environment = {
            "entrypoint": "app.py",
            "agent_server": {"type": "responses_api_agents", "name": "demo_agent"},
            "resources_server": {"type": "resources_servers", "name": "demo_resources"},
        }
        config = {
            "demo_resources": {"resources_servers": {"demo": {"entrypoint": "app.py", "domain": "math"}}},
            "demo_agent": {"responses_api_agents": {"simple_agent": agent}},
            "demo_environment": {"environment_servers": {"single_agent_turn_legacy": environment}},
        }
        if case == "stale_agent_binding":
            config["other_resources"] = {"resources_servers": {"other": {"entrypoint": "app.py", "domain": "math"}}}
            agent["resources_server"] = {"type": "resources_servers", "name": "other_resources"}
        elif case == "ambiguous":
            config["second_environment"] = config["demo_environment"]
            agent["resources_server"] = {"type": "resources_servers", "name": "demo_resources"}
        config_path = tmp_path / "config.yaml"
        config_path.write_text(json.dumps(config))
        entry = replace(self._BETA, name="demo", path=tmp_path, config_path=config_path)
        expected = None if case == "ambiguous" else "demo"
        self._mock_catalog(monkeypatch, entries=(entry,), overrides={"json": True})

        list_environments()

        [payload] = json.loads(capsys.readouterr().out)
        assert (payload["resources_server"], payload["agent_server"]) == (expected, "simple_agent")
        self._mock_catalog(monkeypatch, entries=(entry,), overrides={"json": True, "component_name": "demo"})

        list_environments()

        details = json.loads(capsys.readouterr().out)["details"]
        assert details.get("resources servers") == expected
        assert details["agent"] == "simple_agent"

    def test_json_output_without_manifest_has_null_manifest_path(
        self, monkeypatch: MonkeyPatch, capsys, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        self._mock_catalog(monkeypatch, overrides={"json": True}, entries=(self._BETA,))

        list_environments()

        [payload] = json.loads(capsys.readouterr().out)
        assert payload["status"] == "no-manifest"
        assert payload["path"] == str(tmp_path.resolve() / "benchmarks/beta")
        assert payload["config_path"] == str(tmp_path.resolve() / "benchmarks/beta/config.yaml")
        assert payload["manifest_path"] is None

    def test_query_filters_environments(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_catalog(monkeypatch, overrides={"query": "alpha"})

        list_environments()

        out = capsys.readouterr().out
        assert "Catalog entries matching 'alpha'" in out
        assert "agent" in out
        assert "beta" not in out and "math" not in out

    def test_query_matches_description(self, monkeypatch: MonkeyPatch, capsys) -> None:
        gamma = EnvironmentCatalogEntry(
            name="gamma",
            config_path=Path("environments/gamma/config.yaml"),
            path=Path("environments/gamma"),
            description="Robotics manipulation tasks",
            domain="control",
        )
        self._mock_catalog(monkeypatch, overrides={"query": "Robotics"}, entries=(self._ALPHA, gamma))

        list_environments()

        out = capsys.readouterr().out
        assert "gamma" in out
        assert "alpha" not in out

    def test_catalog_filters(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_catalog(
            monkeypatch,
            overrides={"catalog_kind": "benchmark", "domain": "math", "status": "no-manifest"},
        )

        list_environments()

        out = capsys.readouterr().out
        assert "beta" in out
        assert "alpha" not in out

    def test_modality_filter_keeps_entries_that_list_the_input(self, monkeypatch: MonkeyPatch, capsys) -> None:
        text_only = replace(self._ALPHA, name="gamma", modality=("text",))
        self._mock_catalog(monkeypatch, overrides={"modality": "image"}, entries=(self._ALPHA, self._BETA, text_only))

        list_environments()

        out = capsys.readouterr().out
        assert "alpha" in out
        assert "beta" not in out
        assert "gamma" not in out

    def test_filter_reports_entries_missing_metadata(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_catalog(monkeypatch, overrides={"modality": "text"})

        list_environments()

        assert "1 catalog entry has no modality metadata" in capsys.readouterr().err

    def test_experimental_filter_excludes_unannotated_entries_without_warning(
        self, monkeypatch: MonkeyPatch, capsys
    ) -> None:
        self._mock_catalog(
            monkeypatch,
            overrides={"status": "experimental", "json": True},
            entries=(self._ALPHA, replace(self._ALPHA, name="gamma", status=None)),
        )

        list_environments()

        captured = capsys.readouterr()
        assert [entry["name"] for entry in json.loads(captured.out)] == ["alpha"]
        assert not captured.err

    def _mock_inspect_alpha(self, monkeypatch: MonkeyPatch, *, json_output: bool = False) -> None:
        self._mock_catalog(
            monkeypatch,
            overrides={"component_name": "alpha", "json": json_output},
            entries=(self._ALPHA,),
        )
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "read_environment_details",
            lambda cfg: {
                "domain": "agent",
                "description": "Alpha env",
                "value": "Some value",
                "resources_servers": ["alpha_rs"],
                "agents": ["simple_agent"],
                "datasets": ["train", "example"],
            },
        )

    def test_inspect_environment_by_name(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_inspect_alpha(monkeypatch)

        list_environments()

        out = capsys.readouterr().out
        assert "The alpha environment (domain: agent)" in out
        assert "Value: Some value" in out
        assert "status: experimental" in out
        assert "manifest:" in out and "profile: custom-gym-verifier" in out
        # The manifest's servers, not the names the config file states.
        assert "resources servers: alpha" in out and "alpha_rs" not in out and "agent: simple_agent" in out
        assert "datasets: train, example" in out
        assert "gym env start --environment alpha --model-type vllm_model" in out

    def test_inspect_follows_a_renamed_catalog_name_with_a_warning(
        self, monkeypatch: MonkeyPatch, capsys, caplog: pytest.LogCaptureFixture
    ) -> None:
        from nemo_gym.environment.catalog_renames import RENAMED_CATALOG_NAMES

        self._mock_inspect_alpha(monkeypatch)
        self._mock_catalog(monkeypatch, overrides={"component_name": "alpha/old"}, entries=(self._ALPHA,))
        monkeypatch.setitem(RENAMED_CATALOG_NAMES, "alpha/old", "alpha")

        with caplog.at_level(logging.WARNING):
            list_environments()

        assert "gym env start --environment alpha --model-type vllm_model" in capsys.readouterr().out
        assert "Catalog name `alpha/old` is deprecated: it was renamed to `alpha`" in caplog.text

    @pytest.mark.parametrize("view", ["list", "search", "inspect"])
    @pytest.mark.parametrize("json_output", [False, True])
    def test_omits_absent_status_annotation(
        self, monkeypatch: MonkeyPatch, capsys, tmp_path: Path, view: str, json_output: bool
    ) -> None:
        self._mock_inspect_alpha(monkeypatch, json_output=json_output)
        overrides = {"json": json_output}
        if view == "inspect":
            overrides["component_name"] = "alpha"
        elif view == "search":
            overrides["query"] = "alpha"
        entry = replace(
            self._ALPHA, status=None, config_path=tmp_path / "config.yaml", manifest_path=tmp_path / "manifest.yaml"
        )
        self._mock_catalog(monkeypatch, overrides=overrides, entries=(entry,))

        list_environments()

        out = capsys.readouterr().out
        assert "alpha" in out
        if json_output:
            payload = json.loads(out)
            details = payload["details"] if view == "inspect" else payload[0]
            assert "status" not in details
        else:
            assert "experimental" not in out
            assert "status:" not in out
            assert "None" not in out

    def test_inspect_folds_value_into_description(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_inspect_alpha(monkeypatch, json_output=True)

        list_environments()

        payload = json.loads(capsys.readouterr().out)
        assert payload["description"] == "Alpha env\nValue: Some value"
        assert "value" not in payload and "value" not in payload["details"]

    def test_inspect_json_output(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_inspect_alpha(monkeypatch, json_output=True)

        list_environments()

        assert json.loads(capsys.readouterr().out) == {
            "name": "alpha",
            "type": "environment",
            "domain": "agent",
            "description": "Alpha env\nValue: Some value",
            "details": {
                "config": str(self._ALPHA.config_path.resolve()),
                "status": "experimental",
                "manifest": str(self._ALPHA.manifest_path.resolve()),
                "version": "1.2.3",
                "profile": "custom-gym-verifier",
                "modality": "text, image",
                "licensing": "Apache-2.0",
                "lifecycle": "active",
                "resources servers": "alpha",
                "agent": "simple_agent",
                "datasets": "train, example",
            },
            "usage_example": "gym env start --environment alpha --model-type vllm_model",
        }

    @pytest.mark.parametrize(
        ("kind", "harbor_target", "usage"),
        [
            (
                "benchmark",
                "terminal_bench_4",
                "gym eval run --benchmark tb4 --sandbox <provider> --model-type vllm_model",
            ),
            (
                "environment",
                "terminal_bench_4",
                "gym eval run terminal_bench_4 --agent <harness> --sandbox <provider> --model-type vllm_model",
            ),
            ("benchmark", None, "gym env start --benchmark tb4 --model-type vllm_model"),
        ],
    )
    def test_inspect_shows_how_a_harbor_backed_entry_runs(
        self, monkeypatch: MonkeyPatch, capsys, kind, harbor_target, usage
    ) -> None:
        """`gym env start` does not compose a Harbor-backed entry's environment server; `gym eval run` does."""
        entry = replace(self._ALPHA, name="tb4", kind=kind, harbor_target=harbor_target)
        self._mock_catalog(monkeypatch, overrides={"component_name": "tb4", "json": True}, entries=(entry,))
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "read_environment_details",
            lambda cfg: {"domain": "agent", "description": "", "value": None, "datasets": []},
        )

        list_environments()

        assert json.loads(capsys.readouterr().out)["usage_example"] == usage

    def test_inspect_unknown_environment_exits(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_catalog(monkeypatch, overrides={"component_name": "alfa"}, entries=(self._ALPHA,))

        with raises(SystemExit):
            list_environments()

        out = capsys.readouterr().out
        assert "Unknown environment 'alfa'" in out and "alpha" in out

    def test_inspect_suggestion_never_crosses_kinds(self, monkeypatch: MonkeyPatch, capsys) -> None:
        # `alpha` is the only close match for `alpa`, but it is an environment: under `list benchmarks`
        # it must not be suggested, or the user would be pointed at the wrong workload.
        self._mock_catalog(monkeypatch, overrides={"component_name": "alpa", "catalog_kind": "benchmark"})

        with raises(SystemExit):
            list_environments()

        # Collapse whitespace: rich wraps to the console width, so COLUMNS must not decide the assertion.
        out = " ".join(capsys.readouterr().out.split())
        assert "Unknown benchmark 'alpa'" in out
        assert "alpha" not in out

    def test_inspect_wrong_kind_points_at_the_right_command(self, monkeypatch: MonkeyPatch, capsys) -> None:
        self._mock_catalog(monkeypatch, overrides={"component_name": "alpha", "catalog_kind": "benchmark"})

        with raises(SystemExit):
            list_environments()

        out = " ".join(capsys.readouterr().out.split())
        assert "'alpha' is an environment, not a benchmark." in out
        assert "gym list environments alpha" in out

    def test_inspect_rejects_an_invalid_catalog_kind(self, monkeypatch: MonkeyPatch, capsys) -> None:
        # A bogus kind must be named as the problem, not silently emptied into "Unknown bogus 'alpha'".
        self._mock_catalog(monkeypatch, overrides={"component_name": "alpha", "catalog_kind": "bogus"})

        with raises(SystemExit):
            list_environments()

        assert "Unknown catalog kind 'bogus'" in " ".join(capsys.readouterr().out.split())

    def test_inspect_shows_absolute_config_path(self, monkeypatch: MonkeyPatch, capsys, tmp_path: Path) -> None:
        # Real discovery (via an extra root): the config line must be the config's absolute path.
        cfg = tmp_path / "environments" / "my_env" / "config.yaml"
        cfg.parent.mkdir(parents=True)
        cfg.write_text("my_env:\n  resources_servers:\n    my_env:\n      domain: agent\n      description: D\n")
        monkeypatch.setenv(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, str(tmp_path))
        monkeypatch.setattr(
            nemo_gym.cli.env,
            "_command_overrides",
            lambda: OmegaConf.create({"component_name": "my_env"}),
        )

        list_environments()

        assert f"config: {cfg.resolve()}" in capsys.readouterr().out


def test_version_reports_a_missing_dependency_instead_of_failing(
    monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from importlib.metadata import PackageNotFoundError

    import nemo_gym.cli.general

    installed_version = nemo_gym.cli.general.md_version

    def md_version(dep: str) -> str:
        if dep == "ray":
            raise PackageNotFoundError(dep)
        return installed_version(dep)

    monkeypatch.setattr(nemo_gym.cli.general, "get_global_config_dict", lambda: OmegaConf.create({"json": True}))
    monkeypatch.setattr(nemo_gym.cli.general, "md_version", md_version)

    nemo_gym.cli.general.version()

    dependencies = json.loads(capsys.readouterr().out)["dependencies"]
    assert dependencies["ray"] == "not installed"
    assert dependencies["openai"] == installed_version("openai")


def test_missing_local_lock_does_not_fall_back_to_installed_component(tmp_path, monkeypatch):
    import nemo_gym
    from nemo_gym.server_runtime.supervisor.server_supervisor import _resolve_server_dir

    local = tmp_path / "local/resources_servers/sample"
    installed = tmp_path / "installed/resources_servers/sample"
    for directory in (local, installed):
        directory.mkdir(parents=True)
        (directory / "pyproject.toml").touch()
    (installed / "uv.lock").touch()
    monkeypatch.setattr(nemo_gym, "component_search_roots", lambda: [tmp_path / "local", tmp_path / "installed"])
    assert _resolve_server_dir(Path("resources_servers/sample")) == local


def _gym_env_start(monkeypatch: MonkeyPatch, supervisor: ServerSupervisor) -> None:
    """Run `gym env start` with this supervisor, and put the SIGTERM handler back after it."""
    supervisor.shutdown = MagicMock()
    monkeypatch.setattr(nemo_gym.cli.env, "get_global_config_dict", MagicMock(return_value=OmegaConf.create({})))
    monkeypatch.setattr(nemo_gym.cli.env, "ServerSupervisor", MagicMock(return_value=supervisor))
    # If the command sets no handler, a SIGTERM fails the test and does not end pytest.
    previous = signal.signal(signal.SIGTERM, lambda *_: pytest.fail("gym env start set no SIGTERM handler"))
    try:
        run(None)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _sigterm_arrives(*_: object) -> None:
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(5)
    raise AssertionError("SIGTERM did not interrupt gym env start")


@pytest.mark.parametrize("stopped_while", ["the servers start", "the servers run"])
def test_gym_env_start_stopped_by_sigterm_shuts_down_and_exits_143(
    monkeypatch: MonkeyPatch, stopped_while: str
) -> None:
    """Slurm ends a job with SIGTERM: the servers and the config file must not outlive `gym env start`."""
    supervisor = ServerSupervisor()
    if stopped_while == "the servers start":
        supervisor._start = _sigterm_arrives
    else:
        supervisor._start = MagicMock()
        supervisor._server_client = MagicMock(global_config_dict={"dry_run": False})
        supervisor.poll = _sigterm_arrives

    with raises(SystemExit) as stopped:
        _gym_env_start(monkeypatch, supervisor)

    assert stopped.value.code == 128 + signal.SIGTERM
    supervisor.shutdown.assert_called_once_with()


def test_gym_env_start_exits_143_after_a_start_that_replaced_the_sigterm_handler(monkeypatch: MonkeyPatch) -> None:
    """Ray's init, which the start runs when a server uses Ray, sets a handler of its own that exits with 15."""
    supervisor = ServerSupervisor()
    supervisor._start = lambda *_: signal.signal(signal.SIGTERM, lambda *_: sys.exit(signal.SIGTERM))
    supervisor._server_client = MagicMock(global_config_dict={"dry_run": False})
    supervisor.poll = _sigterm_arrives

    with raises(SystemExit) as stopped:
        _gym_env_start(monkeypatch, supervisor)

    assert stopped.value.code == 128 + signal.SIGTERM
    supervisor.shutdown.assert_called_once_with()


def test_gym_env_start_stopped_by_ctrl_c_while_the_servers_start_still_raises(monkeypatch: MonkeyPatch) -> None:
    supervisor = ServerSupervisor()
    supervisor._start = MagicMock(side_effect=KeyboardInterrupt)

    with raises(KeyboardInterrupt):
        _gym_env_start(monkeypatch, supervisor)

    supervisor.shutdown.assert_called_once_with()


def test_gym_env_start_stopped_by_ctrl_c_while_the_servers_run_still_returns(monkeypatch: MonkeyPatch) -> None:
    supervisor = ServerSupervisor()
    supervisor._start = MagicMock()
    supervisor._server_client = MagicMock(global_config_dict={"dry_run": False})
    supervisor.poll = MagicMock(side_effect=KeyboardInterrupt)

    _gym_env_start(monkeypatch, supervisor)

    supervisor.shutdown.assert_called_once_with()


def test_managed_servers_use_sessions_and_the_configured_shutdown_budget(monkeypatch):
    fixture = TestServerSupervisorH2PingSidecar()
    config = fixture._config(dry_run=False)
    config["server_shutdown_timeout_seconds"] = "7"
    fixture._patch_launch(monkeypatch, config, [])
    process = MagicMock(**{"poll.return_value": None, "wait.return_value": 0})
    launch = MagicMock(return_value=process)
    monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "run_command", launch)
    monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "start_h2_ping_sidecar", MagicMock())
    supervisor = ServerSupervisor()
    supervisor.wait_for_server_readiness = MagicMock()
    supervisor.start(MagicMock())
    try:
        assert launch.call_args.kwargs["start_new_session"] is True
        assert supervisor._server_shutdown_timeout_seconds == 7
    finally:
        supervisor.shutdown()


def test_invalid_shutdown_budget_fails_before_spawning(monkeypatch):
    config = OmegaConf.create({"server_shutdown_timeout_seconds": "inf"})
    monkeypatch.setattr(
        nemo_gym.server_runtime.supervisor.server_supervisor, "get_global_config_dict", MagicMock(return_value=config)
    )
    monkeypatch.setattr(
        nemo_gym.server_runtime.supervisor.server_supervisor.GlobalConfigDictParser,
        "raise_on_no_server_instances",
        MagicMock(),
    )
    initialize = MagicMock()
    launch = MagicMock()
    monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "initialize_ray", initialize)
    monkeypatch.setattr(nemo_gym.server_runtime.supervisor.server_supervisor, "run_command", launch)
    with raises(ConfigError, match="server_shutdown_timeout_seconds"):
        ServerSupervisor().start(None)
    initialize.assert_not_called()
    launch.assert_not_called()


@pytest.mark.parametrize("verifier_error", [False, True])
def test_server_data_validation_checks_manifest_verifiers(
    monkeypatch: MonkeyPatch, tmp_path: Path, verifier_error: bool
) -> None:
    server_dir = tmp_path / "resources_servers/demo"
    server_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    entries = [
        EnvironmentCatalogEntry(
            name=name,
            config_path=tmp_path / name / "config.yaml",
            path=tmp_path / name,
            manifest_path=tmp_path / name / "manifest.yaml",
            resources_server="demo",
        )
        for name in ("benchmark_a", "benchmark_b")
    ]
    monkeypatch.setattr(nemo_gym.cli.env, "discover_environment_catalog", lambda: entries)
    validation = MagicMock(return_value=SimpleNamespace(datasets=()))
    monkeypatch.setattr(nemo_gym.cli.env, "validate_environment", validation)
    verifier = MagicMock(side_effect=RuntimeError("bad verifier") if verifier_error else None)
    monkeypatch.setattr(nemo_gym.cli.env, "_run_manifest_verifier", verifier)
    config = EnvironmentTestConfig(entrypoint="resources_servers/demo", should_validate_data=True)
    if verifier_error:
        with raises(RuntimeError, match="bad verifier"):
            nemo_gym.cli.env._validate_data_single(config)
    else:
        nemo_gym.cli.env._validate_data_single(config)
        assert verifier.call_count == 2
        for entry in entries:
            validation.assert_any_call(entry.manifest_path, entry.config_path, validate_datasets=False)
            verifier.assert_any_call(entry, update_expected=False, validation=validation.return_value)


@pytest.mark.parametrize("legacy_artifact", [None, "example_metrics.json", "example_rollouts.jsonl"])
def test_server_data_validation_keeps_legacy_contract(
    monkeypatch: MonkeyPatch, tmp_path: Path, legacy_artifact: str | None
) -> None:
    server_dir = tmp_path / "resources_servers/demo/data"
    server_dir.mkdir(parents=True)
    (server_dir / "example.jsonl").write_text("{}\n" * 5)
    monkeypatch.chdir(tmp_path)
    entries = ()
    if legacy_artifact:
        (server_dir / legacy_artifact).write_text("{}\n" * 5)
        # Neither partial legacy artifacts nor invalid metrics may bypass legacy validation.
        if legacy_artifact == "example_metrics.json":
            (server_dir / "example.jsonl").write_text("{}\n" * 4)
        entries = (SimpleNamespace(manifest_path=tmp_path / "manifest.yaml", resources_server="demo"),)
    monkeypatch.setattr(nemo_gym.cli.env, "discover_environment_catalog", lambda: entries)
    config = EnvironmentTestConfig(entrypoint="resources_servers/demo", should_validate_data=True)
    message = (
        "Expected 5 examples" if legacy_artifact == "example_metrics.json" else "must run the example data validation"
    )
    with raises(AssertionError, match=message):
        nemo_gym.cli.env._validate_data_single(config)


def test_manifest_server_data_validation_rejects_conflict_artifacts(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "resources_servers/demo/data"
    data_dir.mkdir(parents=True)
    (data_dir / "example-conflict.jsonl").write_text("{}\n")
    monkeypatch.chdir(tmp_path)
    entries = (SimpleNamespace(manifest_path=tmp_path / "manifest.yaml", resources_server="demo"),)
    monkeypatch.setattr(nemo_gym.cli.env, "discover_environment_catalog", lambda: entries)
    verifier = MagicMock()
    monkeypatch.setattr(nemo_gym.cli.env, "_run_manifest_verifier", verifier)
    config = EnvironmentTestConfig(entrypoint="resources_servers/demo", should_validate_data=True)
    with raises(AssertionError, match="Found conflicting paths"):
        nemo_gym.cli.env._validate_data_single(config)
    verifier.assert_not_called()
