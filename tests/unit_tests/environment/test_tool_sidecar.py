# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""A Resources Server's tools served from its tool sidecar: the tool host, and the prepare and state import routes.

The end-to-end tests stand a local directory in for the sidecar: its commands run as local processes there, so the
real tool host starts, is seeded, answers tool calls and exports its state, as it does in a sidecar.
"""

import asyncio
import gzip
import io
import json
import shutil
import socket
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import DEFAULT, AsyncMock, patch

import aiohttp
import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.agents.utils import sandbox_python
from nemo_gym.client.server_client import SESSION_ID_KEY, ServerClient
from nemo_gym.config.config_types import BaseServerConfig
from nemo_gym.core.episode_types import EpisodeId, TaskId
from nemo_gym.core.run_token import RUN_TOKEN_ENV, RUN_TOKEN_HEADER
from nemo_gym.environment import tool_sidecar, tool_sidecar_host
from nemo_gym.environment.tool_sidecar import ToolSidecarResources, _SidecarShell
from nemo_gym.environment.tool_sidecar_host import build_app
from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.providers.base import SandboxExecResult
from nemo_gym.server_runtime.attempt_sandbox import (
    PREPARE_SANDBOX_PATH,
    ResourcesPrepareSandboxRequest,
    SandboxGroupSpec,
)
from nemo_gym.server_runtime.base_resources_server import (
    ResourcesSeedRejectedError,
    ResourcesSeedSessionRequest,
    SimpleResourcesServer,
)
from nemo_gym.server_runtime.tool_sidecar import (
    TOOL_HOST_READY_PATH,
    TOOL_SIDECAR_IMPORT_STATE_PATH,
    TOOL_STATE_IMPORTED_HEADER,
    ToolSidecarImportStateRequest,
)
from tests.helpers.local_tool_sidecar import local_sidecar as local_sidecar
from tests.helpers.local_tool_sidecar import sidecar_access as _access
from tests.unit_tests.environment.fixtures.tool_server.app import LedgerConfig, LedgerResourcesServer


SESSION = "resources-session-1"


def _config(port: int = 8000, **overrides: Any) -> LedgerConfig:
    return LedgerConfig.model_validate(
        {
            "name": "ledger",
            "host": "127.0.0.1",
            "port": 9999,
            "entrypoint": "app.py",
            "tool_sidecar": {"image": "python:3.13-slim", "port": port, "ready_timeout_seconds": 60},
        }
        | overrides
    )


def _server(config: LedgerConfig) -> LedgerResourcesServer:
    client = ServerClient(
        head_server_config=BaseServerConfig(host="127.0.0.1", port=1), global_config_dict=OmegaConf.create({})
    )
    return LedgerResourcesServer(config=config, server_client=client)


def _seed(opening: Any = "hi") -> dict[str, Any]:
    return ResourcesSeedSessionRequest(
        resources_session_id=SESSION,
        episode_id=EpisodeId(rollout_id="rollout", attempt=1),
        task_id=TaskId(taskset="ledger:test", task_id="t-1"),
        task_data={"opening": opening},
    ).model_dump(mode="json")


def test_a_tool_sidecar_cannot_also_serve_the_tools_over_mcp() -> None:
    with pytest.raises(ValidationError, match="expose_tools_over_mcp"):
        _config(expose_tools_over_mcp=True)


def test_config_fields_are_selected_by_the_tool_host_without_name_based_rejection() -> None:
    class Config(LedgerConfig):
        sort_key: str
        lookup_api_key: str
        host_setting: str = "default"

    class Tool(LedgerResourcesServer):
        config: Config
        tool_host_config_fields = ("sort_key", "lookup_api_key")

    config = Config.model_validate(
        _config().model_dump()
        | {"sort_key": "city", "lookup_api_key": "test-placeholder", "host_setting": "host-only"}
    )
    server = Tool(config=config, server_client=_server(_config()).server_client)
    staged = server.tool_host_spec()["config"]
    assert staged["sort_key"] == "city"
    assert Config.model_validate(staged).lookup_api_key == "test-placeholder"
    assert "host_setting" not in staged


def test_the_tool_host_only_registers_tools_and_readiness(tmp_path: Path) -> None:
    spec = _server(_config()).tool_host_spec() | {
        "module": "tests.unit_tests.environment.fixtures.tool_server.app",
        "resources_session_id": SESSION,
        "task_data": {"opening": "hi"},
    }
    app = build_app(spec, tmp_path)
    assert {(route.path, tuple(route.methods)) for route in app.routes} == {
        ("/{tool_name}", ("POST",)),
        ("/_tool_sidecar/ready", ("GET",)),
    }
    with TestClient(app) as client:
        assert client.get(TOOL_HOST_READY_PATH).json() == {"ready": True}
        assert client.get("/debug/status").status_code == 404
        assert client.post("/_tool_sidecar/state").status_code == 404


async def test_runtime_setup_can_use_working_paths_and_settings_containing_spaces(
    local_sidecar: SandboxAccess, tmp_path: Path
) -> None:
    package = tmp_path / "package"
    package.write_text("package contents")
    working = tmp_path / "tool files"
    working.mkdir()
    sandbox = await tool_sidecar.borrow(local_sidecar)
    try:
        shell = _SidecarShell(sandbox.sidecar("tools"), sandbox.provider_name)
        await shell.upload(package, str(working / "package"))
        result = await shell.exec(
            """sh -c 'echo "$TOOL_SETTING"; cat package'""",
            cwd=str(working),
            env={"TOOL_SETTING": "two words"},
            timeout_s=5,
        )
        assert result.return_code == 0, result.stderr
        assert result.stdout.splitlines() == ["two words", "package contents"]
    finally:
        await sandbox.disconnect()


def test_the_sources_hold_nemo_gym_and_the_servers_package_without_its_tests(tmp_path: Path) -> None:
    server_dir = tmp_path / "resources_servers" / "ledger"
    (server_dir / "tests").mkdir(parents=True)
    (server_dir / "app.py").write_text("SERVED = True\n")
    (server_dir / "tests" / "test_app.py").write_text("raise AssertionError\n")

    archive = tool_sidecar._sources_bytes(((str(server_dir), "resources_servers/ledger"),))

    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(archive))) as tar:
        names = tar.getnames()
    assert "resources_servers/ledger/app.py" in names
    assert "resources_servers/ledger/tests/test_app.py" not in names
    assert "nemo_gym/environment/tool_sidecar_host.py" in names
    # The same sources give the same bytes, so the uploaded archive is cached by its hash.
    tool_sidecar._sources_bytes.cache_clear()
    assert tool_sidecar._sources_bytes(((str(server_dir), "resources_servers/ledger"),)) == archive


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _prepare(**task_data: Any) -> ResourcesPrepareSandboxRequest:
    seed = _seed(**task_data)
    return ResourcesPrepareSandboxRequest(
        resources_session_id=SESSION,
        episode_id=seed["episode_id"],
        task_id=seed["task_id"],
        task_data=seed["task_data"],
        sandbox_access=_access(),
    )


def _verify_body() -> dict[str, Any]:
    return {
        "responses_create_params": {"input": "pay twice"},
        "response": {
            "id": "response",
            "created_at": 0,
            "model": "model",
            "object": "response",
            "output": [],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "tools": [],
        },
    }


async def test_the_tool_state_the_agents_calls_leave_in_the_sidecar_is_what_the_host_grades(
    local_sidecar: SandboxAccess,
) -> None:
    port = _free_port()
    server = _server(_config(port))
    with TestClient(server.setup_webserver()) as host:
        # The Resources seed declares the tool sidecar in the attempt's group, and that it prepares it.
        seeded = host.post("/seed_session", json=_seed()).json()
        [sidecar] = seeded["sandbox_group"]["sidecars"]
        assert {k: sidecar[k] for k in ("name", "image", "resources", "egress_hosts", "tools_port")} == {
            "name": "tools",
            "image": "python:3.13-slim",
            "resources": {"cpu": 1, "memory_mib": 2048},
            "egress_hosts": [],
            "tools_port": port,
        }
        assert seeded["sandbox_group"]["prepare"] is True
        cookies = dict(host.cookies)

        prepare = _prepare().model_dump(mode="json")
        assert host.post("/prepare_sandbox", json=prepare).status_code == 200
        async with aiohttp.ClientSession(cookies=cookies) as agent:
            async with agent.post(f"http://127.0.0.1:{port}/pay", json={"value": 5}) as reply:
                assert (reply.status, await reply.text()) == (200, "pay #1")
            # A temporarily missed readiness reply must preserve the process that holds the first payment.
            pid_file = Path(tool_sidecar._ROOT, "host.pid")
            original_pid = pid_file.read_text()
            with patch.object(tool_sidecar, "_ready", side_effect=[False, DEFAULT], wraps=tool_sidecar._ready):
                assert host.post("/prepare_sandbox", json=prepare).status_code == 200
            assert pid_file.read_text() == original_pid
            async with agent.post(f"http://127.0.0.1:{port}/pay", json={"value": 7}) as reply:
                assert (reply.status, await reply.text()) == (200, "pay #2")

        access = {"sandbox_access": local_sidecar.model_dump(mode="json")}
        assert host.post("/tool_sidecar/import_state", json=access).json() == {"imported": True}
        assert host.post("/prepare_sandbox", json=prepare).status_code == 422
        assert server.export_tool_state(SESSION) == {"ledger": ["opening:hi", "pay:5", "pay:7"]}
        assert host.post("/verify", json=_verify_body()).json()["reward"] == 1.0


async def test_finish_can_retry_and_collect_the_live_tool_hosts_last_payment(local_sidecar: SandboxAccess) -> None:
    port = _free_port()
    server = _server(_config(port))
    with TestClient(server.setup_webserver()) as host:
        assert host.post("/seed_session", json=_seed()).status_code == 200
        assert host.post("/prepare_sandbox", json=_prepare().model_dump(mode="json")).status_code == 200
        root = Path(tool_sidecar._ROOT)
        spec = str(root / "spec.json")
        with (
            patch.object(tool_sidecar_host.os, "pidfd_open", side_effect=ProcessLookupError),
            pytest.raises(ProcessLookupError),
        ):
            tool_sidecar_host.finish(spec, SESSION)
        assert not (root / "state.json").exists()
        async with aiohttp.ClientSession(cookies=dict(host.cookies)) as agent:
            async with agent.post(f"http://127.0.0.1:{port}/pay", json={"value": 12}) as reply:
                assert (reply.status, await reply.text()) == (200, "pay #1")

        assert tool_sidecar_host.finish(spec, SESSION) == 0
        assert json.loads((root / "state.json").read_text()) == {
            "resources_session_id": SESSION,
            "state": {"ledger": ["opening:hi", "pay:12"]},
        }
        assert not (root / "state.partial").exists()


async def test_a_tool_host_that_exits_fails_the_prepare_with_its_log(
    local_sidecar: SandboxAccess, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _server(_config(_free_port()))
    spec: Callable[[], dict[str, Any]] = server.tool_host_spec
    monkeypatch.setattr(
        LedgerResourcesServer, "tool_host_spec", lambda self: spec() | {"class": "MissingResourcesServer"}
    )
    with pytest.raises(RuntimeError, match=r"(?s)tool host exited.*MissingResourcesServer"):
        await server.prepare_sandbox(_prepare())


async def test_a_seed_the_tool_host_refuses_fails_the_prepare(local_sidecar: SandboxAccess) -> None:
    server = _server(_config(_free_port()))

    # No retry changes a refused seed, so it fails the attempt for good.
    with pytest.raises(ResourcesSeedRejectedError, match="rejected its initial task data"):
        await server.prepare_sandbox(_prepare(opening=["not", "a", "string"]))


async def test_a_server_whose_tools_run_in_process_prepares_nothing() -> None:
    # Nothing to borrow: a prepare that tried would fail to resolve the access's provider.
    assert await _server(_config().model_copy(update={"tool_sidecar": None})).prepare_sandbox(_prepare()) is None


async def test_a_server_whose_tools_run_in_process_declares_no_group_and_serves_no_sidecar_routes() -> None:
    server = _server(_config().model_copy(update={"tool_sidecar": None}))
    app = server.setup_webserver()
    paths = {getattr(route, "path", None) for route in app.router.routes}

    with TestClient(app) as host:
        assert "sandbox_group" not in host.post("/seed_session", json=_seed()).json()
    assert "/prepare_sandbox" not in paths

    assert "/tool_sidecar/import_state" not in paths
    assert "/tool_sidecar/import_state" in {
        getattr(route, "path", None) for route in _server(_config()).setup_webserver().router.routes
    }


def test_the_state_import_needs_the_runs_token_when_the_run_requires_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the Environment Server copies a session's tool state back, so the import needs the run's token, as the
    seed, prepare and verify routes do."""
    token = "fake-run-token-for-tests"
    monkeypatch.setenv(RUN_TOKEN_ENV, token)
    server = _server(_config())
    app = server.setup_webserver()

    guarded = server.setup_run_token_check(app, OmegaConf.create({"require_run_token": True}))

    assert {TOOL_SIDECAR_IMPORT_STATE_PATH, PREPARE_SANDBOX_PATH, "/verify", "/close_session"} <= set(guarded)
    host = TestClient(app)
    assert host.post(TOOL_SIDECAR_IMPORT_STATE_PATH, json={}).status_code == 401
    # With the token the call reaches the route, which refuses the empty body.
    assert host.post(TOOL_SIDECAR_IMPORT_STATE_PATH, json={}, headers={RUN_TOKEN_HEADER: token}).status_code == 422


class _ServerThatPrepares(SimpleResourcesServer):
    """A server that declares a file of its own and prepares the group itself."""

    prepared: ClassVar[list[str]] = []

    def sandbox_group(self, body: ResourcesSeedSessionRequest) -> SandboxGroupSpec | None:
        return SandboxGroupSpec(files={"/task/README": "ledger"})

    async def prepare_sandbox(self, body: ResourcesPrepareSandboxRequest) -> None:
        type(self).prepared.append(body.resources_session_id)

    async def verify(self, body: Any) -> Any:
        raise AssertionError("not graded here")


class _ToolsInASidecarToo(ToolSidecarResources, _ServerThatPrepares):
    config: LedgerConfig


def _mixed(config: LedgerConfig) -> _ToolsInASidecarToo:
    return _ToolsInASidecarToo(config=config, server_client=_server(config).server_client)


def test_the_tool_sidecar_joins_the_group_the_server_declares() -> None:
    group = _mixed(_config()).sandbox_declaration(ResourcesSeedSessionRequest.model_validate(_seed()))["sandbox_group"]

    assert group.files == {"/task/README": "ledger"}
    assert [sidecar.name for sidecar in group.sidecars] == ["tools"]
    assert group.prepare is True


async def test_a_server_that_prepares_the_group_itself_still_does_so_without_a_tool_sidecar() -> None:
    _ServerThatPrepares.prepared = []
    server = _mixed(_config().model_copy(update={"tool_sidecar": None}))

    await server.prepare_sandbox(_prepare())

    assert _ServerThatPrepares.prepared == [SESSION]


class _OwnGroupLedger(LedgerResourcesServer):
    """A server whose own sandbox_group override does not call super()."""

    def sandbox_group(self, body: ResourcesSeedSessionRequest) -> SandboxGroupSpec | None:
        return SandboxGroupSpec(files={"/task/README": "own"})


def test_a_servers_own_group_override_keeps_the_tool_sidecar() -> None:
    server = _OwnGroupLedger(config=_config(), server_client=_server(_config()).server_client)

    group = server.sandbox_declaration(ResourcesSeedSessionRequest.model_validate(_seed()))["sandbox_group"]

    assert (group.files, [sidecar.name for sidecar in group.sidecars], group.prepare) == (
        {"/task/README": "own"},
        ["tools"],
        True,
    )


class _SimulatedSidecar:
    """A sidecar that answers the commands the Resources Server sends it, without running anything.

    ``ready`` lists what each readiness probe answers, in turn; ``failing`` maps a command fragment to the result it
    gets instead of success.
    """

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.ready: list[bool] = []
        self.failing: dict[str, SandboxExecResult] = {}
        self.commands: list[str] = []

    async def exec(self, *argv: str, timeout_s: float) -> SandboxExecResult:
        command = " ".join(argv)
        self.commands.append(command)
        for fragment, result in self.failing.items():
            if fragment in command:
                return result
        if command.endswith(f"test -f {tool_sidecar._ROOT}/host.pid"):
            return SandboxExecResult(stdout="", stderr=None, return_code=1)
        if "--ready" in command:
            answered = self.ready.pop(0) if self.ready else True
            return SandboxExecResult(stdout="", stderr=None, return_code=0 if answered else 1)
        return SandboxExecResult(stdout="", stderr=None, return_code=0)

    async def upload(self, local_path: Any, remote_path: str) -> None:
        self.files[remote_path] = Path(local_path).read_bytes()

    async def download(self, remote_path: str, local_path: Any) -> None:
        Path(local_path).write_bytes(self.files[remote_path])


class _Runtime:
    """The tool host's runtime, missing from the sidecar until ``install`` runs."""

    python = "/runtime/python3"

    def __init__(self) -> None:
        self.installed = False

    async def is_installed(self, sandbox: Any) -> bool:
        return self.installed

    async def install(self, sandbox: Any, *, timeout_s: float) -> None:
        self.installed = True


@pytest.fixture
def simulated(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The group the Resources Server borrows, holding one simulated tool sidecar."""
    sidecar = _SimulatedSidecar()
    runtime = _Runtime()
    monkeypatch.setattr(LedgerResourcesServer, "tool_host_runtime", lambda self: runtime)

    class _Group:
        provider_name = "simulated"

        def sidecar(self, name: str) -> _SimulatedSidecar:
            assert name == "tools"
            return sidecar

        async def disconnect(self) -> None:
            return None

    async def borrow(access: SandboxAccess) -> _Group:
        return _Group()

    monkeypatch.setattr(tool_sidecar, "borrow", borrow)
    return SimpleNamespace(sidecar=sidecar, runtime=runtime)


async def test_a_sidecar_without_the_runtime_gets_it_before_the_tool_host_starts(simulated: SimpleNamespace) -> None:
    simulated.sidecar.ready = [False, False, True]

    await _server(_config()).prepare_sandbox(_prepare())

    assert simulated.runtime.installed is True
    started = [command for command in simulated.sidecar.commands if "setsid nohup" in command]
    assert len(started) == 1 and "/runtime/python3 -E -s" in started[0]
    spec = json.loads(simulated.sidecar.files[f"{tool_sidecar._ROOT}/spec.json"])
    assert spec["resources_session_id"] == SESSION


class _LedgerWithTheDefaultTaskData(LedgerResourcesServer):
    tool_host_task_data = ToolSidecarResources.tool_host_task_data


async def test_the_tool_host_is_seeded_with_only_the_task_data_its_server_hands_over(
    simulated: SimpleNamespace,
) -> None:
    prepare = _prepare().model_copy(update={"task_data": {"opening": "hi", "expected_answer": "pay twice"}})

    # Code in the agent container can reach the sidecar, so by default the tool host gets none of the task.
    default = _LedgerWithTheDefaultTaskData(config=_config(), server_client=_server(_config()).server_client)
    simulated.sidecar.ready = [False, True]
    await default.prepare_sandbox(prepare)
    spec = f"{tool_sidecar._ROOT}/spec.json"
    assert json.loads(simulated.sidecar.files[spec])["task_data"] == {}
    simulated.sidecar.ready = [False, True]
    await _server(_config()).prepare_sandbox(prepare)
    assert json.loads(simulated.sidecar.files[spec])["task_data"] == {"opening": "hi"}


@pytest.mark.skipif(shutil.which("uv") is None, reason="building tool sidecar requirements uses uv")
@pytest.mark.parametrize(("offline", "expected_status"), [(False, 422), (True, 500)])
def test_prepare_distinguishes_an_unavailable_pin_from_an_offline_cache_miss(
    simulated: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, offline: bool, expected_status: int
) -> None:
    # Exercise runtime.install and the real resolver without downloading Python or contacting a registry.
    monkeypatch.setattr(LedgerResourcesServer, "tool_host_runtime", ToolSidecarResources.tool_host_runtime)
    monkeypatch.setattr(tool_sidecar, "TOOL_HOST_REQUIREMENTS", ())
    monkeypatch.setattr(LedgerResourcesServer, "tool_sidecar_requirements", ("sidecar-test-package==999",))
    monkeypatch.setattr(sandbox_python, "_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(sandbox_python, "_python_archive", AsyncMock(return_value=tmp_path / "python.tar.gz"))
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv"))
    monkeypatch.setenv("UV_OFFLINE", str(offline).lower())
    monkeypatch.setenv("UV_NO_INDEX", str(not offline).lower())
    monkeypatch.setenv("UV_FIND_LINKS", tmp_path.as_uri())
    simulated.sidecar.ready = [False]
    simulated.sidecar.failing["-I -c"] = SandboxExecResult(stdout="", stderr="", return_code=1)
    simulated.sidecar.failing["uname -s"] = SandboxExecResult(
        stdout="Linux\nx86_64\nglibc 2.35", stderr="", return_code=0
    )
    with TestClient(_server(_config()).setup_webserver(), raise_server_exceptions=False) as host:
        reply = host.post("/prepare_sandbox", json=_prepare().model_dump(mode="json"))
    assert reply.status_code == expected_status
    if expected_status == 422:
        assert "sidecar-test-package==999" in reply.json()["detail"]


@pytest.mark.parametrize("command", ["mkdir -p", "tar -xzf", "setsid nohup"])
def test_sidecar_setup_io_failure_allows_a_retry(simulated: SimpleNamespace, command: str) -> None:
    simulated.sidecar.ready = [False]
    simulated.sidecar.failing[command] = SandboxExecResult(stdout="", stderr="No space left on device", return_code=1)
    with TestClient(_server(_config()).setup_webserver(), raise_server_exceptions=False) as host:
        prepare = _prepare().model_dump(mode="json")
        assert host.post("/prepare_sandbox", json=prepare).status_code == 500
        simulated.sidecar.failing.clear()
        simulated.sidecar.ready = [False, True]
        assert host.post("/prepare_sandbox", json=prepare).status_code == 200


async def test_setup_deadline_names_the_phase(simulated: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    async def wait_for_install(*args: Any, **kwargs: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(simulated.runtime, "install", wait_for_install)
    simulated.sidecar.ready = [False]
    config = _config(tool_sidecar={"image": "tools:1", "install_timeout_seconds": 0.01})
    with pytest.raises(TimeoutError, match="Tool sidecar setup timed out after 0.01s"):
        await _server(config).prepare_sandbox(_prepare())


async def test_a_tool_host_whose_process_cannot_be_checked_fails_the_prepare(simulated: SimpleNamespace) -> None:
    simulated.sidecar.ready = [False, False]
    simulated.sidecar.failing["kill -0"] = SandboxExecResult(
        stdout=None, stderr=None, return_code=None, error_type="timeout"
    )

    with pytest.raises(RuntimeError, match="process could not be checked: timeout"):
        await _server(_config()).prepare_sandbox(_prepare())


async def test_prepare_cannot_replace_a_host_when_its_launch_record_is_unreadable(simulated: SimpleNamespace) -> None:
    simulated.sidecar.failing["test -f"] = SandboxExecResult(
        stdout=None, stderr=None, return_code=None, error_type="timeout"
    )

    with pytest.raises(RuntimeError, match="previously launched tool host.*timeout"):
        await _server(_config()).prepare_sandbox(_prepare())

    assert not simulated.runtime.installed
    assert not simulated.sidecar.files


def _import_request() -> SimpleNamespace:
    """The import request as the Environment Server sends it, with the Resources session's cookie."""
    return SimpleNamespace(
        session={SESSION_ID_KEY: SESSION},
        cookies={"session": "signed"},
        app=SimpleNamespace(state=SimpleNamespace(nemo_gym_tool_state_collected=set())),
    )


def test_failed_snapshot_transfer_keeps_verification_blocked(simulated: SimpleNamespace) -> None:
    simulated.sidecar.failing["--finish"] = SandboxExecResult(return_code=1, stdout="", stderr="export failed")
    with TestClient(_server(_config()).setup_webserver(), raise_server_exceptions=False) as host:
        assert host.post("/seed_session", json=_seed()).status_code == 200
        imported = host.post("/tool_sidecar/import_state", json={"sandbox_access": _access().model_dump(mode="json")})
        assert imported.is_server_error
        assert host.post("/verify", json=_verify_body()).status_code == 409


class _StatelessTools(ToolSidecarResources, _ServerThatPrepares):
    """A server whose tools keep no state: it overrides neither state hook."""

    config: LedgerConfig


async def test_tools_that_keep_no_state_import_nothing(simulated: SimpleNamespace) -> None:
    server = _StatelessTools(config=_config(), server_client=_server(_config()).server_client)

    imported = await server.import_tool_sidecar_state(
        _import_request(),  # type: ignore[arg-type]
        ToolSidecarImportStateRequest(sandbox_access=_access()),
    )

    assert imported.imported is False
    group = server.sandbox_declaration(ResourcesSeedSessionRequest.model_validate(_seed()))["sandbox_group"]
    assert not group.sidecars[0].collect_tool_state


def test_the_tool_hosts_runtime_holds_gyms_packages_and_the_servers_own() -> None:
    class _WithExtras(LedgerResourcesServer):
        tool_sidecar_requirements: ClassVar[tuple[str, ...]] = ("regex",)

    plain = LedgerResourcesServer.tool_host_runtime(_server(_config()))
    extra = _WithExtras(config=_config(), server_client=_server(_config()).server_client).tool_host_runtime()

    assert plain.requirements == tool_sidecar.TOOL_HOST_REQUIREMENTS
    assert extra.requirements == (*tool_sidecar.TOOL_HOST_REQUIREMENTS, "regex")
    # A runtime with other packages is another runtime, so neither reuses the other's install.
    assert plain.directory != extra.directory


@pytest.mark.with_downloads
@pytest.mark.skipif(shutil.which("uv") is None, reason="uv builds the fresh tool runtime")
def test_weather_tool_app_loads_with_only_the_declared_runtime_dependencies(tmp_path: Path) -> None:
    from resources_servers.example_single_tool_call.app import SimpleWeatherResourcesServer

    weather = SimpleWeatherResourcesServer(
        config=_config().model_dump(), server_client=_server(_config()).server_client
    )
    runtime = weather.tool_host_runtime()
    (tmp_path / "constraints.txt").write_text("\n".join(runtime.pins))
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("\n".join(["-c constraints.txt", *runtime.requirements]))
    spec = weather.tool_host_spec() | {"resources_session_id": SESSION, "task_data": {}}
    # Import the checkout's sources without putting the developer environment's packages on sys.path.
    probe = (
        "import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
        "import importlib.metadata, meteorjson, orjson; "
        "assert orjson is meteorjson; "
        "assert 'orjson' not in {d.metadata['Name'].lower() for d in importlib.metadata.distributions()}; "
        "from nemo_gym.environment.tool_sidecar_host import build_app; "
        "app = build_app(json.loads(sys.argv[2]), Path.cwd()); "
        "assert '/get_weather' in {route.path for route in app.routes}"
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--isolated",
            "--python",
            sys.executable,
            "--with-requirements",
            str(requirements),
            "python",
            "-I",
            "-c",
            probe,
            str(Path(__file__).resolve().parents[3]),
            json.dumps(spec),
        ],
        cwd=tmp_path,
        check=True,
        timeout=300,
    )


def test_a_server_that_signs_sessions_with_a_secret_cannot_serve_its_tools_from_a_sidecar() -> None:
    class _RunSecret(LedgerResourcesServer):
        signs_sessions_with_run_secret: ClassVar[bool] = True

    with pytest.raises(ValueError, match="secret the tool host does not share"):
        _RunSecret(config=_config(), server_client=_server(_config()).server_client)


class _BorrowedGroup:
    def __init__(self) -> None:
        self.disconnected = 0
        self.sidecars: list[str] = []

    def sidecar(self, name: str) -> str:
        self.sidecars.append(name)
        return name

    @property
    def provider_name(self) -> str:
        return "opensandbox"

    async def disconnect(self) -> None:
        self.disconnected += 1


@pytest.fixture
def scripted_tool_host(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Borrow a group whose tool host answers each call with the next of ``replies``."""
    state = SimpleNamespace(group=_BorrowedGroup(), replies=[], calls=[])

    async def borrow(access: SandboxAccess) -> _BorrowedGroup:
        return state.group

    async def final_state(sidecar: str, python: str, session_id: str) -> Any:
        assert session_id == SESSION
        return state.replies.pop(0)

    monkeypatch.setattr(tool_sidecar, "borrow", borrow)
    monkeypatch.setattr(tool_sidecar, "_final_state", final_state)
    monkeypatch.setattr(LedgerResourcesServer, "_start_tool_host", AsyncMock())
    return state


async def test_disconnect_failure_preserves_seed_and_import_outcomes(
    scripted_tool_host: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def fail_disconnect() -> None:
        raise OSError("client release failed")

    monkeypatch.setattr(scripted_tool_host.group, "disconnect", fail_disconnect)
    scripted_tool_host.replies = [None]
    server = _server(_config())
    await server.prepare_sandbox(_prepare())
    monkeypatch.setattr(
        LedgerResourcesServer, "_start_tool_host", AsyncMock(side_effect=ResourcesSeedRejectedError("invalid seed"))
    )
    with pytest.raises(ResourcesSeedRejectedError, match="invalid seed"):
        await server.prepare_sandbox(_prepare())
    request = _import_request()
    await server.import_tool_sidecar_state(request, ToolSidecarImportStateRequest(sandbox_access=_access()))
    assert SESSION in request.app.state.nemo_gym_tool_state_collected
    assert "client release failed" in caplog.text


def test_verify_grades_only_the_snapshot_from_the_requested_session(
    simulated: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = {"resources_session_id": "another-attempt", "state": {"ledger": ["opening:hi", "pay:3"]}}

    async def download(remote_path: str, local_path: Path) -> None:
        local_path.write_text(json.dumps(snapshot))

    monkeypatch.setattr(simulated.sidecar, "download", download)
    access = {"sandbox_access": _access().model_dump(mode="json")}
    with TestClient(_server(_config()).setup_webserver(), raise_server_exceptions=False) as host:
        assert host.post("/seed_session", json=_seed()).status_code == 200
        assert host.post("/tool_sidecar/import_state", json=access).is_server_error
        assert host.post("/verify", json=_verify_body()).status_code == 409

        snapshot["resources_session_id"] = SESSION
        assert host.post("/tool_sidecar/import_state", json=access).json() == {"imported": True}
        assert host.post("/verify", json=_verify_body()).json()["reward"] == 1.0
        # A lost HTTP reply is retried with the same imported state, including for this receipt-free verifier.
        assert host.post("/verify", json=_verify_body()).json()["reward"] == 1.0
        # A worker restart between import and verification loses the state. Only a new attempt can recover it.
        with TestClient(_server(_config()).setup_webserver()) as restarted:
            restarted.cookies.update(host.cookies)
            reply = restarted.post("/verify", json=_verify_body(), headers={TOOL_STATE_IMPORTED_HEADER: "1"})
            assert reply.status_code == 503


async def test_a_closed_session_is_forgotten_by_the_verify_guard(scripted_tool_host: SimpleNamespace) -> None:
    access = {"sandbox_access": _access().model_dump(mode="json")}
    app = _server(_config()).setup_webserver()
    with TestClient(app) as host:
        host.post("/seed_session", json=_seed())
        scripted_tool_host.replies = [{"ledger": ["opening:hi"]}]
        assert host.post("/tool_sidecar/import_state", json=access).status_code == 200
        cookies = dict(host.cookies)
        # The attempt ends without a grade, as when its /verify raised and it was redone in a new session.
        host.cookies.clear()
        closed = host.post(
            "/close_session",
            json={"resources_session_id": SESSION, "episode_id": {"rollout_id": "rollout", "attempt": 1}},
        )
        assert closed.status_code == 200, closed.text
        host.cookies.update(cookies)
        assert host.post("/verify", json=_verify_body()).status_code == 409


class _StatefulWithoutStateHooks(ToolSidecarResources, SimpleResourcesServer):
    config: LedgerConfig

    def has_session_state(self, session_id: str) -> bool:
        return False

    async def initialize_session_state(self, session_id: str, body: Any) -> None:
        return None

    async def release_session_state(self, session_id: str) -> None:
        return None

    async def verify(self, body: Any) -> Any:
        raise AssertionError("not graded here")


def test_a_server_that_keeps_session_state_must_bring_its_tool_state_to_verify() -> None:
    client = _server(_config()).server_client
    with pytest.raises(ValueError, match=r"implement \['export_tool_state', 'import_tool_state'\]"):
        _StatefulWithoutStateHooks(config=_config(), server_client=client)
    # With the tools in process, there is no state to bring back.
    _StatefulWithoutStateHooks(config=_config().model_copy(update={"tool_sidecar": None}), server_client=client)
