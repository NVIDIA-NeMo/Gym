# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Resources Server's tools served from its tool sidecar: the tool host, and the prepare and state import routes.

The end-to-end tests stand a local directory in for the sidecar: its commands run as local processes there, so the
real tool host starts, is seeded, answers tool calls and exports its state, as it does in a sidecar.
"""

import asyncio
import gzip
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock

import aiohttp
import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.agents.utils import sandbox_python
from nemo_gym.client.server_client import SESSION_ID_KEY, ServerClient, rollout_path_prefix
from nemo_gym.config.config_types import BaseServerConfig
from nemo_gym.core.episode_types import EpisodeId, TaskId
from nemo_gym.environment import tool_sidecar
from nemo_gym.environment.tool_sidecar import ToolSidecarResources, _SidecarShell, secret_paths
from nemo_gym.environment.tool_sidecar_host import build_app
from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SandboxExecResult, SandboxHandle, SandboxStatus
from nemo_gym.server_runtime.attempt_sandbox import ResourcesPrepareSandboxRequest, SandboxGroupSpec
from nemo_gym.server_runtime.base_resources_server import (
    ResourcesSeedRejectedError,
    ResourcesSeedSessionRequest,
    SimpleResourcesServer,
)
from nemo_gym.server_runtime.tool_sidecar import TOOL_STATE_IMPORTED_HEADER, ToolSidecarImportStateRequest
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


class SecretConfig(LedgerConfig):
    judge_api_key: str | None = None
    refresh_token: bool = False


def test_a_config_that_holds_a_credential_cannot_serve_its_tools_from_a_sidecar() -> None:
    with pytest.raises(ValidationError, match=r"\['judge_api_key'\]"):
        SecretConfig.model_validate(_config().model_dump() | {"judge_api_key": "sk-123"})
    # The same credential is fine while the tools run in process, and a flag named like a credential is no credential.
    assert SecretConfig.model_validate(_config().model_dump() | {"judge_api_key": "sk-123", "tool_sidecar": None})
    assert SecretConfig.model_validate(_config().model_dump() | {"refresh_token": True})
    assert secret_paths(
        {
            "judge": {"API_KEY": "x", "private_key": "k"},
            "tokens": ["a"],
            "passwords": "",
            "aws_secret_access_key": "s",
            "auth": {"user": "u"},
            "base_url": "https://user:pass@example.com/v1",  # pragma: allowlist secret
            "plain_url": "https://example.com/v1",
        }
    ) == ["judge.API_KEY", "judge.private_key", "tokens", "aws_secret_access_key", "auth", "base_url"]


def test_the_tool_host_serves_the_tools_and_their_state_but_not_grading(monkeypatch: pytest.MonkeyPatch) -> None:
    locked_sessions = set()
    lock = LedgerResourcesServer.session_lock
    export = LedgerResourcesServer.export_tool_state

    @asynccontextmanager
    async def record_lock(server: LedgerResourcesServer, session_id: str) -> AsyncIterator[None]:
        async with lock(server, session_id):
            locked_sessions.add(session_id)
            try:
                yield
            finally:
                locked_sessions.remove(session_id)

    def export_while_locked(server: LedgerResourcesServer, session_id: str) -> dict[str, Any]:
        assert session_id in locked_sessions
        return export(server, session_id)

    monkeypatch.setattr(LedgerResourcesServer, "session_lock", record_lock)
    monkeypatch.setattr(LedgerResourcesServer, "export_tool_state", export_while_locked)
    config = _config()
    spec = _server(config).tool_host_spec()
    # Relative to the directory above the server's own, as resources_servers/<name>/app.py is to the repository.
    assert spec["module"] == "fixtures.tool_server.app"
    assert spec["class"] == "LedgerResourcesServer"
    # The tool host serves the tools itself.
    assert spec["config"]["tool_sidecar"] is None
    # In this process the fixture's module is importable under its test package's name.
    app = build_app(spec | {"module": "tests.unit_tests.environment.fixtures.tool_server.app"})

    # The Resources Server calls from inside the sidecar; the agent container calls from its own address.
    with TestClient(app, client=("127.0.0.1", 40000)) as local, TestClient(app, client=("10.0.0.7", 40000)) as agent:
        assert agent.get("/debug/status").status_code == 404
        assert agent.get("/_tool_sidecar/ready").json() == {"ready": True}
        probe = {"x-ng-probe-main-container": "1"}
        assert agent.get("/_tool_sidecar/ready", headers=probe).status_code == 200
        assert local.get("/_tool_sidecar/ready", headers=probe).status_code == 403
        # Only the Resources Server seeds the tool host.
        assert agent.post("/seed_session", json=_seed()).status_code == 403
        assert local.post("/seed_session", json=_seed()).status_code == 200
        agent.cookies.clear()
        agent.cookies.update(dict(local.cookies))
        assert agent.post("/pay", json={"value": 3}).text == "pay #1"
        # Only the Resources Server reads the state, and the catch-all tool route does not answer for that route. A
        # rollout prefix, which the server strips before routing, does not get around that.
        assert agent.post("/_tool_sidecar/state").status_code == 403
        prefix = rollout_path_prefix("rollout-1")
        assert agent.post(f"{prefix}/_tool_sidecar/state").status_code == 403
        assert agent.post(f"{prefix}/seed_session", json=_seed()).status_code == 403
        assert local.post("/_tool_sidecar/state").json() == {"state": {"ledger": ["opening:hi", "pay:3"]}}
        # The session's lifecycle and grading stay with the Resources Server: these reach the tool route as unknown
        # tools, so nothing is scored or closed.
        for path in ("/verify", "/close_session", "/aggregate_metrics"):
            reply = agent.post(path, json={"resources_session_id": SESSION})
            assert (reply.status_code, "reward" in reply.text) == (200, False), path
        assert local.post("/_tool_sidecar/state").json()["state"]["ledger"][-1] == "aggregate_metrics:None"


class _RecordingSidecar:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    async def exec(self, *argv: str, timeout_s: float) -> SandboxExecResult:
        self.calls.append(argv)
        return SandboxExecResult(stdout="", stderr=None, return_code=0)

    async def upload(self, local_path: Any, remote_path: str) -> None:
        self.calls.append(("upload", remote_path))


async def test_the_runtime_installs_through_a_shell_in_the_sidecar() -> None:
    sidecar = _RecordingSidecar()
    shell = _SidecarShell(sidecar, "opensandbox")  # type: ignore[arg-type]

    await shell.exec("tar -xzf a.tgz", cwd="/tmp/x y", timeout_s=5, env={"HOME": "/tmp/h o"})
    await shell.exec("true", timeout_s=5)
    await shell.upload("/local/a", "/remote/a")

    assert sidecar.calls == [
        ("sh", "-c", "cd '/tmp/x y' && HOME='/tmp/h o' tar -xzf a.tgz"),
        ("sh", "-c", "true"),
        ("upload", "/remote/a"),
    ]
    assert shell.provider_name == "opensandbox"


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


class _LocalSidecarProvider:
    """A provider whose one sidecar is a local directory: its commands run as local processes."""

    name = "local_sidecar"

    def __init__(self) -> None:
        self.exec_argvs: list[list[str]] = []

    async def sidecar_exec(
        self, handle: SandboxHandle, sidecar: str, argv: list[str], *, timeout_s: float, on_stdout: Any = None
    ) -> SandboxExecResult:
        self.exec_argvs.append(argv)
        process = await asyncio.create_subprocess_exec(
            *argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_s)
        return SandboxExecResult(
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
            return_code=process.returncode,
        )

    async def upload_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: Path, target_path: str
    ) -> None:
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target_path)

    async def download_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: str, target_path: Path
    ) -> None:
        shutil.copyfile(source_path, target_path)

    def sidecar_host(self, handle: SandboxHandle, sidecar: str) -> str:
        return sidecar

    async def connect(self, descriptor: dict[str, Any]) -> SandboxHandle:
        return SandboxHandle(sandbox_id=descriptor["sandbox_id"], provider_name=self.name, raw=None)

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        return {"sandbox_id": handle.sandbox_id}

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return SandboxStatus.RUNNING

    async def close(self, handle: SandboxHandle) -> None:
        raise AssertionError("a borrower never stops the group")

    async def aclose(self) -> None:
        return None


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def local_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The sidecar at ``tmp_path/sidecar``, borrowed through the local provider, with this interpreter as its runtime.

    Every tool host started there is killed afterwards.
    """
    root = tmp_path / "sidecar"
    monkeypatch.setattr(tool_sidecar, "_ROOT", str(root))
    monkeypatch.setattr(tool_sidecar, "_HOST", f"{root}/tool_host/nemo_gym/environment/tool_sidecar_host.py")

    class _InstalledRuntime:
        python = sys.executable

        async def is_installed(self, sandbox: Any) -> bool:
            return True

    monkeypatch.setattr(LedgerResourcesServer, "tool_host_runtime", lambda self: _InstalledRuntime())
    provider = _LocalSidecarProvider()

    async def borrow(access: SandboxAccess) -> AsyncSandbox:
        descriptor = dict(access.connection.descriptor)
        return await AsyncSandbox.connect(descriptor, provider=provider, owns_provider=False)

    monkeypatch.setattr(tool_sidecar, "borrow", borrow)
    yield SimpleNamespace(root=root, provider=provider)
    pid_file = root / "host.pid"
    if pid_file.exists():
        try:
            os.killpg(int(pid_file.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass


def _access() -> SandboxAccess:
    return SandboxAccess.model_validate(
        {
            "connection": {
                "kind": "direct",
                "provider_config_ref": "attempt_sandboxes",
                "descriptor": {"sandbox_id": "group-1", "sidecars": [{"name": "tools", "image": "python:3.13-slim"}]},
            },
            "workdir": "/workspace",
        }
    )


needs_setsid = pytest.mark.skipif(shutil.which("setsid") is None, reason="the tool host starts detached with setsid")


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


@needs_setsid
async def test_the_tool_state_the_agents_calls_leave_in_the_sidecar_is_what_the_host_grades(
    local_sidecar: Any,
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

        await server.prepare_sandbox(_prepare())

        # The agent's tool calls go to the tool host with the Resources session's cookies, which it reads as its own.
        async with aiohttp.ClientSession(cookies=cookies) as agent:
            for value in (5, 7):
                async with agent.post(f"http://127.0.0.1:{port}/pay", json={"value": value}) as reply:
                    assert (reply.status, await reply.text()) == (200, f"pay #{1 if value == 5 else 2}")
        assert server._ledgers[SESSION] == ["opening:hi"]
        # Before the copy, the Resources host would grade an untouched ledger.
        assert host.post(
            "/tool_sidecar/import_state", json={"sandbox_access": _access().model_dump(mode="json")}
        ).json() == {"imported": True}
        assert server._ledgers[SESSION] == ["opening:hi", "pay:5", "pay:7"]
        assert host.post("/verify", json=_verify_body()).json()["reward"] == 1.0

    # A second prepare of the same group finds the tool host answering and starts no second one.
    starts = [argv for argv in local_sidecar.provider.exec_argvs if "setsid nohup" in " ".join(argv)]
    await server.prepare_sandbox(_prepare())
    assert [argv for argv in local_sidecar.provider.exec_argvs if "setsid nohup" in " ".join(argv)] == starts
    assert len(starts) == 1


@needs_setsid
async def test_a_tool_host_that_exits_fails_the_prepare_with_its_log(
    local_sidecar: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _server(_config(_free_port()))
    spec: Callable[[], dict[str, Any]] = server.tool_host_spec
    monkeypatch.setattr(
        LedgerResourcesServer, "tool_host_spec", lambda self: spec() | {"class": "MissingResourcesServer"}
    )
    with pytest.raises(RuntimeError, match=r"(?s)tool host exited.*MissingResourcesServer"):
        await server.prepare_sandbox(_prepare())


@needs_setsid
async def test_a_seed_the_tool_host_refuses_fails_the_prepare(local_sidecar: Any) -> None:
    server = _server(_config(_free_port()))

    # No retry changes a refused seed, so it fails the attempt for good.
    with pytest.raises(ResourcesSeedRejectedError, match="refused the seed with HTTP 422"):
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

    assert server._prepares_sandbox() is True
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
    gets instead of success; ``tool_host`` answers each ``--call`` request with ``(status, body)``.
    """

    def __init__(self, tool_host: Callable[[dict[str, Any]], tuple[int, str]]) -> None:
        self.files: dict[str, bytes] = {}
        self.ready: list[bool] = []
        self.failing: dict[str, SandboxExecResult] = {}
        self.tool_host = tool_host
        self.commands: list[str] = []

    async def exec(self, *argv: str, timeout_s: float) -> SandboxExecResult:
        command = " ".join(argv)
        self.commands.append(command)
        for fragment, result in self.failing.items():
            if fragment in command:
                return result
        if "--ready" in command:
            answered = self.ready.pop(0) if self.ready else True
            return SandboxExecResult(stdout="", stderr=None, return_code=0 if answered else 1)
        if "--call" in argv:
            request = json.loads(self.files[argv[argv.index("--call") + 2]])
            status, body = self.tool_host(request)
            self.files[argv[argv.index("--call") + 3]] = json.dumps(
                {"status": status, "body": body, "cookies": {}}
            ).encode()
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
    calls: list[dict[str, Any]] = []
    replies: dict[str, tuple[int, str]] = {}

    def tool_host(request: dict[str, Any]) -> tuple[int, str]:
        calls.append(request)
        return replies.get(request["path"], (200, "{}"))

    sidecar = _SimulatedSidecar(tool_host)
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
    return SimpleNamespace(sidecar=sidecar, runtime=runtime, calls=calls, replies=replies)


async def test_a_sidecar_without_the_runtime_gets_it_before_the_tool_host_starts(simulated: SimpleNamespace) -> None:
    simulated.sidecar.ready = [False, False, True]

    await _server(_config()).prepare_sandbox(_prepare())

    assert simulated.runtime.installed is True
    started = [command for command in simulated.sidecar.commands if "setsid nohup" in command]
    assert len(started) == 1 and "/runtime/python3 -E -s" in started[0]
    # The seed reached the tool host once it answered, and its call files are gone from the sidecar.
    assert [call["path"] for call in simulated.calls] == ["/seed_session"]
    [removed] = [command for command in simulated.sidecar.commands if command.startswith("rm -f")]
    assert ".request.json" in removed and ".reply.json" in removed


class _LedgerWithTheDefaultTaskData(LedgerResourcesServer):
    tool_host_task_data = ToolSidecarResources.tool_host_task_data


async def test_the_tool_host_is_seeded_with_only_the_task_data_its_server_hands_over(
    simulated: SimpleNamespace,
) -> None:
    prepare = _prepare().model_copy(update={"task_data": {"opening": "hi", "expected_answer": "pay twice"}})

    # Code in the agent container can reach the sidecar, so by default the tool host gets none of the task.
    default = _LedgerWithTheDefaultTaskData(config=_config(), server_client=_server(_config()).server_client)
    await default.prepare_sandbox(prepare)
    # A server whose tools read part of the task hands over that part alone.
    await _server(_config()).prepare_sandbox(prepare)

    assert [call["body"]["task_data"] for call in simulated.calls] == [{}, {"opening": "hi"}]


async def test_a_tool_host_that_fails_the_seed_fails_the_prepare_for_a_retry(simulated: SimpleNamespace) -> None:
    simulated.replies["/seed_session"] = (503, "busy")

    with pytest.raises(RuntimeError, match="failed the seed with HTTP 503: busy"):
        await _server(_config()).prepare_sandbox(_prepare())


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


def _import_request() -> SimpleNamespace:
    """The import request as the Environment Server sends it, with the Resources session's cookie."""
    return SimpleNamespace(
        session={SESSION_ID_KEY: SESSION},
        cookies={"session": "signed"},
        app=SimpleNamespace(state=SimpleNamespace(nemo_gym_tool_state_collected=set())),
    )


async def test_a_state_the_tool_host_does_not_export_is_never_imported(simulated: SimpleNamespace) -> None:
    server = _server(_config())
    simulated.replies["/_tool_sidecar/state"] = (500, "export failed")

    with pytest.raises(RuntimeError, match="did not export its state: HTTP 500: export failed"):
        await server.import_tool_sidecar_state(
            _import_request(),  # type: ignore[arg-type]
            ToolSidecarImportStateRequest(sandbox_access=_access()),
        )
    # The call carried the Resources session's cookie.
    assert simulated.calls[-1]["cookies"] == {"session": "signed"}


class _StatelessTools(ToolSidecarResources, _ServerThatPrepares):
    """A server whose tools keep no state: it overrides neither state hook."""

    config: LedgerConfig


async def test_tools_that_keep_no_state_import_nothing(simulated: SimpleNamespace) -> None:
    server = _StatelessTools(config=_config(), server_client=_server(_config()).server_client)
    simulated.replies["/_tool_sidecar/state"] = (200, json.dumps({"state": server.export_tool_state(SESSION)}))

    imported = await server.import_tool_sidecar_state(
        _import_request(),  # type: ignore[arg-type]
        ToolSidecarImportStateRequest(sandbox_access=_access()),
    )

    assert imported.imported is False
    assert await server.import_tool_state(SESSION, {"ignored": True}) is None


def test_the_tool_hosts_runtime_holds_gyms_packages_and_the_servers_own() -> None:
    class _WithExtras(LedgerResourcesServer):
        tool_sidecar_requirements: ClassVar[tuple[str, ...]] = ("regex",)

    plain = LedgerResourcesServer.tool_host_runtime(_server(_config()))
    extra = _WithExtras(config=_config(), server_client=_server(_config()).server_client).tool_host_runtime()

    assert plain.requirements == tool_sidecar.TOOL_HOST_REQUIREMENTS
    assert extra.requirements == (*tool_sidecar.TOOL_HOST_REQUIREMENTS, "regex")
    # A runtime with other packages is another runtime, so neither reuses the other's install.
    assert plain.directory != extra.directory


def test_a_server_that_signs_sessions_with_a_secret_cannot_serve_its_tools_from_a_sidecar() -> None:
    class _RunSecret(LedgerResourcesServer):
        signs_sessions_with_run_secret: ClassVar[bool] = True

    with pytest.raises(ValueError, match="secret the tool host does not share"):
        _RunSecret(config=_config(), server_client=_server(_config()).server_client)


def test_credentials_in_lists_of_blocks_are_found() -> None:
    assert secret_paths({"servers": [{"name": "a"}, {"api_key": "k"}]}) == ["servers[1].api_key"]


class _ScriptedSidecar:
    """A sidecar whose commands answer from ``answers``: the first pattern found in the command picks the result."""

    def __init__(self, answers: list[tuple[str, SandboxExecResult]]) -> None:
        self.answers = answers
        self.commands: list[str] = []
        self.uploads: list[str] = []

    async def exec(self, *argv: str, timeout_s: float) -> SandboxExecResult:
        command = " ".join(argv)
        self.commands.append(command)
        for pattern, result in self.answers:
            if pattern in command:
                return result
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    async def upload(self, local_path: Any, remote_path: str) -> None:
        self.uploads.append(remote_path)

    async def download(self, remote_path: str, local_path: Path) -> None:
        raise AssertionError("no reply to download")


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

    async def call(sidecar: str, python: str, port: int, method: str, path: str, body: Any, *, cookies: Any) -> Any:
        state.calls.append((sidecar, path, dict(cookies)))
        return state.replies.pop(0)

    async def started(self: Any, sidecar: Any, provider_name: str, config: Any) -> None:
        return None

    monkeypatch.setattr(tool_sidecar, "borrow", borrow)
    monkeypatch.setattr(tool_sidecar, "_call", call)
    monkeypatch.setattr(LedgerResourcesServer, "_start_tool_host", started)
    return state


async def test_disconnect_failure_preserves_seed_and_import_outcomes(
    scripted_tool_host: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def fail_disconnect() -> None:
        raise OSError("client release failed")

    monkeypatch.setattr(scripted_tool_host.group, "disconnect", fail_disconnect)
    scripted_tool_host.replies = [
        {"status": 200},
        {"status": 422, "body": "invalid seed"},
        {"status": 200, "body": '{"state": null}'},
    ]
    server = _server(_config())
    await server.prepare_sandbox(_prepare())
    with pytest.raises(ResourcesSeedRejectedError, match="invalid seed"):
        await server.prepare_sandbox(_prepare())
    request = _import_request()
    await server.import_tool_sidecar_state(request, ToolSidecarImportStateRequest(sandbox_access=_access()))
    assert SESSION in request.app.state.nemo_gym_tool_state_collected
    assert "client release failed" in caplog.text


async def test_a_failed_call_still_removes_the_seed_it_left_in_the_sidecar() -> None:
    sidecar = _ScriptedSidecar(
        [
            ("--call", SandboxExecResult(stdout="", stderr="tool host died", return_code=1)),
            ("rm -f", SandboxExecResult(stdout="", stderr="busy", return_code=1)),
        ]
    )

    # The call's own failure is raised, not the failed removal after it.
    with pytest.raises(
        RuntimeError, match="Could not call /seed_session on the tool host in the tool sidecar: tool host"
    ):
        await tool_sidecar._call(sidecar, "/py", 8000, "POST", "/seed_session", {"task_data": {}}, cookies={})  # type: ignore[arg-type]

    [uploaded] = sidecar.uploads
    assert any(command.startswith("rm -f") and uploaded in command for command in sidecar.commands)


async def test_verify_grades_only_a_session_whose_tool_state_was_read_back_from_the_sidecar(
    scripted_tool_host: SimpleNamespace,
) -> None:
    access = {"sandbox_access": _access().model_dump(mode="json")}
    with TestClient(_server(_config()).setup_webserver()) as host:
        host.post("/seed_session", json=_seed())
        # An Environment Server that never read the state back would grade a ledger no tool call touched.
        refused = host.post("/verify", json=_verify_body())
        assert refused.status_code == 409
        assert "never read back" in refused.json()["detail"]

        scripted_tool_host.replies = [
            {"status": 200, "body": '{"state": {"ledger": ["opening:hi", "pay:2"]}}', "cookies": {}}
        ]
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
    collected = app.state.nemo_gym_tool_state_collected
    with TestClient(app) as host:
        host.post("/seed_session", json=_seed())
        scripted_tool_host.replies = [{"status": 200, "body": '{"state": {"ledger": ["opening:hi"]}}', "cookies": {}}]
        assert host.post("/tool_sidecar/import_state", json=access).status_code == 200
        assert collected == {SESSION}
        # The attempt ends without a grade, as when its /verify raised and it was redone in a new session.
        host.cookies.clear()
        closed = host.post(
            "/close_session",
            json={"resources_session_id": SESSION, "episode_id": {"rollout_id": "rollout", "attempt": 1}},
        )
        assert closed.status_code == 200, closed.text
    assert collected == set()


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


def test_a_credential_is_found_under_a_header_name_a_key_name_or_a_position_in_a_list() -> None:
    assert secret_paths(
        {
            "headers": {"X-Api-Key": "k", "Accept": "application/json"},
            "secret_key": "s",
            "exa_key": "e",
            "sort_key": 3,
            "session_cookie": "c",
            "mirrors": ["https://example.com", "https://user:pass@example.com"],  # pragma: allowlist secret
        }
    ) == ["headers.X-Api-Key", "secret_key", "exa_key", "session_cookie", "mirrors[1]"]


class _Lookup(ToolSidecarResources, SimpleResourcesServer):
    """Tools that keep no state, such as a lookup: the tool host has no state to hand back."""

    config: LedgerConfig

    async def verify(self, body: Any) -> Any:
        raise AssertionError("not graded here")


def test_a_tool_host_whose_tools_keep_no_state_exports_none() -> None:
    lookup = _Lookup(config=_config(), server_client=_server(_config()).server_client)
    spec = lookup.tool_host_spec() | {"module": __name__, "class": "_Lookup"}

    with TestClient(build_app(spec), client=("127.0.0.1", 40000)) as local:
        local.post("/seed_session", json=_seed())
        assert local.post("/_tool_sidecar/state").json() == {"state": None}
