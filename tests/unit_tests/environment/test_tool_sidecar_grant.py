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
"""An Environment Server that grants a Resources Server's tool sidecar: single_agent_turn checks the pairing at
startup, probes the sidecar from the agent container, grants it, and imports the tool state before /verify.

The agent container's reach probe runs for real, in a local shell, against a stand-in tool host on 127.0.0.1. The
provider gives the sidecar's name as its host, as OpenSandbox does, and the agent container resolves that name to the
stand-in, so the address the agent is granted is the one the probe reached.
"""

import asyncio
import http.server
import os
import shutil
import socket
import subprocess
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientConnectionError
from omegaconf import OmegaConf

from environment_servers.single_agent_turn.app import (
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
)
from nemo_gym.agents.base_responses_api_agent import AgentSeedSessionRequest
from nemo_gym.config.global_config import GlobalConfigDictParser
from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.environment.assets import asset_config_path
from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.providers.base import (
    SandboxCapabilities,
    SandboxExecResult,
    SandboxHandle,
    SandboxSpec,
    SandboxStatus,
)
from nemo_gym.server_runtime.base_resources_server import NG_SANDBOX_ACCESS_KEY
from nemo_gym.server_runtime.owned_sandboxes import OwnedSandboxes
from nemo_gym.server_runtime.sandbox_borrow import BorrowedSandbox
from nemo_gym.server_runtime.tool_access import DirectHTTPToolAccess
from nemo_gym.server_runtime.tool_sidecar import TOOL_HOST_READY_PATH, TOOL_STATE_IMPORTED_HEADER
from responses_api_agents.simple_agent.app import SimpleAgent, SimpleAgentConfig
from responses_api_agents.simple_agent.sandbox import SandboxLoop
from tests.helpers.single_agent_turn import _environment_server, _request, _Response


MODEL_HOST = "10.0.0.5"
pytestmark = pytest.mark.skipif(shutil.which("python3") is None, reason="the agent container's probe runs python3")


class _ToolHostStandIn(http.server.ThreadingHTTPServer):
    """Answers the tool host's readiness route, as a started tool host does, and records each request's path."""

    paths: list[str]


class _Ready(http.server.BaseHTTPRequestHandler):
    server: _ToolHostStandIn

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.server.paths.append(self.path)
        if self.path == TOOL_HOST_READY_PATH:
            self.send_response(200)
        else:
            self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture
def tool_host() -> Iterator[_ToolHostStandIn]:
    server = _ToolHostStandIn(("127.0.0.1", 0), _Ready)
    server.paths = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _port(tool_host: _ToolHostStandIn) -> int:
    return tool_host.server_address[1]


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _SidecarProvider:
    """An attempt provider with sidecars: the group's members are records, and a command in the agent container that
    probes the tool host runs in a local shell with ``path`` as its PATH, where a sidecar's name resolves to
    127.0.0.1. Any other command only succeeds."""

    name = "fake"
    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "model_only", "no_network", "hosts_only"}))

    def __init__(self, *, path: str | None = None) -> None:
        self.boxes: dict[str, dict[str, Any]] = {}
        self.probes: list[int] = []
        self.path = path if path is not None else os.environ.get("PATH", "")

    def network_options(self, rule: str, hosts: Sequence[str], provider_options: Mapping[str, Any]) -> dict[str, Any]:
        return {**provider_options, "network_policy": {"rule": rule, "allow": list(hosts)}}

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        sandbox_id = f"sb-{len(self.boxes) + 1}"
        self.boxes[sandbox_id] = {"spec": spec, "state": "running"}
        return SandboxHandle(sandbox_id=sandbox_id, provider_name=self.name, raw=None)

    async def exec(self, handle: SandboxHandle, command: str, **kwargs: Any) -> SandboxExecResult:
        if TOOL_HOST_READY_PATH not in command:
            return SandboxExecResult(stdout="", stderr=None, return_code=0)
        # The agent container resolves a sidecar's name to the sidecar: here, the stand-in on 127.0.0.1.
        for name in self.sidecar_names(handle):
            command = command.replace(f"//{name}:", "//127.0.0.1:").replace(f" {name} ", " 127.0.0.1 ")
        process = await asyncio.create_subprocess_exec(
            "/bin/sh", "-c", command, cwd="/", env={"PATH": self.path}, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), 60)
        self.probes.append(process.returncode)
        return SandboxExecResult(stdout=stdout.decode(), stderr=stderr.decode(), return_code=process.returncode)

    async def upload_file(self, handle: SandboxHandle, source_path: Any, target_path: str) -> None:
        pass

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Any) -> None:
        pass

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return SandboxStatus.RUNNING if self.boxes[handle.sandbox_id]["state"] == "running" else SandboxStatus.STOPPED

    async def close(self, handle: SandboxHandle) -> None:
        self.boxes[handle.sandbox_id]["state"] = "stopped"

    async def aclose(self) -> None:
        pass

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        return {"sandbox_id": handle.sandbox_id, "scope": scope}

    async def connect(self, descriptor: Mapping[str, Any]) -> SandboxHandle:
        return SandboxHandle(sandbox_id=str(descriptor["sandbox_id"]), provider_name=self.name, raw=None)

    async def sidecar_exec(self, *args: Any, **kwargs: Any) -> SandboxExecResult:
        raise AssertionError("the Environment Server never runs commands in the tool sidecar")

    async def upload_sidecar_file(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("the Environment Server never writes to the tool sidecar")

    async def download_sidecar_file(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("the Environment Server never reads the tool sidecar")

    def sidecar_host(self, handle: SandboxHandle, sidecar: str) -> str:
        # As OpenSandbox: the agent container reaches a sidecar by its name.
        return sidecar

    def sidecar_names(self, handle: SandboxHandle) -> list[str]:
        return [sidecar.name for sidecar in self.boxes[handle.sandbox_id]["spec"].sidecars]

    def running(self) -> list[str]:
        return [sandbox_id for sandbox_id, box in self.boxes.items() if box["state"] == "running"]


def _seed_body(port: int) -> dict[str, Any]:
    """The Resources seed's reply: the tool sidecar ``tools`` in the attempt's group, serving on ``port``, prepared."""
    sidecars = [{"name": "tools", "image": "tools:1", "tools_port": port}]
    return {"resources_session_id": "resources-session", "sandbox_group": {"sidecars": sidecars, "prepare": True}}


def _sidecar_server(
    provider: _SidecarProvider, port: int, *, collect_state: bool = True, **config: Any
) -> tuple[SingleAgentTurnEnvironmentServer, Any]:
    """single_agent_turn lending a model-only group from ``provider``, bound to a Resources Server whose config sets
    ``tool_sidecar`` and whose seed declares it on ``port``."""
    base, client = _environment_server()
    settings = {
        "resources_tool_transports": ["direct_http"],
        "sandbox_provider": "attempt_sandboxes",
        "sandbox_config": {
            "image": "python:3.13-slim",
            "workdir": "/workspace",
            "ttl_s": 25200,
            "network": "model_only",
            "model_server": "policy_model",
        },
    }
    server_config = SingleAgentTurnEnvironmentServerConfig.model_validate(base.config.model_dump() | settings | config)
    client.global_config_dict = OmegaConf.merge(
        client.global_config_dict,
        {
            "policy_model": {"responses_api_models": {"vllm_model": {"host": MODEL_HOST, "port": 8000}}},
            "resources": {"resources_servers": {"test": {"tool_sidecar": {"image": "tools:1"}}}},
        },
    )
    agents = client.global_config_dict.agent.responses_api_agents
    agents.simple_agent = agents.pop("test")
    server = SingleAgentTurnEnvironmentServer(config=server_config, server_client=client)
    server._owned_sandboxes["sandbox_provider"] = OwnedSandboxes(
        provider,
        state_dir=None,
        server_name="environment",
        provider_config_ref="attempt_sandboxes",
        global_config=client.global_config_dict,
    )
    seed = _seed_body(port)
    if not collect_state:
        seed["sandbox_group"]["sidecars"][0]["collect_tool_state"] = False
    client.responses[0] = _Response(seed)
    # The prepare reply after the group starts, and the state import's reply before /verify.
    client.responses.insert(1, _Response({"resources_session_id": "resources-session"}))
    if collect_state:
        client.responses.insert(5, _Response({"imported": True}))
    return server, client


def _recording(client: Any, provider: _SidecarProvider) -> list[tuple[str, list[str]]]:
    """Record, at each call the server makes, the sandboxes then running."""
    seen: list[tuple[str, list[str]]] = []
    post = type(client).post

    async def recording_post(self: Any, server_name: str, url_path: str, **kwargs: Any) -> Any:
        seen.append((url_path, provider.running()))
        return await post(self, server_name, url_path, **kwargs)

    object.__setattr__(client, "post", recording_post.__get__(client))
    return seen


def _paths(client: Any) -> list[str]:
    return [path for _, path, _ in client.calls]


async def test_the_agent_is_granted_the_tool_sidecar_it_was_probed_to_reach_and_grading_reads_its_state_first(
    tool_host: _ToolHostStandIn,
) -> None:
    provider = _SidecarProvider()
    server, client = _sidecar_server(provider, _port(tool_host))
    recorded = _recording(client, provider)

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    assert result.result.reward == 1.0
    running_at = dict(recorded)
    # One group: the agent container, model only, and the tool sidecar the seed declared, which reaches no host.
    assert list(provider.boxes) == ["sb-1"]
    spec = provider.boxes["sb-1"]["spec"]
    assert spec.provider_options["network_policy"] == {"rule": "model_only", "allow": [MODEL_HOST]}
    [sidecar] = spec.sidecars
    # The tool port is the one port of the sidecar the agent container is let reach.
    assert (sidecar.name, sidecar.image, sidecar.ports) == ("tools", "tools:1", (_port(tool_host),))
    assert sidecar.provider_options == {"network_policy": {"rule": "no_network", "allow": []}}
    paths = _paths(client)
    assert paths.index("/prepare_sandbox") < paths.index("/v1/agent_sessions")
    assert paths.index("/v1/agent_sessions/close") < paths.index("/tool_sidecar/import_state") < paths.index("/verify")
    calls = {path: kwargs for _, path, kwargs in client.calls}
    prepare = SandboxAccess.model_validate(calls["/prepare_sandbox"]["json"]["sandbox_access"])
    assert prepare.connection.descriptor["sandbox_id"] == "sb-1"
    # The agent container reached the tool host's readiness route before the agent was seeded.
    assert TOOL_HOST_READY_PATH in tool_host.paths
    # The agent's only tool grant is the address it was probed to reach, with the Resources session's cookies.
    seed = AgentSeedSessionRequest.model_validate(calls["/v1/agent_sessions"]["json"])
    [grant] = seed.tool_accesses
    assert isinstance(grant, DirectHTTPToolAccess)
    assert str(grant.base_url).rstrip("/") == f"http://tools:{_port(tool_host)}"
    assert dict(grant.cookies) == {"session": "cookie-value"}
    # The tool state is copied out of the group while it runs. The verifier (mode none) grades it in the Resources
    # Server, lent nothing, after the group has stopped.
    imported = SandboxAccess.model_validate(calls["/tool_sidecar/import_state"]["json"]["sandbox_access"])
    assert imported.connection.descriptor["sandbox_id"] == "sb-1"
    assert running_at["/tool_sidecar/import_state"] == ["sb-1"]
    assert NG_SANDBOX_ACCESS_KEY not in calls["/verify"]["json"]
    assert running_at["/verify"] == []
    assert provider.running() == []


class _SecondSession(_Response):
    """A Resources seed reply whose session cookie differs from the first attempt's."""

    cookies = {"session": type("_Cookie", (), {"value": "second-cookie"})()}


async def test_each_attempt_gets_a_tool_sidecar_of_its_own_seeded_with_its_own_session(
    tool_host: _ToolHostStandIn,
) -> None:
    provider = _SidecarProvider()
    server, client = _sidecar_server(provider, _port(tool_host))
    replies = list(client.responses)
    recorded = _recording(client, provider)

    first = await server.run_request(_request())
    client.responses[:] = [_SecondSession(_seed_body(_port(tool_host))), *replies[1:]]
    second = await server.run_request(
        _request().model_copy(update={"episode_id": EpisodeId(rollout_id="rollout", attempt=3)})
    )

    assert first.failure is None, first.failure
    assert second.failure is None, second.failure
    calls: dict[str, list[dict[str, Any]]] = {}
    for _, path, kwargs in client.calls:
        calls.setdefault(path, []).append(kwargs["json"])
    verify_headers = [kwargs["headers"] for _, path, kwargs in client.calls if path == "/verify"]
    assert all(headers[TOOL_STATE_IMPORTED_HEADER] == "1" for headers in verify_headers)
    # Each attempt starts its own group, with its own tool sidecar; the first group stopped before the second started.
    assert list(provider.boxes) == ["sb-1", "sb-2"]
    assert [[s.name for s in provider.boxes[key]["spec"].sidecars] for key in provider.boxes] == [["tools"], ["tools"]]
    prepare_running = [running for path, running in recorded if path == "/prepare_sandbox"]
    assert prepare_running == [["sb-1"], ["sb-2"]]
    # Each sidecar is seeded with its own attempt's Resources session and episode, never another's.
    sessions = [body["resources_session_id"] for body in calls["/seed_session"]]
    prepares = calls["/prepare_sandbox"]
    assert len(set(sessions)) == 2
    assert [body["resources_session_id"] for body in prepares] == sessions
    assert [body["episode_id"]["attempt"] for body in prepares] == [2, 3]
    assert [
        SandboxAccess.model_validate(b["sandbox_access"]).connection.descriptor["sandbox_id"] for b in prepares
    ] == [
        "sb-1",
        "sb-2",
    ]
    # Each agent is granted its own sidecar with its own attempt's session cookie, and each state is read back from it.
    grants = [AgentSeedSessionRequest.model_validate(body).tool_accesses[0] for body in calls["/v1/agent_sessions"]]
    assert [dict(grant.cookies) for grant in grants] == [{"session": "cookie-value"}, {"session": "second-cookie"}]
    imports = calls["/tool_sidecar/import_state"]
    assert [
        SandboxAccess.model_validate(b["sandbox_access"]).connection.descriptor["sandbox_id"] for b in imports
    ] == [
        "sb-1",
        "sb-2",
    ]
    assert provider.running() == []


def _declaring(port: int, mode: str) -> _Response:
    """The seed's reply from a Resources Server whose ``/verify`` runs in ``mode`` (its ``verifier_mode``)."""
    return _Response(_seed_body(port) | {"verifier_mode": mode})


async def test_a_shared_verifier_reads_the_tool_state_and_borrows_the_same_group(
    tool_host: _ToolHostStandIn,
) -> None:
    provider = _SidecarProvider()
    server, client = _sidecar_server(provider, _port(tool_host))
    client.responses[0] = _declaring(_port(tool_host), "shared")
    recorded = _recording(client, provider)

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    running_at = dict(recorded)
    calls = {path: kwargs for _, path, kwargs in client.calls}
    imported = calls["/tool_sidecar/import_state"]["json"]["sandbox_access"]
    assert imported == calls["/verify"]["json"][NG_SANDBOX_ACCESS_KEY]
    assert running_at["/verify"] == ["sb-1"]
    assert provider.running() == []


async def test_a_separate_verifier_gets_the_tool_state_copied_out_before_the_tool_sidecar_stops(
    tool_host: _ToolHostStandIn,
) -> None:
    provider = _SidecarProvider()
    server, client = _sidecar_server(provider, _port(tool_host))
    client.responses[0] = _declaring(_port(tool_host), "separate")
    recorded = _recording(client, provider)

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    running_at = dict(recorded)
    calls = {path: kwargs for _, path, kwargs in client.calls}
    # The state is read from the agent's group while its tool sidecar runs; the verifier then borrows a fresh group
    # without sidecars or network, started after the agent's group stopped, which no prepare runs in.
    imported = SandboxAccess.model_validate(calls["/tool_sidecar/import_state"]["json"]["sandbox_access"])
    assert imported.connection.descriptor["sandbox_id"] == "sb-1"
    assert running_at["/tool_sidecar/import_state"] == ["sb-1"]
    verifier = SandboxAccess.model_validate(calls["/verify"]["json"][NG_SANDBOX_ACCESS_KEY])
    assert verifier.connection.descriptor["sandbox_id"] == "sb-2"
    assert running_at["/verify"] == ["sb-2"]
    spec = provider.boxes["sb-2"]["spec"]
    assert not spec.sidecars
    assert spec.provider_options["network_policy"]["rule"] == "no_network"
    assert _paths(client).count("/prepare_sandbox") == 1
    assert provider.running() == []


async def test_a_tool_sidecar_the_agent_container_cannot_reach_fails_the_attempt_for_a_retry() -> None:
    provider = _SidecarProvider()
    closed = _closed_port()
    server, client = _sidecar_server(provider, closed)

    result = await server.run_request(_request())

    assert result.result is None
    assert (result.failure.stage, result.failure.terminal) == ("seed", False)
    assert f"cannot reach the tool sidecar at tools:{closed}" in result.failure.failure_reason
    assert provider.probes and provider.probes[0] != 0
    assert "/v1/agent_sessions" not in _paths(client)
    assert "/verify" not in _paths(client)
    assert provider.running() == []


class _SharedLoopbackProvider(_SidecarProvider):
    """A provider whose sidecars share the agent container's loopback, so it gives a loopback address for them."""

    def sidecar_host(self, handle: SandboxHandle, sidecar: str) -> str:
        return "127.0.0.1"

    async def attested_tool_sidecar_url(self, handle: SandboxHandle, sidecar: str) -> str | None:
        box = self.boxes[handle.sandbox_id]
        for member in box["spec"].sidecars:
            if box["state"] == "running" and member.name == sidecar and member.ports:
                return f"http://127.0.0.1:{member.ports[0]}"
        return None


async def test_stateless_sidecar_on_shared_loopback_is_granted_and_needs_no_snapshot(
    tool_host: _ToolHostStandIn,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _SharedLoopbackProvider()
    port = _port(tool_host)
    server, client = _sidecar_server(provider, port, collect_state=False)
    agent = SimpleAgent(
        config=SimpleAgentConfig(
            host="127.0.0.1",
            port=8080,
            entrypoint="app.py",
            name="agent",
            model_server={"type": "responses_api_models", "name": "policy_model"},
        ),
        server_client=client,
    )

    async def borrow(access: SandboxAccess) -> BorrowedSandbox:
        return await BorrowedSandbox.connect(access.connection.descriptor, provider=provider, owns_provider=False)

    monkeypatch.setattr("responses_api_agents.simple_agent.app.borrow", borrow)
    monkeypatch.setattr(
        "responses_api_agents.simple_agent.app.sandbox_server_url", lambda *a, **kw: f"http://{MODEL_HOST}:8000"
    )
    monkeypatch.setattr(SandboxLoop, "install", AsyncMock())
    post = client.post

    async def seed_stock_agent(server_name: str, url_path: str, **kwargs: Any) -> Any:
        if url_path == "/v1/agent_sessions":
            state = await agent._seed_agent_session_state(AgentSeedSessionRequest.model_validate(kwargs["json"]))
            assert state.sandbox_loop is not None
            assert state.resources_cookies == {"session": "cookie-value"}
            await state.sandbox_loop.close(timeout=5)
        return await post(server_name, url_path, **kwargs)

    object.__setattr__(client, "post", seed_stock_agent)
    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    assert result.result.reward == 1.0
    assert TOOL_HOST_READY_PATH in tool_host.paths
    calls = {path: kwargs for _, path, kwargs in client.calls}
    [grant] = AgentSeedSessionRequest.model_validate(calls["/v1/agent_sessions"]["json"]).tool_accesses
    assert grant.sandbox_sidecar == "tools"
    assert str(grant.base_url).rstrip("/") == f"http://127.0.0.1:{port}"
    assert "/tool_sidecar/import_state" not in calls
    assert "/verify" in calls
    assert not provider.running()


async def test_shared_loopback_without_a_provider_binding_is_refused_before_probe_or_agent_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _SidecarProvider()
    monkeypatch.setattr(provider, "sidecar_host", lambda handle, sidecar: "127.0.0.1")
    server, client = _sidecar_server(provider, 8000)

    result = await server.run_request(_request())

    assert (result.failure.stage, result.failure.terminal) == ("seed", True)
    assert "could not confirm" in result.failure.failure_reason
    assert provider.probes == []
    assert "/v1/agent_sessions" not in _paths(client)
    assert provider.running() == []


async def test_a_resources_server_that_cannot_prepare_the_sidecar_fails_the_attempt_before_the_probe(
    tool_host: _ToolHostStandIn,
) -> None:
    provider = _SidecarProvider()
    server, client = _sidecar_server(provider, _port(tool_host))
    client.responses[1] = ClientConnectionError("resources went away")

    result = await server.run_request(_request())

    assert (result.failure.stage, result.failure.terminal) == ("seed", False)
    assert "resources went away" in result.failure.failure_reason
    assert provider.probes == []
    assert "/v1/agent_sessions" not in _paths(client)
    assert provider.running() == []


async def test_an_agent_image_that_cannot_check_the_tool_sidecar_is_granted_nothing(
    tool_host: _ToolHostStandIn, tmp_path: Path
) -> None:
    # An agent image without python3 or bash: the probe's shell finds neither on its PATH.
    provider = _SidecarProvider(path=str(tmp_path))
    server, client = _sidecar_server(provider, _port(tool_host))

    result = await server.run_request(_request())

    assert (result.failure.stage, result.failure.terminal) == ("seed", True)
    assert "neither python3 nor bash" in result.failure.failure_reason
    assert provider.probes == [127]
    assert tool_host.paths == []
    assert "/v1/agent_sessions" not in _paths(client)
    assert provider.running() == []


async def test_tool_state_that_cannot_be_imported_is_never_graded(tool_host: _ToolHostStandIn) -> None:
    provider = _SidecarProvider()
    server, client = _sidecar_server(provider, _port(tool_host))
    client.responses[5] = ClientConnectionError("sidecar went away")

    result = await server.run_request(_request())

    assert result.result is None
    assert (result.failure.stage, result.failure.terminal) == ("verification", False)
    assert "/verify" not in _paths(client)
    assert provider.running() == []


@pytest.mark.parametrize(
    ("sidecars", "refusal"),
    [
        ([{"name": "tools", "image": "tools:1"}], "declared no sidecar that serves them"),
        (
            [
                {"name": "tools", "image": "tools:1", "tools_port": 8000},
                {"name": "more", "image": "t:2", "tools_port": 9},
            ],
            "declared 2 tool sidecars",
        ),
    ],
)
async def test_a_seed_that_does_not_declare_one_tool_sidecar_fails_for_good(
    tool_host: _ToolHostStandIn, sidecars: list[dict[str, Any]], refusal: str
) -> None:
    provider = _SidecarProvider()
    server, client = _sidecar_server(provider, _port(tool_host))
    client.responses[0] = _Response(
        {"resources_session_id": "resources-session", "sandbox_group": {"sidecars": sidecars, "prepare": True}}
    )

    result = await server.run_request(_request())

    assert (result.failure.stage, result.failure.terminal) == ("seed", True)
    assert refusal in result.failure.failure_reason
    assert provider.probes == []
    assert "/v1/agent_sessions" not in _paths(client)
    assert provider.running() == []


def test_a_pairing_that_cannot_start_or_grant_the_tool_sidecar_is_refused_at_startup() -> None:
    server, _ = _sidecar_server(_SidecarProvider(), 8000, resources_tool_transports=["mcp"])
    with pytest.raises(ValueError, match="over direct_http only"):
        server._check_tool_sidecar()

    server, _ = _sidecar_server(_SidecarProvider(), 8000, sandbox_provider=None, sandbox_config=None)
    with pytest.raises(ValueError, match="only with sandbox_provider and sandbox_config set"):
        server._check_tool_sidecar()


@pytest.mark.parametrize(
    "agents",
    [
        {"simple_agent": {"entrypoint": "app.py", "tools": {"calculator": {"type": "python"}}}},
        {"simple_agent": {"entrypoint": "custom.py"}},
        {"pi_agent": {"entrypoint": "app.py"}},
        {},
    ],
)
def test_tool_sidecar_refuses_an_agent_that_can_run_code_or_cannot_be_identified(agents: dict[str, dict]) -> None:
    server, client = _sidecar_server(_SidecarProvider(), 8000)
    client.global_config_dict.agent.responses_api_agents = agents
    with pytest.raises(ValueError, match="stock simple_agent .* with no agent-local tools"):
        server._check_tool_sidecar()


async def test_a_seed_only_tool_sidecar_refuses_the_code_tool_before_creating_a_group() -> None:
    provider = _SidecarProvider()
    server, client = _sidecar_server(provider, 8000)
    del client.global_config_dict.resources.resources_servers.test.tool_sidecar
    client.global_config_dict.agent.responses_api_agents.simple_agent.tools = {"calculator": {"type": "python"}}
    server._check_tool_sidecar()  # No sidecar is known until the Resources Server answers its seed.

    result = await server.run_request(_request())

    assert result.failure.terminal and result.failure.stage == "seed"
    assert "no agent-local tools" in result.failure.failure_reason
    assert provider.boxes == {}
    assert "/v1/agent_sessions" not in _paths(client)


def test_a_model_only_group_may_grant_tools_that_run_in_its_sidecar() -> None:
    # Without the sidecar, model_only with direct_http tools is refused: the sandbox could not reach the Resources host.
    networking = {"opensandbox": {"networking": {"enabled": True, "enforces_network_policy": True}}}
    server, client = _sidecar_server(_SidecarProvider(), 8000)
    client.global_config_dict = OmegaConf.merge(client.global_config_dict, {"attempt_sandboxes": networking})

    server.check_sandbox_provider()

    class _OpenEgressOnly(_SidecarProvider):
        capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "model_only"}))

    server, client = _sidecar_server(_OpenEgressOnly(), 8000)
    client.global_config_dict = OmegaConf.merge(client.global_config_dict, {"attempt_sandboxes": networking})
    with pytest.raises(ValueError, match="cannot apply network 'no_network'"):
        server.check_sandbox_provider()


def test_a_config_without_the_resources_servers_block_serves_the_tools_in_process() -> None:
    server, client = _sidecar_server(_SidecarProvider(), 8000)
    client.global_config_dict = OmegaConf.create(
        {key: value for key, value in client.global_config_dict.items() if key != "resources"}
    )

    assert server.tool_sidecar is None
    # Without a tool sidecar there is nothing to refuse, even without an attempt sandbox to run one in.
    server, client = _sidecar_server(_SidecarProvider(), 8000, sandbox_provider=None, sandbox_config=None)
    client.global_config_dict = OmegaConf.create(
        {key: value for key, value in client.global_config_dict.items() if key != "resources"}
    )
    server._check_tool_sidecar()


@pytest.mark.parametrize(
    ("selector", "name", "environment_name"),
    [
        (
            "resources-server",
            "example_single_tool_call/example_single_tool_call_tool_sidecar",
            "example_single_tool_call_single_agent_turn",
        ),
        ("benchmark", "automationbench/tool_sidecar", "automationbench_environment_server"),
    ],
)
def test_shipped_tool_sidecar_pairing_resolves_and_validates(
    selector: str, name: str, environment_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from environment_servers.single_agent_turn_legacy.app import (
        SingleAgentTurnLegacyEnvironmentServer,
        SingleAgentTurnLegacyEnvironmentServerConfig,
    )

    pytest.importorskip("opensandbox", reason="Validating an OpenSandbox pairing requires the sandbox extra")
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused-in-offline-validation")
    parser = GlobalConfigDictParser()
    _, configs = parser.load_extra_config_paths([asset_config_path(selector, name)])
    model = {"policy_model": {"responses_api_models": {"vllm_model": {"host": MODEL_HOST, "port": 8000}}}}
    config = OmegaConf.merge(*configs, model)
    parser._recursively_swap_keys(config)
    settings = config[environment_name].environment_servers.single_agent_turn_legacy
    _, client = _environment_server()
    client.global_config_dict = config
    environment = SingleAgentTurnLegacyEnvironmentServer(
        config=SingleAgentTurnLegacyEnvironmentServerConfig(
            name=environment_name, host="localhost", port=8000, **settings
        ),
        server_client=client,
    )
    assert environment.config.sandbox_config.network == "model_only"
    assert environment.tool_sidecar.group_sidecar().spec().ports == (8000,)
    environment.check_sandbox_provider()
