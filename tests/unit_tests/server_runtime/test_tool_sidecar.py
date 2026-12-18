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
"""The tool sidecar a Resources Server declares, as the Environment Server adds it to the attempt's group."""

import asyncio
import errno
import http.server
import re
import shutil
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.sandbox.providers.base import SandboxCapabilities, SandboxExecResult
from nemo_gym.server_runtime.attempt_sandbox import SandboxGroupSidecar, SandboxGroupSpec
from nemo_gym.server_runtime.tool_sidecar import (
    TOOL_HOST_READY_PATH,
    ToolSidecarConfig,
    ToolSidecarGrantError,
    tool_sidecar_address,
    tool_sidecar_config_of,
)


class _SidecarsWithoutUpload:
    """Runs sidecars and applies the rules OpenSandbox applies on a deployment that enforces egress."""

    name = "fake"
    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "no_network", "hosts_only", "model_only"}))

    def network_options(self, rule: str, hosts: Sequence[str], provider_options: Mapping[str, Any]) -> dict[str, Any]:
        return {**provider_options, "network_policy": {"rule": rule, "allow": list(hosts)}}

    async def sidecar_exec(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("not called")

    async def download_sidecar_file(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("not called")

    def sidecar_host(self, *args: Any, **kwargs: Any) -> str:
        raise AssertionError("not called")


class _SidecarProvider(_SidecarsWithoutUpload):
    async def upload_sidecar_file(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("not called")


class _NoSidecars:
    name = "plain"
    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "no_network"}))

    def network_options(self, rule: str, hosts: Sequence[str], provider_options: Mapping[str, Any]) -> dict[str, Any]:
        return dict(provider_options)


class _OpenEgressOnly(_SidecarProvider):
    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit"}))


def test_tool_host_installation_requires_file_upload() -> None:
    with pytest.raises(ValueError, match="supports file upload"):
        ToolSidecarConfig(image="tools:1").check_provider(_SidecarsWithoutUpload(), main_has_network_policy=True)


def test_the_seed_declares_the_tool_sidecar_with_its_tools_port_as_the_one_port_the_agent_reaches() -> None:
    closed = ToolSidecarConfig(image="python:3.13-slim")
    sidecar = closed.group_sidecar()
    assert sidecar.network == "no_network"
    assert sidecar.spec().ports == (8000,)

    search = ToolSidecarConfig(image="search:1", name="search", port=9000, egress_hosts=["api.example.com"])
    assert (search.group_sidecar().network, search.group_sidecar().spec().ports) == ("hosts_only", (9000,))
    assert search.group_sidecar().egress_hosts == ["api.example.com"]
    # A sidecar that serves no tools names no port the main container may reach.
    assert SandboxGroupSidecar(name="db", image="db:1").spec().ports == ()


def test_a_provider_that_runs_no_sidecar_or_cannot_close_its_egress_is_refused() -> None:
    config = ToolSidecarConfig(image="python:3.13-slim")
    config.check_provider(_SidecarProvider(), main_has_network_policy=True)
    with pytest.raises(ValueError, match="runs no sidecars"):
        config.check_provider(_NoSidecars(), main_has_network_policy=True)
    with pytest.raises(ValueError, match="cannot apply network 'no_network'"):
        config.check_provider(_OpenEgressOnly(), main_has_network_policy=True)
    with pytest.raises(ValueError, match="cannot reach the tool sidecar 'tools' by its name: .*networking.enabled"):
        config.check_provider(_UnconnectedGroups(), main_has_network_policy=True)


@pytest.mark.parametrize(
    ("port", "reason"), [(8000, "networking.rule_ports_enforced"), (18080, "cannot offer the sandbox control ports")]
)
def test_opensandbox_refuses_an_unusable_tools_port_at_startup(port: int, reason: str) -> None:
    pytest.importorskip("opensandbox", reason="OpenSandbox is part of the sandbox extra")
    from nemo_gym.sandbox.providers.opensandbox.provider import OpenSandboxProvider

    provider = OpenSandboxProvider(networking={"enabled": True, "enforces_network_policy": True})
    config = ToolSidecarConfig(image="tools:1", port=port)
    with pytest.raises(ValueError, match=reason):
        config.check_provider(provider, main_has_network_policy=True)


def test_the_environment_server_reads_the_declaration_from_the_resources_config_block() -> None:
    block = OmegaConf.create({"entrypoint": "app.py", "tool_sidecar": {"image": "python:3.13-slim", "port": 9000}})
    assert tool_sidecar_config_of(block) == ToolSidecarConfig(image="python:3.13-slim", port=9000)
    assert tool_sidecar_config_of(OmegaConf.create({"entrypoint": "app.py"})) is None
    with pytest.raises(ValidationError):
        tool_sidecar_config_of({"tool_sidecar": {"image": "python:3.13-slim", "portt": 9000}})


class _Ready(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.send_response(200 if self.path == TOOL_HOST_READY_PATH else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()


@contextmanager
def _ready_server(host: str) -> Iterator[int]:
    class Server(http.server.ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET

    try:
        server = Server((host, 0), _Ready)
    except OSError as error:
        if host == "::1" and error.errno in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL):
            pytest.skip("IPv6 loopback is unavailable")
        raise
    with server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


class _UnconnectedGroups(_SidecarProvider):
    """Runs sidecars on a deployment that does not connect a group's members, as OpenSandbox without networking."""

    def validate_networking(self) -> None:
        raise NotImplementedError("OpenSandbox networking requires networking.enabled=true")


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _AgentContainer:
    """An agent container whose local shell has one available probe program on its PATH.

    Its environment names a proxy that answers nothing, as an agent image with an egress proxy would.
    """

    def __init__(self, bin_dir: Path, program: str, executable: str, host: str) -> None:
        bin_dir.mkdir()
        (bin_dir / program).symlink_to(executable)
        self.authority = f"[{host}]" if ":" in host else host
        self.tool_port: int | None = None
        self.env = {"PATH": str(bin_dir), "HTTP_PROXY": f"http://127.0.0.1:{_closed_port()}"}
        self.env["http_proxy"] = self.env["HTTP_PROXY"]

    def sidecar(self, name: str) -> Any:
        if name != "tools":
            raise KeyError(name)
        return SimpleNamespace(
            url=lambda port: f"http://{self.authority}:{port}",
            attested_tool_url=AsyncMock(return_value=f"http://{self.authority}:{self.tool_port}"),
        )

    async def exec(self, command: str, *, cwd: str, timeout_s: float) -> SandboxExecResult:
        process = await asyncio.create_subprocess_exec(
            "/bin/sh", "-c", command, cwd=cwd, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_s)
        return SandboxExecResult(
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
            return_code=process.returncode,
        )


def _group(*sidecars: SandboxGroupSidecar) -> SandboxGroupSpec:
    return SandboxGroupSpec(sidecars=list(sidecars), prepare=True)


_TOOLS = ToolSidecarConfig(image="python:3.13-slim").group_sidecar()


_GRANT = {"resources_server": "ledger", "configured": True, "transports": ["direct_http"]}


@pytest.mark.parametrize(("host", "program"), [("127.0.0.1", "python3"), ("::1", "python3"), ("127.0.0.1", "bash")])
async def test_agent_receives_the_reachable_tool_address_despite_its_proxy(
    tmp_path: Path, host: str, program: str
) -> None:
    executable = sys.executable if program == "python3" else shutil.which("bash")
    if executable is None:
        pytest.skip("bash is unavailable")
    agent = _AgentContainer(tmp_path / "bin", program, executable, host)
    other = SandboxGroupSidecar(name="db", image="db:1")
    with _ready_server(host) as port:
        agent.tool_port = port
        tools = ToolSidecarConfig(image="tools:1", port=port).group_sidecar()
        group = _group(other, tools)
        address = await tool_sidecar_address(group, agent, **_GRANT)
        expected_host = "[::1]" if host == "::1" else "127.0.0.1"
        assert address == f"http://{expected_host}:{port}"

    # The same grant must fail once the tool host stops.
    with pytest.raises(RuntimeError, match="cannot reach the tool sidecar"):
        await tool_sidecar_address(group, agent, **_GRANT)


async def test_a_loopback_tool_grant_must_match_the_live_service_port(tmp_path: Path) -> None:
    agent = _AgentContainer(tmp_path / "bin", "python3", sys.executable, "127.0.0.1")
    agent.tool_port = 9000
    # The declared weather port is stale. The provider's current binding is independent of that declaration.
    weather = ToolSidecarConfig(name="tools", image="weather:1", port=8000).group_sidecar()
    with pytest.raises(ToolSidecarGrantError, match="could not confirm"):
        await tool_sidecar_address(_group(weather), agent, **_GRANT)


async def test_tools_in_process_need_no_sidecar_grant() -> None:
    other = SandboxGroupSidecar(name="db", image="postgres:17")
    assert await tool_sidecar_address(_group(other), None, **_GRANT | {"configured": False}) is None
    assert await tool_sidecar_address(None, None, **_GRANT | {"configured": False}) is None


@pytest.mark.parametrize(
    ("group", "overrides", "reason"),
    [
        (None, {}, "'ledger' serves its tools from a sidecar, but its seed declared no sidecar that serves them"),
        (
            _group(_TOOLS, _TOOLS.model_copy(update={"name": "more"})),
            {},
            "'ledger' declared 2 tool sidecars; an agent is granted one direct_http address",
        ),
        (_group(_TOOLS), {"transports": ["mcp"]}, "which this server grants over direct_http only"),
    ],
)
async def test_a_tool_sidecar_that_cannot_be_granted_is_refused_with_why(
    group: SandboxGroupSpec | None, overrides: dict[str, Any], reason: str
) -> None:
    with pytest.raises(ToolSidecarGrantError, match=re.escape(reason)):
        await tool_sidecar_address(group, None, **_GRANT | overrides)


async def test_provider_failures_prevent_a_grant_and_can_be_retried() -> None:
    agent = SimpleNamespace(
        sidecar=lambda name: SimpleNamespace(url=lambda port: f"http://{name}:{port}"),
        exec=AsyncMock(
            return_value=SandboxExecResult(stdout=None, stderr=None, return_code=None, error_type="timeout")
        ),
    )
    with pytest.raises(RuntimeError, match="tools:8000: timeout"):
        await tool_sidecar_address(_group(_TOOLS), agent, **_GRANT)
    with pytest.raises(RuntimeError, match="sandbox group is gone"):
        await tool_sidecar_address(_group(_TOOLS), None, **_GRANT)
