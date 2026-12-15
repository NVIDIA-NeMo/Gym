# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import shutil
import site
import subprocess
import sys
import sysconfig
import time
import venv
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from responses_api_agents.miniswe_sandboxed_agent import mcp_client as module


COUNTER_SERVER = """from mcp.server.fastmcp import FastMCP
mcp = FastMCP("counter")
count = 0
@mcp.tool()
def increment() -> int:
    global count
    count += 1
    return count
mcp.run(transport="stdio")
"""


@pytest.mark.parametrize("transport", ["stdio", "sse", "streamable-http"])
async def test_transport_connections_use_declared_endpoints(monkeypatch, transport):
    calls = []

    @asynccontextmanager
    async def connection(*args, **kwargs):
        calls.append((args, kwargs))
        yield ("read", "write", "unused")

    client = SimpleNamespace(initialize=AsyncMock())

    @asynccontextmanager
    async def session(read, write):
        assert (read, write) == ("read", "write")
        yield client

    for method in ["stdio_client", "sse_client", "streamablehttp_client"]:
        monkeypatch.setattr(module, method, connection)
    monkeypatch.setattr(module, "ClientSession", session)
    server = {
        "name": "browser",
        "transport": transport,
        "command": "tool",
        "args": ["serve"],
        "url": "http://sidecar/mcp",
    }
    async with AsyncExitStack() as stack:
        assert await module.connect(server, stack) is client
    client.initialize.assert_awaited_once()
    if transport == "stdio":
        assert calls[0][0][0].command == "tool"
    else:
        assert calls[0][0][0] == server["url"]
        assert calls[0][1]["headers"] is None
        assert calls[0][1]["httpx_client_factory"] is module.http_client


@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
async def test_http_transports_forward_declared_headers(monkeypatch, transport):
    calls = []

    @asynccontextmanager
    async def connection(*args, **kwargs):
        calls.append((args, kwargs))
        yield ("read", "write", "unused")

    client = SimpleNamespace(initialize=AsyncMock())

    @asynccontextmanager
    async def session(read, write):
        yield client

    monkeypatch.setattr(module, "sse_client" if transport == "sse" else "streamablehttp_client", connection)
    monkeypatch.setattr(module, "ClientSession", session)
    headers = {"Authorization": "Bearer test-token", "X-Region": "eu"}
    server = {"name": "search", "transport": transport, "url": "http://mcp.example/mcp", "headers": headers}
    async with AsyncExitStack() as stack:
        assert await module.connect(server, stack) is client
    assert calls[0][0][0] == server["url"]
    assert calls[0][1]["headers"] == headers
    assert calls[0][1]["httpx_client_factory"] is module.http_client
    async with module.http_client(headers=headers) as http:
        assert {key: http.headers[key] for key in headers} == headers


async def test_mcp_session_preserves_tool_state_across_cli_calls(monkeypatch):
    state = []

    async def call_tool(tool, args):
        if tool == "fail":
            raise ValueError("tool failed")
        state.append(args["value"])
        return SimpleNamespace(model_dump=lambda **_: {"values": list(state)})

    client = SimpleNamespace(
        call_tool=call_tool,
        list_tools=AsyncMock(
            side_effect=[
                SimpleNamespace(tools=[SimpleNamespace(model_dump=lambda **_: {"name": "one"})], nextCursor="next"),
                SimpleNamespace(tools=[SimpleNamespace(model_dump=lambda **_: {"name": "two"})], nextCursor=None),
            ]
        ),
    )
    connect = AsyncMock(return_value=client)
    monkeypatch.setattr(module, "connect", connect)
    with TemporaryDirectory(dir="/tmp", prefix="tb4-mcp-") as directory:
        socket = str(Path(directory) / "mcp.sock")
        daemon = asyncio.create_task(module.serve([{"name": "browser"}], socket))
        try:
            async with asyncio.timeout(5):
                while not Path(socket).exists():
                    if daemon.done():
                        await daemon
                    await asyncio.sleep(0.01)
            assert await module.request(socket, {"operation": "list"}) == {
                "browser": [{"name": "one"}, {"name": "two"}]
            }
            for value in [1, 2]:
                result = await module.request(
                    socket, {"operation": "call", "server": "browser", "tool": "save", "arguments": {"value": value}}
                )
            assert result == {"values": [1, 2]}
            connect.assert_awaited_once()
            with pytest.raises(RuntimeError, match="tool failed"):
                await module.request(
                    socket, {"operation": "call", "server": "browser", "tool": "fail", "arguments": {}}
                )
        finally:
            daemon.cancel()
            await asyncio.gather(daemon, return_exceptions=True)


@pytest.mark.parametrize("operation", ["serve", "list", "call"])
async def test_cli_dispatches_declared_tool_arguments(tmp_path, monkeypatch, capsys, operation):
    monkeypatch.setattr(module, "__file__", str(tmp_path / "client.py"))
    servers = [{"name": "browser", "transport": "sse", "url": "http://sidecar/mcp"}]
    (tmp_path / "servers.json").write_text(json.dumps(servers))
    monkeypatch.setattr(module.sys, "argv", ["client.py", operation, "browser", "navigate", '{"url":"http://app"}'])
    serve = AsyncMock()
    request = AsyncMock(return_value={"content": [{"type": "text", "text": "ok"}]})
    monkeypatch.setattr(module, "serve", serve)
    monkeypatch.setattr(module, "request", request)
    await module.main()
    if operation == "serve":
        serve.assert_awaited_once_with(servers, str(tmp_path / "server.sock"))
        request.assert_not_awaited()
    else:
        assert json.loads(capsys.readouterr().out)["content"][0]["text"] == "ok"
        expected = (
            {"operation": "list"}
            if operation == "list"
            else {"operation": "call", "server": "browser", "tool": "navigate", "arguments": {"url": "http://app"}}
        )
        request.assert_awaited_once_with(str(tmp_path / "server.sock"), expected)


async def test_http_transport_uses_aiohttp():
    async with module.http_client(timeout=10) as client:
        assert client.follow_redirects
        assert type(client).__name__ == "HttpxAiohttpClient"


async def test_real_mcp_stdio_server_retains_state(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(COUNTER_SERVER)
    with TemporaryDirectory(dir="/tmp", prefix="tb4-mcp-real-") as directory:
        socket = str(Path(directory) / "mcp.sock")
        daemon = asyncio.create_task(
            module.serve(
                [{"name": "counter", "transport": "stdio", "command": sys.executable, "args": [str(script)]}], socket
            )
        )
        try:
            async with asyncio.timeout(15):
                while not Path(socket).exists():
                    if daemon.done():
                        await daemon
                    await asyncio.sleep(0.02)
                schemas = await module.request(socket, {"operation": "list"})
                assert schemas["counter"][0]["name"] == "increment"
                for expected in [1, 2]:
                    result = await module.request(
                        socket, {"operation": "call", "server": "counter", "tool": "increment", "arguments": {}}
                    )
                    assert not result["isError"]
                    assert result["content"][0]["text"] == str(expected)
        finally:
            daemon.cancel()
            await asyncio.gather(daemon, return_exceptions=True)


def test_client_run_by_another_python_reruns_under_its_venv():
    """A model may run the client with whichever `python` it finds. The client reruns under the venv it sits in, and
    `exec` keeps the PID, so stopping the PID that started `serve` stops the server."""
    with TemporaryDirectory(dir="/tmp", prefix="mcp-venv-") as directory:
        root = Path(directory)
        # A symlinked venv python, as `uv venv` makes, that reaches this test's MCP packages without installing them.
        venv.EnvBuilder(symlinks=True).create(root)
        packages = sysconfig.get_path("purelib", "venv", vars={"base": directory, "platbase": directory})
        Path(packages, "test-packages.pth").write_text("\n".join(site.getsitepackages()) + "\n")
        shutil.copy(module.__file__, root / "client.py")
        (root / "server.py").write_text(COUNTER_SERVER)
        servers = [
            {"name": "counter", "transport": "stdio", "command": sys.executable, "args": [str(root / "server.py")]}
        ]
        (root / "servers.json").write_text(json.dumps(servers))
        # Without site-packages or PYTHON* variables, this interpreter cannot import the MCP packages itself.
        other = [sys.executable, "-I", "-S", str(root / "client.py")]

        def cli(*argv):
            return subprocess.run([*other, *argv], capture_output=True, text=True, timeout=60)

        with open(root / "serve.log", "w") as log:
            daemon = subprocess.Popen([*other, "serve"], stdout=log, stderr=log, start_new_session=True)
        try:
            for _ in range(300):
                assert daemon.poll() is None, (root / "serve.log").read_text()
                if (root / "server.sock").exists():
                    break
                time.sleep(0.1)
            listed = cli("list")
            assert listed.returncode == 0, listed.stderr
            assert json.loads(listed.stdout)["counter"][0]["name"] == "increment"
            for expected in ["1", "2"]:
                called = cli("call", "counter", "increment", "{}")
                assert called.returncode == 0, called.stderr
                assert json.loads(called.stdout)["content"][0]["text"] == expected
        finally:
            daemon.terminate()
            daemon.wait(10)
        assert cli("list").returncode != 0


@pytest.mark.parametrize("failure", [None, "install", "upload", "start", "cancel"])
async def test_harness_mcp_credentials_use_private_ephemeral_staging(tmp_path, monkeypatch, caplog, failure):
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
    from nemo_gym.sandbox import SandboxExecResult
    from responses_api_agents.miniswe_sandboxed_agent import harness as harness_module

    credential = "dummy-harness-private-credential"
    servers = [
        {
            "name": "search",
            "transport": "streamable-http",
            "url": "http://mcp.example/mcp",
            "headers": {"Authorization": "Bearer " + credential},
        }
    ]
    staging, delivered, commands = [], [], []

    async def exec_(command, **kwargs):
        commands.append(command)
        if failure == "install" and "pip install" in command:
            raise RuntimeError("MCP install failed")
        if failure == "start" and "client.py serve" in command:
            raise RuntimeError("MCP start failed")
        return SandboxExecResult("{}", "", 0)

    async def upload(local, remote):
        if remote.endswith("/servers.json"):
            path = Path(local)
            staging.append(path)
            delivered.append(json.loads(path.read_text()))
            assert not path.is_relative_to(tmp_path / "artifacts")
            assert path.stat().st_mode & 0o077 == 0 or path.parent.stat().st_mode & 0o077 == 0
            if failure == "upload":
                raise RuntimeError("MCP upload failed")
            if failure == "cancel":
                raise asyncio.CancelledError

    sandbox = SimpleNamespace(exec=exec_, upload=upload)
    harness = harness_module.MiniSWEHarness(
        sandbox=sandbox,
        context=harness_module.HarnessContext(session_id="test", instruction="test", mcp_servers=servers),
        config=harness_module.MiniSWEConfig(),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        model_base_url="http://model/v1",
        model_name="test",
        directory=tmp_path / "artifacts",
    )
    monkeypatch.setattr(harness, "_install_miniswe", AsyncMock())
    try:
        if failure:
            with pytest.raises(asyncio.CancelledError if failure == "cancel" else RuntimeError):
                await harness.setup()
        else:
            await harness.setup()
    finally:
        await harness.close()
    if failure != "install":
        assert delivered == [servers]
        assert all(not path.exists() for path in staging)
    artifacts = b"".join(p.read_bytes() for p in harness.directory.rglob("*") if p.is_file())
    assert credential.encode() not in artifacts
    assert credential not in caplog.text + repr(commands)


@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
async def test_real_http_mcp_authentication_preserves_headers_and_state(transport, monkeypatch, caplog):
    import socket

    import uvicorn
    from fastapi import HTTPException
    from mcp.server.fastmcp import FastMCP
    from starlette.responses import Response

    from environment_servers.harbor.session import resolve_mcp_server_headers
    from nemo_gym.data.tasks.harbor import HarborMCPServer

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    credential = "dummy-real-http-mcp-credential"
    count = 0
    authenticated = 0

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        mcp = FastMCP("authenticated-counter", port=port, stateless_http=True)

        @mcp.tool()
        def increment() -> int:
            nonlocal count
            count += 1
            return count

        app = mcp.sse_app() if transport == "sse" else mcp.streamable_http_app()

        async def require_auth(scope, receive, send):
            nonlocal authenticated
            if scope["type"] == "http":
                if dict(scope["headers"]).get(b"authorization") != ("Bearer " + credential).encode():
                    await Response(status_code=401)(scope, receive, send)
                    return
                authenticated += 1
            await app(scope, receive, send)

        server = uvicorn.Server(uvicorn.Config(require_auth, log_level="error", lifespan="on"))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(15):
                while not server.started:
                    if serving.done():
                        await serving
                    await asyncio.sleep(0.01)
                endpoint = "/sse" if transport == "sse" else "/mcp"
                declaration = {
                    "name": "counter",
                    "transport": transport,
                    "url": f"http://127.0.0.1:{port}{endpoint}",
                    "headers": {"Authorization": "Bearer " + credential},
                }
                template = HarborMCPServer.model_validate(
                    {
                        **declaration,
                        "headers": {"Authorization": "Bearer ${SEARCH_TOKEN}"},
                    }
                )
                policy = {declaration["url"]: ["SEARCH_TOKEN"]}
                # A virtual-host override must fail before the HTTP client can send the approved credential.
                for host_header in ("Host", "host", "hOsT"):
                    redirected = template.model_copy(
                        update={"headers": {**template.headers, host_header: "unapproved.example"}}
                    )
                    with pytest.raises(HTTPException) as exc:
                        headers = resolve_mcp_server_headers(
                            redirected, approved_env=policy, env={"SEARCH_TOKEN": credential}
                        )
                        async with module.http_client(headers=headers) as http:
                            await http.get(declaration["url"])
                    assert exc.value.status_code == 422
                assert authenticated == 0
                declaration["headers"] = resolve_mcp_server_headers(
                    template, approved_env=policy, env={"SEARCH_TOKEN": credential}
                )
                async with AsyncExitStack() as stack:
                    client = await module.connect(declaration, stack)
                    assert (await client.list_tools()).tools[0].name == "increment"
                    for expected in (1, 2):
                        result = await client.call_tool("increment", {})
                        assert not result.isError and result.content[0].text == str(expected)
                assert authenticated >= 4
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, 10)
    assert credential not in caplog.text
