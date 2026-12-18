# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import collections
import contextlib
import importlib.util
import logging
import re
import secrets
import ssl
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest

from responses_api_agents.harness_agent import osb_tunnel


SERVER = Path(osb_tunnel.__file__).with_name("osb_tunnel_server.py")


def test_ws_url_keeps_tls_and_defaults_to_wss():
    assert osb_tunnel.ws_url("https://cell.example/proxy/9000") == "wss://cell.example/proxy/9000"
    assert osb_tunnel.ws_url("http://10.0.0.1:9000") == "ws://10.0.0.1:9000"
    assert osb_tunnel.ws_url("cell.example/proxy/9000") == "wss://cell.example/proxy/9000"


def test_ssl_context_falls_back_to_osb_tunnel_cafile(monkeypatch):
    seen = []
    monkeypatch.setattr(osb_tunnel.ssl, "create_default_context", lambda cafile=None: seen.append(cafile) or "ctx")
    monkeypatch.setenv("OSB_TUNNEL_CAFILE", "/certs/cell.pem")
    assert osb_tunnel._ssl_context(None) == "ctx"
    assert osb_tunnel._ssl_context(True) == "ctx"
    monkeypatch.delenv("OSB_TUNNEL_CAFILE")
    osb_tunnel._ssl_context(None)
    assert seen == ["/certs/cell.pem", "/certs/cell.pem", None]


def test_ssl_context_prefers_the_callers_context():
    pinned = ssl.create_default_context()
    assert osb_tunnel._ssl_context(pinned) is pinned


def _load_server(token: str = ""):
    """A fresh in-box server module (its state is module-global) with the box's token set, run in this event loop."""
    spec = importlib.util.spec_from_file_location("osb_tunnel_server", SERVER)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server.TOKEN = token.encode()
    return server


async def _serve(handler) -> asyncio.Server:
    return await asyncio.start_server(handler, "127.0.0.1", 0)


def _port(server: asyncio.Server) -> int:
    return server.sockets[0].getsockname()[1]


def _target(tag: bytes):
    """A tunnel target that answers one request with its tag and the request."""

    async def handle(reader, writer):
        writer.write(tag + await reader.read(100))
        await writer.drain()
        writer.close()

    return handle


async def _call(port: int) -> bytes:
    """An in-box client's request to the box port."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"hi")
    reply = await asyncio.wait_for(reader.read(100), 5)
    writer.close()
    return reply


async def _hello(url: str, payload: bytes | None) -> bytes | None:
    """Connect as a would-be node: the box's hello frame, or None when the box closes without one."""
    async with aiohttp.ClientSession() as session, session.ws_connect(url) as ws:
        if payload is not None:
            await ws.send_bytes(payload)
        msg = await ws.receive(timeout=5)
        return msg.data if msg.type == aiohttp.WSMsgType.BINARY else None


async def test_right_token_connects_and_relays_both_ports(caplog):
    caplog.set_level(logging.DEBUG)
    server = _load_server()
    box = await _serve(server.on_ws)
    box_ports = [await _serve(server.on_port(i)) for i in range(2)]
    targets = [await _serve(_target(b"model:")), await _serve(_target(b"tg:"))]
    commands = []

    async def upload(local, remote):
        pass

    async def run(command, env):
        commands.append(command)
        server.TOKEN = env["OSB_TUNNEL_TOKEN"].encode()  # what the launched server reads from its environment

    async def endpoint(port):
        return SimpleNamespace(endpoint=f"http://127.0.0.1:{_port(box)}", headers={})

    task = await osb_tunnel.start_box_tunnel(
        upload, run, endpoint, "python3", "/work", [("127.0.0.1", _port(t)) for t in targets], None
    )
    assert await _call(_port(box_ports[0])) == b"model:hi"
    assert await _call(_port(box_ports[1])) == b"tg:hi"
    token = server.TOKEN.decode()
    assert len(token) == 43 and token not in commands[0] and token not in caplog.text
    task.cancel()


async def test_wrong_or_missing_token_is_rejected_and_never_logged(capsys, caplog):
    caplog.set_level(logging.DEBUG)
    token = secrets.token_urlsafe(32)
    server = _load_server(token)
    server.HELLO_TIMEOUT = 0.2
    box = await _serve(server.on_ws)
    url = f"ws://127.0.0.1:{_port(box)}"
    hellos = [
        osb_tunnel._frame(osb_tunnel.HELLO, 0, secrets.token_urlsafe(32).encode()),  # wrong token
        osb_tunnel._frame(osb_tunnel.HELLO, 0),  # a hello without a token
        osb_tunnel._frame(osb_tunnel.HELLO, 0, token.encode() * 1000),  # over the hello size limit
        None,  # nothing sent
    ]
    assert [await _hello(url, hello) for hello in hellos] == [None] * 4
    assert server.state["ws"] is None and server.streams == {}
    err = capsys.readouterr().err
    assert "rejected a node session (4 so far)" in err
    assert token not in err and token not in caplog.text


async def test_reopen_replaces_a_half_open_session(capsys):
    token = secrets.token_urlsafe(32)
    server = _load_server(token)
    box, box_port = await _serve(server.on_ws), await _serve(server.on_port(0))
    model = await _serve(_target(b"model:"))
    url = f"ws://127.0.0.1:{_port(box)}"
    async with aiohttp.ClientSession() as session, session.ws_connect(url) as stale:
        # A node session that then goes silent without closing, as a dropped host leg leaves it on the box.
        await stale.send_bytes(osb_tunnel._frame(osb_tunnel.HELLO, 0, token.encode()))
        assert (await stale.receive(timeout=5)).data == osb_tunnel._frame(osb_tunnel.HELLO, 0)
        in_flight = asyncio.create_task(_call(_port(box_port)))  # its OPEN reaches no one
        await asyncio.sleep(0.2)

        connected = asyncio.Event()
        node = asyncio.create_task(osb_tunnel.run_tunnel(url, {}, [("127.0.0.1", _port(model))], connected, token))
        await asyncio.wait_for(connected.wait(), 5)
        assert await _call(_port(box_port)) == b"model:hi"
        assert await in_flight == b""  # the old session's stream is closed, not left to hang
        while (msg := await stale.receive(timeout=5)).type == aiohttp.WSMsgType.BINARY:
            pass  # the in-flight call's OPEN and DATA frames, then the box closes the stale session
        assert msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED)

    wrong = osb_tunnel._frame(osb_tunnel.HELLO, 0, secrets.token_urlsafe(32).encode())
    assert await _hello(url, wrong) is None  # a wrong token still cannot take the slot
    assert await _call(_port(box_port)) == b"model:hi"
    err = capsys.readouterr().err
    assert "replaced the active one" in err and "rejected a node session (1 so far)" in err
    node.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await node


async def _node(token: str):
    """The in-box server (in this loop) with one box port, a model target, and run_tunnel with counts, connected."""
    server = _load_server(token)
    box, box_port = await _serve(server.on_ws), await _serve(server.on_port(0))
    model = await _serve(_target(b"model:"))
    counts, connected = collections.Counter(), asyncio.Event()
    url, targets = f"ws://127.0.0.1:{_port(box)}", [("127.0.0.1", _port(model))]
    node = asyncio.create_task(osb_tunnel.run_tunnel(url, {}, targets, connected, token, counts=counts))
    await asyncio.wait_for(connected.wait(), 5)
    return server, _port(box_port), _port(model), node, counts


async def _until(check):
    for _ in range(200):
        if check():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("timed out")


async def _stop(node):
    node.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await node


@pytest.mark.parametrize("cut", ["drop", "garbage"])
async def test_a_dropped_or_failed_session_is_logged_and_reopened(cut, caplog):
    caplog.set_level(logging.WARNING, logger=osb_tunnel.LOG.name)
    server, box_port, _, node, counts = await _node(secrets.token_urlsafe(32))
    if cut == "drop":
        server.state["ws"].writer.close()  # the proxy drops the box's leg
    else:
        await server.state["ws"].send(b"\x02")  # a frame too short to parse fails the relay
    await _until(lambda: counts["reopens"])
    assert await _call(box_port) == b"model:hi"
    assert (counts["closes"], counts["reopens"], counts["late_reopens"], counts["streams_lost"]) == (1, 1, 0, 0)
    assert "sandbox tunnel closed" in caplog.text and "s after the close" in caplog.text
    await _stop(node)


async def test_no_close_counts_nothing(caplog):
    caplog.set_level(logging.WARNING, logger=osb_tunnel.LOG.name)
    _, box_port, _, node, counts = await _node(secrets.token_urlsafe(32))
    assert await _call(box_port) == b"model:hi"
    assert sum(counts.values()) == 0 and "sandbox tunnel closed" not in caplog.text
    await _stop(node)


async def test_a_reopen_after_the_box_hold_counts_as_late(monkeypatch):
    monkeypatch.setattr(osb_tunnel, "HOLD_S", -1)
    server, _, _, node, counts = await _node(secrets.token_urlsafe(32))
    server.state["ws"].writer.close()
    await _until(lambda: counts["late_reopens"])
    assert (counts["closes"], counts["reopens"], counts["late_reopens"]) == (1, 0, 1)
    await _stop(node)


async def test_a_refused_reopen_gives_up_after_reopen_s(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=osb_tunnel.LOG.name)
    monkeypatch.setattr(osb_tunnel, "REOPEN_S", 2)
    server, _, _, node, counts = await _node(secrets.token_urlsafe(32))
    server.TOKEN = b"another token"  # the box now rejects every reopen hello
    server.state["ws"].writer.close()
    await asyncio.wait({node}, timeout=10)
    assert isinstance(node.exception(), RuntimeError) and re.search(r"did not reopen in [23] s", caplog.text)
    assert (counts["closes"], counts["reopens"]) == (1, 0)


async def test_a_dropped_target_connection_ends_only_its_stream(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=osb_tunnel.LOG.name)
    server, box_port, model_port, node, counts = await _node(secrets.token_urlsafe(32))
    session, real_open = server.state["ws"], asyncio.open_connection

    class DroppedWriter:
        def write(self, data):
            pass

        async def drain(self):
            raise ConnectionResetError("model connection reset")

        def close(self):
            pass

    async def open_connection(host, port, *args, **kwargs):
        if port != model_port:
            return await real_open(host, port, *args, **kwargs)
        return asyncio.StreamReader(), DroppedWriter()  # the reader never returns, so only DATA can fail

    monkeypatch.setattr(asyncio, "open_connection", open_connection)
    assert await _call(box_port) == b""  # that stream ends with a CLOSE
    assert server.state["ws"] is session and sum(counts.values()) == 0 and "sandbox tunnel closed" not in caplog.text
    await _stop(node)


async def _http(port: int, request: bytes) -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    reply = await asyncio.wait_for(reader.read(), 10)
    writer.close()
    return reply


async def test_serve_file_serves_only_its_one_path(tmp_path):
    blob = tmp_path / "pi_x86_64.tar.gz"
    blob.write_bytes(secrets.token_bytes(3 << 20))
    (tmp_path / "other").write_text("not served")
    server = await osb_tunnel.serve_file(blob)
    port = _port(server)
    got = await _http(port, b"GET /pi_x86_64.tar.gz HTTP/1.1\r\nHost: x\r\n\r\n")
    head, body = got.split(b"\r\n\r\n", 1)
    assert head.startswith(b"HTTP/1.1 200") and body == blob.read_bytes()
    assert (await _http(port, b"HEAD /pi_x86_64.tar.gz HTTP/1.1\r\n\r\n")).endswith(b"\r\n\r\n")
    for bad in (
        b"GET /other HTTP/1.1\r\n\r\n",
        b"GET /../other HTTP/1.1\r\n\r\n",
        b"POST /pi_x86_64.tar.gz HTTP/1.1\r\n\r\n",
        b"GET / HTTP/1.1\r\n\r\n",
        b"garbage\r\n\r\n",
    ):
        assert not (await _http(port, bad)).startswith(b"HTTP/1.1 200")
    assert server.sockets[0].getsockname()[0] == "127.0.0.1"
    server.close()


async def test_box_fetches_a_served_file_through_the_third_port(tmp_path):
    blob = tmp_path / "runtime.tar.gz"
    blob.write_bytes(secrets.token_bytes(5 << 20))
    server = _load_server()
    box = await _serve(server.on_ws)
    box_ports = [await _serve(server.on_port(i)) for i in range(3)]
    files = await osb_tunnel.serve_file(blob)
    targets = [await _serve(_target(b"model:")), await _serve(_target(b"tg:")), files]

    async def run(command, env):
        server.TOKEN = env["OSB_TUNNEL_TOKEN"].encode()

    async def endpoint(port):
        return SimpleNamespace(endpoint=f"http://127.0.0.1:{_port(box)}", headers={})

    async def upload(local, remote):
        pass

    task = await osb_tunnel.start_box_tunnel(
        upload, run, endpoint, "python3", "/work", [("127.0.0.1", _port(t)) for t in targets], None
    )
    assert await _call(_port(box_ports[0])) == b"model:hi"
    got = await _http(_port(box_ports[2]), b"GET /runtime.tar.gz HTTP/1.1\r\n\r\n")
    assert got.split(b"\r\n\r\n", 1)[1] == blob.read_bytes()
    assert (await _http(_port(box_ports[2]), b"GET /etc/passwd HTTP/1.1\r\n\r\n")).startswith(b"HTTP/1.1 404")
    task.cancel()


def test_import_refuses_a_server_copy_without_the_token(tmp_path):
    (tmp_path / "osb_tunnel.py").write_text(Path(osb_tunnel.__file__).read_text())
    (tmp_path / "osb_tunnel_server.py").write_text("print('an in-box server that reads no token')\n")
    spec = importlib.util.spec_from_file_location("osb_tunnel_copy", tmp_path / "osb_tunnel.py")
    with pytest.raises(RuntimeError, match="takes no per-box token"):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_server_refuses_to_start_without_a_token():
    result = subprocess.run([sys.executable, "-I", str(SERVER)], env={}, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1 and "OSB_TUNNEL_TOKEN is not set" in result.stderr
