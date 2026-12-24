# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The k3s_box model tunnel end to end on this host: the kit's box side in a subprocess, the host side in the test."""

import asyncio
import os
import socket
import sys

import pytest

from nemo_gym.sandbox.providers.k3s_box import provider, tunnel


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def echo(reader, writer):
    while data := await reader.read(65536):
        writer.write(data.upper())
        await writer.drain()
    writer.close()


@pytest.mark.asyncio
async def test_box_connections_reach_the_target_and_only_with_the_token(tmp_path):
    target = await asyncio.start_server(echo, "127.0.0.1", 0)
    port, sock = free_port(), str(tmp_path / "model.sock")
    box = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(provider.KIT_DIR / "tunnel_server.py"),
        sock,
        env={**os.environ, "K3S_BOX_TUNNEL_TOKEN": "right", "K3S_BOX_TUNNEL_PORT": str(port)},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        assert (await asyncio.wait_for(box.stdout.readline(), 10)).startswith(b"TUNNEL_UP")
        url, address = f"ws://127.0.0.1:{port}/", target.sockets[0].getsockname()[:2]
        wrong = asyncio.Event()
        refused = asyncio.create_task(tunnel.run_tunnel(url, {}, address, "wrong", wrong))
        await asyncio.sleep(1.5)
        assert not wrong.is_set()
        refused.cancel()

        connected = asyncio.Event()
        relay = asyncio.create_task(tunnel.run_tunnel(url, {}, address, "right", connected))
        await asyncio.wait_for(connected.wait(), 10)
        reader, writer = await asyncio.open_unix_connection(sock)
        writer.write(b"hello model")
        await writer.drain()
        assert await asyncio.wait_for(reader.readexactly(11), 10) == b"HELLO MODEL"
        writer.close()
        relay.cancel()
    finally:
        box.kill()
        await box.wait()
        target.close()
