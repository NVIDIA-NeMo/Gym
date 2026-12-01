#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Give a network-less task one TCP port to the model server, over a Unix socket.

host mode (host network): accept on SOCKET, connect each client to HOST:PORT.
task mode (inside `unshare --net`): bring up loopback, accept on 127.0.0.1:PORT,
connect each client to SOCKET, then exec COMMAND. Nothing else is reachable.

usage: net_bridge.py host SOCKET HOST:PORT
       net_bridge.py task SOCKET PORT -- COMMAND [ARG ...]
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import socket
import struct
import sys


SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP = 0x8913, 0x8914, 0x1


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(1 << 16):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


def handler(connect):
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            up_reader, up_writer = await connect()
        except OSError:
            writer.close()
            return
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))

    return handle


async def serve_host(path: str, target: str) -> None:
    host, port = target.rsplit(":", 1)
    if os.path.exists(path):
        os.unlink(path)
    server = await asyncio.start_unix_server(handler(lambda: asyncio.open_connection(host, int(port))), path=path)
    os.chmod(path, 0o600)
    async with server:
        await server.serve_forever()


def loopback_up() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        flags = struct.unpack("16sH", fcntl.ioctl(s, SIOCGIFFLAGS, struct.pack("16sH", b"lo", 0)))[1]
        fcntl.ioctl(s, SIOCSIFFLAGS, struct.pack("16sH", b"lo", flags | IFF_UP))


async def serve_task(path: str, port: int, ready: int) -> None:
    server = await asyncio.start_server(handler(lambda: asyncio.open_unix_connection(path)), "127.0.0.1", port)
    os.write(ready, b"1")
    os.close(ready)
    async with server:
        await server.serve_forever()


def main() -> None:
    mode, path = sys.argv[1], sys.argv[2]
    if mode == "host":
        asyncio.run(serve_host(path, sys.argv[3]))
        return
    port, command = int(sys.argv[3]), sys.argv[sys.argv.index("--") + 1 :]
    loopback_up()
    read_end, write_end = os.pipe()
    if os.fork() == 0:
        os.close(read_end)
        asyncio.run(serve_task(path, port, write_end))
        os._exit(0)
    os.close(write_end)
    if os.read(read_end, 1) != b"1":
        sys.exit("net_bridge: task listener failed to start")
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
