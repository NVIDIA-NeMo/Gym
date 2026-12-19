# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Byte relay between a TCP port and a unix socket in /tmp, to cross from the k3s network namespace to the box's
(the model tunnel listens on the box's 127.0.0.1, which pods cannot reach).
usage: relay.py tcp2unix <listen host> <port> <unix path> | relay.py unix2tcp <unix path> <host> <port>"""

import asyncio
import sys


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    finally:
        writer.close()


async def main():
    mode, a, b, c = sys.argv[1:5]

    async def handle(reader, writer):
        try:
            if mode == "tcp2unix":
                r2, w2 = await asyncio.open_unix_connection(c)
            else:
                r2, w2 = await asyncio.open_connection(b, int(c))
            await asyncio.gather(pipe(reader, w2), pipe(r2, writer))
        except Exception as exc:  # one connection failed, the relay keeps serving
            print(f"RELAY_ERROR {mode} {type(exc).__name__}: {exc}", flush=True)

    if mode == "tcp2unix":
        server = await asyncio.start_server(handle, a, int(b))
    else:
        server = await asyncio.start_unix_server(handle, a)
    print(f"RELAY_UP {mode}", flush=True)
    async with server:
        await server.serve_forever()


asyncio.run(main())
