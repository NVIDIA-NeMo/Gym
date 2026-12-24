# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model tunnel, box side (standard library only): the box has no egress, so the Gym host opens a WebSocket to port 9000
through the OpenSandbox proxy and every connection to the unix socket argv[1] is relayed over it to the host's model
target. Only a WebSocket whose first message is the HELLO frame with the box's token (K3S_BOX_TUNNEL_TOKEN) is used; a
later right hello replaces the active one (the host reopens after a drop).
usage: K3S_BOX_TUNNEL_TOKEN=... tunnel_server.py <unix socket path>"""

import asyncio
import base64
import hashlib
import hmac
import os
import struct
import sys


HELLO, OPEN, DATA, CLOSE = 0, 1, 2, 3
GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
TOKEN = os.environ.get("K3S_BOX_TUNNEL_TOKEN", "").encode()
state = {"ws": None}
streams = {}
counter = [0]


def frame(kind, sid, payload=b""):
    return bytes([kind]) + struct.pack(">I", sid) + payload


class WebSocket:
    """Server side of RFC 6455: unmasked binary frames out, masked frames in, pings answered."""

    def __init__(self, reader, writer):
        self.reader, self.writer, self.lock = reader, writer, asyncio.Lock()

    async def send(self, data, opcode=2):
        n = len(data)
        if n < 126:
            head = struct.pack(">BB", 0x80 | opcode, n)
        elif n < 65536:
            head = struct.pack(">BBH", 0x80 | opcode, 126, n)
        else:
            head = struct.pack(">BBQ", 0x80 | opcode, 127, n)
        async with self.lock:
            self.writer.write(head + data)
            await self.writer.drain()

    async def recv(self, limit=None):
        """The next binary or text message, or None once the peer closes or the message would pass limit bytes."""
        message = b""
        while True:
            b0, b1 = await self.reader.readexactly(2)
            opcode, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", await self.reader.readexactly(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", await self.reader.readexactly(8))[0]
            if limit is not None and len(message) + n > limit:
                return None
            mask = await self.reader.readexactly(4) if b1 & 0x80 else None
            data = await self.reader.readexactly(n)
            if mask and n:
                key = (mask * (n // 4 + 1))[:n]
                data = (int.from_bytes(data, "big") ^ int.from_bytes(key, "big")).to_bytes(n, "big")
            if opcode == 8:
                return None
            if opcode == 9:
                await self.send(data, opcode=10)
                continue
            if opcode == 10:
                continue
            message += data
            if b0 & 0x80:
                return message


def drop_streams():
    for stream in streams.values():
        stream.close()
    streams.clear()


async def on_ws(reader, writer):
    request = await reader.readuntil(b"\r\n\r\n")
    key = next(
        (
            line.split(b":", 1)[1].strip()
            for line in request.split(b"\r\n")
            if line.lower().startswith(b"sec-websocket-key:")
        ),
        None,
    )
    if key is None:
        writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
        writer.close()
        return
    accept = base64.b64encode(hashlib.sha1(key + GUID).digest())
    writer.write(
        b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: "
        + accept
        + b"\r\n\r\n"
    )
    await writer.drain()
    ws = WebSocket(reader, writer)
    try:
        hello = await asyncio.wait_for(ws.recv(limit=1024), 10)
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError):
        hello = None
    if not hmac.compare_digest(hello or b"", frame(HELLO, 0, TOKEN)):
        print("tunnel_server: rejected a session without the token", file=sys.stderr, flush=True)
        writer.close()
        return
    # The old session can be half-open (the host dropped it and no EOF reached the box): its calls are lost with it.
    if state["ws"] is not None:
        drop_streams()
        state["ws"].writer.close()
        print("tunnel_server: a new session replaced the active one", file=sys.stderr, flush=True)
    state["ws"] = ws
    await ws.send(frame(HELLO, 0))
    try:
        while (msg := await ws.recv()) is not None:
            kind, sid = msg[0], struct.unpack(">I", msg[1:5])[0]
            stream = streams.get(sid)
            if stream is None:
                continue
            if kind == DATA:
                stream.write(msg[5:])
                await stream.drain()
            elif kind == CLOSE:
                streams.pop(sid, None)
                stream.close()
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        if state["ws"] is ws:
            state["ws"] = None
            drop_streams()
        writer.close()


async def on_local(reader, writer):
    # Hold a connection up to 120 s for a session, so a reopen after a drop does not fail the call.
    for _ in range(1200):
        if state["ws"] is not None:
            break
        await asyncio.sleep(0.1)
    ws = state["ws"]
    if ws is None:
        writer.close()
        return
    counter[0] += 1
    sid = counter[0]
    streams[sid] = writer
    await ws.send(frame(OPEN, sid))
    try:
        while data := await reader.read(65536):
            await ws.send(frame(DATA, sid, data))
    except Exception:
        pass
    finally:
        if streams.pop(sid, None) is not None:
            try:
                await ws.send(frame(CLOSE, sid))
            except Exception:
                pass
            writer.close()


async def main(path):
    port = int(os.environ.get("K3S_BOX_TUNNEL_PORT", "9000"))
    servers = [await asyncio.start_server(on_ws, "0.0.0.0", port), await asyncio.start_unix_server(on_local, path)]
    print(f"TUNNEL_UP {port} {path}", flush=True)
    await asyncio.gather(*(server.serve_forever() for server in servers))


if __name__ == "__main__":
    if not TOKEN or len(sys.argv) != 2:
        sys.exit("usage: K3S_BOX_TUNNEL_TOKEN=... tunnel_server.py <unix socket path>")
    asyncio.run(main(sys.argv[1]))
