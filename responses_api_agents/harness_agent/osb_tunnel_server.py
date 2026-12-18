# Runs inside the sandbox with the standard library only (any python3 >= 3.8). The harness connects to
# 127.0.0.1:18000 (and to each further port given as an argument). Each connection is relayed over one WebSocket that
# the Gym host opens to port 9000 through the OpenSandbox proxy, because the sandbox network cannot reach the cluster
# that hosts the model server. The OPEN frame names the local port by its index (no payload = index 0), and the host
# relays it to that index's target. Usage: python3 osb_tunnel_server.py [port ...] (default 18000), with the box's
# token in OSB_TUNNEL_TOKEN. Port 9000 is open to anything that reaches the box, so a WebSocket becomes the node
# session only if its first message is a HELLO frame carrying that token. A later right hello replaces the active
# session: only the host holds the token, and a host that reopens has lost its side of the old one.
import asyncio
import base64
import hashlib
import hmac
import os
import struct
import sys


HELLO, OPEN, DATA, CLOSE = 0, 1, 2, 3
GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
TOKEN = os.environ.get("OSB_TUNNEL_TOKEN", "").encode()
HELLO_TIMEOUT = 10
state = {"ws": None}
streams = {}
counter = [0]
rejects = [0]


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
        hello = await asyncio.wait_for(ws.recv(limit=1024), HELLO_TIMEOUT)
    except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError):
        hello = None
    if not hmac.compare_digest(hello or b"", frame(HELLO, 0, TOKEN)):
        rejects[0] += 1
        print(f"osb_tunnel_server: rejected a node session ({rejects[0]} so far)", file=sys.stderr, flush=True)
        writer.close()
        return
    # The old session can be half-open (the host dropped it, and no EOF reached the box). Its streams' calls are lost
    # with it. No await from here to taking the slot, so two right hellos cannot both hold it.
    if state["ws"] is not None:
        for stream in streams.values():
            stream.close()
        streams.clear()
        state["ws"].writer.close()
        print("osb_tunnel_server: a new node session replaced the active one", file=sys.stderr, flush=True)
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
            for stream in streams.values():
                stream.close()
            streams.clear()
        writer.close()


async def on_tcp(reader, writer, index=0):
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
    await ws.send(frame(OPEN, sid, bytes([index]) if index else b""))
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


def on_port(index):
    async def handler(reader, writer):
        await on_tcp(reader, writer, index)

    return handler


async def main():
    ports = [int(p) for p in sys.argv[1:]] or [18000]
    servers = [await asyncio.start_server(on_ws, "0.0.0.0", 9000)]
    for index, port in enumerate(ports):
        servers.append(await asyncio.start_server(on_port(index), "127.0.0.1", port))
    await asyncio.gather(*(server.serve_forever() for server in servers))


if __name__ == "__main__":
    if not TOKEN:
        sys.exit("osb_tunnel_server: OSB_TUNNEL_TOKEN is not set")
    asyncio.run(main())
