# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model calls from an OpenSandbox box to a host the box network cannot reach.

The box runs osb_tunnel_server.py (standard library only): the harness connects to 127.0.0.1:SANDBOX_PORT and each
connection is relayed over one WebSocket that the Gym host opens to the box's SERVER_PORT through the OpenSandbox
proxy. The Gym host side relays each tunneled connection to the target of the box port it came in on (index i of the
box's ports goes to targets[i]: the Gym model server first, then e.g. a resources server's own port). The wss connection
trusts the caller's CA (sandbox_tunnel_ca_file), else OSB_TUNNEL_CAFILE, else the system CAs. The in-box server
needs no packages. Each box gets its own random token, and the in-box server answers only a WebSocket whose hello
carries it, so whoever else reaches the box's SERVER_PORT cannot take the Gym host's place. serve_file serves one local
file on this host's 127.0.0.1 as a tunnel target, so a box with no network route to the cluster can fetch e.g. the agent
runtime tarball through the tunnel.
"""

import asyncio
import collections
import logging
import os
import secrets
import shlex
import ssl
import struct
import tempfile
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import aiohttp


LOG = logging.getLogger(__name__)
HELLO, OPEN, DATA, CLOSE = 0, 1, 2, 3
SANDBOX_PORT = 18000
SERVER_PORT = 9000
SERVER_SCRIPT = (Path(__file__).parent / "osb_tunnel_server.py").read_text()
# A server copy from before the per-box token still answers this module's hello, so a tree that mixed the two would
# run every box's tunnel without its token and without an error. Stop that mix where every tunnel caller imports this.
if "OSB_TUNNEL_TOKEN" not in SERVER_SCRIPT:
    raise RuntimeError(f"{Path(__file__).parent / 'osb_tunnel_server.py'} takes no per-box token: a pre-token copy")
LOG_FIRST_TUNNELS = 16  # the first box connection per target is logged for this many tunnels per process, then not
_logged_tunnels = [0]
HOLD_S = 120  # the in-box server's wait for a WebSocket before it drops a connection
REOPEN_S = 100  # reopen attempts stop this long after a close


def _frame(kind: int, sid: int, payload: bytes = b"") -> bytes:
    return bytes([kind]) + struct.pack(">I", sid) + payload


def _ssl_context(tls: bool | ssl.SSLContext | None = None) -> ssl.SSLContext:
    """The given context, else one trusting only OSB_TUNNEL_CAFILE when set (a cell's self-signed 443 certificate),
    else the system CAs. The chain and the hostname are always verified."""
    if isinstance(tls, ssl.SSLContext):
        return tls
    return ssl.create_default_context(cafile=os.environ.get("OSB_TUNNEL_CAFILE") or None)


def ws_url(endpoint: str) -> str:
    """The endpoint URL with a WebSocket scheme (https -> wss, http -> ws). A scheme-less endpoint gets wss, so the
    proxy's auth header never travels in clear text."""
    if endpoint.startswith("https://"):
        return "wss://" + endpoint[len("https://") :]
    if endpoint.startswith("http://"):
        return "ws://" + endpoint[len("http://") :]
    return endpoint if "://" in endpoint else f"wss://{endpoint}"


async def run_tunnel(
    url: str,
    headers: dict[str, str],
    targets: list[tuple[str, int]],
    connected: asyncio.Event,
    token: str,
    tls: bool | ssl.SSLContext | None = None,
    *,
    counts: collections.Counter | None = None,
) -> None:
    """Relay the box's tunneled connections to their targets (by box port index) until cancelled. A WebSocket that
    closes or fails is logged and reopened for up to REOPEN_S, since the in-box server holds a waiting connection
    HOLD_S for one. counts gets "closes", "streams_lost", "reopens" and "late_reopens" (after HOLD_S, so a waiting
    call was already dropped)."""
    counts = collections.Counter() if counts is None else counts
    base, closed_at = url.split("/proxy")[0], None
    log_opens = _logged_tunnels[0] < LOG_FIRST_TUNNELS
    _logged_tunnels[0] += 1
    seen: set[int] = set()
    async with aiohttp.ClientSession() as session:
        while True:
            ws = None
            # The in-box server needs a moment to bind after it is launched, and the proxy upgrades even when nothing
            # listens on the port, so wait for the server's hello.
            for _ in range(60):
                if closed_at is not None and time.monotonic() - closed_at > REOPEN_S:
                    break
                try:
                    ws = await asyncio.wait_for(
                        session.ws_connect(
                            url,
                            headers=headers,
                            max_msg_size=0,
                            heartbeat=20,
                            ssl=_ssl_context(tls) if url.startswith("wss://") else None,
                        ),
                        10,
                    )
                    await ws.send_bytes(_frame(HELLO, 0, token.encode()))
                    hello = await ws.receive(timeout=10)
                    if hello.type == aiohttp.WSMsgType.BINARY and hello.data[:1] == bytes([HELLO]):
                        break
                    await ws.close()
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                ws = None
                await asyncio.sleep(1)
            if ws is None and closed_at is not None:
                waited = time.monotonic() - closed_at  # REOPEN_S, or less when 60 fast-failing attempts end first
                LOG.error("sandbox tunnel did not reopen in %.0f s, the try has no model path: %s", waited, base)
                raise RuntimeError(f"sandbox tunnel did not reopen: {base}")
            if ws is None:
                raise RuntimeError(f"sandbox tunnel never connected: {base}")
            if closed_at is not None:
                waited = time.monotonic() - closed_at
                counts["reopens" if waited <= HOLD_S else "late_reopens"] += 1
                LOG.warning("sandbox tunnel reopened %.1f s after the close: %s", waited, base)
            connected.set()
            streams: dict[int, asyncio.StreamWriter] = {}
            pumps: set[asyncio.Task] = set()

            async def pump(sid: int, reader: asyncio.StreamReader) -> None:
                try:
                    while data := await reader.read(65536):
                        await ws.send_bytes(_frame(DATA, sid, data))
                except Exception:
                    pass
                finally:
                    if streams.pop(sid, None) is not None and not ws.closed:
                        await ws.send_bytes(_frame(CLOSE, sid))

            error = None
            try:
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.BINARY:
                        continue
                    kind, sid = msg.data[0], struct.unpack(">I", msg.data[1:5])[0]
                    if kind == OPEN:
                        index = msg.data[5] if len(msg.data) > 5 else 0
                        try:
                            if index >= len(targets):
                                raise OSError(f"no tunnel target {index}")
                            reader, writer = await asyncio.open_connection(*targets[index])
                            if log_opens and index not in seen:
                                seen.add(index)
                                LOG.warning(
                                    "sandbox tunnel %s: first box connection to target %d (%s:%d)",
                                    url.split("/")[2],
                                    index,
                                    *targets[index],
                                )
                        except OSError:
                            await ws.send_bytes(_frame(CLOSE, sid))
                            continue
                        streams[sid] = writer
                        task = asyncio.create_task(pump(sid, reader))
                        pumps.add(task)
                        task.add_done_callback(pumps.discard)
                    elif kind == DATA and (writer := streams.get(sid)):
                        try:
                            writer.write(msg.data[5:])
                            await writer.drain()
                        except OSError:  # this stream's target connection dropped: end that stream only
                            streams.pop(sid, None)
                            writer.close()
                            await ws.send_bytes(_frame(CLOSE, sid))
                    elif kind == CLOSE and (writer := streams.pop(sid, None)):
                        writer.close()
            except Exception as relay_error:  # any other relay failure ends this WebSocket like a close
                error = relay_error
            finally:
                lost = len(streams)
                for task in pumps:
                    task.cancel()
                for writer in streams.values():
                    writer.close()
                # A cancelled pump still reads ws and streams, so it must finish before they are rebound.
                await asyncio.gather(*pumps, return_exceptions=True)
                await ws.close()
            closed_at = time.monotonic()
            counts["closes"] += 1
            counts["streams_lost"] += lost
            LOG.warning(
                "sandbox tunnel closed (code %s, %r), %d open streams lost, reopening: %s",
                ws.close_code,
                error or ws.exception(),
                lost,
                base,
            )


async def serve_file(path: str | Path) -> asyncio.Server:
    """Serve one file on 127.0.0.1 (a free port): GET or HEAD of /<its name> returns it, any other request a 404."""
    path = Path(path).resolve()
    name, size = f"/{path.name}".encode(), path.stat().st_size

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, target = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 60)).split(b" ", 2)[:2]
            if method not in (b"GET", b"HEAD") or target != name:
                writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            else:
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n")
                writer.write(b"Content-Length: %d\r\nConnection: close\r\n\r\n" % size)
                if method == b"GET":
                    with path.open("rb") as f:
                        while chunk := await asyncio.to_thread(f.read, 1 << 20):
                            writer.write(chunk)
                            await writer.drain()
            await writer.drain()
        except (OSError, ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
            pass
        finally:
            writer.close()

    return await asyncio.start_server(handle, "127.0.0.1", 0)


async def start_box_tunnel(
    upload: Callable[[Path, str], Awaitable[Any]],
    run: Callable[[str, dict[str, str]], Awaitable[Any]],
    endpoint: Callable[[int], Awaitable[Any]],
    python: str,
    workdir: str,
    targets: list[tuple[str, int]],
    tls: bool | ssl.SSLContext,
    *,
    counts: collections.Counter | None = None,
) -> asyncio.Task:
    """Start the in-box server with the box's python, open the WebSocket and return the relay task once connected.

    upload(local, remote), run(command, env) and endpoint(port) are the box's sandbox operations. The token goes to
    the server in env, never in a command line that a process list or a command log could show.
    """
    token = secrets.token_urlsafe(32)
    script, log = f"{workdir.rstrip('/')}/osb_tunnel_server.py", f"{workdir.rstrip('/')}/osb_tunnel.log"
    with tempfile.TemporaryDirectory() as td:
        local = Path(td) / "osb_tunnel_server.py"
        local.write_text(SERVER_SCRIPT)
        await upload(local, script)
    # A subshell, since execd does not keep a bare trailing & running.
    ports = " ".join(str(SANDBOX_PORT + i) for i in range(len(targets)))
    await run(
        f"(setsid {python} {shlex.quote(script)} {ports} > {shlex.quote(log)} 2>&1 < /dev/null &); sleep 1",
        {"OSB_TUNNEL_TOKEN": token},
    )
    resolved = await endpoint(SERVER_PORT)
    connected = asyncio.Event()
    task = asyncio.create_task(
        run_tunnel(
            ws_url(resolved.endpoint), dict(resolved.headers or {}), targets, connected, token, tls, counts=counts
        )
    )
    waiter = asyncio.ensure_future(connected.wait())
    await asyncio.wait({task, waiter}, timeout=120, return_when=asyncio.FIRST_COMPLETED)
    if not connected.is_set():
        waiter.cancel()
        task.cancel()
        raise RuntimeError("sandbox tunnel did not connect")
    return task


# Runtime delivery through the tunnel for box agents that start the tunnel before their runtime is in the box (anyswe_agent,
# anyterminal_agent): the in-box server runs on the image's own python, the agent serves the runtime file on its host's
# 127.0.0.1, and the box fetches it from its tunnel port with a size check. Same commands as harness_agent's.
IMAGE_PYTHON = (
    "for p in python3 /opt/miniconda3/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do"
    " if command -v $p >/dev/null 2>&1 && $p -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>/dev/null;"
    " then command -v $p; exit 0; fi; done; exit 1"
)


def fetch_cmd(url: str, dest: str) -> str:
    """Download url to dest inside a box with curl, wget or python3, whichever the image has."""
    q_url, q_dest = shlex.quote(url), shlex.quote(dest)
    py = shlex.quote(f"import urllib.request; urllib.request.urlretrieve({url!r}, {dest!r})")
    return (
        f"if command -v curl >/dev/null 2>&1; then curl -fsSL --retry 3 -o {q_dest} {q_url};"
        f" elif command -v wget >/dev/null 2>&1; then wget -qO {q_dest} {q_url};"
        f" elif command -v python3 >/dev/null 2>&1; then python3 -c {py};"
        " else echo 'download requires curl, wget, or python3' >&2; exit 127; fi"
    )


def verified_fetch_cmd(url: str, dest: str, size: int, tries: int = 5) -> str:
    """fetch_cmd retried until the file has the expected byte size, then moved into place, so a cut-off transfer never
    installs a partial runtime. After the last try: one ERROR line and a non-zero exit."""
    part, q = shlex.quote(dest + ".part"), shlex.quote(dest)
    return (
        f"for i in {' '.join(str(i) for i in range(1, tries + 1))}; do [ $i = 1 ] || sleep $i; rm -f {part};"
        f" ({fetch_cmd(url, dest + '.part')}) || true; n=$(wc -c 2>/dev/null < {part});"
        f' if [ "${{n:-0}}" -eq {size} ] 2>/dev/null; then mv {part} {q} && echo RUNTIME_FETCH_TRIES=$i && exit 0; fi; done;'
        f' rm -f {part}; echo "ERROR agent runtime fetch: {size} bytes expected from {url}, got ${{n:-0}} after {tries} tries" >&2; exit 1'
    )


_runtime_servers: dict[Path, asyncio.Future] = {}


async def runtime_target(path: str | Path) -> tuple[str, int]:
    """This process's 127.0.0.1 server of one runtime file (started once per file), as a tunnel target."""
    path = Path(path).resolve()
    if path not in _runtime_servers:
        _runtime_servers[path] = asyncio.ensure_future(serve_file(path))
    server = await _runtime_servers[path]
    return "127.0.0.1", server.sockets[0].getsockname()[1]


async def image_python(exec_: Callable[[str], Awaitable[Any]]) -> str | None:
    """The box image's first python3 >= 3.8 (exec_ runs one command in the box), or None."""
    r = await exec_(IMAGE_PYTHON)
    found = (r.stdout or "").strip().splitlines()[-1:] if r.return_code == 0 else []
    return found[0] if found else None
