# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model tunnel, host side: relay the box's model connections to ``target`` over one WebSocket into the box.

A k3s_box box has no egress, so the box cannot dial the model. The host dials in instead: it opens a WebSocket to the
box's port 9000 through the provider's endpoint (the OpenSandbox server proxy), sends the box's token, then opens a TCP
connection to ``target`` for every connection the box side (``kit/tunnel_server.py``) announces. A WebSocket that drops
is reopened for up to 100 s, which the box side covers by holding new connections 120 s.
"""

import asyncio
import logging
import ssl
import struct
import time

import aiohttp


LOG = logging.getLogger(__name__)
HELLO, OPEN, DATA, CLOSE = 0, 1, 2, 3
BOX_PORT = 9000
REOPEN_S = 100


def _frame(kind: int, sid: int, payload: bytes = b"") -> bytes:
    return bytes([kind]) + struct.pack(">I", sid) + payload


def ws_url(endpoint: str) -> str:
    """The endpoint as a WebSocket URL. A scheme-less endpoint gets wss, so the proxy's auth header is never in clear."""
    for http, ws in (("https://", "wss://"), ("http://", "ws://")):
        if endpoint.startswith(http):
            return ws + endpoint[len(http) :]
    return endpoint if "://" in endpoint else f"wss://{endpoint}"


async def _connect(session: aiohttp.ClientSession, url: str, headers: dict[str, str], token: str):
    """One WebSocket that the box side accepted (its HELLO came back), or None. The proxy upgrades even when nothing
    listens yet, so only the box's HELLO proves the session."""
    try:
        ws = await asyncio.wait_for(
            session.ws_connect(
                url,
                headers=headers,
                max_msg_size=0,
                heartbeat=20,
                ssl=ssl.create_default_context() if url.startswith("wss://") else None,
            ),
            10,
        )
        await ws.send_bytes(_frame(HELLO, 0, token.encode()))
        hello = await ws.receive(timeout=10)
        if hello.type == aiohttp.WSMsgType.BINARY and hello.data[:1] == bytes([HELLO]):
            return ws
        await ws.close()
    except (aiohttp.ClientError, asyncio.TimeoutError):
        pass
    return None


async def run_tunnel(url: str, headers: dict[str, str], target: tuple[str, int], token: str, connected: asyncio.Event):
    """Relay until cancelled. Raises once a dropped WebSocket cannot be reopened within REOPEN_S."""
    closed_at = None
    async with aiohttp.ClientSession() as session:
        while True:
            ws = None
            while ws is None:
                if closed_at is not None and time.monotonic() - closed_at > REOPEN_S:
                    LOG.error(
                        "k3s_box model tunnel did not reopen in %d s, the box has no model route: %s", REOPEN_S, url
                    )
                    raise RuntimeError(f"k3s_box model tunnel did not reopen: {url}")
                ws = await _connect(session, url, headers, token)
                if ws is None:
                    await asyncio.sleep(1)
            if closed_at is not None:
                LOG.warning("k3s_box model tunnel reopened %.1f s after a drop: %s", time.monotonic() - closed_at, url)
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
                        try:
                            reader, writer = await asyncio.open_connection(*target)
                        except OSError as exc:
                            LOG.warning("k3s_box model tunnel: cannot reach %s:%d: %s", *target, exc)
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
                        except OSError:  # this target connection dropped: end that stream only
                            streams.pop(sid, None)
                            writer.close()
                            await ws.send_bytes(_frame(CLOSE, sid))
                    elif kind == CLOSE and (writer := streams.pop(sid, None)):
                        writer.close()
            except Exception as relay_error:  # any other relay failure ends this WebSocket like a drop
                error = relay_error
            finally:
                lost = len(streams)
                for task in pumps:
                    task.cancel()
                for writer in streams.values():
                    writer.close()
                await asyncio.gather(
                    *pumps, return_exceptions=True
                )  # pumps use ws and streams: finish before rebinding
                await ws.close()
            closed_at = time.monotonic()
            LOG.warning(
                "k3s_box model tunnel dropped (code %s, %r), %d open calls lost, reopening: %s",
                ws.close_code,
                error or ws.exception(),
                lost,
                url,
            )
