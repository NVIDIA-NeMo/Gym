# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expose an app on its episode-local origin without exposing provider credentials."""

import asyncio
from urllib.parse import unquote, urlsplit

from aiohttp import ClientError, ClientTimeout, WSMsgType, web

from nemo_gym.client import get_global_aiohttp_client, request
from nemo_gym.sandbox import SandboxEndpoint


_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "content-encoding",
}


class AppProxy:
    """Keep HTTP status, cookies, request bodies and WebSocket frames intact.

    Only this process sees provider routing/authentication headers. App requests
    are never automatically replayed after a transport failure.
    """

    def __init__(
        self, endpoint: SandboxEndpoint, *, port: int, host: str = "127.0.0.1", tls_verify: bool = True
    ) -> None:
        parsed = urlsplit(endpoint.endpoint)
        if parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError("App service endpoint must use routing headers rather than URL credentials")
        self.endpoint, self.port, self.host = endpoint, port, host
        self._runner: web.AppRunner | None = None
        self.failures: list[str] = []
        self._tls_verify = tls_verify

    async def start(self) -> None:
        app = web.Application(client_max_size=128 * 1024 * 1024)
        app.router.add_route("*", "/{path:.*}", self._forward)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        await web.TCPSite(self._runner, self.host, self.port).start()

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _forward(self, incoming: web.Request) -> web.StreamResponse:
        path = incoming.raw_path.split("?", 1)[0]
        for _ in range(5):
            decoded = unquote(path)
            if "\\" in decoded or any(part in {".", ".."} for part in decoded.split("/")):
                raise web.HTTPBadRequest(text="Ambiguous app path")
            if decoded == path:
                break
            path = decoded
        else:
            raise web.HTTPBadRequest(text="Excessive app path encoding")
        try:
            return await self._request(incoming)
        except (ClientError, OSError, TimeoutError) as error:
            self.failures.append(type(error).__name__)
            raise web.HTTPBadGateway(text="App sandbox transport failed") from None

    async def _request(self, incoming: web.Request) -> web.StreamResponse:
        url = self.endpoint.endpoint.rstrip("/") + incoming.raw_path
        headers = {key: value for key, value in incoming.headers.items() if key.lower() not in _HOP_HEADERS}
        headers.update(self.endpoint.headers)
        if incoming.headers.get("Upgrade", "").lower() == "websocket":
            return await self._websocket(incoming, url, headers)
        response = await request(
            incoming.method,
            url,
            headers=headers,
            data=await incoming.read(),
            allow_redirects=False,
            timeout=ClientTimeout(total=300),
            ssl=self._tls_verify,
            _max_num_tries=1,
            _max_connection_retries=0,
            _resend_after_disconnect=False,
        )
        try:
            outgoing = web.StreamResponse(status=response.status, reason=response.reason)
            for key, value in response.headers.items():
                if key.lower() not in _HOP_HEADERS and key.lower() not in {k.lower() for k in self.endpoint.headers}:
                    outgoing.headers.add(key, value)
            await outgoing.prepare(incoming)
            async for block in response.content.iter_chunked(64 * 1024):
                await outgoing.write(block)
            await outgoing.write_eof()
            return outgoing
        finally:
            response.release()

    async def _websocket(self, incoming: web.Request, url: str, headers: dict[str, str]) -> web.WebSocketResponse:
        protocols = tuple(
            p.strip() for p in incoming.headers.get("Sec-WebSocket-Protocol", "").split(",") if p.strip()
        )
        for key in list(headers):
            if key.lower().startswith("sec-websocket-"):
                del headers[key]
        async with get_global_aiohttp_client().ws_connect(
            url, headers=headers, protocols=protocols, ssl=self._tls_verify
        ) as upstream:
            downstream = web.WebSocketResponse(protocols=(upstream.protocol,) if upstream.protocol else ())
            await downstream.prepare(incoming)

            async def relay(source, target):
                async for message in source:
                    if message.type == WSMsgType.TEXT:
                        await target.send_str(message.data)
                    elif message.type == WSMsgType.BINARY:
                        await target.send_bytes(message.data)
                    elif message.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR}:
                        break

            tasks = [
                asyncio.create_task(relay(downstream, upstream)),
                asyncio.create_task(relay(upstream, downstream)),
            ]
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await downstream.close()
            return downstream
