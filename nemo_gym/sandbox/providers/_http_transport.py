# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Adapt sandbox SDK HTTPX requests to Gym's shared aiohttp client."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from datetime import timezone
from email.utils import parsedate_to_datetime

import aiohttp
import httpx

from nemo_gym.client import http_client


logger = logging.getLogger(__name__)
_MAX_RATE_LIMIT_RETRIES = 3


def _retry_after_seconds(value: str | None, *, fallback: float) -> float:
    if value is not None:
        value = value.strip()
        try:
            if value.isascii() and value.isdigit():
                return float(int(value))
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, retry_at.timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            pass
    return fallback


@contextmanager
def _map_aiohttp_exceptions() -> Iterator[None]:
    # SDK retry policies expect HTTPX errors, including while consuming streams.
    # More specific subclasses must precede their base classes.
    try:
        yield
    except aiohttp.SocketTimeoutError as exc:
        raise httpx.ReadTimeout(str(exc)) from exc
    except aiohttp.ConnectionTimeoutError as exc:
        raise httpx.ConnectTimeout(str(exc)) from exc
    except TimeoutError as exc:
        raise httpx.TimeoutException(str(exc)) from exc
    except (aiohttp.ClientProxyConnectionError, aiohttp.ClientHttpProxyError) as exc:
        raise httpx.ProxyError(str(exc)) from exc
    except (aiohttp.ClientPayloadError, aiohttp.ServerDisconnectedError) as exc:
        raise httpx.ReadError(str(exc)) from exc
    except aiohttp.ClientConnectionError as exc:
        raise httpx.ConnectError(str(exc)) from exc
    except (aiohttp.InvalidURL, aiohttp.NonHttpUrlClientError) as exc:
        raise httpx.UnsupportedProtocol(str(exc)) from exc


class _AiohttpResponseStream(httpx.AsyncByteStream):
    def __init__(self, response: aiohttp.ClientResponse) -> None:
        self._response = response

    async def __aiter__(self) -> AsyncIterator[bytes]:
        with _map_aiohttp_exceptions():
            async for chunk in self._response.content.iter_chunked(16 * 1024):
                yield chunk

    async def aclose(self) -> None:
        with _map_aiohttp_exceptions():
            self._response.release()
            await self._response.wait_for_close()


class GymAiohttpTransport(httpx.AsyncBaseTransport):
    """Use Gym's connection pool without transferring session ownership to an SDK."""

    def __init__(
        self,
        *,
        verify: bool = True,
        proxy: httpx.Proxy | None = None,
        raise_on_rate_limit: bool = False,
    ) -> None:
        # SDKs can discard response headers when translating a returned 429.
        # Raising HTTPStatusError retains the response for the provider's retry policy.
        self.raise_on_rate_limit = raise_on_rate_limit
        self.verify = verify
        self.proxy = proxy

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Retry buffered 429s, or raise with their response when the provider owns retries."""
        rate_limit_retries = 0 if self.raise_on_rate_limit else _MAX_RATE_LIMIT_RETRIES
        replayable = True
        try:
            data = request.content or None
        except httpx.RequestNotRead:
            # A consumed upload stream cannot safely be sent again.
            replayable = False
            data = request.stream
            # aiohttp frames streamed bodies itself.
            request.headers.pop("transfer-encoding", None)

        timeout = request.extensions.get("timeout", {})
        for attempt in range(rate_limit_retries + 1):
            with _map_aiohttp_exceptions():
                response = await http_client.request(
                    method=request.method,
                    url=str(request.url),
                    # Only explicit rate-limit rejections are retried here. Connection
                    # failures could follow a successful command submission.
                    _max_connection_retries=1,
                    headers=request.headers.multi_items(),
                    data=data,
                    allow_redirects=False,
                    auto_decompress=False,
                    compress=False,
                    # aiohttp includes ssl in its pool key. A fresh SSLContext per
                    # adapter would prevent connection reuse between providers.
                    ssl=self.verify,
                    server_hostname=request.extensions.get("sni_hostname"),
                    proxy=str(self.proxy.url) if self.proxy else None,
                    proxy_auth=aiohttp.BasicAuth(*self.proxy.auth) if self.proxy and self.proxy.auth else None,
                    proxy_headers=self.proxy.headers if self.proxy else None,
                    timeout=aiohttp.ClientTimeout(
                        total=None,
                        connect=timeout.get("pool"),
                        sock_connect=timeout.get("connect"),
                        sock_read=timeout.get("read"),
                    ),
                )
            if response.status != 429 or not replayable or attempt == rate_limit_retries:
                break

            try:
                delay = _retry_after_seconds(response.headers.get("Retry-After"), fallback=2.0**attempt)
            finally:
                # Free the shared pool slot before sleeping, including on cancellation.
                response.close()
            logger.warning(
                "Sandbox HTTP request rate limited; method=%s host=%s retry=%s/%s sleep_s=%s",
                request.method,
                request.url.host,
                attempt + 1,
                rate_limit_retries,
                delay,
            )
            await asyncio.sleep(delay)

        try:
            extensions = {"http_version": f"HTTP/{response.version.major}.{response.version.minor}".encode()}
            if response.reason:
                extensions["reason_phrase"] = response.reason.encode()
            result = httpx.Response(
                status_code=response.status,
                headers=response.raw_headers,
                stream=_AiohttpResponseStream(response),
                request=request,
                extensions=extensions,
            )
            if self.raise_on_rate_limit and result.status_code == 429:
                try:
                    await result.aread()
                finally:
                    await result.aclose()
                result.raise_for_status()
            return result
        except BaseException:
            response.close()
            raise

    async def aclose(self) -> None:
        # Gym owns the session. Closing one sandbox must not close other sandboxes'
        # connections or the HTTP clients used by model/resources servers.
        pass
