# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve ended-sandbox responses that SDK 0.1.15 otherwise discards."""

from contextlib import contextmanager
from contextvars import ContextVar

import httpx

from nemo_gym.sandbox.providers.base import SandboxDownloadLimitError


_FILE_DOWNLOAD_LIMIT: ContextVar[tuple[str, int] | None] = ContextVar("file_download_limit", default=None)


@contextmanager
def bounded_file_download(source_path: str, max_bytes: int):
    """Keep each download's wire limit local to its task, including SDK-created child tasks."""
    token = _FILE_DOWNLOAD_LIMIT.set((source_path, max_bytes))
    try:
        yield
    finally:
        _FILE_DOWNLOAD_LIMIT.reset(token)


class _BoundedFileStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, source_path: str, max_bytes: int) -> None:
        self._stream, self._source_path, self._max_bytes = stream, source_path, max_bytes

    async def __aiter__(self):
        received = 0
        async for chunk in self._stream:
            if len(chunk) > self._max_bytes - received:
                raise SandboxDownloadLimitError(self._source_path, self._max_bytes)
            received += len(chunk)
            yield chunk

    async def aclose(self) -> None:
        await self._stream.aclose()


class OpenSandboxHttpTransport(httpx.AsyncBaseTransport):
    """Retain bounded command-status HTTP 410 bodies for the SDK error converter."""

    def __init__(self, transport: httpx.AsyncBaseTransport) -> None:
        self._transport = transport

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        # The SDK buffers unsuccessful filesystem responses. Close them without consuming an untrusted body.
        download = request.method == "GET" and request.url.path.endswith("/files/download")
        marker = "nemo_gym_discard_file_error"
        missing = object()
        previous = request.extensions.get(marker, missing)
        if download:
            request.extensions[marker] = True
        if download and _FILE_DOWNLOAD_LIMIT.get() is not None:
            # Bounded transfers require an identity body; do not invite server compression.
            request.headers["Accept-Encoding"] = "identity"
        try:
            response = await self._transport.handle_async_request(request)
        finally:
            if download:
                if previous is missing:
                    request.extensions.pop(marker, None)
                else:
                    request.extensions[marker] = previous
        if download and not response.is_success:
            await response.aclose()
            headers = {k: v for k, v in response.headers.items() if k not in {"content-length", "content-encoding"}}
            observed = httpx.Response(response.status_code, headers=headers, content=b"", request=request)
            if response.status_code == 429:
                observed.raise_for_status()
            return observed
        limit = _FILE_DOWNLOAD_LIMIT.get() if download else None
        if limit is not None:
            source_path, max_bytes = limit
            encoding = response.headers.get("content-encoding", "identity").strip().lower()
            length = response.headers.get("content-length")
            if encoding not in {"", "identity"} or (
                length is not None and length.isdecimal() and int(length) > max_bytes
            ):
                await response.aclose()
                raise SandboxDownloadLimitError(source_path, max_bytes)
            response.stream = _BoundedFileStream(response.stream, source_path, max_bytes)
        # SDK 0.1.15's generated status endpoint has no 410 schema and discards
        # its body. Its HTTPStatusError converter does retain that same JSON.
        # Scope this bridge to status reads; no command is submitted or replayed.
        _, separator, execution_id = request.url.path.rpartition("/command/status/")
        if (
            response.status_code != 410
            or request.method != "GET"
            or not separator
            or not execution_id
            or "/" in execution_id
        ):
            return response
        body = bytearray()
        try:
            async for chunk in response.aiter_bytes():
                body.extend(chunk[: 65537 - len(body)])
                if len(body) > 65536:
                    break
        finally:
            await response.aclose()
        # Oversized bodies supply no termination evidence. The observed HTTP
        # status survives, but a truncated JSON document is never interpreted.
        content = bytes(body) if len(body) <= 65536 else b""
        headers = dict(response.headers)
        headers.pop("content-encoding", None)
        headers.pop("content-length", None)
        observed = httpx.Response(410, headers=headers, content=content, request=request)
        raise httpx.HTTPStatusError("OpenSandbox command status returned HTTP 410", request=request, response=observed)

    async def aclose(self) -> None:
        await self._transport.aclose()
