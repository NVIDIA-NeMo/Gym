# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real SDK before it can decompress or coalesce an untrusted file response."""

import gzip
from types import SimpleNamespace

import httpx
import pytest

from nemo_gym.sandbox.providers.base import SandboxDownloadLimitError, SandboxHandle
from nemo_gym.sandbox.providers.opensandbox._http_transport import OpenSandboxHttpTransport
from nemo_gym.sandbox.providers.opensandbox.provider import OpenSandboxProvider


pytestmark = pytest.mark.sandbox


@pytest.mark.parametrize("encoding", ["gzip", "br", "gzip, identity", "identity", None])
async def test_sdk_download_rejects_encoded_or_oversized_wire_data_before_decoding(tmp_path, encoding):
    from opensandbox.adapters.filesystem_adapter import FilesystemAdapter
    from opensandbox.config import ConnectionConfig
    from opensandbox.models.sandboxes import SandboxEndpoint

    reads = []
    closed = []
    # Tiny decoded data plus large wire padding also must not bypass the byte limit.
    payload = gzip.compress(b"x" * (16 * 1024 * 1024)) + b"\x00" * (1024 * 1024)

    class WireStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            reads.append(True)
            yield payload
            raise AssertionError("The limit must close the response after its first wire chunk")

        async def aclose(self):
            closed.append(True)

    class Network(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            assert request.headers["Accept-Encoding"] == "identity"
            headers = {} if encoding is None else {"Content-Encoding": encoding}
            return httpx.Response(200, headers=headers, stream=WireStream(), request=request)

    transport = OpenSandboxHttpTransport(Network())
    files = FilesystemAdapter(ConnectionConfig(transport=transport), SandboxEndpoint(endpoint="sandbox.example"))
    provider = OpenSandboxProvider(connection={"transport_backend": "httpx", "disable_connection_pooling": True})
    handle = SandboxHandle("bounded", "opensandbox", SimpleNamespace(files=files))
    target = tmp_path / "result"
    target.write_bytes(b"keep")
    try:
        with pytest.raises(SandboxDownloadLimitError):
            await provider.download_file_bounded(handle, "/archive", target, max_bytes=1)
        assert target.read_bytes() == b"keep"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["result"]
        assert len(reads) == (1 if encoding in (None, "identity") else 0)
        assert closed
    finally:
        await files._httpx_client.aclose()
