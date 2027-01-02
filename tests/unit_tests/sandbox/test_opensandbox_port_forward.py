# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the standalone relay with real IPv4 listeners, including on IPv4-only hosts."""

import asyncio
import errno
import socket
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from nemo_gym.sandbox.providers.opensandbox import _port_forward


pytestmark = pytest.mark.sandbox


@pytest.mark.parametrize(
    ("operation", "failure", "can_start"),
    [
        ("bind", errno.EADDRNOTAVAIL, True),
        ("bind", errno.EAFNOSUPPORT, True),
        ("bind", errno.EADDRINUSE, False),
        ("bind", errno.EACCES, False),
        ("socket", errno.EAFNOSUPPORT, True),
        ("socket", errno.EMFILE, False),
    ],
)
async def test_ipv6_failure_after_ipv4_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, failure: int, can_start: bool
) -> None:
    ready = tmp_path / "ready"
    monkeypatch.setattr(sys, "argv", ["relay", "192.0.2.1", str(ready), "0"])
    ipv4 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ipv6 = Mock(spec=socket.socket)
    ipv6.bind.side_effect = OSError(failure, "IPv6 bind failed")

    def listener(family: int, kind: int, proto: int = 0) -> socket.socket:
        if family == socket.AF_INET:
            return ipv4
        assert family == socket.AF_INET6 and kind == socket.SOCK_STREAM
        assert ipv4.getsockname()[0] == "127.0.0.1"
        if operation == "socket":
            raise OSError(failure, "IPv6 socket creation failed")
        return ipv6

    monkeypatch.setattr(socket, "socket", listener)
    task = asyncio.create_task(_port_forward.main())
    try:
        async with asyncio.timeout(5):
            while not task.done() and not ready.exists():
                await asyncio.sleep(0.01)
        if can_start:
            assert not task.done() and ready.read_text() == "ready\n"
            assert ipv4.getsockname()[0] == "127.0.0.1"
        else:
            assert task.done() and not ready.exists()
            with pytest.raises(OSError) as exc:
                await task
            assert exc.value.errno == failure
        if operation == "bind":
            assert ipv6.bind.call_args.args[0][:2] == ("::1", 0)
            ipv6.close.assert_called_once()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert ipv4.fileno() == -1
