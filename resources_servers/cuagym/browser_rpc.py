# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sandbox-local RPC client, invoked only through the provider exec API."""

import json
import socket
import time
from pathlib import Path

from resources_servers.cuagym.browser_sandbox import REQUEST_PATH, RESPONSE_PATH


SOCKET_PATH = "/tmp/cuagym-browser.sock"


def main() -> None:
    deadline = time.monotonic() + 120
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(180)
        while True:
            try:
                client.connect(SOCKET_PATH)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Isolated browser startup timed out") from None
                time.sleep(0.1)
        client.sendall(Path(REQUEST_PATH).read_bytes())
        client.shutdown(socket.SHUT_WR)
        chunks = []
        while chunk := client.recv(65536):
            chunks.append(chunk)
        response = b"".join(chunks)
        json.loads(response)  # Reject partial transport output before replacing the response file.
        Path(RESPONSE_PATH).write_bytes(response)


if __name__ == "__main__":
    main()
