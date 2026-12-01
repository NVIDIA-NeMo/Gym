# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Episode-local Docker CLI compatibility for unchanged task reader functions."""

import base64
import json
import os
import socket
import sys
from pathlib import Path


def main() -> int:
    stdin = sys.stdin.buffer.read(1024 * 1024 + 1) if "-i" in sys.argv or "--interactive" in sys.argv else b""
    if len(stdin) > 1024 * 1024:
        raise ValueError("Verifier stdin exceeds 1 MiB")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        stream.settimeout(150)
        stream.connect(os.environ["SAAS_SANDBOX_VERIFIER_SOCKET"])
        stream.sendall(
            (json.dumps({"argv": sys.argv[1:], "stdin_base64": base64.b64encode(stdin).decode()}) + "\n").encode()
        )
        with stream.makefile("rb") as reader:
            result = json.loads(reader.readline(64 * 1024 * 1024))
    if "file_base64" in result:
        target = Path(sys.argv[3])
        if target.is_dir():
            target = target / sys.argv[2].split(":", 1)[1].rsplit("/", 1)[-1]
        target.write_bytes(base64.b64decode(result["file_base64"], validate=True))
    sys.stdout.write(result["stdout"])
    sys.stderr.write(result["stderr"])
    return int(result["return_code"])


if __name__ == "__main__":
    raise SystemExit(main())
