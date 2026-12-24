# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relay length-prefixed author frames through files in an offline sandbox."""

import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


def relay(worker: Path, author: Path, mailbox: Path) -> int:
    def send_inputs(process: subprocess.Popen) -> None:
        index = 0
        while process.poll() is None:
            path = mailbox / f"input-{index}"
            if not path.exists():
                time.sleep(0.025)
                continue
            payload = path.read_bytes()
            path.unlink()
            try:
                process.stdin.write(struct.pack("!I", len(payload)) + payload)
                process.stdin.flush()
            except BrokenPipeError:
                return
            index += 1

    with subprocess.Popen(
        [sys.executable, str(worker), str(author)],
        cwd=author,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        inputs = threading.Thread(target=send_inputs, args=(process,), daemon=True)
        inputs.start()
        try:
            index = 0
            while header := process.stdout.read(4):
                length = struct.unpack("!I", header)[0]
                if length > 64 * 1024 * 1024:
                    raise ValueError("Author frame exceeds the transport limit")
                payload = process.stdout.read(length)
                if len(payload) != length:
                    raise EOFError("Incomplete author frame")
                temporary = mailbox / "output-partial"
                temporary.write_bytes(payload)
                temporary.replace(mailbox / f"output-{index}")
                index += 1
            return process.wait()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            inputs.join()


if __name__ == "__main__":
    mailbox = Path(sys.argv[3])
    try:
        code = relay(Path(sys.argv[1]), Path(sys.argv[2]), mailbox)
    finally:
        (mailbox / "exited").touch()
    raise SystemExit(code)
