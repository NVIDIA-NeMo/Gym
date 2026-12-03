# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run app providers in Gym's interpreter, independently of the browser SDK."""

import argparse
import json
import logging
import os
import signal
import socketserver
from pathlib import Path

from responses_api_agents.saas_bench_agent.sandbox_slot import OpenSandboxSlot


def serve(specification: dict) -> None:
    """Serve only one episode's start/stop commands over its private Unix socket."""
    slot = OpenSandboxSlot(
        specification["apps"],
        specification["slot_id"],
        settings=specification["settings"],
        prefix=specification["prefix"],
    )
    done = False

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            nonlocal done
            try:
                value = json.loads(self.rfile.readline(1024 * 1024))
                if value["operation"] == "start":
                    slot.start_apps(value["apps"], hostname=value["hostname"])
                    response = {"ok": True, "verifier_socket": os.environ["SAAS_SANDBOX_VERIFIER_SOCKET"]}
                elif value["operation"] == "stop":
                    done = True
                    slot.stop_apps(value["apps"])
                    response = {"ok": True}
                else:
                    raise ValueError("Unknown sandbox controller operation")
            except Exception as error:
                logging.getLogger(__name__).exception("OpenSandbox app lifecycle failed")
                response = {"ok": False, "error_type": type(error).__name__}
            self.wfile.write((json.dumps(response) + "\n").encode())

    path = Path(specification["socket"])
    try:
        with socketserver.UnixStreamServer(str(path), Handler) as server:
            os.chmod(path, 0o600)
            while not done:
                server.handle_request()
    finally:
        try:
            slot.stop_apps(list(specification["apps"]))
        finally:
            path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specification", type=Path)

    def terminate(signum, frame):
        raise SystemExit("Sandbox controller cancelled")

    signal.signal(signal.SIGTERM, terminate)
    serve(json.loads(parser.parse_args().specification.read_text()))


if __name__ == "__main__":
    main()
