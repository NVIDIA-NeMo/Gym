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
"""A stand-in for `otelcol-contrib` in tests of job.sh's collector start.

Like the collector, it binds the listeners its `--config` names, the health check first, exits when one of them is
taken, and answers the health check with the config's healthy body once all are up. With `FAKE_OTELCOL_BARRIER`
set, it waits for that file before binding and first creates `<barrier>.<SLURM_JOB_ID>` to say it is waiting.
`FAKE_OTELCOL_BODY` replaces the healthy body.
"""

import os
import re
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import yaml


def _expand(value: str) -> str:
    return re.sub(r"\$\{env:(\w+)\}", lambda match: os.environ[match.group(1)], value)


def main() -> None:
    with open(sys.argv[sys.argv.index("--config") + 1]) as file:
        config = yaml.safe_load(file)
    health = config["extensions"]["health_check"]
    body = os.environ.get("FAKE_OTELCOL_BODY") or _expand(health.get("response_body", {}).get("healthy", "{}"))
    protocols = config["receivers"]["otlp"]["protocols"].values()
    endpoints = [_expand(health["endpoint"]), *(_expand(protocol["endpoint"]) for protocol in protocols)]

    barrier = os.environ.get("FAKE_OTELCOL_BARRIER")
    if barrier:
        open(f"{barrier}.{os.environ['SLURM_JOB_ID']}", "w").close()
        while not os.path.exists(barrier):
            time.sleep(0.01)

    listeners = []
    for endpoint in endpoints:
        host, port = endpoint.rsplit(":", 1)
        listener = socket.socket()
        # As Go's listeners do.
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((host, int(port)))
            listener.listen()
        except OSError as error:
            print(f"cannot start pipelines: listen tcp {endpoint}: bind: {error.strerror}", flush=True)
            sys.exit(1)
        listeners.append(listener)

    class Health(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(listeners[0].getsockname(), Health, bind_and_activate=False)
    server.socket.close()
    server.socket = listeners[0]
    print("Everything is ready. Begin running and processing data.", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
