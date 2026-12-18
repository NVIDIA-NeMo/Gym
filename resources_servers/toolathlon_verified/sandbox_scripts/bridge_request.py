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
"""Send one request to the tool bridge's Unix socket and print the reply.

Standard library only, so any Python 3 in the task container runs it. The request is a JSON file
``{"method", "path", "body", "timeout_s"}``, which is deleted once read; the reply is one JSON line
``{"status", "body"}``. A bridge that does not answer is reported as status 0 with the error's name, so the
caller can tell a tool's own error from a bridge that is down.
"""

import http.client
import json
import os
import socket
import sys


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def main() -> int:
    socket_path, request_path = sys.argv[1:3]
    with open(request_path, encoding="utf-8") as request_file:
        request = json.load(request_file)
    os.unlink(request_path)
    payload = None if request.get("body") is None else json.dumps(request["body"]).encode()
    try:
        connection = UnixConnection(socket_path, float(request.get("timeout_s", 60)))
        connection.request(
            request["method"], request["path"], body=payload, headers={"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        text = response.read().decode(errors="replace")
        try:
            body = json.loads(text)
        except ValueError:
            body = text
        reply = {"status": response.status, "body": body}
    except OSError as error:
        reply = {"status": 0, "body": {"error": type(error).__name__, "detail": str(error)}}
    sys.stdout.write(json.dumps(reply))
    return 0


if __name__ == "__main__":
    sys.exit(main())
