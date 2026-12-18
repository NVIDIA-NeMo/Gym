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
"""Serve the attempt's tool routes. Initialize tool data at startup and export state on graceful finish."""

import http.client
import importlib
import json
import os
import select
import signal
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any


READY_PATH = "/_tool_sidecar/ready"


def build_app(spec: dict[str, Any], directory: Path) -> Any:
    """Build the tool-only app for one attempt, with the host's session identity."""
    from fastapi import FastAPI
    from fastapi.routing import APIRoute
    from omegaconf import OmegaConf
    from pydantic import ValidationError

    from nemo_gym.client.server_client import ServerClient
    from nemo_gym.config.config_types import BaseServerConfig
    from nemo_gym.server_runtime.base_resources_server import ResourcesSeedRejectedError

    server_class: Any = importlib.import_module(spec["module"])
    for name in spec["class"].split("."):
        server_class = getattr(server_class, name)
    config = server_class.model_fields["config"].annotation.model_validate(spec["config"])
    client = ServerClient(
        head_server_config=BaseServerConfig(host="127.0.0.1", port=spec["port"]),
        global_config_dict=OmegaConf.create({}),
    )
    server = server_class(config=config, server_client=client)
    app: FastAPI = server.setup_webserver()
    server.setup_exception_middleware(app)

    session_id = spec["resources_session_id"]
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[Any]:
        async with original_lifespan(app) as context:
            if server._manages_session_state():
                try:
                    task = server.seed_request_model.model_validate(spec["task_data"])
                    async with server.session_lock(session_id):
                        await server._initialize_session(session_id, task)
                except (ValidationError, ResourcesSeedRejectedError) as error:
                    (directory / "rejected").write_text(str(error))
                    raise
            try:
                yield context
                if (directory / "finish").exists():
                    # Uvicorn has drained all tool calls. Publish only a complete snapshot for this attempt.
                    async with server.session_lock(session_id):
                        state = server.export_tool_state(session_id)
                        partial = directory / "state.partial"
                        partial.write_text(json.dumps({"resources_session_id": session_id, "state": state}))
                        partial.replace(directory / "state.json")
            finally:
                async with server.session_lock(session_id):
                    await server.release_session_state(session_id)

    app.router.lifespan_context = lifespan
    tools = [route for route in app.router.routes if isinstance(route, APIRoute) and "sidecar-tool" in route.tags]

    app.router.routes.clear()

    @app.get(READY_PATH)
    async def ready_response() -> dict[str, bool]:
        return {"ready": True}

    app.router.routes.extend(tools)
    return app


def serve(spec_path: str) -> int:
    import uvicorn

    spec = json.loads(Path(spec_path).read_text())
    directory = Path(spec_path).parent
    (directory / "tool.pid").write_text(str(os.getpid()))
    uvicorn.run(
        build_app(spec, directory),
        host="0.0.0.0",
        port=spec["port"],
        log_level="warning",
        access_log=False,
        proxy_headers=False,
    )
    return 0


def ready(port: int, spec_path: str, session_id: str) -> int:
    """Check a trusted prepare retry against the staged session before accepting an HTTP readiness reply."""
    spec = Path(spec_path)
    if not spec.exists():
        return 1
    if json.loads(spec.read_text())["resources_session_id"] != session_id:
        print("The tool host belongs to a different resources session", file=sys.stderr)
        return 65
    rejected = spec.parent / "rejected"
    if rejected.exists():
        print(f"The tool host rejected its initial task data: {rejected.read_text()}", file=sys.stderr)
        return 65
    if (spec.parent / "finish").exists():
        print("Tool state collection has already started for this attempt", file=sys.stderr)
        return 65
    try:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", READY_PATH)
        return 0 if connection.getresponse().status == 200 else 1
    except OSError:
        return 1


def finish(spec_path: str, session_id: str) -> int:
    """Drain the tool host and wait for its final snapshot. A retried collection reuses the same file."""
    spec = Path(spec_path)
    if json.loads(spec.read_text())["resources_session_id"] != session_id:
        raise ValueError("The tool host belongs to a different resources session")
    directory = spec.parent
    snapshot = directory / "state.json"
    if snapshot.exists():
        return 0
    pid = int((directory / "tool.pid").read_text())
    # A pidfd pins the specific Linux process across retries and PID reuse.
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        if snapshot.exists():
            return 0
        raise
    try:
        if os.fsencode(spec_path) not in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0"):
            if snapshot.exists():
                return 0
            raise RuntimeError("The tool host process is no longer running")
        (directory / "finish").touch()
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        if not poller.poll(270_000):
            raise TimeoutError("Timed out waiting for the tool host to finish")
    except ProcessLookupError:
        if not snapshot.exists():
            raise
    finally:
        os.close(fd)
    if not snapshot.exists():
        raise RuntimeError("The tool host exited without publishing its final state")
    return 0


def main(argv: list[str]) -> int:
    if argv[1:2] == ["--ready"]:
        return ready(int(argv[2]), argv[3], argv[4])
    if argv[1:2] == ["--finish"]:
        return finish(argv[2], argv[3])
    return serve(argv[1])


if __name__ == "__main__":
    # Run as a script in the sidecar: the sources sit two directories above this file, outside any task directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main(sys.argv))
