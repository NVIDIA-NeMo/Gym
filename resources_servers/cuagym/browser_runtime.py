# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Browser-only sandbox entrypoint. No dataset programs or provider credentials enter this process."""

import base64
import json
import os
import socket
import time
from pathlib import Path
from typing import Any

from resources_servers.cuagym.browser_rpc import SOCKET_PATH
from resources_servers.cuagym.browser_sandbox import CONFIG_PATH
from resources_servers.cuagym.browser_worker import CuaGymBrowserSession, _open_episode, snapshot_urls, tab_context
from resources_servers.cuagym.session_sid import HubScope


def dispatch(worker: Any, request: dict[str, Any]) -> dict[str, Any]:
    operation = request["operation"]
    if operation == "health":
        return worker.health()
    if operation == "open":
        # The trusted controller owns task programs and hub reset, not the browser.
        worker.task = None
        worker.close_episode()
        worker.sid = request["sid"]
        worker._internals_scope = HubScope(**request["scope"]) if request["scope"] is not None else None
        worker._blocked_in_history = False
        worker.context, worker.page = worker.loop.run_until_complete(
            _open_episode(
                worker.browser,
                request["start_url"],
                viewport_width=worker.config.viewport_width,
                viewport_height=worker.config.viewport_height,
                init_script=request["init_script"],
                bring_to_front=worker.config.bring_to_front == "page_change",
            )
        )
        worker.task = True  # Only the existing step active-episode guard uses this sentinel.
        time.sleep(worker.config.post_action_screenshot_delay_seconds)
        return {
            "screenshot": worker._screenshot(),
            "tab_context": worker.loop.run_until_complete(tab_context(worker.page)),
        }
    if operation == "step":
        result = worker.step(request["tool_call"])
        if result["done"]:
            result["final_urls"] = worker._final_urls
        return result
    if operation == "urls":
        return {"final_urls": snapshot_urls(worker.context)}
    if operation == "close":
        worker.task = None
        return {"success": worker.close_episode()}
    raise ValueError("Unsupported browser operation")


def main() -> None:
    os.makedirs(os.environ["HOME"], exist_ok=True)
    # Provider creation starts the entrypoint before Sandbox.start uploads its files.
    deadline = time.monotonic() + 120
    while True:
        try:
            config = json.loads(Path(CONFIG_PATH).read_text())
            json.loads(Path(os.environ["CUA_GYM_ENDPOINTS_YAML"]).read_text())
            break
        except (FileNotFoundError, json.JSONDecodeError):
            if time.monotonic() >= deadline:
                raise TimeoutError("Isolated browser configuration upload timed out") from None
            time.sleep(0.1)
    config.update(name="isolated-browser", host="127.0.0.1", port=8080, entrypoint="app.py")
    worker = object.__new__(CuaGymBrowserSession)
    worker._initialize(config)
    try:
        worker._startup()
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(SOCKET_PATH)
            os.chmod(SOCKET_PATH, 0o600)
            server.listen(1)
            while True:
                connection, _ = server.accept()
                with connection:
                    connection.settimeout(180)
                    chunks = []
                    while chunk := connection.recv(65536):
                        chunks.append(chunk)
                    try:
                        result = dispatch(worker, json.loads(b"".join(chunks)))
                        if "screenshot" in result:
                            result["screenshot_b64"] = base64.b64encode(result.pop("screenshot")).decode("ascii")
                        response = {"result": result}
                    except Exception as error:
                        response = {"error": f"{type(error).__name__}: {error}"}
                    connection.sendall(json.dumps(response).encode())
    finally:
        worker.task = None
        worker.shutdown()


if __name__ == "__main__":
    main()
