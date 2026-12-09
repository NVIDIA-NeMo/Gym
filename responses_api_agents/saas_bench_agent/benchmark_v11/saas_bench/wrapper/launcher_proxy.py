# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/wrapper/launcher_proxy.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/wrapper/launcher_proxy.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Force the outer model's delegation choice; never proxy inner actor requests."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


TOOL = "saas_wrapper_run_browser_task"


def bind_delegation(body: dict) -> tuple[dict, str]:
    """Require the real tool call before its result; prohibit further calls after."""
    result = dict(body)
    completed = any(m.get("role") == "tool" for m in body.get("messages", []))
    if completed:
        result["tool_choice"] = "none"
        return result, "report_only"
    names = [t.get("function", {}).get("name") for t in body.get("tools", [])]
    if TOOL not in names:
        raise ValueError("Launcher request does not expose the bound delegation tool")
    result["tool_choice"] = {"type": "function", "function": {"name": TOOL}}
    # A model cannot request independent browser episodes in parallel.
    result["parallel_tool_calls"] = False
    return result, "required_delegation"


class LauncherProxy:
    """Loopback forwarding shim; forwards genuine model responses unchanged."""

    def __init__(
        self,
        endpoint: str,
        receipt: Path,
        *,
        request_headers: dict[str, str] | None = None,
        request_timeout_s: float = 600,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.receipt = receipt
        self.request_headers = dict(request_headers or {})
        self.request_timeout_s = request_timeout_s
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                import requests

                if self.path.rstrip("/") != "/v1/chat/completions":
                    self.send_error(404)
                    return
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                    rewritten, mode = bind_delegation(body)
                except (ValueError, TypeError) as exc:
                    self.send_error(400, str(exc))
                    return
                with owner._lock, owner.receipt.open("a") as stream:
                    stream.write(
                        json.dumps({"mode": mode, "tool_choice": rewritten["tool_choice"], "model": body.get("model")})
                        + "\n"
                    )
                headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in {"host", "connection", "content-length", "transfer-encoding"}
                }
                headers.update(owner.request_headers)
                response_started = False
                try:
                    with requests.post(
                        owner.endpoint + "/chat/completions",
                        json=rewritten,
                        headers=headers,
                        stream=True,
                        timeout=(10, owner.request_timeout_s),
                    ) as upstream:
                        self.send_response(upstream.status_code)
                        for key, value in upstream.headers.items():
                            if key.lower() not in {
                                "content-length",
                                "transfer-encoding",
                                "content-encoding",
                                "connection",
                                "server",
                                "date",
                            }:
                                self.send_header(key, value)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        response_started = True
                        self.close_connection = True
                        for chunk in upstream.iter_content(chunk_size=None):
                            if chunk:
                                self.wfile.write(chunk)
                                self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except requests.RequestException:
                    # Never log authorization headers or provider error payloads.
                    self.close_connection = True
                    if not response_started:
                        self.send_error(502, "Launcher upstream request failed")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.block_on_close = False
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
