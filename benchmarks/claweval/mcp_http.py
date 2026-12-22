# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-local Streamable HTTP transport for the ClawEval media tools.

No model endpoint is implemented here. Sandboxed harnesses receive an ordinary
required MCP HTTP grant; media decoding and budgets remain MediaServer's.
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


if __package__:
    from .mcp_server import MediaServer
else:
    from mcp_server import MediaServer

PROTOCOLS = {"2024-11-05", "2025-03-26", "2025-06-18"}
HOST = "127.0.0.1"
PORT = 17654
MAX_REQUEST_BYTES = 1024 * 1024


WEB_REAL_PATHS = {"web_search": "/web/search", "web_fetch": "/web/fetch"}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _web_real_call(base: str, name: str, arguments: dict) -> dict:
    if not isinstance(arguments, dict):
        raise ValueError("web_real arguments must be an object")
    target = base.rstrip("/") + WEB_REAL_PATHS[name]
    request = Request(target, data=json.dumps(arguments).encode(), headers={"Content-Type": "application/json"})
    try:
        with build_opener(_NoRedirect()).open(request, timeout=60) as reply:
            result = reply.read(MAX_REQUEST_BYTES + 1)
        if len(result) > MAX_REQUEST_BYTES:
            raise ValueError("web_real response exceeds the tool response limit")
        data = json.loads(result)
        is_error = isinstance(data, dict) and bool(data.get("error"))
    except HTTPError as error:
        data = {"error": f"web_real returned HTTP {error.code}"}
        is_error = True
    except (URLError, TimeoutError, ValueError):
        data = {"error": "web_real did not return a usable response"}
        is_error = True
    return {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}], "isError": is_error}


def dispatch(
    server: MediaServer, message: dict, *, web_real_base: str = "", web_real_tools: tuple[dict, ...] = ()
) -> dict | None:
    """Keep media results unchanged; negotiate the HTTP transport's MCP version."""
    if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        return {"jsonrpc": "2.0", "id": message.get("id"), "error": {"code": -32600, "message": "Invalid Request"}}
    method = message["method"]
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return {"jsonrpc": "2.0", "id": message.get("id"), "error": {"code": -32602, "message": "Invalid params"}}
    name = params.get("name")
    if method == "tools/call" and "id" in message and any(tool["name"] == name for tool in web_real_tools):
        result = _web_real_call(web_real_base, name, params.get("arguments", {}))
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}
    response = server.handle(message)
    if response is not None and method == "tools/list" and "result" in response:
        response["result"]["tools"].extend(web_real_tools)
    if response is not None and message["method"] == "initialize" and "result" in response:
        requested = (message.get("params") or {}).get("protocolVersion")
        response["result"]["protocolVersion"] = requested if requested in PROTOCOLS else "2025-06-18"
    return response


def make_handler(
    media: MediaServer, instance: str, *, web_real_base: str = "", web_real_tools: tuple[dict, ...] = ()
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, *args: object) -> None:
            # RPC arguments and returned media never enter task setup logs.
            pass

        def reply(self, status: int, body: dict | None = None) -> None:
            # Count and validate before headers without retaining two full media-response copies.
            encoder = json.JSONEncoder(allow_nan=False)
            size = sum(len(piece.encode()) for piece in encoder.iterencode(body)) if body is not None else 0
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(size))
            self.send_header("Connection", "close")
            self.end_headers()
            if body is not None:
                for piece in encoder.iterencode(body):
                    self.wfile.write(piece.encode())
            self.close_connection = True

        def do_GET(self) -> None:
            if self.path == "/health":
                self.reply(200, {"service": "claweval-media", "instance": instance})
            else:
                # Stateless JSON responses: an SSE listener is deliberately unsupported.
                self.reply(405)

        def do_DELETE(self) -> None:
            self.reply(204 if self.path == "/mcp" else 404)

        def do_POST(self) -> None:
            if self.path != "/mcp":
                self.reply(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_REQUEST_BYTES:
                    self.reply(413)
                    return
                message = json.loads(self.rfile.read(size))
                if not isinstance(message, dict):
                    self.reply(400)
                    return
            except (ValueError, TypeError, UnicodeError):
                self.reply(400)
                return
            try:
                result = dispatch(media, message, web_real_base=web_real_base, web_real_tools=web_real_tools)
                self.reply(202 if result is None else 200, result)
            except Exception as exc:
                if "id" in message:
                    self.reply(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": message.get("id"),
                            "error": {"code": -32603, "message": str(exc)[:500]},
                        },
                    )
                else:
                    self.reply(500)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    args = parser.parse_args()
    if not args.instance or len(args.instance) > 128:
        parser.error("A bounded instance identity is required")
    web_real_base = os.environ.get("CLAW_WEB_REAL_BASE_URL", "")
    web_real_tools = tuple(json.loads(os.environ.get("CLAW_WEB_REAL_TOOLS", "[]")))
    parsed = urlsplit(web_real_base)
    if web_real_tools and (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or any(tool["name"] not in WEB_REAL_PATHS for tool in web_real_tools)
    ):
        parser.error("Search tasks require an operator-configured ClawEval web_real endpoint")
    # Single-threaded dispatch preserves the stdio tool's serialized frame budget.
    with HTTPServer(
        (HOST, PORT),
        make_handler(MediaServer(), args.instance, web_real_base=web_real_base, web_real_tools=web_real_tools),
    ) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
