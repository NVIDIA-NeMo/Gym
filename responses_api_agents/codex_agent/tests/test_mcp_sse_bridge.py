# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the SSE bridge under Node against a real HTTP server that speaks the MCP SSE transport."""

import json
import shutil
import subprocess
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from threading import Thread

import pytest

from responses_api_agents.codex_agent.app import SSE_BRIDGE_FILE, SSE_BRIDGE_HEADERS_ENV


BRIDGE = Path(__file__).parents[1] / SSE_BRIDGE_FILE
BIG = 12345678901234567890
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the SSE bridge")


@contextmanager
def sse_server(*, post_status=202, endpoint="/messages?session=1", redirect_to=None):
    """An MCP server over SSE that answers each posted request with its id, and records what it received."""
    received = {"posted": [], "headers": []}
    events = Queue()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            received["headers"].append(self.headers.get("x-token"))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            # A comment line and CRLF line ends, as servers send them. The first chunk ends between a "\r" and its
            # "\n", inside the endpoint event.
            self.wfile.write(b": ping\r\n\r\nevent: endpoint\r")
            self.wfile.flush()
            time.sleep(0.2)
            self.wfile.write(f"\ndata: {endpoint}\r\n\r\n".encode())
            self.wfile.flush()
            while (event := events.get()) is not None:
                self.wfile.write(event)
                self.wfile.flush()
            self.close_connection = True

        def do_POST(self):
            message = json.loads(self.rfile.read(int(self.headers["content-length"])))
            received["posted"].append((self.path, self.headers.get("x-token"), message))
            self.send_response(post_status)
            if redirect_to:
                self.send_header("location", redirect_to)
            self.send_header("content-length", "0")
            self.end_headers()
            if "id" in message:
                # The reply's JSON is spread over several data lines, which the bridge must write as one line, and
                # holds a number too large for a float. Its lines end with a lone "\r", the last one closing a chunk.
                reply = {"jsonrpc": "2.0", "id": message["id"], "result": {"echo": message["method"], "big": BIG}}
                data = "".join(f"data: {line}\r" for line in json.dumps(reply, indent=1).split("\n"))
                events.put(f"event: message\r{data}\r".encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/sse", received
    finally:
        events.put(None)
        server.shutdown()
        server.server_close()


def run_bridge(url, stdin, *, headers=None):
    env = {SSE_BRIDGE_HEADERS_ENV: json.dumps(headers)} if headers else {}
    return subprocess.run(
        [shutil.which("node"), str(BRIDGE), url], input=stdin, env=env, capture_output=True, text=True, timeout=30
    )


def test_messages_are_relayed_in_both_directions_with_the_grants_headers():
    requests = [{"jsonrpc": "2.0", "id": number, "method": f"call-{number}"} for number in (1, 2, 3)]
    notification = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    stdin = "".join(json.dumps(message) + "\n" for message in [*requests, notification])
    with sse_server() as (url, received):
        # Stdin stays open until the replies are read: the bridge exits once its stdin ends.
        process = subprocess.Popen(
            [shutil.which("node"), str(BRIDGE), url],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={SSE_BRIDGE_HEADERS_ENV: json.dumps({"X-Token": "token-1"})},
            text=True,
        )
        process.stdin.write(stdin)
        process.stdin.flush()
        replies = [json.loads(process.stdout.readline()) for _ in requests]
        process.stdin.close()
        assert process.wait(timeout=30) == 0, process.stderr.read()
    assert replies == [
        {"jsonrpc": "2.0", "id": number, "result": {"echo": f"call-{number}", "big": BIG}} for number in (1, 2, 3)
    ]
    # Posted to the endpoint the server named, in the order written, each with the grant's header.
    assert received["posted"] == [("/messages?session=1", "token-1", message) for message in [*requests, notification]]
    assert received["headers"] == ["token-1"]


INITIALIZE = '{"jsonrpc": "2.0", "id": 1, "method": "initialize"}\n'


def test_an_endpoint_on_another_origin_is_refused_and_gets_no_message():
    with sse_server() as (other_url, other), sse_server(endpoint=other_url) as (url, _):
        result = run_bridge(url, INITIALIZE, headers={"X-Token": "t"})
    assert result.returncode == 1
    assert "the server named an endpoint on another origin" in result.stderr
    assert other == {"posted": [], "headers": []}


def test_a_redirected_post_is_not_followed_to_another_server():
    with sse_server() as (other_url, other), sse_server(post_status=307, redirect_to=other_url) as (url, _):
        result = run_bridge(url, INITIALIZE, headers={"X-Token": "t"})
    assert result.returncode == 1
    assert "could not post a message" in result.stderr
    assert other == {"posted": [], "headers": []}


def test_a_refused_post_ends_the_bridge_with_the_status():
    with sse_server(post_status=500) as (url, _):
        result = run_bridge(url, INITIALIZE)
    assert result.returncode == 1
    assert "the server answered 500 to a posted message" in result.stderr


def test_a_server_that_cannot_be_reached_ends_the_bridge_with_the_reason():
    with sse_server() as (url, _):
        pass
    result = run_bridge(url, "")
    assert result.returncode == 1
    assert "could not open the SSE stream" in result.stderr
