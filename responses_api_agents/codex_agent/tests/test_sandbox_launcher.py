# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the Node launcher's 429 forwarder and native-session snapshot against real HTTP servers."""

import base64
import gzip
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from nemo_gym.agents import REQUEST_GZIP_SCRIPT
from responses_api_agents.codex_agent.sandbox import LAUNCHER_FILE
from tests.helpers.codex_served_responses import CASES, COMPLETED, CREATED, OVERSIZE, OVERSIZED_CASES, chunkings, event


LAUNCHER = Path(__file__).parents[1] / LAUNCHER_FILE
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the Codex launcher")

# Imports the launcher without running it: its first argument is a URL, not the launcher's path.
_PROXY_DRIVER = """
const [launcher, baseUrl, attempts, timeoutMs] = process.argv.slice(1);
const { rateLimitProxy } = await import(launcher);
const server = await rateLimitProxy(baseUrl, "invocation", attempts, { timeoutMs: Number(timeoutMs) });
console.log(`http://127.0.0.1:${server.address().port}`);
process.stdin.on("end", () => process.exit(0)).resume();
"""


def _timeout_after_headers_driver(timeout: float) -> str:
    # Isolate a body deadline from scheduling before headers without replacing the HTTP exchange or timeout handler.
    return f"""
import assert from "node:assert/strict";
import http from "node:http";
import {{ syncBuiltinESMExports }} from "node:module";
const realRequest = http.request.bind(http);
http.request = (url, options, onResponse) => {{
  assert.equal(options.timeout, {timeout * 1000});
  const request = realRequest(url, {{ ...options, timeout: 0 }}, onResponse);
  request.once("response", (response) => queueMicrotask(() => response.emit("timeout")));
  return request;
}};
syncBuiltinESMExports();
"""


@contextmanager
def rate_limit_proxy(base_url, attempts_path, *, timeout, timeout_after_headers: bool = False):
    source = (_timeout_after_headers_driver(timeout) if timeout_after_headers else "") + _PROXY_DRIVER
    process = subprocess.Popen(
        ["node", "--input-type=module", "-e", source, LAUNCHER.as_uri(), base_url, str(attempts_path)]
        + [str(timeout * 1000)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        yield process.stdout.readline().strip()
    finally:
        process.stdin.close()
        process.wait(timeout=10)


@contextmanager
def upstream_server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("statuses", [[429, 429, 200], [429, 429, 429], [400], [500]])
def test_forwarder_retries_only_429_and_retains_every_attempt(tmp_path, statuses):
    requests = []

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            requests.append(
                (self.path, self.headers["x-session-id"], self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(statuses[len(requests) - 1])
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(b"data: first\n\ndata: last\n\n")

    attempts_path = tmp_path / "attempts.jsonl"
    with upstream_server(Upstream) as upstream, rate_limit_proxy(f"{upstream}/v1", attempts_path, timeout=10) as proxy:
        try:
            response = urlopen(
                Request(f"{proxy}/responses", data=b'{"input":"task"}', headers={"x-session-id": "native-session"})
            )
        except HTTPError as error:
            response = error
        with response:
            assert response.status == statuses[-1]
            assert response.headers["Content-Type"] == "text/event-stream"
            assert response.read() == b"data: first\n\ndata: last\n\n"
    assert requests == [("/v1/responses", "invocation.unattributed", b'{"input":"task"}')] * len(statuses)
    assert [json.loads(line)["status"] for line in attempts_path.read_text().splitlines()] == statuses


@pytest.mark.parametrize(
    "damage", [None, "policy", "prompt_only", "failed", "missing_id", "duplicate", "oversize", "truncated"]
)
def test_forwarder_retains_only_completed_compaction_identity_without_changing_stream(tmp_path, damage):
    response = {
        "id": "helper-id",
        "status": "completed",
        "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Summary café"}]}
        ],
    }
    if damage == "missing_id":
        del response["id"]
    if damage == "failed":
        response["status"] = "failed"
    event = json.dumps({"type": "response.completed", "response": response}, ensure_ascii=False).encode()
    wire = b": keepalive\r\n\r\nevent: response.completed\r\ndata: " + event + b"\r\n\r\n"
    if damage == "truncated":
        wire = wire.rstrip(b"\r\n")
    if damage == "duplicate":
        wire += wire
    # A comment frame larger than the launcher's 8 MiB evidence cap; the stream must still arrive whole.
    padding = b": " + b"x" * (8 * 1024 * 1024) + b"\n\n" if damage == "oversize" else b""

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(padding)
            for start in range(0, len(wire), 7):
                self.wfile.write(wire[start : start + 7])
                self.wfile.flush()

    prompt = (
        "You are performing a CONTEXT CHECKPOINT COMPACTION."
        if damage in {"policy", "prompt_only"}
        else "Summarize the current conversation using a different prompt."
    )
    payload = {"input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}]}
    if damage != "prompt_only":
        payload["client_metadata"] = {
            "x-codex-turn-metadata": json.dumps({"request_kind": "turn" if damage == "policy" else "compaction"})
        }
    attempts_path = tmp_path / "attempts.jsonl"
    with upstream_server(Upstream) as upstream, rate_limit_proxy(upstream, attempts_path, timeout=10) as proxy:
        with urlopen(Request(f"{proxy}/responses", data=json.dumps(payload).encode())) as forwarded:
            assert forwarded.read() == padding + wire
    [attempt] = [json.loads(line) for line in attempts_path.read_text().splitlines()]
    assert attempt["status"] == 200
    assert attempt.get("compaction_response") == (
        {"response_id": "helper-id", "summary": "Summary café"} if damage is None else None
    )


def test_reader_names_one_served_response_like_the_local_forwarder(tmp_path):
    # One Node process reads every case at every chunking; the local forwarder's reader is held to the same table.
    streams = tmp_path / "streams.json"
    streams.write_text(
        json.dumps(
            {name: [base64.b64encode(stream).decode(), chunkings(stream)] for name, (stream, _) in CASES.items()}
        )
    )
    script = """
const { readFileSync } = await import("node:fs");
const { servedResponseReader } = await import(process.argv[1]);
const results = {};
for (const [name, [encoded, sizes]] of Object.entries(JSON.parse(readFileSync(process.argv[2], "utf8")))) {
    const stream = Buffer.from(encoded, "base64");
    results[name] = sizes.map((size) => {
        const reader = servedResponseReader();
        for (let start = 0; start < stream.length; start += size) reader.feed(stream.subarray(start, start + size));
        return [reader.result(), reader.skippedOversizedEvent()];
    });
}
console.log(JSON.stringify(results));
"""
    read = subprocess.run(
        ["node", "--input-type=module", "-e", script, LAUNCHER.as_uri(), str(streams)],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    results = json.loads(read.stdout)
    for name, (stream, expected) in CASES.items():
        assert results[name] == [[expected, name in OVERSIZED_CASES]] * len(chunkings(stream)), name


def test_forwarder_marks_a_stream_whose_unread_event_may_have_named_the_call(tmp_path):
    # Its final event is over the reader's 8 MiB cap, so the record names no response and says why.
    stream = CREATED + event("response.completed", {"id": "resp_1", "status": "completed", "pad": "y" * OVERSIZE})

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(stream)

    body = json.dumps(
        {
            "client_metadata": {
                "session_id": "root",
                "thread_id": "root",
                "x-codex-turn-metadata": json.dumps({"request_kind": "turn"}),
            }
        }
    ).encode()
    attempts_path = tmp_path / "attempts.jsonl"
    with upstream_server(Upstream) as upstream, rate_limit_proxy(upstream, attempts_path, timeout=10) as proxy:
        with urlopen(Request(f"{proxy}/responses", data=body)) as forwarded:
            assert forwarded.read() == stream
    assert [json.loads(line) for line in attempts_path.read_text().splitlines()] == [
        {"status": 200, "invocation_id": "invocation", "request_kind": "turn", "served_event_oversized": True}
    ]


@pytest.mark.parametrize("kind", ["turn", "compaction"])
@pytest.mark.parametrize("thread", ["root", "child"])
def test_forwarder_records_the_served_response_with_its_thread_and_request_kind(tmp_path, thread, kind):
    stream = CREATED + COMPLETED

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for start in range(0, len(stream), 9):
                self.wfile.write(stream[start : start + 9])
                self.wfile.flush()

    body = json.dumps(
        {
            "client_metadata": {
                "session_id": "root",
                "thread_id": thread,
                "x-codex-turn-metadata": json.dumps({"request_kind": kind}),
            }
        }
    ).encode()
    attempts_path = tmp_path / "attempts.jsonl"
    with upstream_server(Upstream) as upstream, rate_limit_proxy(upstream, attempts_path, timeout=10) as proxy:
        with urlopen(Request(f"{proxy}/responses", data=body)) as forwarded:
            assert forwarded.read() == stream
    assert [json.loads(line) for line in attempts_path.read_text().splitlines()] == [
        {
            "status": 200,
            "invocation_id": "invocation" if thread == "root" else "invocation.child",
            "request_kind": kind,
            "served_response": {"response_id": "resp_1", "status": "completed"},
        }
    ]


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"\xff",
        b"null",
        b"[]",
        b"{}",
        b'{"client_metadata":null}',
        b'{"client_metadata":[]}',
        b'{"client_metadata":{}}',
        *[
            json.dumps({"client_metadata": {"x-codex-turn-metadata": value}}).encode()
            for value in (
                None,
                {},
                1,
                '{"request_kind":',
                "null",
                "[]",
                '"compaction"',
                "{}",
                '{"request_kind":"turn"}',
                '{"request_kind":"prewarm"}',
                '{"request_kind":["compaction"]}',
            )
        ],
    ],
)
def test_compaction_request_rejects_missing_or_malformed_metadata(body):
    script = (
        "const { compactionRequest } = await import(process.argv[1]);"
        "console.log(JSON.stringify(compactionRequest(Buffer.from(process.argv[2], 'base64'))));"
    )
    checked = subprocess.run(
        ["node", "--input-type=module", "-e", script, LAUNCHER.as_uri(), base64.b64encode(body).decode()],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(checked.stdout) is False


@pytest.mark.parametrize(
    ("retry_after", "delays"),
    [
        (None, [1, 2]),
        ("0", [0, 0]),
        (" 2.5 ", [2.5, 2.5]),
        ("45", [30, 30]),
        ("-3", [0, 0]),
        ("1e400", [1, 2]),
        ("nan", [1, 2]),
        ("inf", [1, 2]),
        ("-inf", [1, 2]),
        ("", [1, 2]),
        ("0x10", [1, 2]),
        ("Wed, 21 Oct 2026 07:28:00 GMT", [1, 2]),
    ],
)
def test_retry_after_is_bounded_and_invalid_values_back_off(retry_after, delays):
    script = (
        "const { retryDelay } = await import(process.argv[1]);"
        "console.log(JSON.stringify([0, 1].map((attempt) => retryDelay(JSON.parse(process.argv[2]), attempt))));"
    )
    computed = subprocess.run(
        ["node", "--input-type=module", "-e", script, LAUNCHER.as_uri(), json.dumps(retry_after)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(computed.stdout) == delays


def test_connection_error_answers_502_and_records_the_error(tmp_path):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
    attempts = tmp_path / "attempts.jsonl"
    attempts.write_text('{"status":429}\n')
    with rate_limit_proxy(f"http://127.0.0.1:{port}", attempts, timeout=1) as proxy:
        with pytest.raises(HTTPError) as reported:
            urlopen(Request(f"{proxy}/responses", data=b"{}"))
    assert reported.value.code == 502
    records = [json.loads(line) for line in attempts.read_text().splitlines()]
    assert records[-1]["status"] is None
    assert "ECONNREFUSED" in records[-1]["error"]


@pytest.mark.parametrize("gzip_enabled", [False, True], ids=["plain", "gzip"])
def test_launcher_starts_codex_behind_the_forwarder(tmp_path, gzip_enabled):
    requests = []
    body = json.dumps(
        {"client_metadata": {"session_id": "root", "thread_id": "child"}, "input": "task " * 1024}
    ).encode()
    launcher = shutil.copyfile(LAUNCHER, tmp_path / LAUNCHER.name)
    shutil.copyfile(REQUEST_GZIP_SCRIPT, tmp_path / REQUEST_GZIP_SCRIPT.name)

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request_body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(
                (self.path, self.headers.get("x-session-id"), self.headers.get("Content-Encoding"), request_body)
            )
            self.send_response(429 if len(requests) == 1 else 200)
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(b"done")

    fake = tmp_path / "fake_codex.mjs"
    fake.write_text(
        "const [flag, setting] = process.argv.slice(2);\n"
        "if (flag !== '-c') process.exit(2);\n"
        "const url = JSON.parse(setting.split('=').slice(1).join('='));\n"
        f"const body = Buffer.from({json.dumps(body.decode())});\n"
        "const response = await fetch(`${url}/responses`, { method: 'POST', body });\n"
        "console.log(JSON.stringify({ type: 'turn.completed', result: await response.text() }));\n"
    )
    with upstream_server(Upstream) as upstream:
        params = {
            "directory": str(tmp_path),
            "cwd": str(tmp_path),
            "env": {},
            "command": [shutil.which("node"), str(fake)],
            "timeout": 5,
            "model_base_url": f"{upstream}/v1",
            "invocation_id": "launcher-invocation",
            "gzip_requests_enabled": gzip_enabled,
        }
        (tmp_path / "input.json").write_text(json.dumps(params))
        launched = subprocess.run(
            ["node", str(launcher), str(tmp_path / "input.json")], capture_output=True, text=True, timeout=15
        )
    assert launched.returncode == 0, launched.stderr
    assert len(requests) == 2
    for path, invocation_id, encoding, request_body in requests:
        assert path == "/v1/responses"
        assert invocation_id == "launcher-invocation.child"
        assert encoding == ("gzip" if gzip_enabled else None)
        assert (gzip.decompress(request_body) if gzip_enabled else request_body) == body
    assert [json.loads(line)["status"] for line in (tmp_path / "model_attempts.jsonl").read_text().splitlines()] == [
        429,
        200,
    ]
    assert json.loads(launched.stdout) == {"type": "turn.completed", "result": "done"}


def launch_codex(tmp_path, command, *, env, sandbox_env=None, inherit_env=False, model_base_url):
    """Run the launcher on ``command`` with the adapter's ``env``, in a sandbox whose own variables are
    ``sandbox_env``."""
    params = {
        "directory": str(tmp_path),
        "cwd": str(tmp_path),
        "env": env,
        "inherit_env": inherit_env,
        "command": command,
        "timeout": 5,
        "model_base_url": model_base_url,
        "invocation_id": "launcher-invocation",
    }
    (tmp_path / "input.json").write_text(json.dumps(params))
    return subprocess.run(
        ["node", str(LAUNCHER), str(tmp_path / "input.json")],
        capture_output=True,
        text=True,
        timeout=15,
        env={"PATH": os.environ["PATH"], **(sandbox_env or {})},
    )


# Stands in for Codex's HTTP client: urllib also takes its proxy and the hosts it calls directly from the environment.
_PROXY_AWARE_CLIENT = """
import json
import sys
import urllib.request

url = json.loads(sys.argv[2].split("=", 1)[1])
request = urllib.request.Request(f"{url}/responses", data=b'{"input": "task"}', method="POST")
with urllib.request.urlopen(request, timeout=10) as response:
    print(response.read().decode())
"""


@pytest.mark.parametrize("inherit_env", [False, True])
def test_a_task_proxy_does_not_carry_calls_to_the_forwarder(tmp_path, inherit_env):
    requests = []

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"done")

    client = tmp_path / "client.py"
    client.write_text(_PROXY_AWARE_CLIENT)
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        # Nothing listens here once the socket closes, so a call sent to this proxy fails.
        proxy = {"http_proxy": f"http://127.0.0.1:{unused.getsockname()[1]}", "no_proxy": "internal.example"}
    with upstream_server(Upstream) as upstream:
        launched = launch_codex(
            tmp_path,
            [sys.executable, str(client)],
            # The proxy is the sandbox's own, which Codex gets with inherit_env, or one that SandboxAccess.env states.
            env={} if inherit_env else proxy,
            sandbox_env=proxy if inherit_env else None,
            inherit_env=inherit_env,
            model_base_url=f"{upstream}/v1",
        )
    assert launched.returncode == 0, launched.stderr
    assert launched.stdout.strip() == "done"
    assert requests == ["/v1/responses"]


TASK_PROXY = "http://proxy.example:3128"
MODEL_SERVER = "http://model.example:9000/v1"


@pytest.mark.parametrize(
    ("model_base_url", "env", "expected"),
    [
        # Neither spelling is set: both name the forwarder's address.
        (MODEL_SERVER, {"HTTP_PROXY": TASK_PROXY}, ("127.0.0.1", "127.0.0.1")),
        (MODEL_SERVER, {"all_proxy": "socks5://proxy.example:1080"}, ("127.0.0.1", "127.0.0.1")),
        # Each spelling keeps its own entries.
        (
            MODEL_SERVER,
            {"HTTP_PROXY": TASK_PROXY, "NO_PROXY": "a.example", "no_proxy": "b.example"},
            ("a.example,127.0.0.1", "b.example,127.0.0.1"),
        ),
        # A spelling without entries takes the other one's, as a tool that reads both does. Codex reads NO_PROXY
        # first even when it is empty.
        (MODEL_SERVER, {"https_proxy": TASK_PROXY, "NO_PROXY": "a.example"}, ("a.example,127.0.0.1",) * 2),
        (MODEL_SERVER, {"HTTP_PROXY": TASK_PROXY, "no_proxy": "b.example"}, ("b.example,127.0.0.1",) * 2),
        (
            MODEL_SERVER,
            {"HTTP_PROXY": TASK_PROXY, "NO_PROXY": "", "no_proxy": "b.example"},
            ("b.example,127.0.0.1",) * 2,
        ),
        # Codex does not apply "*" to an IP address, so NO_PROXY gains the address. curl and Python read no_proxy
        # first and take "*" for every host only as the whole value, so no_proxy keeps it.
        (MODEL_SERVER, {"HTTP_PROXY": TASK_PROXY, "NO_PROXY": "*"}, ("*,127.0.0.1", "*")),
        (MODEL_SERVER, {"HTTP_PROXY": TASK_PROXY, "no_proxy": "*"}, ("*,127.0.0.1", "*")),
        (
            MODEL_SERVER,
            {"HTTP_PROXY": TASK_PROXY, "NO_PROXY": "*", "no_proxy": "b.example"},
            ("*,127.0.0.1", "b.example,127.0.0.1"),
        ),
        # Without a proxy, or without the forwarder, Codex gets the variables as they are.
        (MODEL_SERVER, {"NO_PROXY": "a.example"}, ("a.example", None)),
        (MODEL_SERVER, {}, (None, None)),
        (None, {"HTTP_PROXY": TASK_PROXY, "NO_PROXY": "a.example"}, ("a.example", None)),
    ],
)
def test_no_proxy_gains_the_forwarder_address_only_beside_a_proxy(tmp_path, model_base_url, env, expected):
    fake = tmp_path / "fake_codex.mjs"
    fake.write_text(
        "const seen = Object.entries(process.env).filter(([name]) => /_proxy$/i.test(name));\n"
        "console.log(JSON.stringify(Object.fromEntries(seen)));\n"
    )
    # The forwarder listens without calling the model server until Codex calls it.
    launched = launch_codex(tmp_path, [shutil.which("node"), str(fake)], env=env, model_base_url=model_base_url)
    assert launched.returncode == 0, launched.stderr
    # Codex and its tools still get the task's proxies, for every other address.
    proxies = {name: value for name, value in env.items() if name.lower() != "no_proxy"}
    no_proxy = {name: value for name, value in zip(("NO_PROXY", "no_proxy"), expected) if value is not None}
    assert json.loads(launched.stdout) == proxies | no_proxy


@pytest.mark.parametrize("fault", ["timeout", "truncated_chunk", "truncated_length"])
def test_broken_429_body_is_recorded_and_retried(tmp_path, fault):
    release = Event()
    requests = []

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(self.path)
            if len(requests) > 1:
                self.send_response(200)
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"done")
                return
            self.send_response(429)
            self.send_header("Retry-After", "0")
            if fault == "truncated_chunk":
                self.send_header("Transfer-Encoding", "chunked")
            elif fault == "truncated_length":
                self.send_header("Content-Length", "1000")
            self.end_headers()
            if fault == "timeout":
                release.wait(2)
            elif fault == "truncated_chunk":
                self.wfile.write(b"20\r\nslow down")
            else:
                self.wfile.write(b"slow down")

    attempts_path = tmp_path / "attempts.jsonl"
    with upstream_server(Upstream) as upstream:
        try:
            with rate_limit_proxy(upstream, attempts_path, timeout=0.3) as proxy:
                with urlopen(Request(f"{proxy}/responses", data=b"{}"), timeout=10) as response:
                    assert (response.status, response.read()) == (200, b"done")
        finally:
            release.set()
    records = [json.loads(line) for line in attempts_path.read_text().splitlines()]
    assert [record["status"] for record in records] == [429, 200]
    assert records[0]["transport_error"]
    assert "transport_error" not in records[1]


@pytest.mark.parametrize("fault", ["timeout", "truncated_chunk", "truncated_length", "server_error"])
def test_body_failure_retains_http_status_and_transport_error(tmp_path, fault):
    release = Event()

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if fault == "truncated_chunk":
                self.send_header("Transfer-Encoding", "chunked")
            elif fault == "truncated_length":
                self.send_header("Content-Length", "1000")
            self.end_headers()
            if fault == "timeout":
                release.wait(2)
            elif fault == "truncated_chunk":
                self.wfile.write(b"20\r\ndata: partial")
            elif fault == "truncated_length":
                self.wfile.write(b"data: partial")
            else:
                self.wfile.write(
                    b'data: {"type":"response.failed","response":{"error":{"message":"invalid input"}}}\n\n'
                )

    attempts_path = tmp_path / "attempts.jsonl"
    with upstream_server(Upstream) as upstream:
        try:
            with rate_limit_proxy(
                upstream,
                attempts_path,
                timeout=0.1 if fault == "timeout" else 5,
                timeout_after_headers=fault == "timeout",
            ) as proxy:
                with urlopen(Request(f"{proxy}/responses", data=b"{}"), timeout=5) as response:
                    assert response.status == 200
                    body = response.read()
        finally:
            release.set()
    records = [json.loads(line) for line in attempts_path.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["status"] == 200
    if fault == "server_error":
        assert b"invalid input" in body
        assert "transport_error" not in records[0]
    else:
        assert records[0]["transport_error"]


def test_codex_hanging_up_before_the_response_cancels_the_upstream_stream(tmp_path):
    received, hung_up, upstream_closed = Event(), Event(), Event()

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            received.set()
            hung_up.wait(5)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            # A model stream that would last the rest of the turn unless the forwarder closes it.
            try:
                for _ in range(100):
                    self.wfile.write(b"data: x\n\n")
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                upstream_closed.set()

    attempts_path = tmp_path / "attempts.jsonl"
    with upstream_server(Upstream) as upstream, rate_limit_proxy(upstream, attempts_path, timeout=10) as proxy:
        with socket.create_connection(("127.0.0.1", int(proxy.rsplit(":", 1)[1]))) as codex:
            codex.sendall(b"POST /responses HTTP/1.1\r\nHost: proxy\r\nContent-Length: 2\r\n\r\n{}")
            assert received.wait(5)
        # Let the forwarder see the hang-up before the upstream response starts.
        time.sleep(0.3)
        hung_up.set()
        assert upstream_closed.wait(3)
    assert [json.loads(line) for line in attempts_path.read_text().splitlines()] == [
        {"status": 200, "invocation_id": "invocation.unattributed"}
    ]


def test_snapshot_joins_native_sessions_in_path_order(tmp_path):
    sessions = tmp_path / "home/.codex/sessions"
    # Path order compares components: "2026/9" sorts after "2026/10", and a/b.jsonl before a.b/c.jsonl.
    files = {
        "2026/9/1/late.jsonl": '{"day":"9"}\n',
        "2026/10/19/first.jsonl": '{"id":"first","text":"line separator"}\r\n{"id":"second"}',
        "2026/10/19/second.jsonl": '{"id":"third"}\n',
        "a/b.jsonl": '{"id":"a/b"}\n',
        "a.b/c.jsonl": '{"id":"a.b/c"}\n',
        "2026/10/19/notes.txt": "not a session\n",
    }
    for name, text in files.items():
        (sessions / name).parent.mkdir(parents=True, exist_ok=True)
        (sessions / name).write_bytes(text.encode())
    subprocess.run(["node", str(LAUNCHER), "--snapshot", str(tmp_path)], check=True, capture_output=True, timeout=10)
    assert (tmp_path / "native_session.jsonl").read_bytes().decode().split("\n") == [
        '{"id":"first","text":"line separator"}',
        '{"id":"second"}',
        '{"id":"third"}',
        '{"day":"9"}',
        '{"id":"a/b"}',
        '{"id":"a.b/c"}',
    ]


def test_launcher_reached_through_a_symlink_still_runs(tmp_path):
    (tmp_path / "home/.codex/sessions").mkdir(parents=True)
    (tmp_path / "home/.codex/sessions/rollout.jsonl").write_text('{"id":"only"}\n')
    # For example, a task image whose /tmp is a symlink.
    linked = tmp_path / "linked"
    linked.symlink_to(LAUNCHER.parent, target_is_directory=True)
    subprocess.run(
        ["node", str(linked / LAUNCHER_FILE), "--snapshot", str(tmp_path)], check=True, capture_output=True, timeout=10
    )
    assert (tmp_path / "native_session.jsonl").read_text() == '{"id":"only"}'


def test_snapshot_keeps_every_line_of_a_long_rollout_file(tmp_path):
    (tmp_path / "home/.codex/sessions").mkdir(parents=True)
    lines = [json.dumps({"index": index}) for index in range(200_000)]
    (tmp_path / "home/.codex/sessions/rollout.jsonl").write_text("\n".join(lines) + "\n")
    subprocess.run(["node", str(LAUNCHER), "--snapshot", str(tmp_path)], check=True, capture_output=True, timeout=30)
    assert (tmp_path / "native_session.jsonl").read_text().split("\n") == lines


def test_snapshot_without_native_sessions_writes_nothing(tmp_path):
    subprocess.run(["node", str(LAUNCHER), "--snapshot", str(tmp_path)], check=True, capture_output=True, timeout=10)
    assert not (tmp_path / "native_session.jsonl").exists()


def test_child_requests_keep_the_capture_route_but_have_separate_owners(tmp_path):
    from nemo_gym.trajectory import AgentInvocation, AgentObservationBundle, ModelCallRecord, join_agent_model_calls
    from responses_api_agents.codex_agent.transport import _invocation_for_request

    requests = []

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            requests.append(
                (self.path, self.headers["x-session-id"], self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"data: done\n\n")

    bodies = [
        json.dumps({"client_metadata": {"session_id": "root", "thread_id": thread}, "input": "Exact\n α"}).encode()
        for thread in ["root", "child", "grandchild", "child"]
    ]
    bodies += [b"{}", *(json.dumps({"client_metadata": value}).encode() for value in [None, [], "child", 42])]
    with (
        upstream_server(Upstream) as upstream,
        rate_limit_proxy(f"{upstream}/ng-rollout/0-0/v1", tmp_path / "attempts", timeout=10) as proxy,
    ):
        for body in bodies:
            with urlopen(Request(f"{proxy}/responses", data=body)) as response:
                assert response.read() == b"data: done\n\n"
    expected = ["invocation", "invocation.child", "invocation.grandchild", "invocation.child"] + [
        "invocation.unattributed"
    ] * 5
    assert [r[1] for r in requests] == expected
    assert [_invocation_for_request(body, "invocation") for body in bodies] == expected
    assert all(r[0] == "/ng-rollout/0-0/v1/responses" for r in requests)
    assert [r[2] for r in requests] == bodies

    # Both forwarders must leave unsupported metadata unowned in the actual join,
    # even when the native transcript has a complete parent/child hierarchy.
    for owners in ([r[1] for r in requests], [_invocation_for_request(body, "invocation") for body in bodies]):
        bundle = AgentObservationBundle(
            source="codex",
            records=[
                AgentInvocation(invocation_id="invocation"),
                AgentInvocation(invocation_id="invocation.child", parent_invocation_id="invocation"),
                AgentInvocation(invocation_id="invocation.grandchild", parent_invocation_id="invocation.child"),
            ],
        )
        calls = [
            ModelCallRecord(model_call_id=f"call-{index}", client_session_id=owner, call_index=index)
            for index, owner in enumerate(owners)
        ]
        joined = join_agent_model_calls(bundle, calls)
        assert {
            record.invocation_id: [call.model_call_id for call in record.model_calls] for record in joined.records
        } == {
            "invocation": ["call-0"],
            "invocation.child": ["call-1", "call-3"],
            "invocation.grandchild": ["call-2"],
        }
        assert {gap.detail for gap in joined.gaps if gap.code == "model_call_ownership_unavailable"} == {
            f"capture:call-{index}:call_index={index}" for index in range(4, 9)
        }
