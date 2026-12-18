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
"""The Codex agent's local request forwarder. Core tests import it (the failure-report relay test), so its tests
run in the core suite, where its coverage is counted."""

import asyncio
import json
import socket

import pytest
from aiohttp import web

from nemo_gym.client.http_client import get_global_aiohttp_client, request
from responses_api_agents.codex_agent.transport import (
    ServedResponseReader,
    rate_limit_proxy,
    served_terminal_response_id,
)
from tests.helpers.codex_served_responses import CASES, COMPLETED, CREATED, OVERSIZE, OVERSIZED_CASES, chunkings, event


@pytest.mark.parametrize("statuses", [(429, 429, 200), (429, 429, 429), (400,), (500,)])
async def test_only_rate_limits_retry_and_every_attempt_keeps_body_and_owner(statuses, monkeypatch) -> None:
    monkeypatch.setattr("nemo_gym.client.http_client.get_global_config_dict", lambda **kwargs: {})
    monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT", None)
    seen = []

    async def upstream(incoming):
        seen.append((await incoming.read(), incoming.headers.getall("x-session-id")))
        return web.Response(status=statuses[len(seen) - 1], body=b"payload", headers={"Retry-After": "0"})

    app = web.Application()
    app.router.add_post("/responses", upstream)
    runner = web.AppRunner(app)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        await runner.setup()
        try:
            await web.SockSite(runner, sock).start()
            async with rate_limit_proxy(f"http://127.0.0.1:{sock.getsockname()[1]}", "owner") as url:
                response = await request(
                    "POST", f"{url}/responses", data=b'{"input":[]}', headers={"X-Session-Id": "wrong"}
                )
                try:
                    assert response.status == statuses[-1]
                    assert await response.read() == b"payload"
                finally:
                    response.release()
            assert seen == [(b'{"input":[]}', ["owner.unattributed"])] * len(statuses)
        finally:
            await runner.cleanup()
            await get_global_aiohttp_client().close()


@pytest.mark.parametrize("name", CASES)
def test_reader_names_one_served_response_in_any_chunking(name) -> None:
    stream, expected = CASES[name]
    for size in chunkings(stream):
        reader = ServedResponseReader()
        for start in range(0, len(stream), size):
            reader.feed(stream[start : start + size])
        assert reader.result() == expected, size
        assert reader.skipped_oversized_event == (name in OVERSIZED_CASES), size


def _attempt(response_id, *, status=200, invocation="owner", kind="turn", served="completed", **extra):
    attempt = {"status": status, "invocation_id": invocation, "request_kind": kind, **extra}
    if served is not None:
        attempt["served_response"] = {"response_id": response_id, "status": served}
    return attempt


@pytest.mark.parametrize(
    ("attempts", "expected"),
    [
        ([_attempt("resp_1"), _attempt("resp_2")], "resp_2"),
        # After a compaction, the root thread's last call after the summary is the scored one.
        ([_attempt("resp_1"), _attempt("resp_2", kind="compaction"), _attempt("resp_3")], "resp_3"),
        ([_attempt("resp_1"), _attempt("resp_2", kind="compaction")], "resp_1"),
        ([_attempt("resp_1"), _attempt("resp_2", invocation="owner.child-thread")], "resp_1"),
        ([_attempt("resp_1"), _attempt("resp_2", invocation="owner.unattributed")], "resp_1"),
        ([_attempt("resp_1"), _attempt("resp_2", served="incomplete")], "resp_2"),
        ([_attempt("resp_1"), _attempt("resp_2", served="failed")], "resp_1"),
        ([_attempt("resp_1"), _attempt("resp_2", served=None)], "resp_1"),
        ([_attempt("resp_1"), _attempt("resp_2", transport_error="upstream response ended early")], "resp_1"),
        # An event too large to read may have named the last root call: name none rather than an earlier call.
        ([_attempt("resp_1"), _attempt(None, served=None, served_event_oversized=True)], None),
        ([_attempt(None, served=None, served_event_oversized=True), _attempt("resp_2")], "resp_2"),
        ([_attempt("resp_1"), _attempt(None, served=None, served_event_oversized=True, kind="compaction")], "resp_1"),
        (
            [
                _attempt("resp_1"),
                _attempt(None, served=None, served_event_oversized=True, invocation="owner.child-thread"),
            ],
            "resp_1",
        ),
        ([_attempt("resp_1"), _attempt(None, status=400, served=None)], "resp_1"),
        ([_attempt("resp_1"), {"status": None, "error": "ECONNREFUSED", "invocation_id": "owner"}], "resp_1"),
        ([{"status": 200}, {"status": 429}], None),
        ([_attempt("resp_1", kind=None)], None),
        ([_attempt("")], None),
        ([], None),
    ],
)
def test_terminal_is_the_root_threads_last_served_turn_call(attempts, expected) -> None:
    assert served_terminal_response_id(attempts, "owner") == expected


@pytest.mark.parametrize("record", [False, True])
async def test_proxy_records_each_relayed_response_when_asked(record, monkeypatch) -> None:
    monkeypatch.setattr("nemo_gym.client.http_client.get_global_config_dict", lambda **kwargs: {})
    monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT", None)
    stream = CREATED + COMPLETED

    async def upstream(incoming):
        await incoming.read()
        response = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await response.prepare(incoming)
        for start in range(0, len(stream), 5):
            await response.write(stream[start : start + 5])
        await response.write_eof()
        return response

    body = json.dumps(
        {
            "client_metadata": {
                "session_id": "root",
                "thread_id": "root",
                "x-codex-turn-metadata": json.dumps({"request_kind": "turn"}),
            }
        }
    ).encode()
    attempts = [] if record else None
    app = web.Application()
    app.router.add_post("/responses", upstream)
    runner = web.AppRunner(app)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        await runner.setup()
        try:
            await web.SockSite(runner, sock).start()
            base_url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            async with rate_limit_proxy(base_url, "owner", attempts=attempts) as url:
                for payload in (body, b"not json", body.replace(b'\\"turn\\"', b'\\"compaction\\"')):
                    response = await request("POST", f"{url}/responses", data=payload)
                    try:
                        assert await response.read() == stream
                    finally:
                        response.release()
        finally:
            await runner.cleanup()
            await get_global_aiohttp_client().close()
    served = {"response_id": "resp_1", "status": "completed"}
    if record:
        assert attempts == [
            {"status": 200, "invocation_id": "owner", "request_kind": "turn", "served_response": served},
            {"status": 200, "invocation_id": "owner.unattributed", "served_response": served},
            {"status": 200, "invocation_id": "owner", "request_kind": "compaction", "served_response": served},
        ]
        assert served_terminal_response_id(attempts, "owner") == "resp_1"
    else:
        assert attempts is None


async def test_an_oversized_last_event_names_no_call_rather_than_an_earlier_one(monkeypatch) -> None:
    monkeypatch.setattr("nemo_gym.client.http_client.get_global_config_dict", lambda **kwargs: {})
    monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT", None)
    # The second root turn's final event is over the readers' 8 MiB cap.
    streams = [
        CREATED + COMPLETED,
        event("response.created", {"id": "resp_2", "status": "in_progress", "output": []})
        + event("response.completed", {"id": "resp_2", "status": "completed", "pad": "y" * OVERSIZE}),
    ]

    async def upstream(incoming):
        await incoming.read()
        response = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await response.prepare(incoming)
        await response.write(streams.pop(0))
        await response.write_eof()
        return response

    body = json.dumps(
        {
            "client_metadata": {
                "session_id": "root",
                "thread_id": "root",
                "x-codex-turn-metadata": json.dumps({"request_kind": "turn"}),
            }
        }
    ).encode()
    attempts = []
    app = web.Application()
    app.router.add_post("/responses", upstream)
    runner = web.AppRunner(app)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        await runner.setup()
        try:
            await web.SockSite(runner, sock).start()
            async with rate_limit_proxy(
                f"http://127.0.0.1:{sock.getsockname()[1]}", "owner", attempts=attempts
            ) as url:
                for _ in range(2):
                    response = await request("POST", f"{url}/responses", data=body)
                    try:
                        await response.read()
                    finally:
                        response.release()
        finally:
            await runner.cleanup()
            await get_global_aiohttp_client().close()
    assert attempts == [
        {
            "status": 200,
            "invocation_id": "owner",
            "request_kind": "turn",
            "served_response": {"response_id": "resp_1", "status": "completed"},
        },
        {"status": 200, "invocation_id": "owner", "request_kind": "turn", "served_event_oversized": True},
    ]
    assert served_terminal_response_id(attempts, "owner") is None


@pytest.mark.parametrize(
    ("hang_up_after", "served"),
    [(COMPLETED, {"served_response": {"response_id": "resp_1", "status": "completed"}}), (CREATED, {})],
)
async def test_codex_hanging_up_keeps_the_attempt_and_only_what_codex_received(
    hang_up_after, served, monkeypatch
) -> None:
    # Codex closes the connection once it parses response.completed, and a timeout can cut a stream before it.
    monkeypatch.setattr("nemo_gym.client.http_client.get_global_config_dict", lambda **kwargs: {})
    monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT", None)
    hung_up = asyncio.Event()

    async def upstream(incoming):
        await incoming.read()
        response = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await response.prepare(incoming)
        for event in (CREATED, COMPLETED):
            await response.write(event)
            if event == hang_up_after:
                await hung_up.wait()
                await asyncio.sleep(0.1)
        await response.write_eof()
        return response

    body = json.dumps(
        {
            "client_metadata": {
                "session_id": "root",
                "thread_id": "root",
                "x-codex-turn-metadata": json.dumps({"request_kind": "turn"}),
            }
        }
    ).encode()
    attempts = []
    app = web.Application()
    app.router.add_post("/responses", upstream)
    runner = web.AppRunner(app)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        await runner.setup()
        try:
            await web.SockSite(runner, sock).start()
            async with rate_limit_proxy(
                f"http://127.0.0.1:{sock.getsockname()[1]}", "owner", attempts=attempts
            ) as url:
                reader, writer = await asyncio.open_connection("127.0.0.1", int(url.rsplit(":", 1)[1]))
                writer.write(
                    b"POST /responses HTTP/1.1\r\nHost: codex\r\nContent-Length: %d\r\n\r\n" % len(body) + body
                )
                received = b""
                while hang_up_after not in received:
                    received += await reader.read(65536)
                writer.close()
                hung_up.set()
                await asyncio.sleep(0.5)
        finally:
            await runner.cleanup()
            await get_global_aiohttp_client().close()
    assert attempts == [{"status": 200, "invocation_id": "owner", "request_kind": "turn", **served}]


async def _relay_once(monkeypatch, upstream, payload: bytes, **proxy_kwargs) -> int:
    """POST `payload` through the forwarder to an aiohttp `upstream` handler; return the relayed status."""
    monkeypatch.setattr("nemo_gym.client.http_client.get_global_config_dict", lambda **kwargs: {})
    monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT", None)
    app = web.Application()
    app.router.add_post("/responses", upstream)
    runner = web.AppRunner(app)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        await runner.setup()
        try:
            await web.SockSite(runner, sock).start()
            async with rate_limit_proxy(f"http://127.0.0.1:{sock.getsockname()[1]}", "owner", **proxy_kwargs) as url:
                response = await request("POST", f"{url}/responses", data=payload)
                try:
                    await response.read()
                    return response.status
                finally:
                    response.release()
        finally:
            await runner.cleanup()
            await get_global_aiohttp_client().close()


@pytest.mark.parametrize(
    ("metadata", "scope"),
    [
        ({"session_id": "root", "thread_id": "root"}, "owner"),
        ({"session_id": "root", "thread_id": "child"}, "owner.child"),
        ({"session_id": "root"}, "owner.unattributed"),
        ({"session_id": "root", "thread_id": ""}, "owner.unattributed"),
    ],
)
async def test_capture_scope_follows_the_codex_thread(metadata, scope, monkeypatch) -> None:
    seen = []

    async def upstream(incoming):
        seen.append(incoming.headers["x-session-id"])
        return web.Response(status=200, body=b"")

    payload = json.dumps({"client_metadata": metadata}).encode()
    assert await _relay_once(monkeypatch, upstream, payload) == 200
    assert seen == [scope]


async def test_an_unreadable_retry_after_backs_off_exponentially(monkeypatch) -> None:
    statuses = [429, 200]

    async def upstream(incoming):
        status = statuses.pop(0)
        return web.Response(status=status, body=b"", headers={"Retry-After": "soon"} if status == 429 else {})

    started = asyncio.get_running_loop().time()
    assert await _relay_once(monkeypatch, upstream, b"{}", max_retries=1) == 200
    # The first retry waits 2**0 seconds when Retry-After is not a number.
    assert asyncio.get_running_loop().time() - started >= 0.9
    assert statuses == []
