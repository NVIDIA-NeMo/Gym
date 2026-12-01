# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path
from threading import Event, Lock
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from resources_servers.opencode_search.app import SearchResourcesServer, SearchResourcesServerConfig
from resources_servers.opencode_search.exa_cache_io import search_result


def make_server(root, **settings):
    config = SearchResourcesServerConfig(
        name="cache",
        host="127.0.0.1",
        port=1234,
        entrypoint="app.py",
        sandbox_provider="sandbox",
        sandbox_config={},
        sandbox_image="test-image",
        judge_model_server={"type": "responses_api_models", "name": "policy_model"},
        exa_cache_root=str(root),
        exa_cache_exact_requests=True,
        **settings,
    )
    return SearchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


RESULT = {"content": [{"type": "text", "text": "An ordinary search result."}]}


def payload(query="What is a quasar?", **args):
    return {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "web_search_exa",
            "arguments": {"query": query, "numResults": 8, **args},
        },
    }


def client(proxy):
    return TestClient(proxy.setup_webserver())


@pytest.fixture
def setup_cache(tmp_path, monkeypatch):
    response = MagicMock(status=200)
    response.read = AsyncMock(
        return_value=("event: message\ndata: " + json.dumps({"result": RESULT}) + "\n\n").encode()
    )
    response.headers = {"content-type": "text/event-stream"}
    upstream = AsyncMock(return_value=response)
    monkeypatch.setattr("resources_servers.opencode_search.app.http_request", upstream)
    return make_server(tmp_path, exa_api_key="test-key"), upstream, response


def test_persistent_hit_preserves_content_and_current_request_id(setup_cache):
    proxy, upstream, _ = setup_cache
    with client(proxy) as http:
        first = http.post("/mcp", json=payload())
    with client(make_server(proxy.config.exa_cache_root, exa_api_key="test-key")) as http:
        second = http.post("/mcp", json=payload() | {"id": 99})
    assert first.headers["X-Exa-Cache"] == "miss"
    assert second.headers["X-Exa-Cache"] == "hit"
    assert first.json()["result"] == second.json()["result"] == RESULT
    assert second.json()["id"] == 99
    assert upstream.await_count == 1
    assert upstream.call_args.kwargs["headers"]["x-api-key"] == "test-key"
    assert "test-key" not in "".join(p.read_text() for p in Path(proxy.config.exa_cache_root).rglob("*.json"))


@pytest.mark.parametrize(
    "change",
    [
        {"query": "What is a quasar!"},
        {"query": "What is a Quasar?"},
        {"numResults": 5},
        {"type": "deep"},
        {"livecrawl": "preferred"},
        {"contextMaxCharacters": 123},
    ],
)
def test_distinct_queries_and_settings_do_not_reuse_results(setup_cache, change):
    proxy, upstream, _ = setup_cache
    with client(proxy) as http:
        assert http.post("/mcp", json=payload()).status_code == 200
        changed = payload()
        changed["params"]["arguments"].update(change)
        assert http.post("/mcp", json=changed).headers["X-Exa-Cache"] == "miss"
    assert upstream.await_count == 2


@pytest.mark.parametrize(
    "status,body",
    [
        (429, "do not expose test-key"),
        (503, "unavailable"),
        (200, '{"error":{"message":"bad"}}'),
        (200, '{"result":{"isError":true,"content":[{"type":"text","text":"bad"}]}}'),
        (200, "bad JSON"),
    ],
)
def test_errors_are_not_cached_and_do_not_expose_upstream_body(setup_cache, status, body):
    proxy, upstream, response = setup_cache
    response.status = status
    response.read.return_value = body.encode()
    with client(proxy) as http:
        for _ in range(2):
            result = http.post("/mcp", json=payload())
            assert result.status_code == (status if status != 200 else 502)
            assert "test-key" not in result.text
    assert upstream.await_count == 2
    assert not list(Path(proxy.config.exa_cache_root).rglob("*.json"))


@pytest.mark.parametrize("operation", ["get", "put"])
def test_broken_cache_falls_back_to_real_search(setup_cache, monkeypatch, operation):
    proxy, upstream, _ = setup_cache
    monkeypatch.setattr(proxy._cache, operation, MagicMock(side_effect=OSError("disk unavailable")))
    with client(proxy) as http:
        result = http.post("/mcp", json=payload())
    assert result.status_code == 200
    assert result.json()["result"] == RESULT
    upstream.assert_awaited_once()


def test_upstream_timeout_is_not_cached(setup_cache):
    proxy, upstream, _ = setup_cache
    upstream.side_effect = TimeoutError()
    with client(proxy) as http:
        assert http.post("/mcp", json=payload()).status_code == 502
    assert not list(Path(proxy.config.exa_cache_root).rglob("*.json"))


@pytest.mark.parametrize("body", [{}, [], {"params": []}, payload() | {"method": "initialize"}])
def test_only_search_calls_are_forwarded(setup_cache, body):
    proxy, upstream, _ = setup_cache
    with client(proxy) as http:
        assert http.post("/mcp", json=body).status_code == 400
    upstream.assert_not_awaited()


def test_both_exa_response_formats():
    envelope = json.dumps({"result": RESULT})
    assert search_result(envelope) == RESULT
    assert search_result("event: message\ndata: " + envelope + "\n\n") == RESULT
    assert search_result("[]") is None


def test_plugin_source_is_fixed_and_webfetch_write_routes_absent(setup_cache):
    server, _, _ = setup_cache
    with client(server) as http:
        plugin = http.get("/web_tools_plugin")
        assert plugin.status_code == 200
        assert "export default async function nemoGymWebGuard" in plugin.text
        assert http.post("/webfetch", json={"operation": "put", "result": "fabricated"}).status_code == 404
        assert http.post("/agentx_webfetch_cache", json={"operation": "put"}).status_code == 404


@pytest.mark.parametrize("arguments", [{"urls": ["https://example.org/a"]}, {"urls": ["https://example.org/b"]}])
def test_exa_fetch_caches_successes_with_full_arguments(setup_cache, arguments):
    server, upstream, _ = setup_cache
    query = payload()
    query["params"] = {"name": "web_fetch_exa", "arguments": arguments}
    with client(server) as http:
        assert http.post("/mcp", json=query).headers["X-Exa-Cache"] == "miss"
        assert http.post("/mcp", json=query).headers["X-Exa-Cache"] == "hit"
        query["params"]["arguments"] = arguments | {"maxCharacters": 100}
        assert http.post("/mcp", json=query).headers["X-Exa-Cache"] == "miss"
    assert upstream.await_count == 2


@pytest.mark.parametrize("operation", ["get", "put"])
async def test_slow_disk_does_not_hold_up_live_search(setup_cache, monkeypatch, operation):
    proxy, upstream, _ = setup_cache
    started, release, finished = Event(), Event(), Event()
    monkeypatch.setattr("resources_servers.opencode_search.exa_cache_io._CACHE_IO_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(proxy._cache, "get", lambda *_: (None, "miss"))
    monkeypatch.setattr(proxy._cache, "put", lambda *_: None)

    def stalled(*_):
        started.set()
        try:
            assert release.wait(5)
            return (None, "miss") if operation == "get" else None
        finally:
            finished.set()

    monkeypatch.setattr(proxy._cache, operation, stalled)
    incoming = MagicMock(body=AsyncMock(return_value=json.dumps(payload()).encode()))
    try:
        result = await asyncio.wait_for(proxy._exa_proxy(incoming), timeout=1)
        assert started.is_set() and not finished.is_set()
        assert json.loads(result.body)["result"] == RESULT
        upstream.assert_awaited_once()
    finally:
        release.set()
        assert await asyncio.to_thread(finished.wait, 2)


async def test_timed_out_and_cancelled_calls_do_not_queue_unbounded_disk_work(setup_cache, monkeypatch):
    from resources_servers.opencode_search.exa_cache_io import _CACHE_IO_WORKERS

    proxy, upstream, _ = setup_cache
    started, release = Event(), Event()
    lock = Lock()
    calls = 0
    finished = []
    monkeypatch.setattr("resources_servers.opencode_search.exa_cache_io._CACHE_IO_TIMEOUT_SECONDS", 0.02)

    def stalled(*_):
        nonlocal calls
        done = Event()
        with lock:
            calls += 1
            finished.append(done)
        started.set()
        try:
            assert release.wait(5)
            raise OSError("Late cache failure after caller timeout")
        finally:
            done.set()

    monkeypatch.setattr(proxy._cache, "get", stalled)
    monkeypatch.setattr(proxy._cache, "put", stalled)

    async def search():
        return await proxy._exa_proxy(MagicMock(body=AsyncMock(return_value=json.dumps(payload()).encode())))

    cancelled = asyncio.create_task(search())
    try:
        assert await asyncio.to_thread(started.wait, 1)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        for _ in range(2):
            results = await asyncio.wait_for(asyncio.gather(*(search() for _ in range(32))), timeout=1)
            assert all(json.loads(r.body)["result"] == RESULT for r in results)
            # Slots remain occupied after caller timeouts/cancellation. No jobs accumulate behind them.
            assert calls == _CACHE_IO_WORKERS
        assert upstream.await_count == 64
    finally:
        release.set()
        for done in finished:
            assert await asyncio.to_thread(done.wait, 2)


def test_unusable_cached_payload_falls_back_to_exa(setup_cache, monkeypatch):
    server, upstream, _ = setup_cache
    monkeypatch.setattr(server._cache, "get", lambda *_: ({"not": "an Exa envelope"}, "exact"))
    with client(server) as http:
        result = http.post("/mcp", json=payload())
        assert result.status_code == 200 and result.headers["X-Exa-Cache"] == "miss"
        assert result.json()["result"] == RESULT
    upstream.assert_awaited_once()


def test_endpoint_identity_is_part_of_the_cache_key(setup_cache):
    server, upstream, _ = setup_cache
    with client(server) as http:
        assert http.post("/mcp", json=payload()).headers["X-Exa-Cache"] == "miss"
    another = make_server(server.config.exa_cache_root, exa_upstream_url="https://other.example/mcp")
    with client(another) as http:
        assert http.post("/mcp", json=payload()).headers["X-Exa-Cache"] == "miss"
    assert upstream.await_count == 2
