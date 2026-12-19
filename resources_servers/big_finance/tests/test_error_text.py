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
"""Public tool responses must not disclose credential query values on failures."""

import asyncio
import logging
import subprocess
import sys
from collections.abc import AsyncIterator
from time import process_time
from unittest.mock import MagicMock

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from big_finance_harness.tools import web_search
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from resources_servers.big_finance.app import BigFinanceResourcesServer, BigFinanceResourcesServerConfig


FAKE_KEY = "FAKE-KEY-123"  # pragma: allowlist secret


def _server(*, search: bool = False) -> BigFinanceResourcesServer:
    return BigFinanceResourcesServer(
        config=BigFinanceResourcesServerConfig(
            host="127.0.0.1",
            port=8080,
            entrypoint="",
            name="big_finance_test",
            web_search=search,
            serp_api_key=FAKE_KEY if search else None,
        ),
        server_client=MagicMock(spec=ServerClient),
    )


@pytest.fixture
def resources_server(monkeypatch: pytest.MonkeyPatch) -> BigFinanceResourcesServer:
    for name in ("httpx", "httpcore"):
        monkeypatch.setattr(logging.getLogger(name), "level", logging.INFO)
    monkeypatch.delenv("SERP_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    return _server()


@pytest.fixture
async def search_api(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[str, list[dict[str, str]]]]:
    received = []

    async def handle(request: web.Request) -> web.Response:
        received.append(dict(request.query))
        return web.Response(status=int(request.match_info["status"]), text="upstream failure")

    app = web.Application()
    app.router.add_get("/{status}", handle)
    # The fake endpoint is outside the resources server and would otherwise log its own request credentials.
    monkeypatch.setattr(logging.getLogger("aiohttp.access"), "disabled", True)
    async with TestServer(app) as server:
        yield str(server.make_url("/")), received


@pytest.mark.parametrize("status", [401, 429, 500])
async def test_search_api_keys_are_not_returned_or_logged(
    search_api: tuple[str, list[dict[str, str]]],
    status: int,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url, received = search_api
    monkeypatch.setattr(web_search, "SERPAPI_ENDPOINT", f"{base_url}{status}")
    for name in ("httpx", "httpcore"):
        monkeypatch.setattr(logging.getLogger(name), "level", logging.INFO)
    server = _server(search=True)
    with caplog.at_level(logging.DEBUG), TestClient(server.setup_webserver()) as client:
        response = await asyncio.to_thread(client.post, "/web_search", json={"query": "revenue"})

    assert received and all(query["api_key"] == FAKE_KEY and query["q"] == "revenue" for query in received)
    assert FAKE_KEY not in response.text
    assert FAKE_KEY not in caplog.text
    assert response.status_code == 200
    assert response.text.startswith("web_search failed:")
    assert f"'{status} " in response.text
    assert "api_key=****&q=revenue" in response.text
    assert response.headers["x-nemo-gym-tool-error"] == "true"


@pytest.mark.parametrize(
    "location,masked_location",
    [
        ("/next?api_key=FAKE-REDIRECT-SECRET&q=revenue", "/next?api_key=****&q=revenue"),
        ("//search.invalid/next?token=FAKE-REDIRECT-SECRET&q=revenue", "//search.invalid/next?token=****&q=revenue"),
        ("?apikey=FAKE-REDIRECT-SECRET&q=revenue", "?apikey=****&q=revenue"),
        ("next?api_%6Bey=FAKE-REDIRECT-SECRET's-tail&q=revenue", "next?api_%6Bey=****&q=revenue"),
        ("../next?q=revenue&page=2", "../next?q=revenue&page=2"),
    ],
)
async def test_search_redirect_errors_mask_relative_location_credentials(
    location: str,
    masked_location: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received = []

    async def redirect(request: web.Request) -> web.Response:
        received.append(dict(request.query))
        return web.Response(status=302, headers={"Location": location})

    async def success(request: web.Request) -> web.Response:
        received.append(dict(request.query))
        return web.json_response(
            {
                "organic_results": [
                    {"title": "Annual report", "link": "https://example.org/report", "snippet": "Revenue"}
                ]
            }
        )

    app = web.Application()
    app.router.add_get("/search", redirect)
    app.router.add_get("/success", success)
    monkeypatch.setattr(logging.getLogger("aiohttp.access"), "disabled", True)
    async with TestServer(app) as upstream:
        search_url = str(upstream.make_url("/search"))
        monkeypatch.setattr(web_search, "SERPAPI_ENDPOINT", search_url)
        with TestClient(_server(search=True).setup_webserver()) as client:
            response = await asyncio.to_thread(client.post, "/web_search", json={"query": "revenue"})
            monkeypatch.setattr(web_search, "SERPAPI_ENDPOINT", str(upstream.make_url("/success")))
            normal = await asyncio.to_thread(client.post, "/web_search", json={"query": "revenue"})

    assert received and all(query["api_key"] == FAKE_KEY and query["q"] == "revenue" for query in received)
    assert FAKE_KEY not in response.text
    assert "FAKE-REDIRECT-SECRET" not in response.text
    assert "'s-tail" not in response.text
    assert response.text == (
        f"web_search failed: Redirect response '302 Found' for url '{search_url}"
        "?api_key=****&q=revenue&num=15&engine=google'\n"
        f"Redirect location: '{masked_location}'\n"
        "For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/302"
    )
    assert response.status_code == 200
    assert response.headers["x-nemo-gym-tool-error"] == "true"
    assert normal.json() == {
        "backend": "serpapi",
        "query": "revenue",
        "results": [{"title": "Annual report", "url": "https://example.org/report", "snippet": "Revenue"}],
    }
    assert normal.headers["x-nemo-gym-tool-error"] == "false"


def test_unexpected_search_error_does_not_return_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []

    async def failed_send(_client: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        requests.append(request)
        raise ValueError(f"unusable upstream response for url '{request.url}'")

    # Substitute only the outbound network boundary, retaining the real search tool and request construction.
    monkeypatch.setattr(httpx.AsyncClient, "send", failed_send)
    with TestClient(_server(search=True).setup_webserver()) as client:
        response = client.post("/web_search", json={"query": "revenue"})
    assert requests and requests[0].url.params["api_key"] == FAKE_KEY
    assert FAKE_KEY not in response.text
    assert response.text.startswith("unexpected tool error: ValueError:")
    assert "api_key=****&q=revenue" in response.text
    assert response.headers["x-nemo-gym-tool-error"] == "true"


async def test_fetch_http_error_without_secret_parameters_is_unchanged(
    search_api: tuple[str, list[dict[str, str]]],
    resources_server: BigFinanceResourcesServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url, _ = search_api
    monkeypatch.setenv("BFH_ALLOW_INTERNAL_FETCH", "1")
    url = f"{base_url}404?q=10-K"
    async with httpx.AsyncClient() as upstream:
        failure = await upstream.get(url)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        failure.raise_for_status()
    with TestClient(resources_server.setup_webserver()) as client:
        response = await asyncio.to_thread(client.post, "/fetch_url", json={"url": url})
    assert response.text == f"fetch_url failed: {raised.value}"
    assert response.headers["x-nemo-gym-tool-error"] == "true"


@pytest.mark.parametrize(
    "query,expected",
    [
        ("token=T&q=1", "token=****&q=1"),
        ("api_key=", "api_key=****"),
        ("api_key=*&page=2", "api_key=****&page=2"),
        ("q=1&apikey=K&serpapi_key=OTHER", "q=1&apikey=****&serpapi_key=****"),
        ("q=10-K&page=2", "q=10-K&page=2"),
        ("q=raw nonsecret<value&page=2", "q=raw nonsecret<value&page=2"),
    ],
)
def test_rejected_fetch_url_preserves_nonsecret_parameters(
    query: str,
    expected: str,
    resources_server: BigFinanceResourcesServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BFH_ALLOW_INTERNAL_FETCH", raising=False)
    with TestClient(resources_server.setup_webserver()) as client:
        response = client.post("/fetch_url", json={"url": f"http://127.0.0.1/?{query}"})
    assert response.text == (
        f"fetch_url refuses to fetch 'http://127.0.0.1/?{expected}': resolved address 127.0.0.1 "
        "is in a private/loopback/link-local range"
    )
    assert response.headers["x-nemo-gym-tool-error"] == "true"


def test_import_preserves_http_client_log_levels() -> None:
    code = """
import logging
for name in ("httpx", "httpcore"):
    logging.getLogger(name).setLevel(logging.INFO)
import resources_servers.big_finance.app
for name in ("httpx", "httpcore"):
    assert logging.getLogger(name).level == logging.INFO, name
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, errors="replace")


@pytest.mark.parametrize("parameter,key", [("api_%6Bey", FAKE_KEY), ("api_key", "FAKE-PREFIX'sensitive-tail")])
async def test_fetch_redirect_errors_mask_complete_query_values(
    parameter: str,
    key: str,
    resources_server: BigFinanceResourcesServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BFH_ALLOW_INTERNAL_FETCH", "1")
    monkeypatch.setattr(logging.getLogger("aiohttp.access"), "disabled", True)
    received = []

    async def redirect(request: web.Request) -> web.Response:
        return web.Response(status=302, headers={"Location": f"/failed?q=revenue&{parameter}={key}"})

    async def failed(request: web.Request) -> web.Response:
        received.append(dict(request.query))
        return web.Response(status=401, text="denied")

    async def success(request: web.Request) -> web.Response:
        return web.Response(text="revenue is 123")

    app = web.Application()
    app.router.add_get("/redirect", redirect)
    app.router.add_get("/failed", failed)
    app.router.add_get("/success", success)
    async with TestServer(app) as upstream:
        with TestClient(resources_server.setup_webserver()) as client:
            response = await asyncio.to_thread(
                client.post, "/fetch_url", json={"url": str(upstream.make_url("/redirect"))}
            )
            normal = await asyncio.to_thread(
                client.post, "/fetch_url", json={"url": str(upstream.make_url("/success"))}
            )
    assert received and all(query == {"q": "revenue", "api_key": key} for query in received)
    assert key not in response.text
    assert "sensitive-tail" not in response.text
    assert "401 Unauthorized" in response.text
    assert f"q=revenue&{parameter}=****" in response.text
    assert response.headers["x-nemo-gym-tool-error"] == "true"
    assert normal.text == "revenue is 123"
    assert normal.headers["x-nemo-gym-tool-error"] == "false"


def test_rejected_fetch_url_handles_long_query_without_delay(
    resources_server: BigFinanceResourcesServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BFH_ALLOW_INTERNAL_FETCH", raising=False)
    url = "http://127.0.0.1/?" + "?" * 32_000
    with TestClient(resources_server.setup_webserver()) as client:
        started = process_time()
        response = client.post("/fetch_url", json={"url": url})
        cpu_seconds = process_time() - started
    assert response.headers["x-nemo-gym-tool-error"] == "true"
    assert "private/loopback/link-local" in response.text
    assert url in response.text
    # No I/O or retries occur: this URL is rejected locally. Allow a wide margin above the linear scan's few ms.
    assert cpu_seconds < 0.5


@pytest.mark.parametrize(
    "value",
    [
        "FAKE PREFIX-SENSITIVE",
        "FAKE<ANGLE-SENSITIVE",
        "FAKE>ANGLE-SENSITIVE",
        "FAKE\tTAB-SENSITIVE",
        'FAKE"DOUBLE-SENSITIVE',
        "FAKE' SINGLE-SENSITIVE",
        "FAKE' \"BOTH-SENSITIVE",
    ],
)
def test_rejected_fetch_url_masks_the_complete_raw_query_value(
    resources_server: BigFinanceResourcesServer,
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.delenv("BFH_ALLOW_INTERNAL_FETCH", raising=False)
    url = f"http://127.0.0.1/?q=revenue&api_key={value}&page=2"
    with TestClient(resources_server.setup_webserver()) as client:
        response = client.post("/fetch_url", json={"url": url})
    assert response.status_code == 200
    assert response.headers["x-nemo-gym-tool-error"] == "true"
    assert "SENSITIVE" not in response.text
    assert "FAKE" not in response.text
    assert "q=revenue&api_key=****&page=2" in response.text
    assert "private/loopback/link-local" in response.text
