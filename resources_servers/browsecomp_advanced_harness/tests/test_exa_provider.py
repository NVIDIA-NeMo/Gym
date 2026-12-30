# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Tests for the Exa search provider in browsecomp_advanced_harness.

The Exa path mirrors the reference harness: search returns highlight snippets
INLINE (never written to pages/, even in terminal mode); browse fetches full text
via /contents and reuses the existing disk/inline formatting. exclude_domains are
honored. Per-call metering records provider + function for the cost/latency summary.
"""

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientResponseError, RequestInfo
from multidict import CIMultiDict, CIMultiDictProxy
from pytest import fixture
from yarl import URL

import resources_servers.browsecomp_advanced_harness.app as app_module
from nemo_gym.client import SESSION_ID_KEY, ServerClient
from resources_servers.browsecomp_advanced_harness.app import (
    BrowseRequest,
    ExaAIOHTTPClient,
    TavilySearchAIOHTTPClient,
    TavilySearchRequest,
    TavilySearchResourcesServer,
    TavilySearchResourcesServerConfig,
)


_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_DUMMY_EXCLUDE_DOMAINS_FILE = os.path.join(_TEST_DIR, "dummy_exclude_domains_file.json")


class TestExaProvider:
    @fixture
    def config(self) -> TavilySearchResourcesServerConfig:
        return TavilySearchResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            search_provider="exa",
            exa_api_key="test_exa_key",  # pragma: allowlist secret
            exclude_domains_file_path=_DUMMY_EXCLUDE_DOMAINS_FILE,
        )

    @fixture
    def server(self, config: TavilySearchResourcesServerConfig) -> TavilySearchResourcesServer:
        return TavilySearchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    def _req(self) -> MagicMock:
        m = MagicMock()
        m.session = {SESSION_ID_KEY: "test_session_id"}
        return m

    def _exa_server_per_session(self, ws_root: str) -> TavilySearchResourcesServer:
        config = TavilySearchResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            search_provider="exa",
            exa_api_key="test_exa_key",  # pragma: allowlist secret
            exclude_domains_file_path=_DUMMY_EXCLUDE_DOMAINS_FILE,
            workspace="per_session",
            workspace_root=ws_root,
        )
        return TavilySearchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    # ---- config validation ----

    def test_config_requires_exa_key(self) -> None:
        with pytest.raises(ValueError):
            TavilySearchResourcesServerConfig(
                host="0.0.0.0",
                port=8080,
                entrypoint="",
                name="",
                search_provider="exa",
                exclude_domains_file_path=_DUMMY_EXCLUDE_DOMAINS_FILE,
            )

    def test_config_requires_tavily_key(self) -> None:
        with pytest.raises(ValueError):
            TavilySearchResourcesServerConfig(
                host="0.0.0.0",
                port=8080,
                entrypoint="",
                name="",
                search_provider="tavily",
                exclude_domains_file_path=_DUMMY_EXCLUDE_DOMAINS_FILE,
            )

    # ---- search ----

    async def test_exa_search_highlights(self, server: TavilySearchResourcesServer) -> None:
        mock = MagicMock()
        mock.search = AsyncMock(
            return_value={
                "results": [
                    {"title": "T1", "url": "https://x.com", "highlights": ["foo", "bar"]},
                ]
            }
        )
        server._exa_clients = [mock]

        resp = await server.search(self._req(), TavilySearchRequest(queries=["who won"]))
        mock.search.assert_called_once()
        assert "[Search Query]: who won" in resp.results_string
        assert "[Title]: T1" in resp.results_string
        assert "[URL]: https://x.com" in resp.results_string
        assert "[Snippet]: foo ... bar" in resp.results_string
        # highlights-only: never the inline full-content marker
        assert "[Content]" not in resp.results_string

    async def test_exa_search_passes_exclude_domains(self, server: TavilySearchResourcesServer) -> None:
        mock = MagicMock()
        mock.search = AsyncMock(return_value={"results": []})
        server._exa_clients = [mock]

        await server.search(self._req(), TavilySearchRequest(queries=["q"]))
        _, kwargs = mock.search.call_args
        assert "blacklisteddomain.com" in (kwargs.get("exclude_domains") or [])

    async def test_exa_search_budget_drops_oversized(self, server: TavilySearchResourcesServer) -> None:
        mock = MagicMock()
        mock.search = AsyncMock(
            return_value={"results": [{"title": "BIG", "url": "https://x.com", "highlights": ["z" * 500]}]}
        )
        server._exa_clients = [mock]

        resp = await server.search(self._req(), TavilySearchRequest(queries=["q"], max_total_length=50))
        # entry exceeds the 50-char per-query budget -> dropped; only the query header remains
        assert "BIG" not in resp.results_string
        assert "[Search Query]: q" in resp.results_string

    async def test_exa_search_no_page_writes(self, tmp_path) -> None:
        server = self._exa_server_per_session(str(tmp_path))
        mock = MagicMock()
        mock.search = AsyncMock(
            return_value={"results": [{"title": "T", "url": "https://x.com", "highlights": ["hl"]}]}
        )
        server._exa_clients = [mock]

        server._get_page_writer("test_session_id")  # create the workspace
        await server.search(self._req(), TavilySearchRequest(queries=["q"]))

        pages = list((Path(tmp_path) / "test_session_id" / "pages").iterdir())
        assert pages == []  # exa search is highlights-only, never writes pages

    # ---- browse ----

    async def test_exa_browse_inline(self, server: TavilySearchResourcesServer) -> None:
        mock = MagicMock()
        mock.get_contents = AsyncMock(return_value={"results": [{"url": "https://x.com", "text": "FULL BODY TEXT"}]})
        server._exa_clients = [mock]

        resp = await server.browse(self._req(), BrowseRequest(urls=["https://x.com"]))
        mock.get_contents.assert_called_once()
        assert "[URL]: https://x.com" in resp.results_string
        assert "FULL BODY TEXT" in resp.results_string

    async def test_exa_browse_page_writer(self, tmp_path) -> None:
        server = self._exa_server_per_session(str(tmp_path))
        mock = MagicMock()
        mock.get_contents = AsyncMock(return_value={"results": [{"url": "https://x.com", "text": "PAGE CONTENT"}]})
        server._exa_clients = [mock]
        server._get_page_writer("test_session_id")

        resp = await server.browse(self._req(), BrowseRequest(urls=["https://x.com"]))
        assert "[Saved to]:" in resp.results_string
        assert "[Preview]:" in resp.results_string
        browse_files = list((Path(tmp_path) / "test_session_id" / "pages").glob("*browse*"))
        assert len(browse_files) == 1
        assert "PAGE CONTENT" in browse_files[0].read_text()

    async def test_exa_browse_excluded_urls(self, server: TavilySearchResourcesServer) -> None:
        resp = await server.browse(self._req(), BrowseRequest(urls=["https://blacklisteddomain.com/page"]))
        assert "Error: no URLs provided." in resp.results_string

    async def test_exa_browse_failure(self, server: TavilySearchResourcesServer) -> None:
        mock = MagicMock()
        mock.get_contents = AsyncMock(side_effect=Exception("exa boom"))
        server._exa_clients = [mock]

        resp = await server.browse(self._req(), BrowseRequest(urls=["https://x.com"]))
        assert "Failed to extract content" in resp.results_string

    # ---- invalid API key ----

    @staticmethod
    def _http_response(status: int, body: dict):
        r = MagicMock()
        r.status = status
        r.content.read = AsyncMock(return_value=json.dumps(body).encode())
        r.json = AsyncMock(return_value=body)
        return r

    async def test_exa_401_aborts_benchmark(self, monkeypatch) -> None:
        client = ExaAIOHTTPClient(headers={}, base_url="https://api.exa.ai", debug=False)
        fake_request = AsyncMock(return_value=self._http_response(401, {"error": "invalid key"}))
        monkeypatch.setattr(app_module, "request", fake_request)
        monkeypatch.setattr(app_module.os, "_exit", MagicMock(side_effect=SystemExit(1)))

        with pytest.raises(SystemExit):
            await client.search("q", num_results=5)
        app_module.os._exit.assert_called_once_with(77)
        fake_request.assert_awaited_once()  # no retries on auth failure

    async def test_tavily_403_aborts_benchmark(self, monkeypatch) -> None:
        client = TavilySearchAIOHTTPClient(headers={}, base_url="https://api.tavily.com", debug=False)
        fake_request = AsyncMock(return_value=self._http_response(403, {"error": "forbidden"}))
        monkeypatch.setattr(app_module, "request", fake_request)
        monkeypatch.setattr(app_module.os, "_exit", MagicMock(side_effect=SystemExit(1)))

        with pytest.raises(SystemExit):
            await client.post("/search", {"query": "q"}, 30)
        app_module.os._exit.assert_called_once_with(77)
        fake_request.assert_awaited_once()

    _EXA_REFUSAL = {
        "requestId": "r",
        "error": "Sorry, we've detected unsafe content and can't process this request.",
        "tag": "PROHIBITED_CONTENT",
    }

    @pytest.mark.parametrize(
        "body",
        [
            _EXA_REFUSAL,
            {"requestId": "r", "error": "Content was rejected by a safety policy.", "tag": "CONTENT_FILTER_ERROR"},
        ],
    )
    async def test_exa_content_refusal_fails_only_the_call(self, body: dict, monkeypatch) -> None:
        # Exa tags a 403 that refuses one request on content-safety grounds; that is not a bad key.
        client = ExaAIOHTTPClient(headers={}, base_url="https://api.exa.ai", debug=False)
        fake_request = AsyncMock(return_value=self._http_response(403, body))
        monkeypatch.setattr(app_module, "request", fake_request)
        monkeypatch.setattr(app_module.os, "_exit", MagicMock(side_effect=SystemExit(1)))

        with pytest.raises(app_module.SearchProviderRefusal, match=body["tag"]):
            await client.search("q", num_results=5)
        app_module.os._exit.assert_not_called()
        fake_request.assert_awaited_once()

    @pytest.mark.parametrize(
        "provider,status,body",
        [
            # An account-level 403 tag aborts even when its message reads like a refusal.
            ("exa", 403, {"requestId": "r", "error": "Team API access has been revoked.", "tag": "TEAM_BLOCKED"}),
            ("exa", 403, {"requestId": "r", "error": "Blocked: unsafe content policy.", "tag": "FEATURE_DISABLED"}),
            # A 402 is about the account, whatever its tag: no credits, or a key or team over its budget.
            ("exa", 402, {"requestId": "r", "error": "No credits remaining.", "tag": "NO_MORE_CREDITS"}),
            ("exa", 402, {"requestId": "r", "error": "Budget exceeded.", "tag": "API_KEY_BUDGET_EXCEEDED"}),
            # Tavily's own statuses for a spent plan and for a spent pay-as-you-go limit.
            ("tavily", 432, {"detail": {"error": "This request exceeds your plan's set usage limit."}}),
            ("tavily", 433, {"detail": {"error": "This request exceeds the pay-as-you-go limit."}}),
            # Only a 403 can be a refusal; a 401 is always a bad key.
            ("exa", 401, _EXA_REFUSAL),
            ("tavily", 401, {"detail": {"error": "Sorry, we've detected unsafe content."}}),
            # Without a tag, only the refusal wording counts; a policy-sounding account error aborts.
            ("tavily", 403, {"detail": {"error": "Account suspended for a content policy violation."}}),
        ],
    )
    async def test_auth_failure_that_is_not_a_content_refusal_aborts(
        self, provider: str, status: int, body: dict, monkeypatch
    ) -> None:
        fake_request = AsyncMock(return_value=self._http_response(status, body))
        monkeypatch.setattr(app_module, "request", fake_request)
        monkeypatch.setattr(app_module.os, "_exit", MagicMock(side_effect=SystemExit(1)))

        with pytest.raises(SystemExit):
            if provider == "exa":
                await ExaAIOHTTPClient(headers={}, debug=False).search("q", num_results=5)
            else:
                client = TavilySearchAIOHTTPClient(headers={}, base_url="https://api.tavily.com", debug=False)
                await client.post("/search", json.dumps({"query": "q"}), 30)
        app_module.os._exit.assert_called_once_with(77)
        fake_request.assert_awaited_once()

    async def test_refused_search_reaches_the_agent_as_a_failed_search(
        self, server: TavilySearchResourcesServer, monkeypatch
    ) -> None:
        # Drives the real Exa client, so the refusal must cross ExaAIOHTTPClient._post and _exa_search_one.
        fake_request = AsyncMock(return_value=self._http_response(403, self._EXA_REFUSAL))
        monkeypatch.setattr(app_module, "request", fake_request)
        monkeypatch.setattr(app_module.os, "_exit", MagicMock(side_effect=SystemExit(1)))

        result = await server.search(self._req(), TavilySearchRequest(queries=["q"]))

        assert result.results_string == f"Search failed: exa refused this request: {json.dumps(self._EXA_REFUSAL)}"
        app_module.os._exit.assert_not_called()
        fake_request.assert_awaited_once()

    @pytest.mark.parametrize("function", ["search", "browse"])
    async def test_exa_error_reply_is_a_failed_call_not_an_empty_result(
        self, function: str, server: TavilySearchResourcesServer, monkeypatch, capsys
    ) -> None:
        url = URL("https://api.exa.ai")
        response = self._http_response(400, {"requestId": "r", "error": "Invalid.", "tag": "INVALID_REQUEST_BODY"})
        response.ok = False
        response.request_info = RequestInfo(url, "POST", CIMultiDictProxy(CIMultiDict()), url)
        response.raise_for_status = MagicMock(
            side_effect=ClientResponseError(response.request_info, (), status=400, message="Bad Request")
        )
        fake_request = AsyncMock(return_value=response)
        monkeypatch.setattr(app_module, "request", fake_request)

        if function == "search":
            result = await server.search(self._req(), TavilySearchRequest(queries=["q"]))
            assert result.results_string.startswith("Search failed: 400")
        else:
            result = await server.browse(self._req(), BrowseRequest(urls=["https://x.com"]))
            assert result.results_string.startswith("Failed to extract content: 400")

        (call,) = server._session_id_to_metrics["test_session_id"].async_tavily_calls
        assert (call.function, call.status, call.num_results_offered) == (function, "error", None)
        fake_request.assert_awaited_once()
        # The agent sees only the status, so the server's log keeps Exa's reason.
        assert "INVALID_REQUEST_BODY" in capsys.readouterr().out

    @pytest.mark.parametrize("workspace", ["none", "per_session"])
    async def test_tavily_refused_search_reaches_the_agent_as_a_failed_search(
        self, workspace: str, tmp_path, monkeypatch
    ) -> None:
        # Drives the real Tavily client, so the refusal must cross tavily-python and both search helpers.
        kwargs = {}
        if workspace == "per_session":
            kwargs = {"workspace": "per_session", "workspace_root": str(tmp_path)}
        config = TavilySearchResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            search_provider="tavily",
            tavily_api_key="test_tavily_key",  # pragma: allowlist secret
            exclude_domains_file_path=_DUMMY_EXCLUDE_DOMAINS_FILE,
            **kwargs,
        )
        server = TavilySearchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        body = {"detail": {"error": "Sorry, we've detected unsafe content and can't process this request."}}
        fake_request = AsyncMock(return_value=self._http_response(403, body))
        monkeypatch.setattr(app_module, "request", fake_request)
        monkeypatch.setattr(app_module.os, "_exit", MagicMock(side_effect=SystemExit(1)))

        result = await server.search(self._req(), TavilySearchRequest(queries=["q"]))

        assert "Search failed: tavily refused this request" in result.results_string
        app_module.os._exit.assert_not_called()
        fake_request.assert_awaited_once()

    # ---- dispatch ----

    async def test_dispatch_routes_to_exa_not_tavily(self, server: TavilySearchResourcesServer) -> None:
        exa = MagicMock()
        exa.search = AsyncMock(return_value={"results": []})
        tavily = MagicMock()
        tavily.search = AsyncMock(return_value={"results": []})
        server._exa_clients = [exa]
        server._async_tavily_clients = [tavily]

        await server.search(self._req(), TavilySearchRequest(queries=["q"]))
        exa.search.assert_called_once()
        tavily.search.assert_not_called()

    # ---- metering ----

    async def test_metering_one_record_per_query(self, server: TavilySearchResourcesServer) -> None:
        mock = MagicMock()
        mock.search = AsyncMock(return_value={"results": []})
        server._exa_clients = [mock]

        await server.search(self._req(), TavilySearchRequest(queries=["q1", "q2", "q3"]))
        recs = [
            c for c in server._session_id_to_metrics["test_session_id"].async_tavily_calls if c.function == "search"
        ]
        assert len(recs) == 3
        assert all(c.provider == "exa" for c in recs)
        assert all(c.time_taken is not None for c in recs)

    async def test_metering_browse_record(self, server: TavilySearchResourcesServer) -> None:
        mock = MagicMock()
        mock.get_contents = AsyncMock(return_value={"results": [{"url": "https://x.com", "text": "t"}]})
        server._exa_clients = [mock]

        await server.browse(self._req(), BrowseRequest(urls=["https://x.com"]))
        recs = [
            c for c in server._session_id_to_metrics["test_session_id"].async_tavily_calls if c.function == "browse"
        ]
        assert len(recs) == 1
        assert recs[0].provider == "exa"

    # ---- max_results config ----

    def _server_with_max_results(self, provider: str, max_results: int) -> TavilySearchResourcesServer:
        kwargs = dict(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            search_provider=provider,
            exclude_domains_file_path=_DUMMY_EXCLUDE_DOMAINS_FILE,
            max_results=max_results,
        )
        if provider == "exa":
            kwargs["exa_api_key"] = "test_exa_key"  # pragma: allowlist secret
        else:
            kwargs["tavily_api_key"] = "test_tavily_key"  # pragma: allowlist secret
        config = TavilySearchResourcesServerConfig(**kwargs)
        return TavilySearchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    def test_max_results_config_default_is_5(self, config: TavilySearchResourcesServerConfig) -> None:
        assert config.max_results == 5

    async def test_exa_search_uses_configured_max_results(self) -> None:
        server = self._server_with_max_results("exa", 10)
        mock = MagicMock()
        mock.search = AsyncMock(return_value={"results": []})
        server._exa_clients = [mock]

        await server.search(self._req(), TavilySearchRequest(queries=["q"]))
        _, kwargs = mock.search.call_args
        assert kwargs.get("num_results") == 10

    async def test_tavily_search_uses_configured_max_results(self) -> None:
        server = self._server_with_max_results("tavily", 10)
        mock = MagicMock()
        mock.search = AsyncMock(return_value={"results": []})
        server._async_tavily_clients = [mock]

        await server.search(self._req(), TavilySearchRequest(queries=["q"]))
        _, kwargs = mock.search.call_args
        assert kwargs.get("max_results") == 10
