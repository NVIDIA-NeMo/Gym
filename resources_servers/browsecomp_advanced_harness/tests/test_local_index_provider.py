"""Local evidence must never fall back to web providers or shared web caches."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

import resources_servers.browsecomp_advanced_harness.app as module
from nemo_gym.server_utils import SESSION_ID_KEY, ServerClient
from resources_servers.browsecomp_advanced_harness.app import (
    BrowseRequest,
    TavilySearchRequest,
    TavilySearchResourcesServer,
    TavilySearchResourcesServerConfig,
)


def config(**kwargs):
    return TavilySearchResourcesServerConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="",
        name="",
        search_provider="local_index",
        exclude_domains_file_path=str(Path(__file__).with_name("dummy_exclude_domains_file.json")),
        **kwargs,
    )


@pytest.mark.parametrize(
    "url", ["https://example.org", "http://example.org", "http://user@127.0.0.1", "http://localhost/?redirect=x"]
)
def test_reject_nonlocal_or_ambiguous_adapter_urls(url):
    with pytest.raises(ValueError):
        config(local_index_url=url)


async def test_decomposed_search_and_browse_use_only_local_adapter():
    server = TavilySearchResourcesServer(config=config(), server_client=MagicMock(spec=ServerClient))
    req = MagicMock()
    req.session = {SESSION_ID_KEY: "local-test"}
    server._cache_get_search = AsyncMock(side_effect=AssertionError("web cache used"))
    server._cache_get_extract = AsyncMock(side_effect=AssertionError("web cache used"))
    server._local_index_post = AsyncMock(
        return_value={"results": [{"id": "a", "url": "index://a", "text": "local evidence"}]}
    )
    result = await server.search(req, TavilySearchRequest(queries=["first", "second"]))
    assert "local evidence" in result.results_string
    assert server._local_index_post.await_count == 2
    metrics = server._session_id_to_metrics["local-test"]
    assert metrics.num_index_queries == 2 and metrics.num_index_search_calls == 1
    await server.browse(req, BrowseRequest(urls=["index://a"]))
    assert metrics.num_index_browse_lookups == 1
    await server.browse(req, BrowseRequest(urls=["https://example.org"]))
    assert server._local_index_post.await_count == 3
    server._cache_get_search.assert_not_awaited()
    server._cache_get_extract.assert_not_awaited()


async def test_adapter_does_not_follow_redirects_or_environment_proxies(monkeypatch):
    original = httpx.AsyncClient
    options = {}

    def make(**kwargs):
        options.update(kwargs)
        return original(
            **kwargs,
            transport=httpx.MockTransport(
                lambda request: httpx.Response(302, headers={"location": "https://example.org"})
            ),
        )

    monkeypatch.setattr(module, "AsyncClient", make)
    server = TavilySearchResourcesServer(config=config(), server_client=MagicMock(spec=ServerClient))
    with pytest.raises(httpx.HTTPStatusError):
        await server._local_index_post("/search", {"query": "q"})
    assert options["trust_env"] is False and options["follow_redirects"] is False
