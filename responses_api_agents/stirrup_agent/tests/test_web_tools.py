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
"""The runner's web search and page fetch against a stub API with Exa's request shapes."""

import json

import httpx
import pytest

from responses_api_agents.stirrup_agent.web_tools import WebTools, WebToolsSettings, mismatched_web_tools


_BASE = "http://search.test"
_BLOCKED = "<error>blocked: this cannot be looked up during the evaluation</error>"


def _web(handler, **settings) -> tuple[WebTools, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(record))
    return WebTools(WebToolsSettings(base_url=_BASE, **settings), client, _BASE), requests


async def test_search_sends_exa_shapes_without_credentials_and_drops_blocked_results():
    results = [
        {"title": "GDP", "url": "https://stats.test/gdp", "highlights": ["growth <1%>", "by region"]},
        {"title": "Answers", "url": "https://answers.test/leaked/task", "highlights": ["the answer"]},
    ]
    web, requests = _web(
        lambda request: httpx.Response(200, json={"results": results}),
        exclude_domains=["hf.co"],
        blocked_url_substrings=["/leaked/"],
    )

    reply = await web.search("gdp by region")

    assert reply == (
        "<results>\n<result>\n<title>GDP</title>\n<url>https://stats.test/gdp</url>"
        "\n<content>growth &lt;1%&gt; ... by region</content>\n</result>\n</results>"
    )
    (request,) = requests
    assert str(request.url) == f"{_BASE}/search"
    assert json.loads(request.content) == {
        "query": "gdp by region",
        "numResults": 5,
        "type": "auto",
        "contents": {"highlights": True},
        "excludeDomains": ["hf.co"],
    }
    assert "authorization" not in request.headers
    assert "x-api-key" not in request.headers


async def test_a_blocked_query_is_refused_without_a_call():
    web, requests = _web(lambda request: httpx.Response(500), blocked_patterns=["gdpval"])

    assert await web.search("GDPval answers") == _BLOCKED
    assert requests == []


@pytest.mark.parametrize(
    ("response", "failure"),
    [(httpx.Response(429), "HTTP 429"), (httpx.Response(200, text="not json"), "a reply that is not JSON")],
)
async def test_a_failed_search_names_the_failure_but_not_the_api_address(response, failure):
    web, _ = _web(lambda request: response)

    reply = await web.search("gdp")

    assert reply == f"<error>search failed: {failure}</error>"
    assert _BASE not in reply


async def test_fetch_returns_the_page_text_and_refuses_excluded_sites_and_redirects_to_them():
    def contents(request: httpx.Request) -> httpx.Response:
        url = json.loads(request.content)["urls"][0]
        landed = "https://huggingface.co/x" if url.endswith("/moved") else url
        return httpx.Response(200, json={"results": [{"url": landed, "text": "GDP grew."}]})

    web, requests = _web(contents, exclude_domains=["huggingface.co"], max_characters=1000)

    page = "https://stats.test/gdp"
    assert await web.fetch(page) == f"<web_fetch><url>{page}</url><body>GDP grew.</body></web_fetch>"
    assert json.loads(requests[0].content) == {"urls": [page], "text": {"maxCharacters": 1000}}
    excluded = "https://docs.huggingface.co/x"
    assert await web.fetch(excluded) == f"<web_fetch><url>{excluded}</url>{_BLOCKED}</web_fetch>"
    moved = "https://stats.test/moved"
    assert await web.fetch(moved) == f"<web_fetch><url>{moved}</url>{_BLOCKED}</web_fetch>"
    # The excluded page is refused before any call, the redirect after one.
    assert len(requests) == 2


async def test_a_search_reply_whose_results_are_not_a_list_is_a_tool_error():
    web, _ = _web(lambda request: httpx.Response(200, json={"results": 1}))

    assert await web.search("gdp") == "<error>search failed: a reply whose results are not a list</error>"


async def test_search_results_keep_only_the_fields_that_are_text():
    results = [
        {"title": "GDP", "url": "https://stats.test/gdp", "highlights": [None, "grew", 3]},
        {"title": 7, "url": None, "highlights": [None], "text": {"not": "text"}},
        "not a result",
    ]
    web, _ = _web(lambda request: httpx.Response(200, json={"results": results}))

    assert await web.search("gdp") == (
        "<results>\n<result>\n<title>GDP</title>\n<url>https://stats.test/gdp</url>\n<content>grew</content>"
        "\n</result>\n<result>\n<title></title>\n<url></url>\n<content></content>\n</result>\n</results>"
    )


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ({"results": 1}, "page fetch failed: a reply whose results are not a list"),
        ({"results": [{"url": "https://stats.test/gdp", "text": 5}]}, "no readable text was returned for this page"),
    ],
)
async def test_a_malformed_fetch_reply_is_a_tool_error(reply, error):
    web, _ = _web(lambda request: httpx.Response(200, json=reply))

    page = "https://stats.test/gdp"
    assert await web.fetch(page) == f"<web_fetch><url>{page}</url><error>{error}</error></web_fetch>"


def _tool(name: str, *parameters: str) -> dict:
    return {"name": name, "parameters": {"type": "object", "properties": {p: {"type": "string"} for p in parameters}}}


def test_only_web_tools_with_exactly_the_parameters_the_runner_reads_match():
    settings = WebToolsSettings(base_url=_BASE)
    tools = [
        _tool("web_search", "query"),
        _tool("fetch_web_page", "url"),
        _tool("finish", "reason", "paths"),
    ]
    assert mismatched_web_tools(settings, tools) == []

    tools = [
        _tool("web_search", "search_query", "start_date", "end_date"),
        _tool("fetch_web_page", "url", "max_length"),
        _tool("finish", "reason"),
    ]
    assert mismatched_web_tools(settings, tools) == ["web_search", "fetch_web_page"]
