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
"""Web search and page fetch answered by the sandbox runner itself, over Exa's request shapes.

``web_search`` and ``fetch_web_page`` call an API with the request shapes of Exa's ``/search`` and ``/contents``.
The sandbox holds no key, so the API is a keyless endpoint the sandbox can reach, such as a search proxy that adds
the key, or a resources server route that does. A guard refuses queries and URLs that match a blocked pattern, URL
substring or site, and drops the search results that do. Replies have the shape of the GDPval resources server's
tools.

The sandbox has no Gym, so this module imports only what the runner's runtime has.
"""

from __future__ import annotations

import re
from html import escape
from typing import Any, Iterable, Optional
from urllib.parse import unquote, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field


class WebToolsSettings(BaseModel):
    """How the runner answers ``web_search`` and ``fetch_web_page``."""

    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(
        description=(
            "The API the tools call, with Exa's /search and /contents routes and no key. A path that starts with / "
            "is on the resources server the session's tool access names, called with that access."
        )
    )
    num_results: int = Field(default=5, ge=1, le=100)
    search_type: str = "auto"
    # Exa's per-page text limit for fetch_web_page.
    max_characters: int = Field(default=40_000, ge=1, le=2_000_000)
    # Sent with every search, and refused by fetch_web_page with their subdomains.
    exclude_domains: list[str] = Field(default_factory=list)
    # Case-insensitive regexes refused in a query or URL and dropped from search results.
    blocked_patterns: list[str] = Field(default_factory=list)
    # Lower-case substrings refused anywhere in a URL.
    blocked_url_substrings: list[str] = Field(default_factory=list)
    blocked_message: str = "blocked: this cannot be looked up during the evaluation"
    # Replies longer than this keep their start and end.
    max_output_chars: int = Field(default=40_000, ge=1)
    timeout_s: float = Field(default=180, gt=0)
    search_tool: str = "web_search"
    fetch_tool: str = "fetch_web_page"
    # What the model reads for each tool the runner answers, in place of the row's own description.
    search_description: str = "Search the web. Returns top results with content snippets."
    fetch_description: str = "Fetch and extract the main text content from a web page."


class SearchArguments(BaseModel):
    query: str


class FetchArguments(BaseModel):
    url: str


def mismatched_web_tools(settings: WebToolsSettings, tools: Iterable[dict[str, Any]]) -> list[str]:
    """The request's web tools whose parameters are not the ones the runner answers.

    The runner reads only ``query`` for search and ``url`` for fetch, so a row's tool with other parameters, such as
    a date range, would lose them.
    """
    answered = {
        settings.search_tool: set(SearchArguments.model_fields),
        settings.fetch_tool: set(FetchArguments.model_fields),
    }
    return [
        tool["name"]
        for tool in tools
        if tool.get("name") in answered
        and set((tool.get("parameters") or {}).get("properties") or {}) != answered[tool["name"]]
    ]


def truncate(text: str, limit: int) -> str:
    """Keep the start and the end of a reply longer than ``limit``, as the GDPval resources server does."""
    if len(text) <= limit:
        return text
    return (
        text[: limit // 2]
        + f"\n... This content has been truncated from an original {len(text)} characters to stay below {limit} "
        "characters ...\n" + text[-limit // 2 :]
    )


def _text(value: object) -> str:
    """A reply field as text: a string as it is, anything else as no text."""
    return value if isinstance(value, str) else ""


def _highlights(value: object) -> list[str]:
    """A result's highlights that are strings; a field that is not a list has none."""
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _results(data: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The reply's results that are objects, no results when it has none, or None when ``results`` is not a list."""
    results = data.get("results")
    if results is None:
        return []
    if not isinstance(results, list):
        return None
    return [row for row in results if isinstance(row, dict)]


class WebGuard:
    """Refuse blocked queries and URLs, and drop the search results that mention them."""

    def __init__(self, patterns: Iterable[str], domains: Iterable[str] = (), url_substrings: Iterable[str] = ()):
        parts = list(patterns)
        self._pattern = re.compile("|".join(f"(?:{part})" for part in parts), re.IGNORECASE) if parts else None
        self._domains = [domain.lower().rstrip(".") for domain in domains]
        self._url_substrings = [substring.lower() for substring in url_substrings]

    def blocks(self, text: str) -> bool:
        return self._pattern is not None and self._pattern.search(text) is not None

    def blocks_url(self, url: str) -> bool:
        """Whether the URL matches a pattern or substring, decoded or not, or is on an excluded site."""
        decoded = unquote(url)
        if self.blocks(url) or self.blocks(decoded):
            return True
        lowered = (url + " " + decoded).lower()
        if any(substring in lowered for substring in self._url_substrings):
            return True
        try:
            host = (urlsplit(url).hostname or "").rstrip(".")
        except ValueError:
            return True
        return any(host == domain or host.endswith("." + domain) for domain in self._domains)

    def keeps(self, result: dict[str, Any]) -> bool:
        if self.blocks_url(_text(result.get("url"))):
            return False
        texts = [_text(result.get(key)) for key in ("title", "text", "summary")] + _highlights(
            result.get("highlights")
        )
        return not any(self.blocks(text) for text in texts if text)


class WebTools:
    """``web_search`` and ``fetch_web_page`` over an Exa-compatible API. Both return the reply text and never raise."""

    def __init__(self, settings: WebToolsSettings, client: httpx.AsyncClient, base_url: str) -> None:
        self._settings = settings
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._guard = WebGuard(settings.blocked_patterns, settings.exclude_domains, settings.blocked_url_substrings)

    async def _post(self, route: str, body: dict[str, Any]) -> tuple[Optional[dict[str, Any]], str]:
        """The API's JSON reply, or None and why it failed, without the API's address, which differs by deployment."""
        try:
            response = await self._client.post(f"{self._base_url}{route}", json=body, timeout=self._settings.timeout_s)
        except httpx.HTTPError as error:
            return None, f"no response ({type(error).__name__})"
        if response.status_code != 200:
            return None, f"HTTP {response.status_code}"
        try:
            data = response.json()
        except ValueError:
            return None, "a reply that is not JSON"
        return (data, "") if isinstance(data, dict) else (None, "a reply that is not a JSON object")

    async def search(self, query: str) -> str:
        settings = self._settings
        if self._guard.blocks(query):
            return f"<error>{escape(settings.blocked_message)}</error>"
        body = {
            "query": query,
            "numResults": settings.num_results,
            "type": settings.search_type,
            "contents": {"highlights": True},
            **({"excludeDomains": settings.exclude_domains} if settings.exclude_domains else {}),
        }
        data, failure = await self._post("/search", body)
        if data is None:
            return f"<error>search failed: {failure}</error>"
        rows = _results(data)
        if rows is None:
            return "<error>search failed: a reply whose results are not a list</error>"
        results = "\n".join(
            f"<result>\n<title>{escape(_text(row.get('title')))}</title>"
            f"\n<url>{escape(_text(row.get('url')))}</url>"
            f"\n<content>{escape(' ... '.join(_highlights(row.get('highlights'))) or _text(row.get('text')))}</content>"
            "\n</result>"
            for row in rows
            if self._guard.keeps(row)
        )
        return truncate(f"<results>\n{results}\n</results>", settings.max_output_chars)

    async def fetch(self, url: str) -> str:
        settings = self._settings
        if self._guard.blocks_url(url):
            return f"<web_fetch><url>{url}</url><error>{escape(settings.blocked_message)}</error></web_fetch>"
        data, failure = await self._post(
            "/contents", {"urls": [url], "text": {"maxCharacters": settings.max_characters}}
        )
        if data is None:
            return f"<web_fetch><url>{url}</url><error>page fetch failed: {failure}</error></web_fetch>"
        rows = _results(data)
        if rows is None:
            return f"<web_fetch><url>{url}</url><error>page fetch failed: a reply whose results are not a list</error></web_fetch>"
        pages = [row for row in rows if _text(row.get("text"))]
        if not pages:
            return f"<web_fetch><url>{url}</url><error>no readable text was returned for this page</error></web_fetch>"
        # A redirect can end on another page, which the guard checks too.
        if self._guard.blocks_url(_text(pages[0].get("url"))):
            return f"<web_fetch><url>{url}</url><error>{escape(settings.blocked_message)}</error></web_fetch>"
        body = truncate(pages[0]["text"], settings.max_output_chars)
        return f"<web_fetch><url>{url}</url><body>{body}</body></web_fetch>"
