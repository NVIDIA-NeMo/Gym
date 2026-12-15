# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply the source policy before BigFinance's benchmark checks and result limit."""

import aiohttp
from big_finance_harness.tools import ToolError, WebSearchTool
from big_finance_harness.tools.web_search import TAVILY_ENDPOINT

from nemo_gym.client import request
from resources_servers.sec_local_index.tdm import TdmPolicy


class FilteredWebSearchTool(WebSearchTool):
    def __init__(self, tdm: TdmPolicy, timeout_s: float):
        super().__init__(timeout_s=timeout_s)
        self.tdm = tdm

    @property
    def backend(self):
        return _FilteredBackend(super().backend, self.tdm)


class _FilteredBackend:
    def __init__(self, backend, tdm: TdmPolicy):
        self.backend = backend
        self.name = backend.name
        self.tdm = tdm

    async def search(self, query: str, max_results: int) -> list[dict]:
        if self.name != "tavily":
            return self.tdm.filter_results(await self.backend.search(query, max_results))

        # The harness's Tavily backend has no parameter for provider-side exclusions.
        response = await request(
            method="POST",
            url=TAVILY_ENDPOINT,
            headers={"Authorization": f"Bearer {self.backend.api_key}"},
            json={
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",
                "include_answer": False,
                "include_raw_content": False,
                "exclude_domains": self.tdm.exclude_domains,
            },
            timeout=aiohttp.ClientTimeout(total=self.backend.timeout_s),
            allow_redirects=False,
            _max_num_tries=3,
            _max_connection_retries=2,
        )
        async with response:
            if response.status != 200:
                raise ToolError(f"Search failed with HTTP {response.status}")
            hits = (await response.json()).get("results") or []
        return [
            {"url": item["url"], "title": item.get("title") or "", "snippet": item.get("content") or ""}
            for item in self.tdm.filter_results(hits)
        ]
