# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in Exa search cache for the Agent-X OpenCode pairing."""

import asyncio
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore

from aiohttp import ClientError, ClientTimeout
from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, SecretStr

from nemo_gym.client import request
from resources_servers.opencode_search.exa_cache import ExaCache


logger = logging.getLogger(__name__)

# Cache I/O is optional. Limit both its request budget and outstanding disk work per server process.
# A timed-out thread cannot be stopped; it retains its slot until the actual disk operation finishes.
_CACHE_IO_TIMEOUT_SECONDS = 0.25
_CACHE_IO_WORKERS = 4
_CACHE_IO_POOL = ThreadPoolExecutor(max_workers=_CACHE_IO_WORKERS, thread_name_prefix="agentx-exa-cache")
_CACHE_IO_SLOTS = BoundedSemaphore(_CACHE_IO_WORKERS)


async def _cache_io(function, *args):
    if not _CACHE_IO_SLOTS.acquire(blocking=False):
        return None  # Busy/stalled cache: do not enqueue more work or delay live search.
    try:
        submitted = _CACHE_IO_POOL.submit(function, *args)
    except BaseException:
        _CACHE_IO_SLOTS.release()
        raise
    submitted.add_done_callback(lambda _: _CACHE_IO_SLOTS.release())
    pending = asyncio.wrap_future(submitted)
    # Consume failures even when the caller has already timed out or disconnected.
    pending.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    return await asyncio.wait_for(asyncio.shield(pending), timeout=_CACHE_IO_TIMEOUT_SECONDS)


class AgentXExaCacheConfig(BaseModel, extra="forbid"):
    root: Path
    api_key: SecretStr = SecretStr("")
    upstream_url: str = "https://mcp.exa.ai/mcp"
    timeout_seconds: float = Field(default=25, gt=0)


def search_result(body: str) -> dict | None:
    """Extract a successful text result from Exa's JSON or single-event SSE reply."""
    candidates = (
        [body]
        if body.lstrip().startswith("{")
        else [line[5:].strip() for line in body.splitlines() if line.startswith("data:")]
    )
    for candidate in candidates:
        try:
            envelope = json.loads(candidate)
        except ValueError:
            continue
        if not isinstance(envelope, dict) or envelope.get("error") is not None:
            continue
        result = envelope.get("result")
        if not isinstance(result, dict) or result.get("isError"):
            continue
        content = result.get("content")
        if isinstance(content, list) and any(
            isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
            for item in content
        ):
            return result
    return None


class AgentXExaCache:
    def __init__(self, config: AgentXExaCacheConfig):
        self.config = config
        # Reuse the atomic disk store, but isolate full-request keys from BrowseComp's query-only keys.
        # A threshold above one disables that store's fuzzy matching; no legacy/provider substitution.
        self.store = ExaCache(str(config.root / "agentx-exa-v1"), fuzzy_threshold=2, use_tavily=False)

    async def call(self, incoming: Request) -> JSONResponse:
        try:
            body = await incoming.json()
            params = body["params"]
            args = params["arguments"]
            if (
                body.get("jsonrpc") != "2.0"
                or body.get("method") != "tools/call"
                or params.get("name") != "web_search_exa"
                or not isinstance(args.get("query"), str)
                or not args["query"].strip()
            ):
                raise ValueError("Not a search request")
        except (ValueError, KeyError, TypeError, AttributeError):
            return JSONResponse({"error": "Expected an Exa web_search_exa tool call"}, status_code=400)

        # Every argument participates, including case, result count, search type and live-crawl mode.
        key = hashlib.sha256(
            json.dumps([self.config.upstream_url, args], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        result = None
        try:
            entry = await _cache_io(self.store.get, "search", key)
            cached = entry[0] if entry is not None else None
            if isinstance(cached, dict):
                result = search_result(json.dumps({"result": cached}))
        except Exception as error:  # A cache error must not prevent a real search.
            logger.warning("Agent-X Exa cache lookup failed: %s", type(error).__name__)
        hit = result is not None
        if not hit:
            response = None
            try:
                headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
                if self.config.api_key.get_secret_value():
                    headers["x-api-key"] = self.config.api_key.get_secret_value()
                response = await request(
                    "POST",
                    self.config.upstream_url,
                    json=body,
                    headers=headers,
                    timeout=ClientTimeout(total=self.config.timeout_seconds),
                    _max_num_tries=1,
                    _max_connection_retries=0,
                )
                if response.status != 200:
                    # Do not expose upstream error bodies, which can contain credentials.
                    return JSONResponse({"error": "Exa search failed"}, status_code=response.status)
                result = search_result(await response.text())
                if result is None:
                    return JSONResponse({"error": "Exa returned no usable search result"}, status_code=502)
            except (ClientError, TimeoutError):
                return JSONResponse({"error": "Exa search transport failed"}, status_code=502)
            finally:
                if response is not None:
                    response.release()
            try:
                await _cache_io(self.store.put, "search", key, result)
            except Exception as error:
                logger.warning("Agent-X Exa cache write failed: %s", type(error).__name__)
        # Cache provider content, never the request id or filtered text. The existing plugin filters every reply.
        return JSONResponse(
            {"jsonrpc": "2.0", "id": body.get("id"), "result": result},
            headers={"X-AgentX-Exa-Cache": "hit" if hit else "miss"},
        )
