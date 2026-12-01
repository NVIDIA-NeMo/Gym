# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Store successful sandbox WebFetch results without fetching URLs on the Gym host."""

import asyncio
import hashlib
import json
import logging
import time
from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import JSONResponse

from resources_servers.opencode_multimodal_benchmarks.agentx_exa_cache import AgentXExaCacheConfig
from resources_servers.opencode_search.exa_cache import ExaCache


logger = logging.getLogger(__name__)
MAX_ENTRY_BYTES = 8 * 1024 * 1024  # Includes base64 encoding of native WebFetch's 5 MiB image limit.


class AgentXWebFetchCache:
    def __init__(self, config: AgentXExaCacheConfig):
        self.ttl = config.webfetch_ttl_seconds
        self.store = ExaCache(
            str(config.root / "agentx-webfetch-v1"), provider="webfetch", fuzzy_threshold=2, use_tavily=False
        )

    async def call(self, incoming: Request) -> JSONResponse:
        try:
            chunks = bytearray()
            async for chunk in incoming.stream():
                chunks.extend(chunk)
                if len(chunks) > MAX_ENTRY_BYTES:
                    return JSONResponse({"error": "Cache entry too large"}, status_code=413)
            body = json.loads(chunks)
            url = body["url"]
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("Expected a public HTTP URL without credentials")
            fmt = body["format"]
            operation = body["operation"]
            if fmt not in ("text", "markdown", "html") or operation not in ("get", "put"):
                raise ValueError("Invalid cache operation")
            key = hashlib.sha256(json.dumps([url, fmt]).encode()).hexdigest()
            if operation == "put":
                result = body["result"]
                if (
                    not isinstance(result, dict)
                    or not isinstance(result.get("output"), str)
                    or not isinstance(result.get("title"), str)
                    or result.get("metadata") != {}
                    or set(result) - {"output", "title", "metadata", "attachments"}
                ):
                    raise ValueError("Expected an untruncated WebFetch result")
                for attachment in result.get("attachments", []):
                    if (
                        attachment.get("type") != "file"
                        or attachment.get("mime") not in ("image/png", "image/jpeg", "image/gif", "image/webp")
                        or not attachment.get("url", "").startswith(f"data:{attachment['mime']};base64,")
                    ):
                        raise ValueError("Expected an inline image")
        except (ValueError, KeyError, TypeError, AttributeError, UnicodeError):
            return JSONResponse({"error": "Invalid WebFetch cache request"}, status_code=400)

        try:
            if operation == "put":
                await asyncio.to_thread(self.store.put, "browse", key, {"created_at": time.time(), "result": result})
                return JSONResponse({"stored": True})
            cached, _ = await asyncio.to_thread(self.store.get, "browse", key)
            if isinstance(cached, dict) and 0 <= time.time() - cached.get("created_at", 0) < self.ttl:
                return JSONResponse({"hit": True, "result": cached["result"]})
        except Exception as error:
            logger.warning("Agent-X WebFetch cache unavailable: %s", type(error).__name__)
        return JSONResponse({"hit": False})
