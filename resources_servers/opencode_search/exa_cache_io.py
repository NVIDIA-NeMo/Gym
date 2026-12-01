# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded optional disk I/O and result validation for exact-request Exa caching."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore


# Cache I/O is optional. Limit both its request budget and outstanding disk work per server process.
# A timed-out thread cannot be stopped; it retains its slot until the actual disk operation finishes.
_CACHE_IO_TIMEOUT_SECONDS = 0.25
_CACHE_IO_WORKERS = 4
_CACHE_IO_POOL = ThreadPoolExecutor(max_workers=_CACHE_IO_WORKERS, thread_name_prefix="opencode-exa-cache")
_CACHE_IO_SLOTS = BoundedSemaphore(_CACHE_IO_WORKERS)


async def cache_io(function, *args):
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


def search_result(body: str) -> dict | None:
    """Extract a successful text result from Exa's JSON or single-event SSE reply."""
    if not isinstance(body, str):
        return None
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
