# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded renewal recovery using the server's confirmed expiration, not a guessed TTL."""

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable


LOGGER = logging.getLogger(__name__)


async def renew_until_cancelled(
    *,
    renew: Callable[[], Awaitable[None]],
    expiration: Callable[[], Awaitable[float]],
    retryable: Callable[[Exception], bool],
    interval_s: float,
    recovery_s: float,
    margin_s: float = 60,
    clock: Callable[[], float] = time.monotonic,
    wall_clock: Callable[[], float] = time.time,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    next_interval: Callable[[], float] | None = None,
    retry_jitter: Callable[[float], float] = lambda delay: delay,
) -> None:
    """Retry transient failures only while the last confirmed expiration remains safe.

    Read back after ambiguous writes. Cancellation is never caught, and neither
    a successful HTTP write nor an unavailable readback advances the deadline.
    The initial read must succeed: inventing an expiration could keep using an
    already expired sandbox. Callers retain the existing fail-closed behavior.
    """
    confirmed = await expiration()
    if not math.isfinite(confirmed):
        raise ValueError("Sandbox expiration must be finite")
    safe_until = clock() + confirmed - wall_clock() - margin_s
    failed_since = None
    delay = interval_s if next_interval is None else next_interval()
    while True:
        remaining = safe_until - clock()
        if failed_since is not None:
            remaining = min(remaining, failed_since + recovery_s - clock())
        if remaining <= 0:
            raise TimeoutError("Sandbox renewal recovery exhausted before confirmed expiration")
        await sleep(min(delay if failed_since is None else retry_jitter(delay), remaining))
        if clock() >= safe_until or (failed_since is not None and clock() >= failed_since + recovery_s):
            raise TimeoutError("Sandbox renewal recovery exhausted before confirmed expiration")
        attempt_started = clock()
        deadline = min(safe_until, (attempt_started if failed_since is None else failed_since) + recovery_s)
        error = None
        try:
            async with asyncio.timeout(max(0, deadline - clock())):
                await renew()
        except Exception as exc:
            if not retryable(exc):
                raise
            error = exc
        try:
            async with asyncio.timeout(max(0, deadline - clock())):
                observed = await expiration()
            if not math.isfinite(observed):
                raise ValueError("Sandbox expiration must be finite")
            if observed < confirmed:
                raise ValueError("Sandbox expiration moved backwards; refusing stale lifetime")
            if clock() >= deadline:
                raise TimeoutError("Sandbox renewal readback exceeded recovery deadline")
            if observed > confirmed:
                confirmed = observed
                safe_until = clock() + confirmed - wall_clock() - margin_s
                failed_since = None
                delay = interval_s if next_interval is None else next_interval()
                continue
            error = error or TimeoutError("Sandbox renewal did not advance confirmed expiration")
        except Exception as exc:
            if not retryable(exc):
                raise
            error = exc
        if failed_since is None:
            failed_since = attempt_started
            delay = 5.0
        else:
            delay = min(60.0, delay * 2)
        LOGGER.warning("Sandbox renewal pending recovery; confirmed expiration=%s: %s", confirmed, error)
