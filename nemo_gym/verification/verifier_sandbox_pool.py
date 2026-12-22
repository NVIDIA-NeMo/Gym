# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exclusive, bounded reuse of a verifier's offline sandboxes."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from secrets import token_hex
from time import monotonic
from typing import Any, Protocol

from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SandboxSpec


LOG = logging.getLogger(__name__)


class _SandboxOwner(Protocol):
    async def create(self, key: str, spec: SandboxSpec) -> AsyncSandbox: ...
    def get(self, key: str) -> AsyncSandbox | None: ...
    async def stop(self, key: str) -> None: ...


@dataclass
class VerifierSandboxUse:
    """One exclusive checkout. Mark it reusable only after grading and cleanup succeed."""

    key: str
    sandbox: AsyncSandbox
    spec: SandboxSpec
    expires_at: float
    max_uses: int
    uses: int = 0
    reusable: bool = False


# The verifiers that can stand in for each other: the same sandbox spec and use limit.
_Kind = tuple[SandboxSpec, int]


class VerifierSandboxPool:
    """Keep idle verifiers for one server and provider. The server owns and stops the sandboxes.

    A verifier is live from the moment its sandbox starts until it is stopped, whether lent or idle. A checkout that
    names ``max_live`` waits while that many verifiers of its kind are live, until one is returned or stopped. Waiting
    checkouts are served in arrival order: a later one never takes the verifier returned to an earlier one. A verifier
    whose stop failed stays live, and its stop is tried again until it succeeds or the pool closes.
    """

    # The wait before a failed stop is tried again, doubled after each failure up to a minute.
    STOP_RETRY_SECONDS = 1.0

    def __init__(self) -> None:
        self._idle: list[VerifierSandboxUse] = []
        self._live: list[_Kind] = []
        self._waiters: list[tuple[_Kind, asyncio.Future[None]]] = []
        # Stops that no checkout awaits: a cancelled caller's, a failed start's, and the retries of failed ones.
        self._pending_stops: set[asyncio.Future[Any]] = set()
        self._closed = False

    def close(self) -> None:
        """End checkout before the owner's shutdown sweep stops idle and active sandboxes."""
        self._closed = True
        self._idle.clear()
        for _, waiter in self._waiters:
            if not waiter.done():
                waiter.set_result(None)
        # The owner's shutdown sweep stops the sandboxes whose stops failed.
        for stop in self._pending_stops:
            stop.cancel()

    @asynccontextmanager
    async def checkout(
        self, owner: _SandboxOwner, spec: SandboxSpec, *, max_uses: int, max_live: int | None = None
    ) -> AsyncIterator[VerifierSandboxUse]:
        """Lend a compatible idle verifier or create one.

        Concurrent grades get separate sandboxes, at most ``max_live`` of a kind at once when it is set.
        """
        kind = (spec, max_uses)
        use = await self._take(owner, kind, max_live)
        use.uses += 1
        use.reusable = False
        try:
            # Shutdown may have begun while the provider was starting this sandbox.
            if self._closed:
                raise RuntimeError("the verifier sandbox pool is closed")
            yield use
        except BaseException:
            use.reusable = False
            raise
        finally:
            if use.reusable and use.uses < max_uses and not self._closed and monotonic() < use.expires_at:
                self._idle.append(use)
                self._wake(kind)
            else:
                await self._retire_use(owner, use)

    async def _take(self, owner: _SandboxOwner, kind: _Kind, max_live: int | None) -> VerifierSandboxUse:
        spec, max_uses = kind
        # A new checkout lines up behind those already waiting, including one woken for a returned verifier that has
        # not run yet. Once woken, a checkout that finds nothing to take waits again at the front of the line.
        arriving = True
        while True:
            if self._closed:
                raise RuntimeError("the verifier sandbox pool is closed")
            behind = arriving and max_live is not None and any(waiting == kind for waiting, _ in self._waiters)
            if not behind:
                use = next((entry for entry in reversed(self._idle) if (entry.spec, entry.max_uses) == kind), None)
                if use is not None:
                    # Remove before awaiting so another request cannot take the same sandbox.
                    self._idle.remove(use)
                    if monotonic() < use.expires_at and owner.get(use.key) is use.sandbox:
                        self._pass_on(kind, max_live)
                        return use
                    await self._retire_use(owner, use)
                    arriving = False
                    continue
                if max_live is None or self._live.count(kind) < max_live:
                    break
            await self._wait(kind, front=not arriving)
            arriving = False
        # Live while the provider starts it, so concurrent checkouts cannot pass the cap.
        self._live.append(kind)
        self._pass_on(kind, max_live)
        key = f"verifier/{token_hex(16)}"
        expires_at = monotonic() + spec.ttl_s if spec.ttl_s is not None else float("inf")
        try:
            sandbox = await owner.create(key, spec)
        except BaseException:
            # A start that fails after the provider made the sandbox leaves it tracked if the owner's stop failed too.
            # It keeps its place until a stop succeeds; a stop of a key without a sandbox frees the place at once.
            self._keep(asyncio.ensure_future(_stop(owner, key))).add_done_callback(
                lambda done: self._after_stop(owner, key, kind, done)
            )
            raise
        return VerifierSandboxUse(key, sandbox, spec, expires_at, max_uses)

    async def _wait(self, kind: _Kind, *, front: bool = False) -> None:
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        entry = (kind, waiter)
        if front:
            self._waiters.insert(0, entry)
        else:
            self._waiters.append(entry)
        try:
            await waiter
        except BaseException:
            self._waiters = [other for other in self._waiters if other is not entry]
            # A wakeup that arrived together with the cancellation belongs to the next checkout of this kind.
            if waiter.done() and not waiter.cancelled():
                self._wake(kind)
            raise
        self._waiters = [other for other in self._waiters if other is not entry]

    def _wake(self, kind: _Kind) -> None:
        """Wake the longest-waiting checkout of ``kind``, which takes the idle verifier or the free place."""
        for waiting, waiter in self._waiters:
            if waiting == kind and not waiter.done():
                waiter.set_result(None)
                return

    def _pass_on(self, kind: _Kind, max_live: int | None) -> None:
        """Wake the next waiting checkout if more is free than the checkouts woken ahead of it will take.

        Two verifiers can come back in one loop step while one checkout waits: the second wakes nobody, and a checkout
        that arrives before the woken one runs lines up behind it, so without this the second would sit unused.
        """
        if max_live is None:
            return
        free = max_live - self._live.count(kind) + sum((entry.spec, entry.max_uses) == kind for entry in self._idle)
        for waiting, waiter in self._waiters:
            if free <= 0:
                return
            if waiting == kind:
                if not waiter.done():
                    waiter.set_result(None)
                    return
                free -= 1

    def _release(self, kind: _Kind) -> None:
        self._live.remove(kind)
        self._wake(kind)

    async def _retire_use(self, owner: _SandboxOwner, use: VerifierSandboxUse) -> None:
        # A native cancellation (asyncio.timeout) passes the owner's shield and would cut the provider's stop short,
        # leaving the container running after its place was freed. The stop finishes in its own task, and a cancelled
        # caller's place is freed only once it has.
        kind = (use.spec, use.max_uses)
        stop = asyncio.ensure_future(_stop(owner, use.key))
        try:
            await asyncio.shield(stop)
        except BaseException:
            self._keep(stop).add_done_callback(lambda done: self._after_stop(owner, use.key, kind, done))
            raise
        # Settled here rather than in a callback, so a checkout that stopped an expired verifier takes the place before
        # a later one.
        self._after_stop(owner, use.key, kind, stop)

    def _after_stop(self, owner: _SandboxOwner, key: str, kind: _Kind, stop: asyncio.Future[bool]) -> None:
        """Free a stopped verifier's place, or keep it taken while the stop is tried again."""
        if self._closed or (not stop.cancelled() and stop.exception() is None and stop.result()):
            self._release(kind)
            return
        self._keep(asyncio.ensure_future(self._stop_again(owner, key, kind)))

    def _keep(self, stop: asyncio.Future[Any]) -> asyncio.Future[Any]:
        """Hold a stop no checkout awaits until it ends, so it is not collected while it runs."""
        self._pending_stops.add(stop)
        stop.add_done_callback(self._pending_stops.discard)
        return stop

    async def _stop_again(self, owner: _SandboxOwner, key: str, kind: _Kind) -> None:
        delay = self.STOP_RETRY_SECONDS
        try:
            while not self._closed:
                await asyncio.sleep(delay)
                if await _stop(owner, key):
                    return
                delay = min(2 * delay, 60.0)
        finally:
            self._release(kind)


async def _stop(owner: _SandboxOwner, key: str) -> bool:
    """Stop a verifier's sandbox. A failed stop leaves the owner tracking it, so it can be tried again."""
    try:
        await owner.stop(key)
    except Exception:
        LOG.warning("Could not stop verifier sandbox %s; trying again before its place is reused", key, exc_info=True)
        return False
    return True
