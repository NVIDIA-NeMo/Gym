# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exclusive, bounded reuse of a verifier's offline sandboxes."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from secrets import token_hex
from time import monotonic
from typing import Protocol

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


class VerifierSandboxPool:
    """Keep idle verifiers for one server and provider. The server owns and stops the sandboxes."""

    def __init__(self) -> None:
        self._idle: list[VerifierSandboxUse] = []
        self._closed = False

    def close(self) -> None:
        """End checkout before the owner's shutdown sweep stops idle and active sandboxes."""
        self._closed = True
        self._idle.clear()

    @asynccontextmanager
    async def checkout(
        self, owner: _SandboxOwner, spec: SandboxSpec, *, max_uses: int
    ) -> AsyncIterator[VerifierSandboxUse]:
        """Lend a compatible idle verifier or create one. Concurrent grades get separate sandboxes."""
        if self._closed:
            raise RuntimeError("the verifier sandbox pool is closed")
        use = next(
            (entry for entry in reversed(self._idle) if entry.spec == spec and entry.max_uses == max_uses), None
        )
        if use is not None:
            # Remove before awaiting so another request cannot take the same sandbox.
            self._idle.remove(use)
            if monotonic() >= use.expires_at or owner.get(use.key) is not use.sandbox:
                await _retire(owner, use.key)
                use = None
        if use is None:
            key = f"verifier/{token_hex(16)}"
            expires_at = monotonic() + spec.ttl_s if spec.ttl_s is not None else float("inf")
            use = VerifierSandboxUse(key, await owner.create(key, spec), spec, expires_at, max_uses)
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
            else:
                await _retire(owner, use.key)


async def _retire(owner: _SandboxOwner, key: str) -> None:
    try:
        await owner.stop(key)
    except Exception:
        LOG.warning("Could not stop verifier sandbox %s; its owner will retry at shutdown", key, exc_info=True)
