# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import time

import pytest

from nemo_gym.sandbox.providers.base import SandboxHandle, SandboxSpec
from nemo_gym.server_runtime.owned_sandboxes import OwnedSandboxes
from nemo_gym.verification.verifier_sandbox_pool import VerifierSandboxPool
from tests.unit_tests.server_runtime.test_checkpoint_sandbox import FakeSnapshotProvider


async def test_overlapping_verifier_checkouts_are_exclusive_and_failed_uses_are_retired() -> None:
    owner = OwnedSandboxes(FakeSnapshotProvider(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)
    async with pool.checkout(owner, spec, max_uses=8) as first:
        async with pool.checkout(owner, spec, max_uses=8) as other:
            assert other.key != first.key
            other.reusable = True
        assert owner.get(first.key) is first.sandbox
        # Simulate a masked verification by leaving this checkout unmarked.
    assert owner.get(first.key) is None
    with pytest.raises(asyncio.CancelledError):
        async with pool.checkout(owner, spec, max_uses=8) as again:
            assert (again.key, again.uses) == (other.key, 2)
            again.reusable = True
            raise asyncio.CancelledError
    assert owner.keys == []


async def test_expired_verifier_is_replaced_and_shutdown_stops_partial_batches() -> None:
    owner = OwnedSandboxes(FakeSnapshotProvider(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)
    async with pool.checkout(owner, spec, max_uses=8) as first:
        first.reusable = True
    first.expires_at = time.monotonic() - 1
    async with pool.checkout(owner, spec, max_uses=8) as second:
        assert second.key != first.key
        assert owner.get(first.key) is None
        second.reusable = True
    assert owner.keys == [second.key]
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        async with pool.checkout(owner, spec, max_uses=8):
            pytest.fail("shutdown admitted another grade")
    await owner.aclose()
    assert owner.keys == []


async def test_shutdown_during_create_retires_the_new_sandbox_before_lending_it() -> None:
    pool = VerifierSandboxPool()

    class ClosingProvider(FakeSnapshotProvider):
        async def create(self, spec: SandboxSpec) -> SandboxHandle:
            pool.close()
            return await super().create(spec)

    owner = OwnedSandboxes(ClosingProvider(), state_dir=None, server_name="grader")
    with pytest.raises(RuntimeError, match="closed"):
        async with pool.checkout(owner, SandboxSpec(image="grader", ttl_s=60), max_uses=8):
            pytest.fail("lent a sandbox after shutdown")
    assert owner.keys == []
