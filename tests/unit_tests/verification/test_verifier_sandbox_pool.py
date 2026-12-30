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


async def _settle() -> None:
    # Let the started grades run until each one waits.
    for _ in range(50):
        await asyncio.sleep(0)


async def test_a_wakeup_that_meets_a_cancellation_passes_to_the_next_waiting_grade() -> None:
    owner = OwnedSandboxes(FakeSnapshotProvider(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)
    lent: list[str] = []

    async def grade() -> None:
        async with pool.checkout(owner, spec, max_uses=8, max_live=1) as use:
            lent.append(use.key)
            use.reusable = True

    async with pool.checkout(owner, spec, max_uses=8, max_live=1) as held:
        first, second = asyncio.create_task(grade()), asyncio.create_task(grade())
        await _settle()
        assert lent == []  # Both wait at the cap rather than start another verifier.
        held.reusable = True
    # Returning the verifier woke the first waiting grade, which is cancelled before it runs.
    first.cancel()
    await asyncio.wait_for(second, 5)
    assert lent == [held.key] and owner.keys == [held.key]
    with pytest.raises(asyncio.CancelledError):
        await first


async def test_a_grade_waiting_at_the_cap_is_served_before_a_later_one() -> None:
    owner = OwnedSandboxes(FakeSnapshotProvider(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)
    lent: list[str] = []
    returned, arrived = asyncio.Event(), asyncio.Event()

    async def grade(name: str, *, after: asyncio.Event | None = None) -> None:
        if after is not None:
            await after.wait()
        async with pool.checkout(owner, spec, max_uses=8, max_live=1) as use:
            lent.append(name)
            if name == "holder":
                await returned.wait()
            use.reusable = True

    holder = asyncio.create_task(grade("holder"))
    await _settle()
    waiting = asyncio.create_task(grade("waiting"))
    later = asyncio.create_task(grade("later", after=arrived))
    await _settle()
    # The later grade reaches the pool in the same loop step in which the holder returns the verifier.
    returned.set()
    arrived.set()
    await asyncio.wait_for(asyncio.gather(holder, waiting, later), 5)
    assert lent == ["holder", "waiting", "later"] and len(owner.keys) == 1


async def test_two_verifiers_returned_in_one_step_serve_the_woken_grade_and_the_one_behind_it() -> None:
    owner = OwnedSandboxes(FakeSnapshotProvider(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)
    lent: list[str] = []
    finish = {name: asyncio.Event() for name in ("first", "second", "woken", "later")}

    async def grade(name: str) -> None:
        async with pool.checkout(owner, spec, max_uses=8, max_live=2) as use:
            lent.append(name)
            await finish[name].wait()
            use.reusable = True

    holders = [asyncio.create_task(grade("first")), asyncio.create_task(grade("second"))]
    await _settle()
    woken = asyncio.create_task(grade("woken"))
    await _settle()
    # Both verifiers come back in one loop step, and a later grade arrives before the woken one runs.
    finish["first"].set()
    finish["second"].set()
    later = asyncio.create_task(grade("later"))
    await _settle()
    # The second verifier serves the later grade now, not once the woken grade returns its own.
    assert lent == ["first", "second", "woken", "later"]
    finish["woken"].set()
    finish["later"].set()
    await asyncio.wait_for(asyncio.gather(*holders, woken, later), 5)
    assert len(owner.keys) == 2


async def test_shutdown_wakes_grades_waiting_at_the_cap() -> None:
    owner = OwnedSandboxes(FakeSnapshotProvider(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)

    async def grade() -> None:
        async with pool.checkout(owner, spec, max_uses=8, max_live=1):
            pytest.fail("shutdown admitted another grade")

    async with pool.checkout(owner, spec, max_uses=8, max_live=1):
        waiting = asyncio.create_task(grade())
        await _settle()
        pool.close()
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(waiting, 5)


async def test_a_grade_cancelled_while_its_verifier_stops_still_stops_it_before_freeing_its_place() -> None:
    stopping, finish = asyncio.Event(), asyncio.Event()

    class SlowStop(FakeSnapshotProvider):
        async def close(self, handle: SandboxHandle) -> None:
            stopping.set()
            await finish.wait()
            await super().close(handle)

    provider = SlowStop()
    owner = OwnedSandboxes(provider, state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)

    async def masked() -> None:
        async with pool.checkout(owner, spec, max_uses=8, max_live=1):
            pass  # Not marked reusable, so the checkout stops its verifier.

    first = asyncio.create_task(masked())
    await stopping.wait()
    # asyncio.timeout cancels natively, which the owner's shield does not hold off.
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    waiting = asyncio.create_task(masked())
    await _settle()
    # The cancelled grade's verifier still counts until its stop finishes, so no second one starts.
    assert not waiting.done() and len(provider.boxes) == 1
    finish.set()
    await asyncio.wait_for(waiting, 5)
    assert owner.keys == [] and all(box["state"] == "stopped" for box in provider.boxes.values())


async def test_a_grade_that_stops_an_expired_verifier_at_the_cap_takes_the_freed_place_first() -> None:
    stopping, finish = asyncio.Event(), asyncio.Event()

    class SlowFirstStop(FakeSnapshotProvider):
        async def close(self, handle: SandboxHandle) -> None:
            if not finish.is_set():
                stopping.set()
                await finish.wait()
            await super().close(handle)

    owner = OwnedSandboxes(SlowFirstStop(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)
    lent: list[str] = []

    async def grade(name: str) -> None:
        async with pool.checkout(owner, spec, max_uses=8, max_live=1) as use:
            lent.append(name)
            use.reusable = True

    async with pool.checkout(owner, spec, max_uses=8, max_live=1) as first:
        first.reusable = True
    first.expires_at = time.monotonic() - 1
    early = asyncio.create_task(grade("early"))
    await stopping.wait()
    # A later grade arrives while the early one stops the expired verifier, and waits at the cap.
    late = asyncio.create_task(grade("late"))
    await _settle()
    finish.set()
    await asyncio.wait_for(asyncio.gather(early, late), 5)
    assert lent == ["early", "late"]


@pytest.mark.parametrize("cancelled", [False, True], ids=["failed", "cancelled"])
async def test_a_verifier_that_never_started_frees_its_place_under_the_cap(cancelled: bool) -> None:
    starting, answer = asyncio.Event(), asyncio.Event()

    class FirstStartFails(FakeSnapshotProvider):
        async def create(self, spec: SandboxSpec) -> SandboxHandle:
            if not starting.is_set():
                starting.set()
                await answer.wait()  # The owner lets a cancelled start finish before it moves on.
                raise RuntimeError("the provider could not start it")
            return await super().create(spec)

    owner = OwnedSandboxes(FirstStartFails(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)

    async def grade() -> str:
        async with pool.checkout(owner, spec, max_uses=8, max_live=1) as use:
            use.reusable = True
            return use.key

    first = asyncio.create_task(grade())
    await starting.wait()
    if cancelled:
        first.cancel()
        await asyncio.sleep(0)
    answer.set()
    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError):
        await first
    # Its place is free again: the next grade starts a verifier instead of waiting for one that never started.
    assert await asyncio.wait_for(grade(), 5) in owner.keys


async def test_grades_waiting_at_the_cap_are_served_in_arrival_order() -> None:
    owner = OwnedSandboxes(FakeSnapshotProvider(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)
    served: list[int] = []

    async def grade(index: int) -> None:
        async with pool.checkout(owner, spec, max_uses=8, max_live=1) as use:
            served.append(index)
            use.reusable = True

    async with pool.checkout(owner, spec, max_uses=8, max_live=1) as held:
        waiting = []
        for index in range(3):
            waiting.append(asyncio.create_task(grade(index)))
            await _settle()
        held.reusable = True
    await asyncio.wait_for(asyncio.gather(*waiting), 5)
    assert served == [0, 1, 2]


async def test_a_verifier_whose_stop_fails_keeps_its_place_until_a_retry_stops_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(VerifierSandboxPool, "STOP_RETRY_SECONDS", 0.01)
    failures = [RuntimeError("provider unreachable")]

    class FlakyStop(FakeSnapshotProvider):
        async def close(self, handle: SandboxHandle) -> None:
            if failures:
                raise failures.pop()
            await super().close(handle)

    owner = OwnedSandboxes(FlakyStop(), state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60)
    async with pool.checkout(owner, spec, max_uses=8, max_live=1) as first:
        pass  # Not reusable, so it is retired, and its first stop fails.
    assert owner.keys == [first.key]
    async with asyncio.timeout(5):
        async with pool.checkout(owner, spec, max_uses=8, max_live=1) as second:
            # The replacement starts only once a retry has stopped the first.
            assert owner.keys == [second.key] and not failures


async def test_a_verifier_whose_start_and_stop_fail_keeps_its_place_until_a_retry_stops_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(VerifierSandboxPool, "STOP_RETRY_SECONDS", 0.01)

    class FailedStart(FakeSnapshotProvider):
        uploads_to_fail, stops_to_fail = 1, 2

        async def upload_file(self, handle: SandboxHandle, source_path: object, target_path: str) -> None:
            if self.uploads_to_fail:
                self.uploads_to_fail -= 1
                raise RuntimeError("upload failed")

        async def close(self, handle: SandboxHandle) -> None:
            if self.stops_to_fail:
                self.stops_to_fail -= 1
                raise RuntimeError("provider unreachable")
            await super().close(handle)

    provider = FailedStart()
    owner = OwnedSandboxes(provider, state_dir=None, server_name="grader")
    pool = VerifierSandboxPool()
    spec = SandboxSpec(image="grader", ttl_s=60, files={"/check.py": "print(1)"})
    with pytest.raises(RuntimeError, match="upload failed"):
        async with pool.checkout(owner, spec, max_uses=8, max_live=1):
            pytest.fail("lent a verifier whose start failed")
    # The owner's rollback stop failed, so the sandbox still runs.
    assert len(owner.keys) == 1
    async with asyncio.timeout(5):
        async with pool.checkout(owner, spec, max_uses=8, max_live=1) as second:
            # The replacement starts only once a retry has stopped the first.
            assert owner.keys == [second.key] and not provider.stops_to_fail
