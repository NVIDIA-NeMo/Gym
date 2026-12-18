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

import asyncio
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from resources_servers.toolathlon_verified.account_lock import RELEASED_MARKER, AccountLock, AccountLockTimeout


def _age(path, seconds: float = 3600) -> None:
    old = time.time() - seconds
    os.utime(path, (old, old))


def _owner(lock: AccountLock) -> dict:
    return json.loads((lock.held / "owner.json").read_text())


@pytest.mark.asyncio
async def test_a_held_lock_blocks_another_holder_until_it_is_released(tmp_path) -> None:
    first, second = AccountLock(tmp_path, "repo"), AccountLock(tmp_path, "repo")
    await first.acquire(owner={"task": "a"}, timeout_s=1)
    assert _owner(first)["task"] == "a"
    with pytest.raises(AccountLockTimeout):
        await second.acquire(owner={"task": "b"}, timeout_s=0.05, poll_s=0.01)
    waiting = asyncio.create_task(second.acquire(owner={"task": "b"}, timeout_s=5, poll_s=0.01))
    await asyncio.sleep(0.03)
    assert not waiting.done()
    await first.release()
    await asyncio.wait_for(waiting, 5)
    assert _owner(second)["task"] == "b"
    await second.release()
    third = AccountLock(tmp_path, "repo")
    await third.acquire(owner={}, timeout_s=1)
    # Folders of acquisitions before the latest released one are removed, so the lock's folder stays small.
    assert sorted(path.name for path in (tmp_path / "repo").iterdir()) == ["gen-00000002", "gen-00000003"]
    await third.release()


@pytest.mark.asyncio
async def test_locks_with_different_names_do_not_block_each_other(tmp_path) -> None:
    first, second = AccountLock(tmp_path, "repo-a"), AccountLock(tmp_path, "repo-b")
    await first.acquire(owner={}, timeout_s=1)
    await second.acquire(owner={}, timeout_s=1)
    await first.release()
    await second.release()


@pytest.mark.asyncio
async def test_a_lock_nobody_refreshed_is_taken_over(tmp_path) -> None:
    dead = AccountLock(tmp_path, "repo", refresh_every_s=3600)
    await dead.acquire(owner={"task": "a"}, timeout_s=1)
    _age(dead.held)
    lock = AccountLock(tmp_path, "repo", stale_after_s=600)
    await lock.acquire(owner={"task": "b"}, timeout_s=1)
    assert _owner(lock)["task"] == "b"
    await lock.release()
    await dead.release()


def test_of_two_rollouts_that_find_the_lock_stale_only_one_takes_it(tmp_path) -> None:
    """Both contenders have seen the stale lock before either acts, which is where a takeover can go wrong."""
    stale = tmp_path / "repo" / "gen-00000001"
    stale.mkdir(parents=True)
    _age(stale)
    both_listed = threading.Barrier(2, timeout=10)

    class Contender(AccountLock):
        listed = threading.local()

        def _generations(self) -> list[int]:
            generations = super()._generations()
            if not getattr(self.listed, "done", False):
                self.listed.done = True
                both_listed.wait()
            return generations

    contenders = [Contender(tmp_path, "repo"), Contender(tmp_path, "repo")]
    with ThreadPoolExecutor(2) as pool:
        taken = list(pool.map(lambda lock: lock._try_take({}), contenders))
    assert sorted(path is not None for path in taken) == [False, True]


@pytest.mark.asyncio
async def test_a_holder_that_was_taken_over_cannot_refresh_or_release_the_new_holders_lock(tmp_path) -> None:
    stalled = AccountLock(tmp_path, "repo", refresh_every_s=0.01)
    await stalled.acquire(owner={"task": "a"}, timeout_s=1)
    stalled._refresh.cancel()  # the holder stalls: no refresh for longer than stale_after_s
    _age(stalled.held)
    taker = AccountLock(tmp_path, "repo", refresh_every_s=3600)
    await taker.acquire(owner={"task": "b"}, timeout_s=1)

    # The stalled holder wakes up, refreshes and releases. Both act on its own acquisition only.
    stalled._refresh = asyncio.create_task(stalled._keep_fresh(stalled.held))
    _age(taker.held, 300)
    await asyncio.sleep(0.05)
    assert time.time() - taker.held.stat().st_mtime > 200
    await stalled.release()
    assert not (taker.held / RELEASED_MARKER).exists()
    with pytest.raises(AccountLockTimeout):
        await AccountLock(tmp_path, "repo").acquire(owner={}, timeout_s=0.05, poll_s=0.01)
    await taker.release()


def test_a_folder_created_from_an_outdated_listing_holds_nothing(tmp_path) -> None:
    """A contender lists the folders, stalls while others take and release the lock, then creates its folder."""
    held = AccountLock(tmp_path, "repo")

    class Outdated(AccountLock):
        calls = 0

        def _generations(self) -> list[int]:
            self.calls += 1
            if self.calls == 1:
                return []  # what the folder held before anybody took the lock
            return super()._generations()

    (tmp_path / "repo").mkdir()
    for number in (2, 3):  # others took the lock twice since; the first folder is already removed
        (tmp_path / "repo" / f"gen-{number:08d}").mkdir()
    assert Outdated(tmp_path, "repo")._try_take({}) is None
    assert sorted(path.name for path in (tmp_path / "repo").iterdir()) == ["gen-00000002", "gen-00000003"]
    assert held._try_take({}) is None


@pytest.mark.asyncio
async def test_an_acquisition_cancelled_while_it_takes_the_lock_releases_it(tmp_path) -> None:
    entered, leave = threading.Event(), threading.Event()

    class Slow(AccountLock):
        def _try_take(self, owner):
            entered.set()
            leave.wait(10)
            return super()._try_take(owner)

    slow = Slow(tmp_path, "repo")
    acquiring = asyncio.create_task(slow.acquire(owner={}, timeout_s=5))
    await asyncio.to_thread(entered.wait, 10)
    acquiring.cancel()
    with pytest.raises(asyncio.CancelledError):
        await acquiring
    leave.set()
    other = AccountLock(tmp_path, "repo")
    await other.acquire(owner={"task": "b"}, timeout_s=5, poll_s=0.01)
    await other.release()


@pytest.mark.asyncio
async def test_a_holder_keeps_its_lock_fresh(tmp_path) -> None:
    lock = AccountLock(tmp_path, "repo", stale_after_s=600, refresh_every_s=0.01)
    await lock.acquire(owner={}, timeout_s=1)
    _age(lock.held)
    await asyncio.sleep(0.1)
    assert time.time() - lock.held.stat().st_mtime < 60
    await lock.release()


@pytest.mark.asyncio
async def test_releasing_a_lock_that_was_never_acquired_leaves_the_holder_alone(tmp_path) -> None:
    holder, other = AccountLock(tmp_path, "repo"), AccountLock(tmp_path, "repo")
    await holder.acquire(owner={}, timeout_s=1)
    await other.release()
    with pytest.raises(AccountLockTimeout):
        await other.acquire(owner={}, timeout_s=0.05, poll_s=0.01)
    await holder.release()


def test_a_lock_name_must_be_one_path_segment(tmp_path) -> None:
    for name in ("", "a/b", "../a"):
        with pytest.raises(ValueError):
            AccountLock(tmp_path, name)
