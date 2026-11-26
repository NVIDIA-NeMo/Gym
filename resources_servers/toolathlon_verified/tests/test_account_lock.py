# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import time

import pytest

from resources_servers.toolathlon_verified.account_lock import AccountLock, AccountLockTimeout


@pytest.mark.asyncio
async def test_a_held_lock_blocks_another_holder_until_it_is_released(tmp_path) -> None:
    first, second = AccountLock(tmp_path, "repo"), AccountLock(tmp_path, "repo")
    await first.acquire(owner={"task": "a"}, timeout_s=1)
    assert json.loads((tmp_path / "repo" / "owner.json").read_text())["task"] == "a"
    with pytest.raises(AccountLockTimeout):
        await second.acquire(owner={"task": "b"}, timeout_s=0.05, poll_s=0.01)
    waiting = asyncio.create_task(second.acquire(owner={"task": "b"}, timeout_s=5, poll_s=0.01))
    await asyncio.sleep(0.03)
    assert not waiting.done()
    await first.release()
    await asyncio.wait_for(waiting, 5)
    assert json.loads((tmp_path / "repo" / "owner.json").read_text())["task"] == "b"
    await second.release()
    assert not (tmp_path / "repo").exists()


@pytest.mark.asyncio
async def test_locks_with_different_names_do_not_block_each_other(tmp_path) -> None:
    first, second = AccountLock(tmp_path, "repo-a"), AccountLock(tmp_path, "repo-b")
    await first.acquire(owner={}, timeout_s=1)
    await second.acquire(owner={}, timeout_s=1)
    await first.release()
    await second.release()


@pytest.mark.asyncio
async def test_a_lock_nobody_refreshed_is_taken_over(tmp_path) -> None:
    abandoned = tmp_path / "repo"
    abandoned.mkdir()
    (abandoned / "owner.json").write_text("{}")
    old = time.time() - 3600
    os.utime(abandoned, (old, old))
    lock = AccountLock(tmp_path, "repo", stale_after_s=600)
    await lock.acquire(owner={"task": "b"}, timeout_s=1)
    assert json.loads((abandoned / "owner.json").read_text())["task"] == "b"
    assert [path.name for path in tmp_path.iterdir()] == ["repo"]
    await lock.release()


@pytest.mark.asyncio
async def test_a_holder_keeps_its_lock_fresh(tmp_path) -> None:
    lock = AccountLock(tmp_path, "repo", stale_after_s=600, refresh_every_s=0.01)
    await lock.acquire(owner={}, timeout_s=1)
    old = time.time() - 3600
    os.utime(tmp_path / "repo", (old, old))
    await asyncio.sleep(0.1)
    assert time.time() - (tmp_path / "repo").stat().st_mtime < 60
    await lock.release()


@pytest.mark.asyncio
async def test_releasing_a_lock_that_was_never_acquired_leaves_the_holder_alone(tmp_path) -> None:
    holder, other = AccountLock(tmp_path, "repo"), AccountLock(tmp_path, "repo")
    await holder.acquire(owner={}, timeout_s=1)
    await other.release()
    assert (tmp_path / "repo").is_dir()
    await holder.release()


def test_a_lock_name_must_be_one_path_segment(tmp_path) -> None:
    for name in ("", "a/b", "../a"):
        with pytest.raises(ValueError):
            AccountLock(tmp_path, name)
