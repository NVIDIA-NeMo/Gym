# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep two rollouts from changing the same objects of one account set at once.

Many Toolathlon tasks create fixed names in a shared external account (a GitHub repository, a Notion page, a
spreadsheet), and the task's own setup deletes and recreates them. Two rollouts of such a task on one account
set, whether repeats in one run or the same task in two runs, corrupt each other's state and are scored as
model failures. An account lock is a folder in a directory every such run can reach (a shared filesystem):
creating the folder takes the lock, and its holder touches it while it works. A lock that nobody has touched
for ``stale_after_s`` belonged to a run that died, and the next rollout takes it over.
"""

import asyncio
import contextlib
import json
import os
import shutil
import socket
import uuid
from pathlib import Path
from time import monotonic, time


class AccountLockTimeout(TimeoutError):
    """The lock stayed held past the caller's deadline."""


class AccountLock:
    """One named lock under ``directory``. Acquire once, release once."""

    def __init__(
        self, directory: str | Path, name: str, *, stale_after_s: float = 600, refresh_every_s: float = 60
    ) -> None:
        if not name or Path(name).name != name:
            raise ValueError(f"account lock name must be one path segment, not {name!r}")
        self.path = Path(directory) / name
        self.stale_after_s = stale_after_s
        self.refresh_every_s = refresh_every_s
        self._refresh: asyncio.Task[None] | None = None

    def _age_s(self) -> float:
        try:
            return time() - self.path.stat().st_mtime
        except FileNotFoundError:
            return 0.0

    def _try_take(self, owner: dict[str, object]) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.mkdir()
        except FileExistsError:
            if self._age_s() <= self.stale_after_s:
                return False
            # Rename before deleting, so of two rollouts that find the lock stale only one removes it.
            discarded = self.path.with_name(f"{self.path.name}.stale-{uuid.uuid4().hex}")
            with contextlib.suppress(FileNotFoundError):
                self.path.rename(discarded)
                shutil.rmtree(discarded, ignore_errors=True)
            return self._try_take(owner)
        (self.path / "owner.json").write_text(json.dumps(owner | {"host": socket.gethostname(), "pid": os.getpid()}))
        return True

    async def _keep_fresh(self) -> None:
        while True:
            await asyncio.sleep(self.refresh_every_s)
            with contextlib.suppress(OSError):
                os.utime(self.path)

    async def acquire(self, *, owner: dict[str, object], timeout_s: float, poll_s: float = 5) -> None:
        """Wait for the lock, then hold it and keep it fresh until ``release``."""
        deadline = monotonic() + timeout_s
        while not await asyncio.to_thread(self._try_take, owner):
            if monotonic() >= deadline:
                raise AccountLockTimeout(f"account lock {self.path} stayed held for {timeout_s:g}s")
            await asyncio.sleep(poll_s)
        self._refresh = asyncio.create_task(self._keep_fresh())

    async def release(self) -> None:
        """Give the lock up. Releasing a lock that was never acquired does nothing."""
        if self._refresh is None:
            return
        self._refresh.cancel()
        self._refresh = None
        await asyncio.to_thread(shutil.rmtree, self.path, True)
