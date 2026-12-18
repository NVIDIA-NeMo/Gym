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
"""Keep two rollouts from changing the same objects of one account set at once.

Many Toolathlon tasks create fixed names in a shared external account (a GitHub repository, a Notion page, a
spreadsheet), and the task's own setup deletes and recreates them. Two rollouts of such a task on one account
set, whether repeats in one run or the same task in two runs, corrupt each other's state and are scored as
model failures. An account lock is a folder in a directory every such run can reach (a shared filesystem).

Each acquisition makes a folder of its own inside the lock's folder, numbered one above the latest
(``gen-00000001``, ``gen-00000002``, ...). The latest one holds the lock until its holder marks it released, or
stops touching it for ``stale_after_s``, which means its run died. Only creating a folder decides who holds the
lock, and a folder's name is never used twice, so a holder refreshes and releases only its own acquisition: one
that was taken over while it stalled cannot disturb the rollout that took over.
"""

import asyncio
import contextlib
import json
import os
import shutil
import socket
from pathlib import Path
from time import monotonic, time


GENERATION_PREFIX = "gen-"
RELEASED_MARKER = "released"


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
        self.held: Path | None = None
        self._refresh: asyncio.Task[None] | None = None

    def _generations(self) -> list[int]:
        numbers = []
        for entry in os.listdir(self.path):
            number = entry.removeprefix(GENERATION_PREFIX)
            if entry.startswith(GENERATION_PREFIX) and number.isdigit():
                numbers.append(int(number))
        return sorted(numbers)

    def _generation(self, number: int) -> Path:
        return self.path / f"{GENERATION_PREFIX}{number:08d}"

    def _is_free(self, generation: Path) -> bool:
        """Whether the latest acquisition was released, or its holder stopped refreshing it."""
        if (generation / RELEASED_MARKER).exists():
            return True
        return time() - generation.stat().st_mtime > self.stale_after_s

    def _try_take(self, owner: dict[str, object]) -> Path | None:
        self.path.mkdir(parents=True, exist_ok=True)
        try:
            generations = self._generations()
            if generations and not self._is_free(self._generation(generations[-1])):
                return None
            mine = self._generation(generations[-1] + 1 if generations else 1)
            # Of the rollouts that find the lock free, only one creates the next folder.
            mine.mkdir()
        except (FileExistsError, FileNotFoundError):
            return None
        (mine / "owner.json").write_text(json.dumps(owner | {"host": socket.gethostname(), "pid": os.getpid()}))
        # A rollout that listed the folders long ago may have created one that others have since passed and
        # removed. Its folder is then not the latest, and it holds nothing.
        if self._generations()[-1:] != [int(mine.name.removeprefix(GENERATION_PREFIX))]:
            shutil.rmtree(mine, ignore_errors=True)
            return None
        for number in generations[:-1]:
            shutil.rmtree(self._generation(number), ignore_errors=True)
        return mine

    @staticmethod
    def _mark_released(generation: Path) -> None:
        with contextlib.suppress(OSError):
            (generation / RELEASED_MARKER).touch()

    async def _keep_fresh(self, generation: Path) -> None:
        while True:
            await asyncio.sleep(self.refresh_every_s)
            with contextlib.suppress(OSError):
                os.utime(generation)

    async def acquire(self, *, owner: dict[str, object], timeout_s: float, poll_s: float = 5) -> None:
        """Wait for the lock, then hold it and keep it fresh until ``release``."""
        deadline = monotonic() + timeout_s
        while True:
            attempt = asyncio.ensure_future(asyncio.to_thread(self._try_take, owner))
            try:
                generation = await asyncio.shield(attempt)
            except asyncio.CancelledError:
                # The attempt runs in a thread and may still take the lock; nobody would release it.
                attempt.add_done_callback(
                    lambda done: done.exception() is None and done.result() and self._mark_released(done.result())
                )
                raise
            if generation is not None:
                break
            if monotonic() >= deadline:
                raise AccountLockTimeout(f"account lock {self.path} stayed held for {timeout_s:g}s")
            await asyncio.sleep(poll_s)
        self.held = generation
        self._refresh = asyncio.create_task(self._keep_fresh(generation))

    async def release(self) -> None:
        """Give the lock up. Releasing a lock that was never acquired does nothing."""
        if self._refresh is None or self.held is None:
            return
        self._refresh.cancel()
        self._refresh = None
        generation, self.held = self.held, None
        await asyncio.to_thread(self._mark_released, generation)
