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
"""Window gate of a NOOA window session: end the activation when a watched file changed.

The sandbox worker calls ``FileWindowGate.before_call`` before every policy call. When the watched file (the
task's submission) changed since the last cut, the gate ends the current activation there: it writes
``cut-<k>.json`` with the response ids of the policy calls since the last cut, and holds the policy call until
the agent server writes ``go-<k+1>`` for the next activation. The first policy call of an episode always cuts, so
activation 1 ends before any policy call and the environment server can grade the start file.

The file is compared by size and modification time, never read. The gate decides only where activations end; the
environment server grades each cut with the trusted resources server and closes a window only when the graded
predictions changed.
"""

import asyncio
import json
import os
import stat
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from responses_api_agents.nooa_agent.gym_llm import GymModelCall


# How often a held policy call looks for the next activation's go file.
GO_POLL_SECONDS = 0.5


class WindowFiles(BaseModel):
    """Where a window session's gate writes its cuts and reads its releases, inside the sandbox."""

    model_config = ConfigDict(extra="forbid")

    directory: str
    watched_file: str


def cut_path(directory: str, index: int) -> str:
    return f"{directory}/cut-{index}.json"


def go_path(directory: str, index: int) -> str:
    return f"{directory}/go-{index}"


def file_fingerprint(path: str) -> str | None:
    """Size and modification time of a regular file; None for no file, a symlink or another file type."""
    try:
        status = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(status.st_mode):
        return None
    return f"{status.st_size}:{status.st_mtime_ns}"


class FileWindowGate:
    """Cut activations before a policy call whose watched file changed; see the module docstring."""

    _UNSET = object()

    def __init__(self, files: WindowFiles, *, poll_seconds: float = GO_POLL_SECONDS) -> None:
        self._directory = Path(files.directory)
        self._watched = files.watched_file
        self._poll_seconds = poll_seconds
        self._index = 1
        self._seen: object = self._UNSET
        self._cut_at = 0

    async def before_call(self, calls: Sequence[GymModelCall]) -> None:
        fingerprint = await asyncio.to_thread(file_fingerprint, self._watched)
        if fingerprint == self._seen:
            return
        self._seen = fingerprint
        call_ids = [call.response.id for call in calls[self._cut_at :] if call.response is not None]
        self._cut_at = len(calls)
        await asyncio.to_thread(self._write_cut, self._index, call_ids)
        self._index += 1
        go = Path(go_path(str(self._directory), self._index))
        while not await asyncio.to_thread(go.exists):
            await asyncio.sleep(self._poll_seconds)

    def _write_cut(self, index: int, call_ids: list[str]) -> None:
        # Written whole, then renamed, so the agent server never reads half a file.
        target = Path(cut_path(str(self._directory), index))
        partial = target.with_suffix(".tmp")
        partial.write_text(json.dumps({"call_ids": call_ids}))
        partial.replace(target)
