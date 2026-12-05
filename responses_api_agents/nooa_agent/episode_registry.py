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
"""One JSON file per window-RL episode, so emitted windows survive a server restart."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote


class EpisodeRegistry:
    def __init__(self, directory: str | None) -> None:
        self._directory = Path(directory) if directory else None
        if self._directory is not None:
            self._directory.mkdir(parents=True, exist_ok=True)

    def _path(self, episode_id: str) -> Path:
        return self._directory / f"{quote(episode_id, safe='')}.json"

    def save(self, state: dict[str, Any]) -> None:
        if self._directory is None:
            return
        path = self._path(state["episode_id"])
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, path)

    def resume_state_path(self, episode_id: str) -> str | None:
        """Where the sandbox relay keeps the episode's model-call state (not a registry entry)."""
        if self._directory is None:
            return None
        (self._directory / "relay").mkdir(exist_ok=True)
        return str(self._directory / "relay" / f"{quote(episode_id, safe='')}.json")

    def load(self, episode_id: str) -> dict[str, Any] | None:
        if self._directory is None or not (path := self._path(episode_id)).is_file():
            return None
        return json.loads(path.read_text())

    def iter_all(self) -> Iterator[dict[str, Any]]:
        """Every entry, one at a time (all of them at once can be 100+ GB)."""
        if self._directory is None:
            return
        for path in sorted(self._directory.glob("*.json")):
            yield json.loads(path.read_text())
