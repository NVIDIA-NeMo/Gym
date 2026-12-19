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
"""Keep a Chat Completions provider's encrypted reasoning for the tool turns of a session.

A hosted reasoning model that never returns its reasoning as text returns it encrypted instead. A Chat Completions
gateway in front of such a model (LiteLLM) puts it on the reply's assistant message as ``reasoning_items`` and takes
it back in the same place. No harness returns a message field it does not know, so the model would start every call
without its earlier reasoning. This store saves the items of each reply under the reply's tool call IDs and puts
them back on the assistant message that carries one of those IDs in a later request of the same session.

One append-only file per session, on local disk, shared by the worker processes of a model server. Only tool turns
are kept: the provider reads reasoning only from the turns after the last user message.

The items are whatever the reply's message carries under ``reasoning_items``. A model server that asks the endpoint
on /v1/responses (``nemo_gym.models.chat_via_responses``) puts the reply's message items there too, so their order
and ``phase`` are kept with the reasoning.

A gateway in front of an Anthropic model returns the reasoning as signed ``thinking_blocks`` on the same message and
takes them back there. A store made with that key keeps them the same way, unchanged: the signature covers the block.
"""

import fcntl
import hashlib
import json
import logging
import os
import tempfile
import time
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)

REASONING_ITEMS_KEY = "reasoning_items"
THINKING_BLOCKS_KEY = "thinking_blocks"


def _kept_field(message: Any, key: str) -> list[Any] | None:
    """What a gateway put on an assistant message under ``key``, or None."""
    if not isinstance(message, dict):
        return None
    value = message.get(key) or (message.get("provider_specific_fields") or {}).get(key)
    return value if isinstance(value, list) and value else None


def reasoning_items_of(message: Any) -> list[Any] | None:
    """The encrypted reasoning items a gateway put on an assistant message, or None."""
    return _kept_field(message, REASONING_ITEMS_KEY)


def _tool_call_ids(message: Any) -> list[str]:
    if not isinstance(message, dict):
        return []
    return [
        call["id"]
        for call in message.get("tool_calls") or []
        if isinstance(call, dict) and isinstance(call.get("id"), str) and call["id"]
    ]


def default_reasoning_items_dir() -> str:
    return os.path.join(tempfile.gettempdir(), f"nemo-gym-reasoning-items-{os.getuid()}")


class ReasoningItemsStore:
    def __init__(
        self, directory: str | None, ttl_seconds: float, keys: Sequence[str] = (REASONING_ITEMS_KEY,)
    ) -> None:
        self._directory = Path(directory or default_reasoning_items_dir())
        self._ttl_seconds = ttl_seconds
        self._next_sweep = 0.0
        # The assistant message fields this store keeps.
        self.keys = tuple(keys)

    def _path(self, session_key: str) -> Path:
        return self._directory / (hashlib.sha256(session_key.encode()).hexdigest()[:32] + ".jsonl")

    def save(self, session_key: str, message: Any) -> bool:
        """Save the reasoning items of a reply that calls tools. Return whether anything was saved."""
        fields = {key: value for key in self.keys if (value := _kept_field(message, key))}
        ids = _tool_call_ids(message)
        if not fields or not ids:
            return False
        line = json.dumps({"tool_call_ids": ids, **fields}, separators=(",", ":")) + "\n"
        self._directory.mkdir(parents=True, exist_ok=True)
        with open(self._path(session_key), "a", encoding="utf-8") as handle:
            # Parallel agents of one session reply at the same time, each through any worker process.
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.write(line)
                handle.flush()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        self._sweep()
        return True

    def attach(self, session_key: str, messages: Sequence[Any]) -> int:
        """Put saved reasoning items back on the assistant tool turns of a request. Return how many turns got them."""
        wanted = [
            message
            for message in messages
            if isinstance(message, MutableMapping)
            and message.get("role") == "assistant"
            and message.get("tool_calls")
            and not all(message.get(key) for key in self.keys)
        ]
        if not wanted:
            return 0
        try:
            with open(self._path(session_key), encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
                try:
                    lines = handle.readlines()
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except FileNotFoundError:
            return 0
        entry_of_id: dict[str, int] = {}
        entries: list[dict[str, Any]] = []
        for line in lines:
            try:
                entry = json.loads(line)
                ids = entry["tool_call_ids"]
                fields = {key: entry[key] for key in self.keys if key in entry}
            except (ValueError, KeyError, TypeError):
                continue
            if not fields:
                continue
            entries.append(fields)
            for tool_call_id in ids:
                entry_of_id[tool_call_id] = len(entries) - 1
        attached: set[int] = set()
        for message in wanted:
            # A harness may split one reply's parallel calls over several assistant messages: the first gets them.
            index = next((entry_of_id[i] for i in _tool_call_ids(dict(message)) if i in entry_of_id), None)
            if index is None or index in attached:
                continue
            # A field the harness sent back itself stays as sent.
            missing = {key: value for key, value in entries[index].items() if not message.get(key)}
            if not missing:
                continue
            message.update(missing)
            attached.add(index)
        return len(attached)

    def _sweep(self) -> None:
        """Remove the files of sessions that saved nothing for ``ttl_seconds``: nothing tells this store a session ended."""
        now = time.time()
        if now < self._next_sweep:
            return
        self._next_sweep = now + self._ttl_seconds / 4
        try:
            for entry in os.scandir(self._directory):
                if entry.name.endswith(".jsonl") and entry.stat().st_mtime < now - self._ttl_seconds:
                    os.unlink(entry.path)
        except OSError as error:  # Another worker removed the same file, or the directory is gone.
            logger.debug("reasoning items sweep stopped: %r", error)


def strip_reasoning_items(messages: Sequence[Any], keys: Sequence[str] = (REASONING_ITEMS_KEY,)) -> None:
    for message in messages:
        if isinstance(message, MutableMapping):
            for key in keys:
                message.pop(key, None)
