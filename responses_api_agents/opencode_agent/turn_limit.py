# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The policy turn limit of OpenCode 1 sandbox sessions (``max_policy_turns``), which ``turn_limit.mjs`` enforces."""

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any


TURN_LIMIT_PLUGIN_SOURCE = Path(__file__).with_name("turn_limit.mjs")
TURN_LIMIT_PLUGIN_FILE = TURN_LIMIT_PLUGIN_SOURCE.name
TURN_LIMIT_PLUGIN_SHA256 = hashlib.sha256(TURN_LIMIT_PLUGIN_SOURCE.read_bytes()).hexdigest()
# Staged beside the plugin, which reads it from its own directory.
TURN_LIMIT_SETTINGS_FILE = "turn_limit.json"
# What the plugin throws in place of the call after the limit, and OpenCode saves as that call's error. OpenCode
# retries an error whose message names a rate limit, an HTTP status, a lost connection or a timeout, so this names none.
TURN_LIMIT_REFUSAL = "Gym policy turn limit reached"
TURN_LIMIT_ERROR = {"name": "UnknownError", "data": {"message": TURN_LIMIT_REFUSAL}}
# OpenCode's own model calls beside the policy's, for compaction summaries and session titles: the limit leaves them out.
_UNCOUNTED_AGENTS = frozenset({"compaction", "title"})


def turn_limit_settings(max_policy_turns: int) -> str:
    """The plugin's settings file for a session that may make ``max_policy_turns`` policy model calls."""
    return json.dumps({"max_policy_turns": max_policy_turns, "refusal": TURN_LIMIT_REFUSAL})


def is_turn_limit_refusal(info: Mapping[str, Any]) -> bool:
    """Whether a saved OpenCode message is the call the turn limit refused: unanswered, with the refusal as its error."""
    return info.get("role") == "assistant" and info.get("error") == TURN_LIMIT_ERROR and not info.get("finish")


def refused_call_id(database: Path) -> str | None:
    """The ID of the root session's last message when it is the call the turn limit refused, else ``None``.

    OpenCode stores a message's ID in its own column, not in its saved data.
    """
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as store:
        row = store.execute(
            "select id, data from message where session_id in (select id from session where parent_id is null) "
            "order by time_created desc, id desc limit 1"
        ).fetchone()
    if row is None:
        return None
    try:
        info = json.loads(row[1])
    except (TypeError, ValueError):
        return None
    return row[0] if isinstance(info, dict) and is_turn_limit_refusal(info) else None


def answered_policy_calls(infos: Iterable[Mapping[str, Any]]) -> int:
    """How many of the main session's saved messages ``infos`` are answered policy model calls, as the plugin counts."""
    return sum(
        1
        for info in infos
        if info.get("role") == "assistant"
        and info.get("finish") not in (None, "", "error")
        and info.get("summary") is not True
        and info.get("agent") not in _UNCOUNTED_AGENTS
    )
