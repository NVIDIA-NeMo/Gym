# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model call a deadline cut off in an OpenCode 1 sandbox session (``exclude_unfinished_call_on_timeout``).

OpenCode saves an assistant message when a model call starts and adds parts as the response streams in: text and
reasoning parts, which get an end time once the model ends them, and tool parts, ``pending`` while the model writes
the call's input and ``running`` once the input is whole and the tool starts. OpenCode records the call's finish
reason and completion time only after the tools the call started have returned. A call saved with neither, and with
no error, was therefore either still streaming when the deadline stopped OpenCode, or streamed in whole and was
running its tools. Only the first is an unfinished call, one whose response never reached OpenCode whole: a part the
model was still writing shows it, and so does a call with no part yet.
"""

import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any


_RESPONSE_PARTS = frozenset({"text", "reasoning", "tool"})


def is_unfinished_call(message: Mapping[str, Any]) -> bool:
    """Whether a saved OpenCode message (``info`` and ``parts``) is a policy model call whose response OpenCode was
    still receiving. A compaction summary is not a policy call."""
    info = message.get("info")
    if not isinstance(info, Mapping):
        return False
    time = info.get("time")
    if (
        info.get("role") != "assistant"
        or info.get("finish")
        or info.get("error")
        or (time.get("completed") if isinstance(time, Mapping) else None)
        or info.get("summary") is True
        or info.get("agent") == "compaction"
    ):
        return False
    response = [
        part
        for part in message.get("parts") or []
        if isinstance(part, Mapping) and part.get("type") in _RESPONSE_PARTS
    ]
    return not response or any(_still_written(part) for part in response)


def _still_written(part: Mapping[str, Any]) -> bool:
    """Whether the model was still writing this part: a tool call's input, or text or reasoning with no end time."""
    if part.get("type") == "tool":
        state = part.get("state")
        return isinstance(state, Mapping) and state.get("status") == "pending"
    time = part.get("time")
    return not (time.get("end") if isinstance(time, Mapping) else None)


def unfinished_call_id(database: Path) -> str | None:
    """The ID of the root session's last message when it is an unfinished model call, else ``None``.

    OpenCode stores a message's ID in its own column, not in its saved data.
    """
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as store:
        row = store.execute(
            "select id, data from message where session_id in (select id from session where parent_id is null) "
            "order by time_created desc, id desc limit 1"
        ).fetchone()
        if row is None:
            return None
        parts = store.execute("select data from part where message_id = ?", (row[0],)).fetchall()
    message = {"info": _saved(row[1]), "parts": [_saved(part[0]) for part in parts]}
    return row[0] if is_unfinished_call(message) else None


def _saved(data: str | bytes | None) -> dict[str, Any]:
    """A saved message's or part's data, or an empty mapping when it is not a JSON object."""
    try:
        value = json.loads(data)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}
