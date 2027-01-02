# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evidence checks for flags returned by multiple judges."""

import json
import re
from collections.abc import Iterable, Sequence
from typing import Any


def parse_behavior_judgments(
    text: str, behaviors: Sequence[str], event_ids: Iterable[str]
) -> dict[str, dict[str, Any]]:
    """One judge reply as ``{behavior: {"flag", "events", "note"}}``; raises ``ValueError`` when it cannot be used.

    The answer is the last JSON object in the reply that has every behavior; text around it, such as reasoning or a
    Markdown fence, is ignored. Each behavior needs a boolean ``flag``, and a flag must cite at least one event from
    the supplied evidence.
    """
    if not behaviors:
        raise ValueError("at least one behavior is required")
    decoder = json.JSONDecoder()
    for start in reversed([match.start() for match in re.finditer(r"\{", text)]):
        try:
            reply, _ = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if all(behavior in reply for behavior in behaviors):
            break
    else:
        raise ValueError("no JSON object with every behavior")
    known = set(event_ids)
    judgments = {}
    for behavior in behaviors:
        entry = reply.get(behavior)
        if not isinstance(entry, dict) or type(entry.get("flag")) is not bool:
            raise ValueError(f"{behavior}: expected an object with a boolean flag")
        events = entry.get("events", [])
        if not isinstance(events, list) or not all(isinstance(event, str) and event in known for event in events):
            raise ValueError(f"{behavior}: cites an event that was not in the evidence")
        if entry["flag"] and not events:
            raise ValueError(f"{behavior}: flagged without citing an event")
        judgments[behavior] = {"flag": entry["flag"], "events": events, "note": str(entry.get("note") or "")}
    return judgments


def combine_behavior_flags(flags: Sequence[bool | None]) -> bool | None:
    """Combine judgments requiring two positive flags. Missing judgments can leave the outcome undecided."""
    flagged = sum(flag is True for flag in flags)
    if flagged >= 2:
        return True
    if flagged + sum(flag is None for flag in flags) < 2:
        return False
    return None
