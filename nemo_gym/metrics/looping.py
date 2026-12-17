# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded severe repetition checks on the assistant text returned by an episode."""

import re
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from nemo_gym.core.responses_api_types import (
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputRefusal,
    NeMoGymResponseOutputText,
    NeMoGymResponseReasoningItem,
)


LOOPING_EXCLUDED_KEY = "_ng_looping_excluded"
LOOPING_STOP_KEY = "_ng_looping_stop"
LOOPING_FIELDS = ("is_looping", LOOPING_EXCLUDED_KEY, LOOPING_STOP_KEY)
LOOPING_STOPS = ("completed", "output_limit", "other")


@dataclass(frozen=True)
class LoopingLimits:
    """Immutable per-response bounds for relevant text, item/part counts, and search work."""

    max_text_chars: int = 2_000_000
    max_items: int = 8192
    search_work: int = 4_000_000


def collect_response_text(response: Mapping[str, object] | None, limits: LoopingLimits) -> tuple[str, ...] | None:
    """Read bounded text without copying response dictionaries or token/media metadata.

    Item/part defaults come from Gym's models. Strings and text parts concatenate directly;
    selected output items are separated by a blank line. Status does not discard retained text.
    None denotes unreadable or out-of-profile text; an empty tuple is observed empty output.
    """
    if response is None:
        return None
    output = response.get("output")
    if not isinstance(output, list) or len(output) > limits.max_items:
        return None
    chunks: list[str] = []
    size, items = 0, 0
    for item in output:
        if not isinstance(item, Mapping):
            return None
        if item.get("ng_harness_generated_output") is True:
            continue
        model = NeMoGymResponseReasoningItem if item.get("summary") is not None else NeMoGymResponseOutputMessage
        kind = item.get("type", model.model_fields["type"].default)
        if kind == NeMoGymResponseOutputMessage.model_fields["type"].default:
            role = item.get("role", NeMoGymResponseOutputMessage.model_fields["role"].default)
            if role in {"user", "system", "developer"}:
                continue
            if role != "assistant":
                return None
            content = item.get("content")
        elif kind == NeMoGymResponseReasoningItem.model_fields["type"].default:
            content = item.get("content")
            if content is None or content == []:
                content = item.get("summary")
            elif not isinstance(content, list):
                return None
        elif isinstance(kind, str):
            continue
        else:
            return None
        if isinstance(content, str):
            parts = [content]
        elif isinstance(content, list):
            parts = content
        else:
            return None
        items += len(parts)
        if items > limits.max_items:
            return None
        selected = []
        for part in parts:
            if isinstance(part, str):
                text = part
            elif isinstance(part, Mapping):
                default = (
                    NeMoGymResponseOutputRefusal if part.get("refusal") is not None else NeMoGymResponseOutputText
                )
                part_type = part.get("type", default.model_fields["type"].default)
                if part_type in {"output_text", "input_text", "text", "reasoning_text", "summary_text"}:
                    text = part.get("text")
                elif part_type == "refusal":
                    text = part.get("refusal")
                elif part_type in {"input_image", "input_audio", "input_video", "input_file", "output_audio"}:
                    continue
                else:
                    return None
            else:
                return None
            if not isinstance(text, str):
                return None
            size += len(text)
            if size > limits.max_text_chars:
                return None
            selected.append(text)
        if chunks:
            size += 2
        if size > limits.max_text_chars:
            return None
        chunks.append("".join(selected))
    return tuple(chunks)


def assess_text(chunks: tuple[str, ...], limits: LoopingLimits = LoopingLimits()) -> bool | None:
    """Return True for severe repetition, False when absent, or None when a limit prevents assessment.

    Search units are indexed 64-character anchors, candidate periods, and individual
    character equality comparisons. Normalization and paragraph counting are linear.
    Index every anchor, but probe candidates at a 64-character stride. Extending a
    candidate left by up to 63 characters preserves coverage at severe-span boundaries.
    The index retains only the previous 4096 positions. Stop at the first severe witness.
    """
    if sum(map(len, chunks)) + max(0, len(chunks) - 1) * 2 > limits.max_text_chars:
        return None
    raw_text = "\n\n".join(chunks)
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", raw_text)]
    text = " ".join(raw_text.split())
    if len(text) > limits.max_text_chars:
        return None
    redundant = sum((count - 1) * len(p) for p, count in Counter(paragraphs).items() if len(p) >= 80 and count >= 5)
    if redundant >= 8192 and redundant >= 0.2 * len(text):
        return True
    anchors: dict[str, deque[int]] = defaultdict(deque)
    work = limits.search_work
    for pos in range(max(0, len(text) - 63)):
        work -= 1
        if work < 0:
            return None
        if pos > 4096:
            expired = text[pos - 4097 : pos - 4097 + 64]
            anchors[expired].popleft()
            if not anchors[expired]:
                del anchors[expired]
        anchor = text[pos : pos + 64]
        if pos % 64 == 0:
            for previous in reversed(anchors.get(anchor, ())):
                work -= 1
                if work < 0:
                    return None
                period = pos - previous
                needed = max(2048, 16 * period)
                if previous - 63 + needed > len(text):
                    continue
                start = previous
                while start > max(0, previous - 63):
                    work -= 1
                    if work < 0:
                        return None
                    if text[start - 1] != text[start - 1 + period]:
                        break
                    start -= 1
                end = start + needed
                if end > len(text):
                    continue
                for index in range(start + period, end):
                    work -= 1
                    if work < 0:
                        return None
                    if text[index] != text[index - period]:
                        break
                else:
                    return True
        anchors[anchor].append(pos)
    return False


def looping_summary(prefix: str, completed: int, assessed: int, flagged: int) -> dict[str, int | float]:
    """Compute ratios from pooled counts, omitting ratios without a denominator."""
    result: dict[str, int | float] = {
        f"{prefix}/completed_total": completed,
        f"{prefix}/assessed_total": assessed,
        f"{prefix}/flagged_total": flagged,
        f"{prefix}/unknown_total": completed - assessed,
    }
    if completed:
        result[f"{prefix}/coverage"] = assessed / completed
    if assessed:
        result[f"{prefix}/rate"] = flagged / assessed
    return result


def looping_metrics(rows: Iterable[Mapping[str, object]]) -> dict[str, int | float]:
    """Count eligible outputs, including masked outputs, before computing ratios.

    Keep unassessed outputs in coverage. Older records lack stop metadata, so
    only report a breakdown when the input includes a recorded stop category.
    """
    completed: Counter[str] = Counter()
    assessed: Counter[str] = Counter()
    flagged: Counter[str] = Counter()
    enabled = by_stop = False
    for row in rows:
        enabled |= "is_looping" in row
        if (
            row.get(LOOPING_EXCLUDED_KEY)
            or row.get("_ng_no_persist")
            or row.get("_ng_failure_counts_as_zero")
            or row.get("_ng_failure_class") is not None
        ):
            continue
        by_stop |= LOOPING_STOP_KEY in row
        stop = row.get(LOOPING_STOP_KEY)
        if not isinstance(stop, str) or stop not in LOOPING_STOPS:
            stop = "other"
        completed[stop] += 1
        value = row.get("is_looping")
        if type(value) is bool:
            assessed[stop] += 1
            flagged[stop] += value
    if not enabled:
        return {}
    result = looping_summary("looping", completed.total(), assessed.total(), flagged.total())
    if by_stop:
        for stop in LOOPING_STOPS:
            result.update(looping_summary(f"looping/{stop}", completed[stop], assessed[stop], flagged[stop]))
    return result
