# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared final-answer extraction and grading with integer points verdicts."""

import re
from collections.abc import Awaitable, Callable
from typing import Literal, TypeVar

from nemo_gym.core import JUDGE_UNPARSEABLE, NeMoGymChatCompletion, NeMoGymResponse
from nemo_gym.verification import (
    JudgeError,
    record_parsed_judge_verdict,
    record_rejected_judge_reply,
)


_REASONING_BLOCK = re.compile(r"<(think|thinking|thought)>.*?</\1>", re.IGNORECASE | re.DOTALL)
_UNPAIRED_CLOSE = re.compile(r"^.*?</(?:think|thinking|thought)>", re.IGNORECASE | re.DOTALL)
_UNPAIRED_OPEN = re.compile(r"<(?:think|thinking|thought)>.*$", re.IGNORECASE | re.DOTALL)
_POINTS_TAG = re.compile(r"<points>(.*?)</points>", re.IGNORECASE | re.DOTALL)
_POINTS_VALUE = re.compile(r"\s*(?:Final\s+score:\s*)?([0-9]+)\s*", re.IGNORECASE)
_VERDICT_ATTEMPTS = 3


JudgeVerdictMode = Literal["first_capped", "single_in_range"]
_JudgeResponse = NeMoGymResponse | NeMoGymChatCompletion
_JudgeResponseT = TypeVar("_JudgeResponseT", bound=_JudgeResponse)


# The points-tag regex from Gym's original MathArena judge port.
_POINTS_RE = re.compile(r"<points>\s*([0-9]+)\s*</points>", flags=re.IGNORECASE | re.DOTALL)

# Reasoning models that aren't parsed into a separate `reasoning` output item
# emit their trace inline. Mirrors `imo_proofbench_judge`.
_THINK_TAG_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", flags=re.DOTALL | re.IGNORECASE)
_UNPAIRED_THINK_CLOSE_RE = re.compile(r"^.*?</think(?:ing)?>", flags=re.DOTALL | re.IGNORECASE)


def strip_thinking_traces(text: str) -> str:
    """Drop inline ``<think>`` / ``<thinking>`` blocks, including an unpaired close.

    MathArena's judge sees the post-think reply, so this matches upstream as
    well as keeping the (billed) judge prompt down to the actual answer.
    """
    text = _THINK_TAG_RE.sub("", text)
    text = _UNPAIRED_THINK_CLOSE_RE.sub("", text)
    return text.strip()


def raw_message_text(response: NeMoGymResponse | None) -> str:
    """Assistant text from a Responses API payload, verbatim."""
    if response is None:
        return ""
    chunks: list[str] = []
    for item in response.output or []:
        if getattr(item, "type", None) != "message":
            continue
        for content in getattr(item, "content", None) or []:
            if getattr(content, "type", None) == "output_text":
                chunks.append(content.text or "")
    return "\n".join(chunks).strip()


def parse_points(judge_text: str, *, judge_points_max: int = 2) -> int | None:
    """Return the first integer points verdict, capped at the rubric maximum.

    Return ``None`` when no points block is present. The cap bounds normalized
    rewards at 1 even when a judge exceeds the rubric's maximum.
    """
    if not judge_text:
        return None
    match = _POINTS_RE.search(judge_text)
    if match is None:
        return None
    return min(int(match.group(1)), judge_points_max)


def _strip_inline_reasoning(text: str) -> str:
    text = _REASONING_BLOCK.sub("", text)
    text = _UNPAIRED_CLOSE.sub("", text)
    return _UNPAIRED_OPEN.sub("", text).strip()


def final_assistant_text(response: NeMoGymResponse) -> str:
    """Read the marked final answer, or the last unmarked assistant message."""
    final = None
    for item in reversed(response.output):
        if item.type != "message":
            continue
        if item.phase == "final_answer":
            final = item
            break
        if item.phase is None and final is None:
            final = item
    if final is None:
        return ""
    text = "".join(part.text for part in final.content if part.type == "output_text")
    return _strip_inline_reasoning(text)


def _parse_points(text: str, max_points: int) -> int | None:
    fields = _POINTS_TAG.findall(text)
    if len(fields) != 1:
        return None
    match = _POINTS_VALUE.fullmatch(fields[0])
    if match is None:
        return None
    try:
        points = int(match.group(1))
    except ValueError:
        return None
    return points if 0 <= points <= max_points else None


def judge_reply_text(reply: _JudgeResponse) -> str:
    """Return the judge text for the rollout record, including its assessment."""
    if isinstance(reply, NeMoGymChatCompletion):
        content = reply.choices[0].message.content if reply.choices else None
        return content.strip() if content else ""
    return raw_message_text(reply)


def _judge_completed(reply: _JudgeResponse) -> bool:
    if isinstance(reply, NeMoGymChatCompletion):
        if not reply.choices:
            return False
        choice = reply.choices[0]
        return (
            choice.finish_reason == "stop"
            and getattr(choice, "native_finish_reason", None) != "repetition"
            and getattr(choice, "stop_reason", None) != "repetition_detected"
        )
    return reply.status in (None, "completed") and reply.incomplete_details is None and reply.error is None


def _parse_capped_verdict(text: str, max_points: int) -> int | None:
    points = parse_points(strip_thinking_traces(text), judge_points_max=max_points)
    return parse_points(text, judge_points_max=max_points) if points is None else points


def _parse_single_verdict(reply: _JudgeResponse, max_points: int) -> int | None:
    if isinstance(reply, NeMoGymChatCompletion):
        return _parse_points(_strip_inline_reasoning(judge_reply_text(reply)), max_points)
    return _parse_points(final_assistant_text(reply), max_points)


async def call_points_judge(
    request: Callable[[], Awaitable[_JudgeResponseT]],
    *,
    max_points: int,
    verdict_mode: JudgeVerdictMode = "single_in_range",
) -> tuple[int, _JudgeResponseT]:
    """Call the selected judge transport and apply the configured verdict rules."""
    require_single_verdict = verdict_mode == "single_in_range"
    attempts = _VERDICT_ATTEMPTS if require_single_verdict else 1
    for _ in range(attempts):
        reply = await request()
        completed = _judge_completed(reply)
        if require_single_verdict:
            points = _parse_single_verdict(reply, max_points) if completed else None
        else:
            points = _parse_capped_verdict(judge_reply_text(reply), max_points)
        if points is not None:
            if completed:
                record_parsed_judge_verdict()
            return points, reply
        if require_single_verdict:
            record_rejected_judge_reply()
    if not require_single_verdict:
        raise JudgeError("judge response has no parsable <points> verdict")
    raise JudgeError(
        f"Judge did not return one valid 0–{max_points} points verdict after {attempts} attempts",
        failure_kind=JUDGE_UNPARSEABLE,
    )
