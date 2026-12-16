# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared final-answer extraction and grading with integer points verdicts."""

import re
from collections.abc import Awaitable, Callable
from typing import Literal, TypeVar

from nemo_gym.core import JUDGE_UNPARSEABLE, NeMoGymChatCompletion, NeMoGymResponse, NeMoGymResponseOutputMessage
from nemo_gym.verification import (
    JudgeError,
    record_parsed_judge_verdict,
    record_rejected_judge_reply,
)


_REASONING_BLOCK = re.compile(r"<(think|thinking|thought)>.*?</\1>", re.IGNORECASE | re.DOTALL)
_UNPAIRED_CLOSE = re.compile(r"^.*?</(?:think|thinking|thought)>", re.IGNORECASE | re.DOTALL)
_REASONING_OPEN = re.compile(r"<(?:think|thinking|thought)>", re.IGNORECASE)
_POINTS_TAG = re.compile(r"<points>(.*?)</points>", re.IGNORECASE | re.DOTALL)
_POINTS_VALUE = re.compile(r"\s*(?:Final\s+score:\s*)?([0-9]+)\s*", re.IGNORECASE)
_VERDICT_ATTEMPTS = 3


JudgeVerdictMode = Literal["first_capped", "single_in_range"]
_JudgeResponse = NeMoGymResponse | NeMoGymChatCompletion
_JudgeResponseT = TypeVar("_JudgeResponseT", bound=_JudgeResponse)


# The points-tag regex from Gym's original MathArena judge port.
_FIRST_INTEGER_POINTS = re.compile(r"<points>\s*([0-9]+)\s*</points>", flags=re.IGNORECASE | re.DOTALL)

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
    """Return all assistant output text with newline separators."""
    if response is None:
        return ""
    chunks = [
        part.text
        for item in response.output
        if isinstance(item, NeMoGymResponseOutputMessage)
        for part in item.content
        if part.type == "output_text"
    ]
    return "\n".join(chunks).strip()


def _strip_inline_reasoning(text: str) -> str:
    return _UNPAIRED_CLOSE.sub("", _REASONING_BLOCK.sub("", text)).strip()


def _final_message_text(response: NeMoGymResponse) -> str:
    final = None
    for item in reversed(response.output):
        if not isinstance(item, NeMoGymResponseOutputMessage):
            continue
        if item.phase == "final_answer":
            final = item
            break
        if item.phase is None and final is None:
            final = item
    if final is None:
        return ""
    return "".join(part.text for part in final.content if part.type == "output_text")


def final_assistant_text(response: NeMoGymResponse) -> str:
    """Read the marked final answer, or the last unmarked assistant message."""
    text = _strip_inline_reasoning(_final_message_text(response))
    # A leading unclosed tag is an unfinished trace. Keep literal tags in the answer.
    return "" if _REASONING_OPEN.match(text) else text


def _parse_first_capped_points(text: str, max_points: int) -> int | None:
    """Prefer points after the thinking trace, with a fallback to the raw reply."""
    match = _FIRST_INTEGER_POINTS.search(strip_thinking_traces(text)) or _FIRST_INTEGER_POINTS.search(text)
    if match is None:
        return None
    return min(int(match.group(1)), max_points)


def _parse_single_in_range_points(text: str, max_points: int) -> int | None:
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
    # Chat-to-Responses conversion can preserve repetition alongside a completed status.
    return (
        reply.status in (None, "completed")
        and reply.incomplete_details is None
        and reply.error is None
        and getattr(reply, "native_finish_reason", None) != "repetition"
        and getattr(reply, "native_stop_reason", None) != "repetition_detected"
    )


def _parse_single_verdict(reply: _JudgeResponse, max_points: int) -> int | None:
    text = judge_reply_text(reply) if isinstance(reply, NeMoGymChatCompletion) else _final_message_text(reply)
    # Scores inside an unfinished judge trace are tentative.
    text_before_unclosed_trace = _REASONING_OPEN.split(_strip_inline_reasoning(text), maxsplit=1)[0]
    return _parse_single_in_range_points(text_before_unclosed_trace, max_points)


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
            points = _parse_first_capped_points(judge_reply_text(reply), max_points)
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
