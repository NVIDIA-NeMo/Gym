# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final-answer and points grading shared by the MathArena resources servers."""

import re

from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.failure_kinds import JUDGE_UNPARSEABLE
from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.verification.judge import (
    JudgeError,
    call_judge,
    record_parsed_judge_verdict,
    record_rejected_judge_reply,
)


_REASONING_BLOCK = re.compile(r"<(think|thinking|thought)>.*?</\1>", re.IGNORECASE | re.DOTALL)
_UNPAIRED_CLOSE = re.compile(r"^.*?</(?:think|thinking|thought)>", re.IGNORECASE | re.DOTALL)
_UNPAIRED_OPEN = re.compile(r"<(?:think|thinking|thought)>.*$", re.IGNORECASE | re.DOTALL)
_POINTS_TAG = re.compile(r"<points>(.*?)</points>", re.IGNORECASE | re.DOTALL)
_POINTS_VALUE = re.compile(r"\s*(?:Final\s+score:\s*)?([0-9]+)\s*", re.IGNORECASE)
_VERDICT_ATTEMPTS = 3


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
    text = _REASONING_BLOCK.sub("", text)
    text = _UNPAIRED_CLOSE.sub("", text)
    return _UNPAIRED_OPEN.sub("", text).strip()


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


async def call_matharena_points_judge(
    server_client: ServerClient,
    *,
    server_name: str,
    params: NeMoGymResponseCreateParamsNonStreaming,
    max_points: int,
) -> tuple[int, NeMoGymResponse]:
    """Return the first valid verdict, retrying invalid judge replies as MathArena does."""
    for _ in range(_VERDICT_ATTEMPTS):
        reply = await call_judge(
            server_client,
            server_name=server_name,
            url_path="/v1/responses",
            json=params,
            response_model=NeMoGymResponse,
        )
        if reply.status in (None, "completed") and reply.incomplete_details is None and reply.error is None:
            points = _parse_points(final_assistant_text(reply), max_points)
            if points is not None:
                record_parsed_judge_verdict()
                return points, reply
        record_rejected_judge_reply()
    raise JudgeError(
        f"MathArena judge did not return one valid 0–{max_points} points verdict after {_VERDICT_ATTEMPTS} attempts",
        failure_kind=JUDGE_UNPARSEABLE,
    )
