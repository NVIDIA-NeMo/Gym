# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic scoring for the reviewed BioProBench Harbor tasksets."""

import json
import re
from collections import defaultdict, deque
from itertools import combinations

from nemo_gym.verifiers import final_text


_ANSWER = re.compile(r"\[ANSWER_START\](.*?)\[ANSWER_END\]", re.DOTALL)


def verify(response: dict | None, task_data: dict) -> dict[str, float]:
    """Score the final assistant message and record the sufficient statistics for aggregation."""
    assistant_messages = [item for item in (response or {}).get("output", []) if item.get("role") == "assistant"]
    text = final_text({"output": assistant_messages}).rsplit("</think>", 1)[-1].strip()
    matches = _ANSWER.findall(text)
    invalid = {"reward": 0.0, "parsed": 0.0}
    task_type = task_data["task_type"]
    reference = task_data["reference"]

    if task_type == "ERR":
        answer = matches[0] if matches else text.rpartition("\n")[2]
        label = {"true": True, "false": False}.get(answer.strip().lower())
        if label is None:
            return invalid
        return {
            "reward": float(label == reference),
            "parsed": 1.0,
            "true_positive": float(not label and not reference),
            "false_positive": float(not label and reference),
            "false_negative": float(label and not reference),
        }

    if not matches:
        return invalid
    if task_type == "PQA":
        answer, separator, confidence = matches[0].rpartition("&")
        confidence = confidence.strip()
        if not separator or not re.fullmatch(r"[0-9]{1,3}", confidence) or int(confidence) > 100:
            return invalid
        correct = float(answer.strip() == reference)
        return {"reward": correct, "parsed": 1.0, "brier": (int(confidence) / 100 - correct) ** 2}

    if task_type != "ORD":
        raise ValueError(f"Unknown task type {task_type!r}")
    try:
        indices = json.loads(matches[-1])
    except (ValueError, RecursionError):
        return invalid
    displayed = task_data["displayed"]
    if (
        not isinstance(indices, list)
        or len(indices) != len(displayed)
        or any(type(index) is not int for index in indices)
        or set(indices) != set(range(len(displayed)))
    ):
        return invalid
    predicted = [displayed[index] for index in indices]
    # Match the nth occurrence of each text in the prediction to its nth
    # occurrence in the reference. Swapping identical text has no effect.
    positions: dict[str, deque[int]] = defaultdict(deque)
    for index, step in enumerate(reference):
        positions[step].append(index)
    ranks = [positions[step].popleft() for step in predicted]
    discordant = sum(first > second for first, second in combinations(ranks, 2))
    pair_count = len(ranks) * (len(ranks) - 1) // 2
    return {
        "reward": float(predicted == reference),
        "parsed": 1.0,
        "concordant_pairs": float(pair_count - discordant),
        "discordant_pairs": float(discordant),
    }
