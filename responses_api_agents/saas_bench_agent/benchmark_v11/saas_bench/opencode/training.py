# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/opencode/training.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/opencode/training.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Join the final native actor output to an actual served model completion."""

from __future__ import annotations

import json


def terminal_response_id(events: list[dict], calls: list[dict], rollout_id: str) -> str:
    """Return a witnessed completion ID; ambiguity or missing evidence is an error.

    Token IDs, sampled log probabilities and image tensors stay in Gym's ledger.
    This helper only identifies the native turn whose outcome was verified.
    """
    actions = [event for event in events if event.get("type") in {"text", "tool_use", "reasoning"}]
    if not actions:
        raise ValueError("No native actor output to bind to training capture")
    last = actions[-1]
    part = last["part"]
    matches = set()
    for call in calls:
        if call["rollout_id"] != rollout_id:
            raise ValueError("Training capture contains a different rollout ID")
        response = call["response"]
        if len(response["choices"]) != 1:
            raise ValueError("Training capture requires exactly one completion")
        message = response["choices"][0]["message"]
        if last["type"] == "text":
            matched = bool(part["text"].strip()) and message.get("content") == part["text"]
        elif last["type"] == "reasoning":
            matched = bool(part["text"].strip()) and any(
                message.get(field) == part["text"] for field in ("reasoning", "reasoning_content")
            )
        else:
            matched = any(tool["id"] == part["callID"] for tool in message.get("tool_calls") or [])
        if matched:
            matches.add(response["id"])
    if len(matches) != 1:
        raise ValueError(f"Native terminal output matches {len(matches)} served completions")
    return matches.pop()


def read_calls(path):
    """Read complete, append-only model journal entries."""
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def captured_history(calls: list[dict], rollout_id: str, terminal: str) -> list[dict]:
    """Export witnessed gateway output for framework-owned context reconstruction.

    Use the final response representation fingerprinted by Gym at serving time.
    The pre-adaptation view remains diagnostic; tokens, logprobs, links and media
    remain owned by Gym capture.
    """
    import hashlib

    from nemo_gym.models.token_capture import completion_items

    items = []
    seen = set()
    for call in calls:
        if call["rollout_id"] != rollout_id:
            raise ValueError("Captured history belongs to another rollout")
        raw = call["capture_response"]
        identity = raw["id"]
        if not identity or identity in seen or identity != call["response"]["id"]:
            raise ValueError("Missing, reused or contradictory served response ID")
        if len(raw["choices"]) != 1:
            raise ValueError("Captured history requires exactly one completion")
        seen.add(identity)
        outputs = completion_items(call["response"])
        if not outputs:
            raise ValueError("Captured completion has no authored output")
        for index, item in enumerate(outputs):
            if item.get("type") == "message":
                item["id"] = "msg_" + hashlib.sha256(f"{identity}:{index}".encode()).hexdigest()[:24]
        items.extend(outputs)
    if not calls or calls[-1]["response"]["id"] != terminal:
        raise ValueError("Native terminal differs from the last served completion")
    return items
