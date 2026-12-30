# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/structured_output.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/structured_output.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Normalize completed response decorations without changing actions or inferring again."""

from __future__ import annotations

import copy
import re
from typing import Any

from pydantic import ValidationError


_LEADING_REASONING = re.compile(r"^<(think|thinking)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.IGNORECASE | re.DOTALL)
_XML = re.compile(
    r"^<(tool_call|tool_calls|json_schema|response|output|answer)>\s*(.*?)\s*</\1>$",
    re.IGNORECASE | re.DOTALL,
)


def normalize_structured_content(content: str) -> tuple[str, str]:
    """Remove complete outer wrappers, never extract an action from unfinished reasoning.

    The JSON validator remains authoritative. JSON examples inside reasoning,
    malformed JSON, multiple answers and literal tags inside JSON strings must
    not be mistaken for a valid executable action.
    """
    remaining = content.strip()
    reasoning: list[str] = []
    while True:
        match = _LEADING_REASONING.match(remaining)
        if match is not None:
            reasoning.append(match.group(2))
            remaining = remaining[match.end() :].strip()
        elif (match := _FENCE.fullmatch(remaining)) is not None:
            remaining = match.group(1).strip()
        elif (match := _XML.fullmatch(remaining)) is not None:
            remaining = match.group(2).strip()
        else:
            break
    return remaining, "\n".join(reasoning)


def normalize_structured_response(response: Any, state: dict) -> Any:
    """Return a normalized copy for the SDK after original wire evidence is recorded."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        return response
    choice = choices[0]
    state["finish_reason"] = getattr(choice, "finish_reason", None)
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None)
    state["has_completion_text"] = isinstance(content, str) and bool(content.strip())
    # A token-limited generation stays a token-limited generation, even if
    # it contains an earlier complete JSON object or an apparent final answer.
    if state["finish_reason"] == "length":
        return response
    if not isinstance(content, str) or not content.strip():
        return response
    cleaned, reasoning = normalize_structured_content(content)
    if cleaned == content and not reasoning:
        return response
    normalized = copy.deepcopy(response)
    normalized.choices[0].message.content = cleaned
    if reasoning and not (getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)):
        normalized.choices[0].message.reasoning_content = reasoning
    state["normalized"] = True
    state["leading_reasoning_characters"] = len(reasoning)
    return normalized


def structured_failure_kind(exc: Exception, state: dict) -> str | None:
    """Keep schema/model-cap failures distinct from transport and runtime faults."""
    if state.get("finish_reason") == "length":
        return "output_token_limit"
    seen: set[int] = set()
    cause: BaseException | None = exc
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if state.get("has_completion_text") and isinstance(cause, ValidationError):
            return "malformed_tool_call"
        cause = cause.__cause__ or cause.__context__
    return None
