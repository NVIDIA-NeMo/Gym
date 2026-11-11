# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token usage and API cost of GDPVal's judge calls.

Every judge response that comes back adds its ``usage`` to a per-judge total, including responses later
discarded as invalid, since the API bills them too. Failed requests return no usage and are not counted.

Cost comes from two independent sources, kept apart so neither is mistaken for the other:

- ``reported_cost_usd``: what the endpoint itself reports per response, from ``usage.cost`` in the body
  (e.g. OpenRouter) or the ``x-litellm-response-cost`` header (LiteLLM proxies). ``reported_cost_calls``
  counts the responses that reported one, so a partial sum is visible as such.
- ``estimated_cost_usd``: tokens times the per-million-token prices configured on the panel member,
  present only when the member has prices.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional


COST_HEADER = "x-litellm-response-cost"

USAGE_COUNTERS = (
    "calls",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "reported_cost_calls",
)


def empty_usage() -> Dict[str, Any]:
    return {**{key: 0 for key in USAGE_COUNTERS}, "reported_cost_usd": 0.0}


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    value = getattr(obj, name, None)
    if value is None:
        # Provider-specific fields the SDK model does not declare (e.g. OpenRouter's usage.cost).
        value = (getattr(obj, "model_extra", None) or {}).get(name)
    return value


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _cost(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        cost = float(value)
    except ValueError:
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def record_usage(totals: Dict[str, Any], response: Any, headers: Optional[Mapping[str, str]] = None) -> None:
    """Add one chat-completion response's usage and reported cost to ``totals``."""
    usage = _field(response, "usage")
    totals["calls"] += 1
    totals["input_tokens"] += _count(_field(usage, "prompt_tokens"))
    totals["output_tokens"] += _count(_field(usage, "completion_tokens"))
    totals["cached_input_tokens"] += _count(_field(_field(usage, "prompt_tokens_details"), "cached_tokens"))
    totals["reasoning_tokens"] += _count(_field(_field(usage, "completion_tokens_details"), "reasoning_tokens"))
    cost = _cost(_field(usage, "cost"))
    if cost is None and headers is not None:
        cost = _cost(headers.get(COST_HEADER))
    if cost is not None:
        totals["reported_cost_usd"] += cost
        totals["reported_cost_calls"] += 1


def merge_usage(into: Dict[str, Any], other: Mapping[str, Any]) -> None:
    for key in USAGE_COUNTERS:
        into[key] += int(other.get(key, 0) or 0)
    into["reported_cost_usd"] += float(other.get("reported_cost_usd", 0.0) or 0.0)


def estimated_cost_usd(
    usage: Mapping[str, Any],
    *,
    input_usd_per_mtok: Optional[float],
    cached_input_usd_per_mtok: Optional[float],
    output_usd_per_mtok: Optional[float],
) -> Optional[float]:
    """Price ``usage`` at per-million-token rates; None unless input and output prices are both set.

    Cached input tokens are billed at the cached rate when one is set, else at the input rate. Reasoning
    tokens are part of the output tokens, as the OpenAI usage schema counts them.
    """
    if input_usd_per_mtok is None or output_usd_per_mtok is None:
        return None
    cached = int(usage.get("cached_input_tokens", 0) or 0)
    uncached = max(int(usage.get("input_tokens", 0) or 0) - cached, 0)
    cached_rate = input_usd_per_mtok if cached_input_usd_per_mtok is None else cached_input_usd_per_mtok
    output = int(usage.get("output_tokens", 0) or 0)
    return (uncached * input_usd_per_mtok + cached * cached_rate + output * output_usd_per_mtok) / 1_000_000
