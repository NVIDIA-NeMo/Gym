# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run MCP-Universe evaluator configs against an answer's final text.

Trimmed from SalesforceAIResearch/MCP-Universe @ 0df6c42717f2a618d34f5b271efd05be462b9e4d
`mcpuniverse/evaluator/evaluator.py` (Apache-2.0): interprets the same `func` chain
(`json -> get(key) -> ...`), then calls the same comparison op with its `value` and
`op_args`. Jinja templating of `value`/`op_args` is not needed by these tasks and is
omitted; no evaluator config in financial_analysis uses it.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import yfinance_functions  # noqa: F401  registers the yfinance.* comparison functions
from .functions import COMPARISON_FUNCTIONS, EVALUATION_FUNCTIONS, FunctionResult


def _parse_func(func: str) -> list[dict[str, Any]]:
    """Parse the upstream `func` chain, e.g. `json -> get(key) -> len`."""
    items = [part.strip() for part in func.split("->") if part.strip()]
    funcs = []
    for item in items:
        name = item.split("(")[0].strip()
        if name not in EVALUATION_FUNCTIONS:
            raise ValueError(f"unknown evaluation function `{name}`")
        info: dict[str, Any] = {"name": name}
        match = re.search(r"\((.*?)\)", item)
        if match:
            info["args"] = [arg.strip() for arg in match.group(1).split(",")]
        funcs.append(info)
    return funcs


def _flatten_results(value: Any) -> list[FunctionResult]:
    if isinstance(value, FunctionResult):
        return [value]
    if isinstance(value, (list, tuple)):
        out: list[FunctionResult] = []
        for item in value:
            out.extend(_flatten_results(item))
        return out
    raise TypeError(f"cannot extract function results from {type(value)}")


async def evaluate_one(config: dict[str, Any], response_text: str) -> tuple[bool, str]:
    """Evaluate one upstream evaluator config against the agent's final text.

    Returns (passed, reason), mirroring `Evaluator.evaluate`. A malformed JSON
    answer or a bad evaluator config is a failed evaluation, not an exception.
    """
    try:
        result: Any = FunctionResult(result=response_text)
        for func in _parse_func(config.get("func", "")):
            result = await EVALUATION_FUNCTIONS[func["name"]](result, *func.get("args", []))

        op = config.get("op") or ""
        value = config.get("value")
        op_args = config.get("op_args")
        for item in _flatten_results(result):
            if not op:
                continue
            passed, reason = await COMPARISON_FUNCTIONS[op](item.result, value, op_args, context=None)
            if not passed:
                return False, reason
        return True, ""
    except json.JSONDecodeError:
        return False, "JSON decoding error"
    except Exception as error:  # noqa: BLE001 - an evaluator failure is a scored failure
        return False, f"evaluation error: {error}"


async def evaluate_task(evaluators: list[dict[str, Any]], response_text: str) -> tuple[bool, list[str]]:
    """Run every evaluator of a task; the task passes when all of them pass."""
    reasons = []
    for config in evaluators:
        passed, reason = await evaluate_one(config, response_text)
        if not passed:
            reasons.append(reason)
    return not reasons, reasons
