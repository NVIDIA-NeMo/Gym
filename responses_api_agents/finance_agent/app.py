# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Multi-turn tool-calling loop for finance research benchmarks.

One loop serves all benchmark profiles. Everything that differs between them is a
config value, not a branch in this file: the nudge injected on a prose-only
turn, whether the run is bounded by turns or by wall clock, and which tool
errors abort a rollout instead of being handed back to the model. Those three
fields are required, so a config states its policy rather than inheriting a
default that happens to suit another benchmark. Additional policies select
whether prose ends a rollout and whether a tool-call batch runs concurrently.

The values the Vals profiles use are pinned against the upstream package by tests
in ``resources_servers/finance_agent_v2/tests``, which is where that package is
installed.
"""

import asyncio
import json
import logging
import re
import time
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

from aiohttp import ClientError, ClientResponseError
from fastapi import Request, Response
from pydantic import ConfigDict, Field

from nemo_gym.agents import (
    BaseResponsesAPIAgentConfig,
    Body,
    SimpleResponsesAPIAgent,
)
from nemo_gym.agents.utils.verify_call import masked_verify_failure, verify_with_transport_retry
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest, ModelServerRef, ResourcesServerRef
from nemo_gym.core import (
    AGENT_RUN_ERROR,
    FailureBoundary,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputMessage,
    NgFailureEvent,
    accumulate_response_usage,
    observe_scored_despite_failure,
)
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyRequest, BaseVerifyResponse
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


logger = logging.getLogger(__name__)

_MODEL_OUTPUT_TYPES = frozenset({"reasoning", "function_call"})

# The model is reached over HTTP, so a context-window rejection arrives as error
# text rather than a typed exception and has to be recognised by shape.
_CONTEXT_OVERFLOW_RE = re.compile(
    r"maximum context length is \d+ tokens|"
    r"context length is (?:only )?\d+ tokens|"
    r"maximum input length of \d+ tokens|"
    r"Please reduce the length of the input|"
    r"exceed.* context (limit|window|length)|"
    r"context window exceeds|"
    r"exceeds maximum length|"
    r"too long.*tokens.*maximum|"
    r"too large for model with \d+ maximum context length|"
    r"longer than the model's context length|"
    r"too many tokens.*size limit exceeded|"
    r"prompt is too long|"
    r"maximum prompt length|"
    r"input length should be|"
    r"sent message larger than max|"
    r"input tokens exceeded|"
    r"(messages?|total length).*too long|"
    r"payload.*too large|"
    r"string too long|"
    r"input exceeded the context window",
    re.IGNORECASE,
)


def _decoded_object(raw: str) -> Optional[dict]:
    """JSON-decode *raw*, returning None unless it decodes to an object."""
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _tool_label(namespace: Optional[str], name: str) -> str:
    return name if namespace is None else f"{namespace}.{name}"


_RETRYABLE_RESOURCES_STATUSES = frozenset({502, 503, 504})


class StopReason(str, Enum):
    """Why the loop ended.

    Recorded on the rollout so a zero from "never submitted" is distinguishable
    from a zero from "judged wrong".
    """

    DONE_TOOL = "done_tool"
    ASSISTANT_MESSAGE = "assistant_message"
    MAX_TURNS = "max_turns"
    MAX_TIME = "max_time"
    MAX_OUTPUT_TOKENS = "max_output_tokens"
    TEXT_ONLY = "text_only"
    ERROR = "error"


class ErrorCause(str, Enum):
    """Why a loop that ended with ``StopReason.ERROR`` failed, recorded as ``error_cause``."""

    MODEL_CALL_FAILED = "model_call_failed"
    CONTEXT_OVERFLOW = "context_overflow"
    TOOL_ABORTED = "tool_aborted"


class ToolErrorType(str, Enum):
    """Rule-based classification of tool call errors for RL/eval observability.

    Unrecognized errors fall back to ``UNKNOWN_ERROR`` (fail-safe: monitored, never
    misattributed as a model schema mistake).
    """

    NONE = "none"
    INVALID_TOOL = "invalid_tool"
    INVALID_ARGS = "invalid_args"
    TOOL_USAGE_ERROR = "tool_usage_error"
    EXTERNAL_ERROR = "external_error"
    BUDGET_LIMIT = "budget_limit"
    UNKNOWN_ERROR = "unknown_error"


_TOOL_ERROR_HEADER = "x-nemo-gym-tool-error"
_TOOL_ERROR_TYPE_HEADER = "x-nemo-gym-tool-error-type"
_RETRIEVAL_USAGE_HEADER = "x-nemo-gym-retrieval-usage"
_VALID_TOOL_ERROR_TYPES = frozenset(member.value for member in ToolErrorType)
_TOOL_MARKUP_LEAK_RE = re.compile(r"</?(?:tool_call|parameter)\b", re.IGNORECASE)


def _extract_declared_tool_schemas(tools: Any) -> Dict[Tuple[Optional[str], str], Dict[str, Any]]:
    """Map ``(namespace, tool_name)`` to each declared function tool's JSON Schema."""
    schemas: Dict[Tuple[Optional[str], str], Dict[str, Any]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("name"), str):
            params = tool.get("parameters")
            schemas[(None, tool["name"])] = params if isinstance(params, dict) else {}
        elif tool.get("type") == "namespace" and isinstance(tool.get("name"), str):
            ns = tool["name"]
            for function in tool.get("tools") or []:
                if (
                    isinstance(function, dict)
                    and function.get("type") == "function"
                    and isinstance(function.get("name"), str)
                ):
                    params = function.get("parameters")
                    schemas[(ns, function["name"])] = params if isinstance(params, dict) else {}
    return schemas


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "null":
        return value is None
    return True


def _matches_property_schema(value: Any, prop_schema: Dict[str, Any]) -> bool:
    if "anyOf" in prop_schema and isinstance(prop_schema["anyOf"], list):
        return any(
            isinstance(branch, dict) and _matches_property_schema(value, branch) for branch in prop_schema["anyOf"]
        )
    if "oneOf" in prop_schema and isinstance(prop_schema["oneOf"], list):
        return any(
            isinstance(branch, dict) and _matches_property_schema(value, branch) for branch in prop_schema["oneOf"]
        )
    schema_type = prop_schema.get("type")
    if isinstance(schema_type, str):
        if not _matches_json_type(value, schema_type):
            return False
    elif isinstance(schema_type, list):
        if not any(isinstance(t, str) and _matches_json_type(value, t) for t in schema_type):
            return False
    if "enum" in prop_schema and isinstance(prop_schema["enum"], list):
        if value not in prop_schema["enum"]:
            return False
    if isinstance(value, list) and isinstance(prop_schema.get("items"), dict):
        item_schema = prop_schema["items"]
        if any(not _matches_property_schema(item, item_schema) for item in value):
            return False
    return True


def _validate_args_against_schema(args: Any, schema: Optional[Dict[str, Any]]) -> Optional[str]:
    """Validate decoded tool arguments against a function tool's JSON Schema.

    Returns a short diagnostic reason when invalid, or ``None`` when valid (or when
    the tool declares an empty/unconstrained schema).
    """
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    if not schema or not isinstance(schema, dict):
        return None

    properties = schema.get("properties")
    prop_map = properties if isinstance(properties, dict) else {}

    required = schema.get("required")
    if isinstance(required, list):
        for key in required:
            if not isinstance(key, str):
                continue
            if key not in args:
                return f"missing required argument '{key}'"
            if args[key] is None and key in prop_map and isinstance(prop_map[key], dict):
                if not _matches_property_schema(None, prop_map[key]):
                    return f"required argument '{key}' cannot be null"

    if prop_map and schema.get("additionalProperties") is not True:
        for key in args:
            if key not in prop_map:
                return f"unexpected argument '{key}'"

    for key, val in args.items():
        prop_schema = prop_map.get(key)
        if not isinstance(prop_schema, dict):
            continue
        if not _matches_property_schema(val, prop_schema):
            return f"argument '{key}' does not match declared schema"
    return None


def _parse_retrieval_usage_header(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    """Decode per-call retrieval token usage emitted via ``x-nemo-gym-retrieval-usage``."""
    if not raw:
        return None
    payload = _decoded_object(raw)
    if payload is None:
        return None
    calls = payload.get("calls", 1)
    inp = payload.get("input_tokens")
    outp = payload.get("output_tokens")
    reas = payload.get("reasoning_tokens")
    if not isinstance(calls, int) or isinstance(calls, bool) or calls <= 0:
        return None
    if not isinstance(inp, int) or isinstance(inp, bool):
        inp = 0
    if not isinstance(outp, int) or isinstance(outp, bool):
        outp = 0
    if reas is not None and (not isinstance(reas, int) or isinstance(reas, bool)):
        reas = None
    return {
        "calls": calls,
        "input_tokens": max(0, inp),
        "output_tokens": max(0, outp),
        "reasoning_tokens": max(0, reas) if reas is not None else None,
    }


def _accumulate_retrieval_usage(acc: Optional[Dict[str, Any]], delta: Dict[str, Any]) -> Dict[str, Any]:
    """Sum retrieval LLM token usage across ``retrieve_information`` calls in one rollout."""
    if acc is None:
        reas = delta["reasoning_tokens"]
        return {
            "calls": delta["calls"],
            "input_tokens": delta["input_tokens"],
            "output_tokens": delta["output_tokens"],
            "reasoning_tokens": reas if reas is not None else 0,
            "reasoning_tokens_available": reas is not None,
        }
    reas = delta["reasoning_tokens"]
    available = bool(acc["reasoning_tokens_available"]) and (reas is not None)
    return {
        "calls": acc["calls"] + delta["calls"],
        "input_tokens": acc["input_tokens"] + delta["input_tokens"],
        "output_tokens": acc["output_tokens"] + delta["output_tokens"],
        "reasoning_tokens": (acc["reasoning_tokens"] + reas) if available else 0,
        "reasoning_tokens_available": available,
    }


def _count_tool_call_markup_leaks(outputs: List[Any]) -> int:
    """Count assistant text turns that leaked raw tool-call markup into plain text."""
    leaks = 0
    for item in outputs:
        if getattr(item, "type", None) != "message" or getattr(item, "role", None) != "assistant":
            continue
        text = "".join(
            getattr(part, "text", "") or ""
            for part in (getattr(item, "content", None) or [])
            if isinstance(getattr(part, "text", None), str)
        )
        if text and _TOOL_MARKUP_LEAK_RE.search(text):
            leaks += 1
    return leaks


_KNOWN_FINANCE_TOOLS: Tuple[str, ...] = (
    "web_search",
    "edgar_search",
    "sec_filing_search",
    "parse_html_page",
    "fetch_url",
    "retrieve_information",
    "calculator",
    "price_history",
    "python_exec",
    "submit_final_result",
    "final_answer",
)
_KNOWN_FINANCE_TOOLS_SET = frozenset(_KNOWN_FINANCE_TOOLS)


def _count_tool_call_turns(outputs: List[Any]) -> Tuple[int, int]:
    """Count model turns containing >=1 tool call and turns containing >=2 parallel tool calls."""
    tool_call_turns = 0
    parallel_tool_call_turns = 0
    fn_calls_in_turn = 0

    for item in outputs:
        t = getattr(item, "type", None)
        is_model_item = t in _MODEL_OUTPUT_TYPES or (t == "message" and getattr(item, "role", None) == "assistant")
        if is_model_item:
            if t == "function_call":
                fn_calls_in_turn += 1
        else:
            if fn_calls_in_turn >= 1:
                tool_call_turns += 1
            if fn_calls_in_turn >= 2:
                parallel_tool_call_turns += 1
            fn_calls_in_turn = 0

    if fn_calls_in_turn >= 1:
        tool_call_turns += 1
    if fn_calls_in_turn >= 2:
        parallel_tool_call_turns += 1
    return tool_call_turns, parallel_tool_call_turns


def compute_rollout_observability(response: NeMoGymResponse, reward: float) -> Dict[str, Any]:
    """Build flat ``obs_*`` observability fields for NeMo-RL and Gym metrics.

    Every rollout emits the exact same key set so trainers that inspect only the
    first rollout's keys (e.g. NeMo-RL ``rollout_manager``) stay aligned, and Gym's
    ``RewardProfiler`` automatically computes per-rollout ``mean/obs_*`` (plus
    std/min/max/median and across-repeat CIs) in ``agent_metrics`` while official
    ``key_metrics`` exclude ``mean/obs_*``.

    Token ``None`` vs ``0`` semantics:
    - When ``response.usage`` is missing (e.g. crash fallback), all ``obs_agent_*``
      token fields are ``None`` so crashes do not bias token means downward.
    - When ``response.usage`` is present but the backend omitted ``reasoning_tokens``,
      ``obs_agent_reasoning_tokens`` and ``obs_agent_non_reasoning_tokens`` are ``None``
      while ``obs_agent_input_tokens`` and ``obs_agent_output_tokens`` stay exact ints.
    - When ``obs_retrieval_calls == 0``, all ``obs_retrieval_*`` token fields are ``0``
      (genuinely zero retrieval tokens spent). When ``obs_retrieval_calls > 0`` and any
      retrieval call omitted ``reasoning_tokens``, ``obs_retrieval_reasoning_tokens``
      and ``obs_retrieval_non_reasoning_tokens`` are ``None``.
    """
    outputs = list(getattr(response, "output", None) or [])
    metadata = getattr(response, "metadata", None) or {}

    tool_calls_by_name: Dict[str, int] = {}
    call_id_to_name: Dict[str, str] = {}
    per_tool_flat: Dict[str, int] = {f"obs_tool_calls_{name}": 0 for name in _KNOWN_FINANCE_TOOLS}
    per_tool_flat["obs_tool_calls_other"] = 0
    tool_calls_total = 0
    for item in outputs:
        if getattr(item, "type", None) != "function_call":
            continue
        tool_calls_total += 1
        name = getattr(item, "name", None) or "unknown"
        tool_calls_by_name[name] = tool_calls_by_name.get(name, 0) + 1
        call_id = getattr(item, "call_id", None)
        if isinstance(call_id, str):
            call_id_to_name[call_id] = name
        if name in _KNOWN_FINANCE_TOOLS_SET:
            per_tool_flat[f"obs_tool_calls_{name}"] += 1
        else:
            per_tool_flat["obs_tool_calls_other"] += 1

    tool_call_turns, parallel_tool_call_turns = _count_tool_call_turns(outputs)
    markup_leaks = _count_tool_call_markup_leaks(outputs)

    raw_steps = metadata.get("steps")
    try:
        agent_steps = int(raw_steps) if raw_steps is not None else 0
    except (TypeError, ValueError):
        agent_steps = 0
    stop_reason = metadata.get("stop_reason")

    error_counts = {
        ToolErrorType.INVALID_TOOL.value: 0,
        ToolErrorType.INVALID_ARGS.value: 0,
        ToolErrorType.TOOL_USAGE_ERROR.value: 0,
        ToolErrorType.EXTERNAL_ERROR.value: 0,
        ToolErrorType.BUDGET_LIMIT.value: 0,
        ToolErrorType.UNKNOWN_ERROR.value: 0,
    }
    tool_errors_by_name: Dict[str, int] = {}
    raw_error_types = metadata.get("tool_call_error_types")
    parsed_error_types = _decoded_object(raw_error_types) if isinstance(raw_error_types, str) else None
    if parsed_error_types:
        for call_id, err_type in parsed_error_types.items():
            if err_type in error_counts:
                error_counts[err_type] += 1
                tool_name = call_id_to_name.get(call_id, "unknown")
                tool_errors_by_name[tool_name] = tool_errors_by_name.get(tool_name, 0) + 1
            elif isinstance(err_type, str) and err_type != ToolErrorType.NONE.value:
                error_counts[ToolErrorType.UNKNOWN_ERROR.value] += 1
                tool_name = call_id_to_name.get(call_id, "unknown")
                tool_errors_by_name[tool_name] = tool_errors_by_name.get(tool_name, 0) + 1

    model_err_total = (
        error_counts[ToolErrorType.INVALID_TOOL.value]
        + error_counts[ToolErrorType.INVALID_ARGS.value]
        + error_counts[ToolErrorType.TOOL_USAGE_ERROR.value]
    )

    # Main agent token usage (excludes retrieve_information LLM calls).
    usage = getattr(response, "usage", None)
    if usage is None:
        agent_input_tokens: Optional[int] = None
        agent_output_tokens: Optional[int] = None
        agent_reasoning_tokens: Optional[int] = None
        agent_non_reasoning_tokens: Optional[int] = None
    else:
        agent_input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        agent_output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        output_details = getattr(usage, "output_tokens_details", None)
        raw_agent_reasoning = getattr(output_details, "reasoning_tokens", None) if output_details is not None else None
        if raw_agent_reasoning is None:
            agent_reasoning_tokens = None
            agent_non_reasoning_tokens = None
        else:
            agent_reasoning_tokens = int(raw_agent_reasoning)
            agent_non_reasoning_tokens = max(0, agent_output_tokens - agent_reasoning_tokens)

    # Retrieval LLM token usage (retrieve_information only, separated from main agent).
    raw_retrieval = metadata.get("retrieval_usage")
    parsed_retrieval = _decoded_object(raw_retrieval) if isinstance(raw_retrieval, str) else None
    if parsed_retrieval and int(parsed_retrieval.get("calls") or 0) > 0:
        retrieval_calls = int(parsed_retrieval.get("calls") or 0)
        retrieval_input_tokens: Optional[int] = int(parsed_retrieval.get("input_tokens") or 0)
        retrieval_output_tokens: Optional[int] = int(parsed_retrieval.get("output_tokens") or 0)
        if bool(parsed_retrieval.get("reasoning_tokens_available")):
            retrieval_reasoning_tokens: Optional[int] = int(parsed_retrieval.get("reasoning_tokens") or 0)
            retrieval_non_reasoning_tokens: Optional[int] = max(
                0, retrieval_output_tokens - retrieval_reasoning_tokens
            )
        else:
            retrieval_reasoning_tokens = None
            retrieval_non_reasoning_tokens = None
    else:
        retrieval_calls = 0
        retrieval_input_tokens = 0
        retrieval_output_tokens = 0
        retrieval_reasoning_tokens = 0
        retrieval_non_reasoning_tokens = 0

    return {
        "obs_tool_calls_total": tool_calls_total,
        "obs_tool_calls_by_name": tool_calls_by_name,
        "obs_tool_errors_by_name": tool_errors_by_name,
        **per_tool_flat,
        "obs_agent_steps": agent_steps,
        "obs_tool_call_turns": tool_call_turns,
        "obs_parallel_tool_call_turns": parallel_tool_call_turns,
        "obs_stopped_done_tool": stop_reason == StopReason.DONE_TOOL.value,
        "obs_stopped_assistant_message": stop_reason == StopReason.ASSISTANT_MESSAGE.value,
        "obs_stopped_max_turns": stop_reason == StopReason.MAX_TURNS.value,
        "obs_stopped_max_time": stop_reason == StopReason.MAX_TIME.value,
        "obs_stopped_max_output_tokens": stop_reason == StopReason.MAX_OUTPUT_TOKENS.value,
        "obs_stopped_error": stop_reason == StopReason.ERROR.value,
        "obs_tool_err_invalid_tool": error_counts[ToolErrorType.INVALID_TOOL.value],
        "obs_tool_err_invalid_args": error_counts[ToolErrorType.INVALID_ARGS.value],
        "obs_tool_err_usage": error_counts[ToolErrorType.TOOL_USAGE_ERROR.value],
        "obs_tool_err_external": error_counts[ToolErrorType.EXTERNAL_ERROR.value],
        "obs_tool_err_budget_limit": error_counts[ToolErrorType.BUDGET_LIMIT.value],
        "obs_tool_err_unknown": error_counts[ToolErrorType.UNKNOWN_ERROR.value],
        "obs_tool_err_model_total": model_err_total,
        "obs_has_model_tool_error": model_err_total > 0,
        "obs_positive_reward_with_model_tool_error": (reward > 0.0) and (model_err_total > 0),
        "obs_tool_call_markup_leak_turns": markup_leaks,
        "obs_agent_input_tokens": agent_input_tokens,
        "obs_agent_output_tokens": agent_output_tokens,
        "obs_agent_reasoning_tokens": agent_reasoning_tokens,
        "obs_agent_non_reasoning_tokens": agent_non_reasoning_tokens,
        "obs_retrieval_calls": retrieval_calls,
        "obs_retrieval_input_tokens": retrieval_input_tokens,
        "obs_retrieval_output_tokens": retrieval_output_tokens,
        "obs_retrieval_reasoning_tokens": retrieval_reasoning_tokens,
        "obs_retrieval_non_reasoning_tokens": retrieval_non_reasoning_tokens,
    }


def _is_obs_metric_key(key: str) -> bool:
    """True when any slash-delimited segment of a metric key belongs to observability."""
    return any(part == "obs" or part.startswith("obs_") for part in key.split("/"))


def postprocess_observability_metrics(
    metrics: AggregateMetrics,
    verify_responses: List[Dict[str, Any]],
) -> AggregateMetrics:
    """Keep official metrics first, move ``obs_*`` metrics to the tail, and append pooled rates.

    - ``key_metrics``: strips any ``mean/obs_*`` keys as defense-in-depth so headline
      metrics stay 100% official even if a resources server did not override ``get_key_metrics``.
    - ``agent_metrics``: preserves every official key first in its original order, then
      places all profiler-computed ``obs_*`` metrics (including across-repeat means and CIs),
      then appends pooled / per-tool error rates derived from scored (non-masked) rollouts.
    """
    result = metrics.model_copy(deep=True)
    result.key_metrics = {k: v for k, v in result.key_metrics.items() if not _is_obs_metric_key(k)}

    official_agent = {k: v for k, v in result.agent_metrics.items() if not _is_obs_metric_key(k)}
    obs_agent = {k: v for k, v in result.agent_metrics.items() if _is_obs_metric_key(k)}

    scored = [r for r in verify_responses if isinstance(r, dict) and not r.get("mask_sample")]
    rows_with_obs = [r for r in scored if "obs_tool_calls_total" in r]

    derived: Dict[str, Any] = {}
    if rows_with_obs:
        n_obs = len(rows_with_obs)
        derived["obs/rollouts_with_obs"] = n_obs
        derived["obs/agent_reasoning_tokens_coverage"] = (
            sum(1 for r in rows_with_obs if r.get("obs_agent_reasoning_tokens") is not None) / n_obs
        )
        retrieval_rows = [r for r in rows_with_obs if int(r.get("obs_retrieval_calls") or 0) > 0]
        if retrieval_rows:
            derived["obs/retrieval_reasoning_tokens_coverage"] = sum(
                1 for r in retrieval_rows if r.get("obs_retrieval_reasoning_tokens") is not None
            ) / len(retrieval_rows)

        total_calls_by_tool: Dict[str, int] = {}
        total_errors_by_tool: Dict[str, int] = {}
        for r in rows_with_obs:
            calls_map = r.get("obs_tool_calls_by_name")
            if isinstance(calls_map, dict):
                for tool_name, count in calls_map.items():
                    if isinstance(tool_name, str) and isinstance(count, int) and not isinstance(count, bool):
                        total_calls_by_tool[tool_name] = total_calls_by_tool.get(tool_name, 0) + count
            errors_map = r.get("obs_tool_errors_by_name")
            if isinstance(errors_map, dict):
                for tool_name, count in errors_map.items():
                    if isinstance(tool_name, str) and isinstance(count, int) and not isinstance(count, bool):
                        total_errors_by_tool[tool_name] = total_errors_by_tool.get(tool_name, 0) + count

        pooled_calls = sum(total_calls_by_tool.values())
        pooled_errors = sum(total_errors_by_tool.values())
        if pooled_calls > 0:
            derived["obs/tool_error_rate"] = pooled_errors / pooled_calls
        for tool_name in sorted(total_errors_by_tool):
            err_total = total_errors_by_tool[tool_name]
            derived[f"obs/tool_errors_per_rollout/{tool_name}"] = err_total / n_obs
            tool_calls = total_calls_by_tool.get(tool_name, 0)
            if tool_calls > 0:
                derived[f"obs/tool_error_rate/{tool_name}"] = err_total / tool_calls

    result.agent_metrics = {**official_agent, **obs_agent, **derived}
    return result


class FinanceAgentConfig(BaseResponsesAPIAgentConfig):
    resources_server: ResourcesServerRef
    model_server: ModelServerRef
    no_tool_call_nudge: str = Field(
        ...,
        description="Injected as a user message when a turn produces prose and "
        "no tool call, so the loop continues instead of stopping.",
    )
    prose_only_behavior: Literal["nudge", "finish"] = Field(
        default="nudge",
        description="What to do when a turn contains no tool call. "
        "'nudge' injects no_tool_call_nudge after assistant prose and continues; "
        "'finish' ends the run even when the response has no text. "
        "continue_if_not_tool_call=False takes precedence over this policy.",
    )
    tool_call_execution: Literal["sequential", "concurrent"] = Field(
        default="sequential",
        description="Whether tool calls emitted in one model turn execute in "
        "model order or concurrently. Concurrent results are still appended "
        "in the original call order.",
    )
    tool_error_observation: Literal["json", "error_prefix"] = Field(
        default="json",
        description="How failed tool calls are shown to the model. 'json' keeps "
        "the shared loop's legacy JSON payload; 'error_prefix' renders the "
        "'[ERROR] <message>' observation.",
    )
    raise_on_tool_http_error: bool = Field(
        default=False,
        description="Convert unsuccessful tool HTTP responses to error observations. "
        "False preserves the legacy behavior of forwarding their response bodies.",
    )
    done_tool_requires_success: bool = Field(
        default=False,
        description="Require a successful terminal tool result before ending either execution mode. "
        "False preserves termination whenever a terminal tool is invoked.",
    )
    max_time_seconds: Optional[float] = Field(
        ...,
        description="Wall-clock budget for the loop, checked before each model "
        "call, or null for no budget. This is the agent's hard stop; a resource "
        "server's max_rollout_time_seconds is a softer budget that only makes "
        "tools return an error asking the model to submit.",
    )
    abort_on_tool_error_types: List[str] = Field(
        ...,
        description="Exception type names in a tool's error payload that abort "
        "the whole rollout instead of being fed back to the model. Empty means "
        "every tool error is fed back and the run continues.",
    )
    max_steps: Optional[int] = Field(
        default=None,
        description="Maximum model turns, or null for no turn cap.",
    )
    resources_server_retries: int = Field(
        default=0,
        ge=0,
        description="Extra attempts at seed_session and verify when the resources server answers "
        "502, 503 or 504, as a multi-worker server's session routing does when it cannot reach the "
        "worker holding the session. Both calls must be safe to repeat on that server. "
        "0 fails the rollout on the first such answer.",
    )
    keep_response_on_verify_failure: bool = Field(
        default=False,
        description="When verify fails after its retries, or its reply cannot be read or parsed, return "
        "the generated rollout as a masked zero (masked_verify_failure), instead of failing the run, "
        "whose empty error response a trainer cannot use. Also retries a reply lost in transport "
        "against a STATELESS verifier (verify_with_transport_retry).",
    )
    done_tools: List[str] = Field(
        default_factory=lambda: ["submit_final_result"],
        description="Tool names that signal the agent loop should terminate. "
        "Sequential execution skips later calls when a terminal tool is "
        "invoked; concurrent execution finishes the full batch. "
        "done_tool_requires_success controls whether a failed terminal call can end either mode.",
    )
    model_call_timeout: Optional[float] = Field(
        default=None,
        description="Timeout in seconds for each model server call. None = no timeout.",
    )
    tool_call_timeout: Optional[float] = Field(
        default=None,
        description="Timeout in seconds for each tool (resource server) call. None = no timeout.",
    )
    truncate_on_overflow: bool = Field(
        default=False,
        description="When True, drop the oldest exchange on context-overflow "
        "errors and retry. Intended for eval only — during training the full "
        "trajectory must be preserved so reward assignment is accurate.",
    )
    continue_if_not_tool_call: bool = Field(
        default=True,
        description="When True (Gym eval default), a turn with assistant text and "
        "no tool call injects no_tool_call_nudge and the loop continues. When False "
        "(GRPO overlay), that turn ends the episode so a synthetic user message "
        "cannot break NeMo-RL monotonic trajectories.",
    )


class FinanceAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class FinanceAgentVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class FinanceAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    # Per-trace tool-call counts (dicts for offline post-processing + flat obs_* scalars
    # for automatic mean/obs_* aggregation in agent_metrics and NeMo-RL WandB).
    obs_tool_calls_total: int = 0
    obs_tool_calls_by_name: Dict[str, int] = Field(default_factory=dict)
    obs_tool_errors_by_name: Dict[str, int] = Field(default_factory=dict)
    obs_tool_calls_web_search: int = 0
    obs_tool_calls_edgar_search: int = 0
    obs_tool_calls_sec_filing_search: int = 0
    obs_tool_calls_parse_html_page: int = 0
    obs_tool_calls_fetch_url: int = 0
    obs_tool_calls_retrieve_information: int = 0
    obs_tool_calls_calculator: int = 0
    obs_tool_calls_price_history: int = 0
    obs_tool_calls_python_exec: int = 0
    obs_tool_calls_submit_final_result: int = 0
    obs_tool_calls_final_answer: int = 0
    obs_tool_calls_other: int = 0

    # Trajectory turn and termination statistics.
    obs_agent_steps: int = 0
    obs_tool_call_turns: int = 0
    obs_parallel_tool_call_turns: int = 0
    obs_stopped_done_tool: bool = False
    obs_stopped_assistant_message: bool = False
    obs_stopped_max_turns: bool = False
    obs_stopped_max_time: bool = False
    obs_stopped_max_output_tokens: bool = False
    obs_stopped_error: bool = False

    # Tool-call error observability (shadow mode; does not modify reward).
    obs_tool_err_invalid_tool: int = 0
    obs_tool_err_invalid_args: int = 0
    obs_tool_err_usage: int = 0
    obs_tool_err_external: int = 0
    obs_tool_err_budget_limit: int = 0
    obs_tool_err_unknown: int = 0
    obs_tool_err_model_total: int = 0
    obs_has_model_tool_error: bool = False
    obs_positive_reward_with_model_tool_error: bool = False
    obs_tool_call_markup_leak_turns: int = 0

    # Main agent token usage (policy turns only; excludes retrieve_information).
    # None when usage / reasoning_tokens was not reported by the backend.
    obs_agent_input_tokens: Optional[int] = None
    obs_agent_output_tokens: Optional[int] = None
    obs_agent_reasoning_tokens: Optional[int] = None
    obs_agent_non_reasoning_tokens: Optional[int] = None

    # Retrieval LLM token usage (retrieve_information only; separated from obs_agent_*).
    obs_retrieval_calls: int = 0
    obs_retrieval_input_tokens: Optional[int] = 0
    obs_retrieval_output_tokens: Optional[int] = 0
    obs_retrieval_reasoning_tokens: Optional[int] = 0
    obs_retrieval_non_reasoning_tokens: Optional[int] = 0


class FinanceAgent(SimpleResponsesAPIAgent):
    config: FinanceAgentConfig

    @staticmethod
    def _is_context_overflow_error(exc: Exception) -> bool:
        """True when *exc* indicates the input exceeded the model's context window."""
        return _CONTEXT_OVERFLOW_RE.search(str(exc)) is not None

    @staticmethod
    def _is_model_output(item: Any) -> bool:
        """True for items that originated from a model response (not tool results or user messages)."""
        t = getattr(item, "type", None)
        if t in _MODEL_OUTPUT_TYPES:
            return True
        return t == "message" and getattr(item, "role", None) == "assistant"

    @staticmethod
    def _truncate_oldest_exchange(outputs: List[Any]) -> List[Any]:
        """Remove the oldest model-response + tool-results exchange from outputs.

        Skips the first contiguous block of model output items, then skips the
        following non-model items (tool results, injected user messages), and
        returns everything after that boundary.
        """
        if len(outputs) <= 1:
            return outputs

        i = 0
        n = len(outputs)

        while i < n and FinanceAgent._is_model_output(outputs[i]):
            i += 1

        while i < n and not FinanceAgent._is_model_output(outputs[i]):
            i += 1

        if i >= n:
            return outputs

        return outputs[i:]

    @staticmethod
    def _tool_error_message(tool_output: str, *, is_error: Optional[bool] = None) -> Optional[str]:
        """Use explicit tool status when available, falling back to the legacy payload.

        Two shapes arrive here. A reply from the resource server is wrapped as
        ``{"results": "<payload>"}`` where the payload is itself a JSON string,
        so an error is double-encoded and the inner object must be decoded
        separately. A tool call that never reached the server (timeout,
        transport failure) is rendered locally as a flat ``{"error": ...}``.

        Explicit status takes precedence over the payload, so successful tool
        text can contain an ``error`` field without being classified as a failure.
        """
        if is_error is not None:
            return tool_output if is_error else None
        payload = _decoded_object(tool_output)
        if payload is None:
            return None

        results = payload.get("results")
        if isinstance(results, str):
            inner = _decoded_object(results)
            if inner is not None and isinstance(inner.get("error"), str):
                return inner["error"]

        error = payload.get("error")
        return error if isinstance(error, str) else None

    def _aborting_error_type(self, tool_output: str, *, is_error: Optional[bool] = None) -> Optional[str]:
        """Return the abort-worthy exception type named in *tool_output*, if any."""
        if not self.config.abort_on_tool_error_types:
            return None
        error = self._tool_error_message(tool_output, is_error=is_error)
        if error is None:
            return None
        return next(
            (name for name in self.config.abort_on_tool_error_types if error.startswith(f"{name}:")),
            None,
        )

    def _render_tool_observation(self, tool_output: str, *, is_error: Optional[bool] = None) -> str:
        """Render an error for the selected harness without changing success output."""
        if self.config.tool_error_observation != "error_prefix":
            return tool_output
        error = self._tool_error_message(tool_output, is_error=is_error)
        if error is not None:
            return f"[ERROR] {error}"
        return tool_output

    async def _execute_tool_call(
        self,
        output_function_call: NeMoGymResponseFunctionToolCall,
        cookies: Any,
        declared_tools: List[Tuple[Optional[str], str]],
        declared_tool_schemas: Optional[Dict[Tuple[Optional[str], str], Dict[str, Any]]] = None,
    ) -> Tuple[str, Any, Optional[bool], str, Optional[Dict[str, Any]]]:
        """Execute one tool call and render failures as tool outputs.

        Only the request's function tools run, each named by its namespace and name: the resources server
        serves its lifecycle endpoints, such as verify and seed_session, at the same paths as its tools.
        """
        tool = (output_function_call.namespace or None, output_function_call.name)
        if tool not in declared_tools:
            available = ", ".join(_tool_label(*declared) for declared in declared_tools)
            error = f"Tool '{_tool_label(*tool)}' does not exist. Available tools: {available}"
            tool_output = (
                error if self.config.tool_error_observation == "error_prefix" else json.dumps({"error": error})
            )
            return (
                tool_output,
                None,
                True if self.config.tool_error_observation == "error_prefix" else None,
                ToolErrorType.INVALID_TOOL.value,
                None,
            )

        response_cookies = None
        is_error = None
        error_type = ToolErrorType.NONE.value
        retrieval_usage: Optional[Dict[str, Any]] = None
        schema_error: Optional[str] = None
        http_status: Optional[int] = None
        header_error_type: Optional[str] = None
        try:
            parsed_args = json.loads(output_function_call.arguments)
            schema = (declared_tool_schemas or {}).get(tool)
            schema_error = _validate_args_against_schema(parsed_args, schema)
            coro = self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path=f"/{output_function_call.name}",
                json=parsed_args,
                cookies=cookies,
            )
            api_response = await asyncio.wait_for(coro, timeout=self.config.tool_call_timeout)
            response_cookies = api_response.cookies
            raw_status = getattr(api_response, "status", None)
            http_status = raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else None
            headers = getattr(api_response, "headers", None) or {}
            retrieval_usage = _parse_retrieval_usage_header(headers.get(_RETRIEVAL_USAGE_HEADER))
            raw_error_type = headers.get(_TOOL_ERROR_TYPE_HEADER)
            if raw_error_type in _VALID_TOOL_ERROR_TYPES:
                header_error_type = raw_error_type
            if self.config.raise_on_tool_http_error:
                await raise_for_status(api_response)
            tool_output = (await api_response.content.read()).decode()
            error_header = headers.get(_TOOL_ERROR_HEADER)
            if error_header in ("true", "false"):
                is_error = error_header == "true"

            if header_error_type is not None:
                error_type = header_error_type
                if schema_error is not None and error_type in (
                    ToolErrorType.NONE.value,
                    ToolErrorType.UNKNOWN_ERROR.value,
                    ToolErrorType.TOOL_USAGE_ERROR.value,
                ):
                    error_type = ToolErrorType.INVALID_ARGS.value
            elif http_status == 422:
                error_type = ToolErrorType.INVALID_ARGS.value
            elif http_status == 404:
                error_type = ToolErrorType.INVALID_TOOL.value
            elif http_status is not None and (http_status >= 500 or http_status == 429):
                error_type = ToolErrorType.EXTERNAL_ERROR.value
            elif schema_error is not None:
                error_type = ToolErrorType.INVALID_ARGS.value
            elif self._tool_error_message(tool_output, is_error=is_error) is not None:
                error_type = ToolErrorType.UNKNOWN_ERROR.value
            else:
                error_type = ToolErrorType.NONE.value
        except asyncio.TimeoutError:
            logger.warning(
                "Tool call '%s' timed out after %ss",
                output_function_call.name,
                self.config.tool_call_timeout,
            )
            error = (
                f"Tool call timed out after {self.config.tool_call_timeout}s. "
                "Please try a different approach or submit your final answer."
            )
            tool_output = (
                error if self.config.tool_error_observation == "error_prefix" else json.dumps({"error": error})
            )
            is_error = True if self.config.tool_error_observation == "error_prefix" else None
            error_type = ToolErrorType.EXTERNAL_ERROR.value
        except Exception as e:
            logger.error(
                "Tool call '%s' failed: %s: %s",
                output_function_call.name,
                type(e).__name__,
                e,
            )
            error = (
                f"Tool call failed: {type(e).__name__}: {e}. "
                "Please try a different approach or submit your final answer."
            )
            tool_output = (
                error if self.config.tool_error_observation == "error_prefix" else json.dumps({"error": error})
            )
            is_error = True if self.config.tool_error_observation == "error_prefix" else None
            if header_error_type is not None:
                error_type = header_error_type
            elif isinstance(e, (json.JSONDecodeError, TypeError)):
                error_type = ToolErrorType.INVALID_ARGS.value
            elif http_status == 422 or (isinstance(e, ClientResponseError) and e.status == 422):
                error_type = ToolErrorType.INVALID_ARGS.value
            elif http_status == 404 or (isinstance(e, ClientResponseError) and e.status == 404):
                error_type = ToolErrorType.INVALID_TOOL.value
            elif (
                (http_status is not None and (http_status >= 500 or http_status == 429))
                or (isinstance(e, ClientResponseError) and (e.status >= 500 or e.status == 429))
                or isinstance(e, (ClientError, OSError))
            ):
                error_type = ToolErrorType.EXTERNAL_ERROR.value
            elif schema_error is not None:
                error_type = ToolErrorType.INVALID_ARGS.value
            else:
                error_type = ToolErrorType.UNKNOWN_ERROR.value
        return tool_output, response_cookies, is_error, error_type, retrieval_usage

    @staticmethod
    def _merge_cookies(cookies: Any, updates: List[Any]) -> Any:
        """Merge concurrent response cookies deterministically in call order."""
        merged = dict(cookies.items())
        for update in updates:
            if update is not None:
                merged.update(update.items())
        return merged

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        body = body.model_copy(deep=True)

        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]
        declared_tools = [(None, tool["name"]) for tool in body.tools if tool.get("type") == "function"] + [
            (tool["name"], function["name"])
            for tool in body.tools
            if tool.get("type") == "namespace"
            for function in tool.get("tools") or []
            if function.get("type") == "function"
        ]
        declared_tool_schemas = _extract_declared_tool_schemas(body.tools)

        new_outputs: List[Any] = []
        tool_call_error_status: dict[str, bool] = {}
        tool_call_error_types: dict[str, str] = {}
        retrieval_usage_acc: Optional[Dict[str, Any]] = None
        final_model_turn_start = 0
        usage = None
        step = 0
        last_model_response: Optional[NeMoGymResponse] = None
        model_server_cookies = None
        resources_server_cookies = request.cookies

        done_tools_set = set(self.config.done_tools)
        max_steps = self.config.max_steps
        max_time_seconds = self.config.max_time_seconds
        started_at = time.monotonic()
        stop_reason = StopReason.ERROR
        error_cause: Optional[ErrorCause] = None

        # Check max_steps at the TOP so we never start a turn past the limit.
        while max_steps is None or step < max_steps:
            # Checked before the turn's query, so an exhausted budget ends the
            # run rather than paying for one more call.
            if max_time_seconds is not None:
                elapsed = time.monotonic() - started_at
                if elapsed >= max_time_seconds:
                    logger.warning(
                        "Time budget exhausted (%.0fs / %.0fs) after %d steps — terminating agent loop",
                        elapsed,
                        max_time_seconds,
                        step,
                    )
                    stop_reason = StopReason.MAX_TIME
                    break

            step += 1
            new_body = body.model_copy(update={"input": body.input + new_outputs})

            try:
                coro = self.server_client.post(
                    server_name=self.config.model_server.name,
                    url_path=self.url_path_for_request("/v1/responses", request),
                    json=new_body,
                    cookies=model_server_cookies,
                )
                model_resp_raw = await asyncio.wait_for(coro, timeout=self.config.model_call_timeout)

                await raise_for_status(model_resp_raw)
                model_response_json = await get_response_json(model_resp_raw)
                model_server_cookies = model_resp_raw.cookies
                model_response = NeMoGymResponse.model_validate(model_response_json)
            except asyncio.TimeoutError:
                logger.warning(
                    "Model call timed out after %ss on step %d — terminating agent loop",
                    self.config.model_call_timeout,
                    step,
                )
                stop_reason = StopReason.ERROR
                error_cause = ErrorCause.MODEL_CALL_FAILED
                break
            except Exception as e:
                if self.config.truncate_on_overflow and self._is_context_overflow_error(e):
                    truncated = self._truncate_oldest_exchange(new_outputs)
                    if len(truncated) < len(new_outputs):
                        logger.info(
                            "Context overflow on step %d — truncated oldest exchange: %d → %d output items",
                            step,
                            len(new_outputs),
                            len(truncated),
                        )
                        new_outputs = truncated
                        continue
                logger.error("Model call failed on step %d: %s: %s", step, type(e).__name__, e)
                stop_reason = StopReason.ERROR
                error_cause = (
                    ErrorCause.CONTEXT_OVERFLOW if self._is_context_overflow_error(e) else ErrorCause.MODEL_CALL_FAILED
                )
                break

            output = model_response.output
            last_model_response = model_response
            final_model_turn_start = len(new_outputs)
            new_outputs.extend(output)

            usage = accumulate_response_usage(usage, model_response.usage)

            if model_response.incomplete_details and model_response.incomplete_details.reason == "max_output_tokens":
                stop_reason = StopReason.MAX_OUTPUT_TOKENS
                break

            all_fn_calls: List[NeMoGymResponseFunctionToolCall] = [o for o in output if o.type == "function_call"]
            all_output_messages: List[NeMoGymResponseOutputMessage] = [
                o for o in output if o.type == "message" and o.role == "assistant"
            ]

            if not all_fn_calls:
                if all_output_messages and not self.config.continue_if_not_tool_call:
                    logger.info(
                        "Text-only turn on step %d with continue_if_not_tool_call=false — terminating agent loop",
                        step,
                    )
                    stop_reason = StopReason.TEXT_ONLY
                    break
                if self.config.prose_only_behavior == "finish":
                    stop_reason = StopReason.ASSISTANT_MESSAGE
                    break
            if not all_fn_calls and all_output_messages:
                logger.info(
                    "Text-only turn on step %d — injecting no-tool-call nudge",
                    step,
                )
                new_outputs.append(NeMoGymEasyInputMessage(role="user", content=self.config.no_tool_call_nudge))
                continue

            done = False
            aborted = False
            if self.config.tool_call_execution == "concurrent":
                results = await asyncio.gather(
                    *(
                        self._execute_tool_call(call, resources_server_cookies, declared_tools, declared_tool_schemas)
                        for call in all_fn_calls
                    )
                )
                resources_server_cookies = self._merge_cookies(
                    resources_server_cookies,
                    [cookies for _, cookies, _, _, _ in results],
                )
                for output_function_call, (
                    tool_output,
                    _,
                    is_error,
                    call_error_type,
                    call_retrieval_usage,
                ) in zip(all_fn_calls, results):
                    if is_error is not None:
                        tool_call_error_status[output_function_call.call_id] = is_error
                    tool_call_error_types[output_function_call.call_id] = call_error_type
                    if call_retrieval_usage is not None:
                        retrieval_usage_acc = _accumulate_retrieval_usage(retrieval_usage_acc, call_retrieval_usage)
                    new_outputs.append(
                        NeMoGymFunctionCallOutput(
                            type="function_call_output",
                            call_id=output_function_call.call_id,
                            output=self._render_tool_observation(tool_output, is_error=is_error),
                        )
                    )

                # All calls in a concurrent batch run. An accepted terminal
                # call takes precedence over other failures in that same batch.
                done = any(
                    call.name in done_tools_set
                    and (
                        not self.config.done_tool_requires_success
                        or self._tool_error_message(tool_output, is_error=is_error) is None
                    )
                    for call, (tool_output, _, is_error, _, _) in zip(all_fn_calls, results)
                )
                if done:
                    stop_reason = StopReason.DONE_TOOL
                else:
                    aborted = any(
                        self._aborting_error_type(tool_output, is_error=is_error)
                        for tool_output, _, is_error, _, _ in results
                    )
                    if aborted:
                        stop_reason = StopReason.ERROR
                        error_cause = ErrorCause.TOOL_ABORTED

                if done or aborted:
                    break
                continue

            for output_function_call in all_fn_calls:
                (
                    tool_output,
                    response_cookies,
                    is_error,
                    call_error_type,
                    call_retrieval_usage,
                ) = await self._execute_tool_call(
                    output_function_call,
                    resources_server_cookies,
                    declared_tools,
                    declared_tool_schemas,
                )
                if response_cookies is not None:
                    resources_server_cookies = response_cookies
                if is_error is not None:
                    tool_call_error_status[output_function_call.call_id] = is_error
                tool_call_error_types[output_function_call.call_id] = call_error_type
                if call_retrieval_usage is not None:
                    retrieval_usage_acc = _accumulate_retrieval_usage(retrieval_usage_acc, call_retrieval_usage)

                tool_response = NeMoGymFunctionCallOutput(
                    type="function_call_output",
                    call_id=output_function_call.call_id,
                    output=self._render_tool_observation(tool_output, is_error=is_error),
                )
                new_outputs.append(tool_response)

                if output_function_call.name in done_tools_set and (
                    not self.config.done_tool_requires_success
                    or self._tool_error_message(tool_output, is_error=is_error) is None
                ):
                    logger.info(
                        "Tool '%s' signaled done — terminating agent loop",
                        output_function_call.name,
                    )
                    done = True
                    stop_reason = StopReason.DONE_TOOL
                    break

                if error_type := self._aborting_error_type(tool_output, is_error=is_error):
                    logger.error(
                        "Tool '%s' raised %s — aborting rollout",
                        output_function_call.name,
                        error_type,
                    )
                    aborted = True
                    stop_reason = StopReason.ERROR
                    error_cause = ErrorCause.TOOL_ABORTED
                    break

            if done or aborted:
                break
        else:
            if max_steps is not None:
                stop_reason = StopReason.MAX_TURNS

        if stop_reason is StopReason.MAX_TURNS:
            logger.warning("Reached max_steps=%d — terminating agent loop", max_steps)

        logger.info("Agent loop finished after %d steps: stop_reason=%s", step, stop_reason.value)

        if last_model_response is None:
            logger.error("Agent loop terminated without any successful model response")
            last_model_response = NeMoGymResponse(
                id="error",
                created_at=0.0,
                model="error",
                object="response",
                output=new_outputs or [],
                tools=[],
                parallel_tool_calls=False,
                tool_choice="auto",
            )

        cookie_items = list(resources_server_cookies.items())
        if model_server_cookies:
            cookie_items.extend(model_server_cookies.items())
        for k, v in cookie_items:
            response.set_cookie(k, v)

        last_model_response.output = new_outputs
        last_model_response.usage = usage
        # Carry why the loop ended into the rollout. Without this the stop reason
        # exists only in the agent's log, so a results file cannot distinguish an
        # answer the model chose to submit from one cut short by the time budget or
        # a tool abort. ``metadata`` is the Responses API's own string-keyed side
        # channel, so it survives verify() untouched.
        last_model_response.metadata = {
            **(last_model_response.metadata or {}),
            "stop_reason": stop_reason.value,
            "steps": str(step),
        }
        if error_cause is not None:
            last_model_response.metadata["error_cause"] = error_cause.value
        if tool_call_error_status:
            # Keep explicit provenance for stateless reverification without
            # adding fields to the shared Responses API tool-output type.
            last_model_response.metadata["tool_call_error_status"] = json.dumps(tool_call_error_status)
        if tool_call_error_types:
            last_model_response.metadata["tool_call_error_types"] = json.dumps(tool_call_error_types)
        if retrieval_usage_acc is not None:
            last_model_response.metadata["retrieval_usage"] = json.dumps(retrieval_usage_acc)
        if stop_reason is StopReason.ASSISTANT_MESSAGE:
            last_model_response.metadata["final_model_turn_start"] = str(final_model_turn_start)
        return last_model_response

    @staticmethod
    def _attach_observability(verify_response: FinanceAgentVerifyResponse) -> FinanceAgentVerifyResponse:
        obs = compute_rollout_observability(verify_response.response, float(verify_response.reward))
        return verify_response.model_copy(update=obs)

    async def run(self, request: Request, body: FinanceAgentRunRequest) -> FinanceAgentVerifyResponse:
        try:
            return await self._run_inner(request, body)
        except Exception as e:
            logger.error("run() failed — returning reward=0: %s: %s", type(e).__name__, e)
            # The reward stays 0; the rollout is recorded as scored despite the crash.
            observe_scored_despite_failure(
                boundary=FailureBoundary.AGENT,
                failure_kind=AGENT_RUN_ERROR,
                failure_reason=f"run() failed and was scored 0: {type(e).__name__}: {e}",
                stage="agent",
            )
            empty_response = NeMoGymResponse(
                id="error",
                created_at=0.0,
                model="error",
                object="response",
                output=[],
                tools=[],
                parallel_tool_calls=False,
                tool_choice="auto",
                metadata={"stop_reason": StopReason.ERROR.value},
            )
            return self._attach_observability(
                FinanceAgentVerifyResponse(
                    responses_create_params=body.responses_create_params,
                    response=empty_response,
                    reward=0.0,
                )
            )

    async def _post_resources_server(self, url_path: str, json: Any, cookies: Any) -> Any:
        """POST to the resources server, retrying the gateway statuses up to resources_server_retries times."""
        attempts = self.config.resources_server_retries + 1
        for attempt in range(1, attempts + 1):
            response = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path=url_path,
                json=json,
                cookies=cookies,
            )
            if response.ok or response.status not in _RETRYABLE_RESOURCES_STATUSES or attempt == attempts:
                await raise_for_status(response)
                return response
            try:
                content = await response.content.read()
            except (ClientError, TimeoutError) as error:
                content = f"<error body unavailable: {type(error).__name__}: {error}>".encode()
            delay = min(2.0 ** (attempt - 1), 10.0)
            logger.warning(
                "%s returned %s (attempt %d/%d), retrying in %.0fs: %s",
                url_path,
                response.status,
                attempt,
                attempts,
                delay,
                content[:1000].decode(errors="replace"),
            )
            await asyncio.sleep(delay)

    async def _run_inner(self, request: Request, body: FinanceAgentRunRequest) -> FinanceAgentVerifyResponse:
        cookies = request.cookies

        seed_session_response = await self._post_resources_server("/seed_session", body.model_dump(), cookies)
        cookies = seed_session_response.cookies

        response = await self.server_client.post(
            server_name=self.config.name,
            url_path=self.url_path_for_run("/v1/responses", body),
            json=body.responses_create_params,
            cookies=cookies,
        )
        await raise_for_status(response)
        cookies = response.cookies

        verify_request = FinanceAgentVerifyRequest.model_validate(
            body.model_dump() | {"response": await get_response_json(response)}
        )

        verify_request_data = verify_request.model_dump()

        async def verify() -> FinanceAgentVerifyResponse:
            verify_response = await self._post_resources_server("/verify", verify_request_data, cookies)
            return self._attach_observability(
                FinanceAgentVerifyResponse.model_validate(await get_response_json(verify_response))
            )

        if not self.config.keep_response_on_verify_failure:
            return await verify()
        try:
            return await verify_with_transport_retry(
                verify, server_client=self.server_client, server_name=self.config.resources_server.name
            )
        except NgFailureEvent as failure:
            cause = failure.__cause__
            logger.error("verify failed — keeping the rollout masked: %s: %s", type(cause).__name__, cause)
            result = masked_verify_failure(verify_request_data, failure)
            # NeMo RL versions that predate the top-level field read instance_config.
            result["instance_config"] = {**(result.get("instance_config") or {}), "mask_sample": True}
            return self._attach_observability(FinanceAgentVerifyResponse.model_validate(result))

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Proxy aggregate_metrics to the resources server and place obs_* after official metrics."""
        response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/aggregate_metrics",
            json=body,
        )
        await raise_for_status(response)
        metrics = AggregateMetrics.model_validate(await get_response_json(response))
        return postprocess_observability_metrics(metrics, body.verify_responses)


if __name__ == "__main__":
    FinanceAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = FinanceAgent.run_webserver()  # noqa: F401
