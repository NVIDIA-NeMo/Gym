# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Separate gradeable model endings from unavailable episode execution."""

from __future__ import annotations

from openai import APIConnectionError, APIStatusError


MODEL_ENDINGS = frozenset(
    {
        "action_budget",
        "time_budget",
        "step_budget",
        "invalid_output",
        "output_token_limit",
        "model_rejection",
        "repeated_action",
    }
)


def call_failure(error: Exception, structured_kind: str | None, *, response_state: dict | None = None) -> dict:
    """Use typed provider/schema evidence, never arbitrary error-text patterns."""
    if structured_kind in {"malformed_tool_call", "output_token_limit"}:
        return {
            "origin": "model",
            "termination": "output_token_limit" if structured_kind == "output_token_limit" else "invalid_output",
        }
    # The SDK wraps provider exceptions; retain their typed causal evidence.
    seen = set()
    cause = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, (APIStatusError, APIConnectionError)):
            error = cause
            break
        cause = cause.__cause__ or cause.__context__
    if isinstance(error, APIStatusError):
        status = error.status_code
        return {
            "origin": "model" if status in {400, 413, 422} else "evaluation",
            "termination": "model_rejection" if status in {400, 413, 422} else "provider_error",
            "status_code": status,
        }
    if isinstance(error, APIConnectionError):
        return {"origin": "evaluation", "termination": "provider_error"}
    # A healthy completion choice with no action text is a model output failure,
    # not the SDK's internally generated provider-error status.
    if (
        response_state
        and response_state.get("finish_reason") == "stop"
        and response_state.get("has_completion_text") is False
    ):
        return {"origin": "model", "termination": "invalid_output"}
    return {"origin": "evaluation", "termination": "runtime_error"}


def gradeable_actor(actor: dict) -> bool:
    """Require a finished actor process and an explicit model ending for partial work."""
    if actor.get("failure_origin") == "evaluation":
        return False
    if actor.get("status") == "completed":
        return True
    return (
        actor.get("status") == "incomplete"
        and actor.get("failure_origin") == "model"
        and actor.get("termination") in MODEL_ENDINGS
    )
