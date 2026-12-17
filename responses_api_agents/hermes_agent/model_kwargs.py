# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared model-request adaptation for host and sandbox Hermes runtimes (stdlib only)."""

import hashlib
import json
from typing import Any


_INLINE_TOKEN_FIELDS = frozenset(
    {"prompt_token_ids", "generation_token_ids", "generation_log_probs", "routed_experts"}
)


def _message_identity_state(message: dict[str, Any]) -> bytes | None:
    # Timestamp, persistence flags and token arrays do not change authored content. Refuse
    # identity reuse when anything else is rewritten after the original construction hook.
    excluded = _INLINE_TOKEN_FIELDS | {"timestamp"}
    if any(not isinstance(key, str) for key in message):
        return None
    payload = {key: value for key, value in message.items() if not key.startswith("_") and key not in excluded}
    try:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()).digest()
    except (TypeError, ValueError):
        return None


def retained_terminal_response_id(agent: Any, result: dict[str, Any]) -> str | None:
    """Identify a retained final assistant object without guessing from content or API-call order."""
    if result.get("interrupted") or result.get("failed") or result.get("response_transformed"):
        return None
    messages = result.get("messages") or []
    final = messages[-1] if messages else None
    if not isinstance(final, dict) or final.get("role") != "assistant" or final.get("tool_calls"):
        return None
    witnesses = [entry for entry in getattr(agent, "_gym_message_response_ids", []) if entry[0] is final]
    identities = {entry[1] for entry in witnesses}
    state = _message_identity_state(final)
    if len(identities) != 1 or state is None or any(entry[2] != state for entry in witnesses):
        return None
    response_id = identities.pop()
    declared = result.get("terminal_response_id")
    return response_id if declared in (None, response_id) else None


def _retains_sampled_text(sampled: dict[str, Any], saved: dict[str, Any]) -> bool:
    from agent.conversation_loop import _STALE_MARKER_RE

    if any(saved.get(key) != value for key, value in sampled.items() if key != "content" and value):
        return False
    sampled_content = sampled.get("content")
    visible = saved.get("content") or ""
    # The pinned tool-round handler removes bare markers after building the message.
    if saved.get("tool_calls") and _STALE_MARKER_RE.fullmatch(visible.strip()):
        return False
    if (sampled_content or "") == visible:
        return True
    # Hermes can split an inline reasoning block from the visible text at storage time.
    reasoning = saved.get("reasoning")
    return reasoning is not None and sampled_content == f"<think>{reasoning}</think>{visible}"


# Where a Chat Completions usage holds each count (details object or None, field), and the session counter Hermes
# keeps it in. The counters are the ones sandbox_runner.py exports as the run's usage.
_USAGE_SESSION_COUNTERS = (
    (None, "prompt_tokens", "session_prompt_tokens"),
    (None, "completion_tokens", "session_completion_tokens"),
    ("prompt_tokens_details", "cached_tokens", "session_cache_read_tokens"),
    ("completion_tokens_details", "reasoning_tokens", "session_reasoning_tokens"),
)


def _session_counts(agent: Any) -> list[Any]:
    return [getattr(agent, counter, None) for _, _, counter in _USAGE_SESSION_COUNTERS]


def _count_usage(agent: Any, usage: Any) -> None:
    for details, field, counter in _USAGE_SESSION_COUNTERS:
        value = getattr(getattr(usage, details, None) if details else usage, field, None)
        current = getattr(agent, counter, None)
        if type(value) is int and type(current) is int:
            setattr(agent, counter, current + value)


class _SummaryCompatChildren(list):
    """Install Gym's summary adapter before a delegated child starts running."""

    _gym_child_hook_supported = True

    def append(self, child: Any) -> None:
        self._gym_prepare_child(child)
        super().append(child)


def _without_stale_token_echo(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # The worker splices an echoed prefix at the *last assistant* boundary. An older echo would skip intervening turns.
    latest = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "assistant"), None)
    outgoing = messages
    for i, message in enumerate(messages):
        if _INLINE_TOKEN_FIELDS.isdisjoint(message):
            continue
        if i == latest and message.get("prompt_token_ids") and message.get("generation_token_ids"):
            continue
        if outgoing is messages:
            outgoing = messages.copy()
        outgoing[i] = {key: value for key, value in message.items() if key not in _INLINE_TOKEN_FIELDS}
    return outgoing


def _model_api_kwargs(kwargs: dict[str, Any], *, preserve_reasoning_history: bool) -> dict[str, Any]:
    kwargs = kwargs.copy()
    extra_body = dict(kwargs.get("extra_body") or {})
    # The SDK lets extra_body override the ordinary request body.
    body = extra_body if "messages" in extra_body else kwargs
    if isinstance(body.get("messages"), list):
        body["messages"] = _without_stale_token_echo(body["messages"])
    metadata = dict(kwargs.get("metadata") or {})
    template_kwargs = json.loads(metadata.pop("chat_template_kwargs", None) or "{}")
    template_kwargs.update(extra_body.pop("chat_template_kwargs", None) or {})
    # Thinking mode belongs to the Model Server; only history preservation is harness-owned.
    template_kwargs.pop("enable_thinking", None)
    if preserve_reasoning_history:
        template_kwargs["truncate_history_thinking"] = False
    # Gym rejects chat_template_kwargs at the top level, where the SDK expands extra_body.
    if template_kwargs:
        metadata["chat_template_kwargs"] = json.dumps(template_kwargs)
    if extra_body:
        kwargs["extra_body"] = extra_body
    else:
        kwargs.pop("extra_body", None)
    if metadata:
        kwargs["metadata"] = metadata
    else:
        kwargs.pop("metadata", None)
    return kwargs


def _keep_sampled_continuation_fragments(collapse: Any) -> Any:
    """Keep each sampled continuation fragment when Hermes stops continuing a truncated reply.

    At its continuation ceiling Hermes replaces the turn's fragment rows, which carry Gym's token IDs and log
    probabilities, with one stitched assistant row that has none. The turn ends right after, so restore the rows
    as a recovered continuation leaves them: fragments and continuation prompts, unflagged.
    """

    def collapse_and_keep(
        agent: Any, messages: list[Any], current_turn_user_idx: Any, *, finish_reason: str, parts: Any = None
    ) -> str:
        valid_index = isinstance(current_turn_user_idx, int) and current_turn_user_idx >= 0
        start = current_turn_user_idx + 1 if valid_index else 0
        before = list(messages[start:])
        partial = collapse(agent, messages, current_turn_user_idx, finish_reason=finish_reason, parts=parts)
        # Only the ceiling ("length") ends the turn here; the error path's trail may end on an unanswered prompt.
        if finish_reason != "length" or not any(
            isinstance(row, dict) and row.get("_length_continuation_fragment") for row in before
        ):
            return partial
        for row in before:
            if isinstance(row, dict):
                row.pop("_length_continuation_fragment", None)
                row.pop("_length_continuation_nudge", None)
        messages[start:] = before
        agent._session_messages = messages
        return partial

    collapse_and_keep._gym_keeps_fragments = True
    return collapse_and_keep


def _install_continuation_fragment_capture() -> None:
    try:
        from agent import turn_truncation
    except ImportError:  # Not running inside the pinned Hermes runtime.
        return
    if not getattr(turn_truncation.collapse_continuation_trail, "_gym_keeps_fragments", False):
        turn_truncation.collapse_continuation_trail = _keep_sampled_continuation_fragments(
            turn_truncation.collapse_continuation_trail
        )


def configure_model_calls(
    agent: Any, *, preserve_reasoning_history: bool, retain_inline_tokens_on_tool_id_change: bool = False
) -> None:
    """Adapt primary and delegated Hermes calls to Gym's model and training contracts."""
    if getattr(agent, "_gym_model_calls_configured", False):
        return
    agent._disable_streaming = agent._disable_streaming_seed = True
    _install_continuation_fragment_capture()
    original_build_kwargs = agent._build_api_kwargs
    original_build_message = agent._build_assistant_message
    original_handle_max_iterations = agent._handle_max_iterations

    def build_kwargs(api_messages: list, tools_for_api: list | None = None) -> dict[str, Any]:
        kwargs = _model_api_kwargs(
            original_build_kwargs(api_messages, tools_for_api=tools_for_api),
            preserve_reasoning_history=preserve_reasoning_history,
        )
        kwargs["stream"] = False
        # Hermes doubles the output cap on each truncation retry, up to 32,768 tokens. Gym's `max_tokens` is the
        # per-call budget that runs are compared and trained under, so keep every call within it.
        configured = getattr(agent, "max_tokens", None)
        if isinstance(configured, int):
            for key in ("max_tokens", "max_completion_tokens"):
                if isinstance(kwargs.get(key), int) and kwargs[key] > configured:
                    kwargs[key] = configured
        return kwargs

    summary_responses: list[tuple[str | None, dict[str, Any], str | None]] | None = None
    summary_usages: list[Any] = []
    # Strong object references avoid ID reuse and never add adapter fields to native history.
    agent._gym_message_response_ids = []

    def remember_message(message: dict[str, Any], response_id: str | None) -> None:
        state = _message_identity_state(message) if response_id is not None else None
        if state is not None:
            agent._gym_message_response_ids.append((message, response_id, state))

    def capture_token_data(original_normalize: Any) -> Any:
        def normalize(response: Any, **kwargs: Any) -> Any:
            return attach_token_data(response, original_normalize(response, **kwargs))

        return normalize

    def attach_token_data(response: Any, normalized: Any) -> Any:
        raw = response.choices[0].message
        response_id = getattr(response, "id", None)
        if not isinstance(response_id, str) or not response_id.strip():
            response_id = None
        bundle = {key: value for key in _INLINE_TOKEN_FIELDS if (value := getattr(raw, key, None)) is not None}
        # Keep the sample on its exact response so retries and delegated calls cannot exchange evidence.
        normalized.provider_data = {
            **(normalized.provider_data or {}),
            "gym_response_id": response_id,
            "gym_training": bundle,
            "gym_sampled_text": raw.model_dump(
                exclude={"role", "tool_calls", *_INLINE_TOKEN_FIELDS}, exclude_none=True
            ),
            "gym_sampled_tool_ids": [call.id for call in raw.tool_calls or []],
            "gym_sampled_functions": [
                {"name": call.function.name, "arguments": call.function.arguments}
                if getattr(call, "function", None) is not None
                else None
                for call in raw.tool_calls or []
            ],
        }
        if summary_responses is not None:
            # The summary handler keeps only plain text, discarding other sampled fields.
            other_fields = raw.model_dump(exclude={"role", "content", *_INLINE_TOKEN_FIELDS}, exclude_none=True)
            text = None if any(other_fields.values()) else raw.content
            summary_responses.append((text, bundle, response_id))
            summary_usages.append(getattr(response, "usage", None))
        return normalized

    original_get_transport = agent._get_transport

    def get_transport(api_mode: str | None = None) -> Any:
        # Hermes clears its transport cache when it rebuilds the client after transient errors, so wrap every
        # transport it creates, not only the first cached one, or later turns lose their token IDs.
        transport = original_get_transport(api_mode)
        if (
            (api_mode or agent.api_mode) == "chat_completions"
            and transport is not None
            and not getattr(transport, "_gym_token_capture", False)
        ):
            transport.normalize_response = capture_token_data(transport.normalize_response)
            transport._gym_token_capture = True
        return transport

    agent._get_transport = get_transport
    get_transport("chat_completions")

    def build_message(assistant_message: Any, finish_reason: str) -> dict[str, Any]:
        message = original_build_message(assistant_message, finish_reason)
        provider_data = assistant_message.provider_data or {}
        # Compare functions in emission order. Hermes can rename the call IDs it uses to pair tool results.
        calls = message.get("tool_calls") or []
        functions = [call.get("function") for call in calls]
        ids_match = [call.get("id") for call in calls] == provider_data.get("gym_sampled_tool_ids", [])
        sampled = provider_data.get("gym_sampled_text")
        if (
            sampled is not None
            and (ids_match or retain_inline_tokens_on_tool_id_change)
            and functions == provider_data.get("gym_sampled_functions", [])
        ):
            if _retains_sampled_text(sampled, message):
                message.update(provider_data.get("gym_training", {}))
                if not calls:
                    remember_message(message, provider_data.get("gym_response_id"))
            elif finish_reason == "length" and not calls and isinstance(sampled.get("content"), str):
                # Hermes's continuation trail keeps the sampled fragment tokens while trimming displayed whitespace.
                trimmed = {**sampled, "content": sampled["content"].strip()}
                if _retains_sampled_text(trimmed, message):
                    message.update(provider_data.get("gym_training", {}))
        return message

    def handle_max_iterations(messages: list[dict[str, Any]], api_call_count: int) -> str:
        if not getattr(agent, "_gym_iteration_limit_reached", False):
            agent._gym_iteration_limit_reached = True
            callback = getattr(agent, "_gym_on_iteration_limit_reached", None)
            invocation_id = getattr(agent, "_gym_invocation_id", None)
            if callable(callback) and isinstance(invocation_id, str):
                callback(invocation_id=invocation_id)
        # The summary appends plain text directly instead of calling _build_assistant_message.
        # Only the successful final attempt owns the newly appended assistant turn.
        nonlocal summary_responses
        summary_responses = []
        summary_usages.clear()
        original_length = len(messages)
        counts_before = _session_counts(agent)
        try:
            summary = original_handle_max_iterations(messages, api_call_count)
            if summary_responses and len(messages) > original_length and messages[-1].get("role") == "assistant":
                text, bundle, response_id = summary_responses[-1]
                if isinstance(text, str) and text == messages[-1].get("content"):
                    messages[-1].update(bundle)
                    remember_message(messages[-1], response_id)
            return summary
        finally:
            summary_responses = None
            # Hermes adds a reply's usage to the agent's session counters in its turn loop, and requests the
            # summary outside it. Count every attempt here, unless the counters moved: then Hermes counted them,
            # or the sandbox observer counted the earlier attempts and counts the last one when the run ends.
            if _session_counts(agent) == counts_before:
                for usage in summary_usages:
                    _count_usage(agent, usage)

    agent._build_api_kwargs = build_kwargs
    agent._build_assistant_message = build_message
    agent._handle_max_iterations = handle_max_iterations
    agent._gym_model_calls_configured = True

    children = getattr(agent, "_active_children", None)
    if isinstance(children, list):
        if not getattr(children, "_gym_child_hook_supported", False):
            children = _SummaryCompatChildren(children)
            agent._active_children = children
        children._gym_prepare_child = lambda child: configure_model_calls(
            child,
            preserve_reasoning_history=preserve_reasoning_history,
            retain_inline_tokens_on_tool_id_change=retain_inline_tokens_on_tool_id_change,
        )
