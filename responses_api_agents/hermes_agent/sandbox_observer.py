# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect Hermes events inside a sandbox without importing NeMo Gym."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable
from contextvars import ContextVar
from copy import deepcopy
from time import monotonic, time
from typing import Any
from uuid import uuid4


# Revalidate these private hooks and session counters when updating the upstream pin.
_COMPACTION_METHOD = "_compress_context"
_CONTEXT_COMPRESSOR_ATTR = "context_compressor"
_COMPRESSION_COUNT_ATTR = "compression_count"
_COMPRESSED_TOKENS_ATTR = "last_prompt_tokens"
_COMPACTION_MESSAGES_ARG = "messages"
_COMPACTION_INPUT_TOKENS_ARG = "approx_tokens"
_SUMMARY_CALL_FUNCTION = "call_llm"
# Hermes counts the model calls it dropped in a row at its stale timeout here, and resets it when a call answers.
_STALE_STREAK_ATTR = "_consecutive_stale_streams"
COMPRESSION_TASK = "compression"

# Exported result field -> Hermes session counter; shared with sandbox_runner.py.
SESSION_TOKEN_COUNTERS = {
    "prompt_tokens": "session_prompt_tokens",
    "completion_tokens": "session_completion_tokens",
    "cache_read_tokens": "session_cache_read_tokens",
    "reasoning_tokens": "session_reasoning_tokens",
}
# Chat Completions totals use the same names in the exported result.
_USAGE_TOTAL_FIELDS = ("prompt_tokens", "completion_tokens")
# Chat Completions details object, nested field, exported result field.
_USAGE_DETAIL_FIELDS = (
    ("prompt_tokens_details", "cached_tokens", "cache_read_tokens"),
    ("completion_tokens_details", "reasoning_tokens", "reasoning_tokens"),
)

_SUMMARY_CAPTURE: ContextVar[Any] = ContextVar("gym_hermes_summary_capture", default=None)


def _message_key(message: Any) -> tuple[Any, ...]:
    """The fields that tell one conversation message from another: role, content and tool call IDs."""
    if not isinstance(message, dict):
        return (None, message, None, ())
    calls = message.get("tool_calls") or []
    return (
        message.get("role"),
        message.get("content"),
        message.get("tool_call_id"),
        tuple(call.get("id") if isinstance(call, dict) else None for call in calls),
    )


def _continuation_start(compacted: list[tuple[Any, tuple[Any, ...]]], messages: list[Any]) -> tuple[int, bool]:
    """Index of the first message added after a compaction, and whether the compacted list's end was found.

    `compacted` holds each message of the compacted list with the key it had then. Hermes later merges the summary
    message into the assistant message after it, so the conversation can be shorter than the compacted list was,
    and it adds fields to messages it keeps. So the compacted list's last message is looked up as the same object,
    then by key, and never by position alone.

    When that message is no longer there, the boundary is unknown and no length is assumed. The index then follows
    the last message that is still the same object as, or has the key of, a message of the compacted list, and is
    0 when there is none. Messages from before the compaction may then appear twice; a message added after it is
    kept unless it has the key of a compacted one.
    """
    if not compacted:
        return 0, True
    last, last_key = compacted[-1]
    for index in range(len(messages) - 1, -1, -1):
        if messages[index] is last:
            return index + 1, True
    limit = min(len(compacted), len(messages))
    keys = [_message_key(message) for message in messages[:limit]]
    for index in range(limit - 1, -1, -1):
        if keys[index] == last_key:
            return index + 1, True
    for index in range(limit - 1, -1, -1):
        if any(messages[index] is row or keys[index] == key for row, key in compacted):
            return index + 1, False
    return 0, False


def _response_usage(response: Any) -> dict[str, int]:
    """The token counts a model response reports, by exported result field; a count it leaves out is absent."""

    def read(source: Any, key: str) -> Any:
        return source.get(key) if isinstance(source, dict) else getattr(source, key, None)

    usage = read(response, "usage")
    if usage is None:
        return {}
    counts = {field: read(usage, field) for field in _USAGE_TOTAL_FIELDS}
    for details, key, field in _USAGE_DETAIL_FIELDS:
        counts[field] = read(read(usage, details), key)
    return {field: count for field, count in counts.items() if type(count) is int and count >= 0}


def _install_summary_capture(compressor: Any) -> None:
    # The pinned compressor calls this module-level function, including for
    # delegated agents. ContextVar keeps overlapping invocations separate.
    original = getattr(compressor, _SUMMARY_CALL_FUNCTION)
    if getattr(original, "_gym_observed", False):
        return

    def observed(**kwargs: Any) -> Any:
        response = original(**kwargs)
        capture = _SUMMARY_CAPTURE.get()
        if capture is not None and kwargs.get("task") == COMPRESSION_TASK:
            capture(response)
        return response

    observed._gym_observed = True
    setattr(compressor, _SUMMARY_CALL_FUNCTION, observed)


class _ObservedChildren(list):
    _gym_child_hook_supported = True

    def __init__(self, values: Iterable[Any], observer: "SandboxHermesObserver", parent_id: str):
        super().__init__(values)
        self.observer = observer
        self.parent_id = parent_id
        self._gym_prepare_child = getattr(values, "_gym_prepare_child", None)

    def append(self, child: Any) -> None:
        if self._gym_prepare_child is not None:
            self._gym_prepare_child(child)
        super().append(child)
        self.observer._child_added(child, self.parent_id)


class SandboxHermesObserver:
    """Capture raw event dictionaries for host-side validation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._executing_tool: ContextVar[tuple[str, str] | None] = ContextVar("executing_tool", default=None)
        # Hermes runs `delegate_task` on its sequential path, outside `_invoke_tool`, so each parent's running
        # delegation is the call that spawns its children.
        self._running_delegations: dict[str, str] = {}
        self._child_index = 0
        # Every agent a delegate_task call started, at any depth. Hermes keeps each one's token counters on the
        # agent itself and leaves them out of the parent's.
        self._children: list[Any] = []
        self._started_ticks: dict[tuple[str, str], float] = {}
        self._tools: dict[tuple[str, str], dict[str, Any]] = {}
        self._invocations: dict[str, dict[str, Any]] = {
            "root": {
                "invocation_id": "root",
                "model_response_ids": [],
                "messages": [],
                "status": "unknown",
            }
        }
        self._compactions: list[dict[str, Any]] = []
        # Per invocation: the history compactions removed from model context, then each message of the latest
        # compacted list with its key at that time, which locate where the turns added after it begin.
        self._history: dict[str, tuple[list[dict[str, Any]], list[tuple[Any, tuple[Any, ...]]]]] = {}
        self._summary_usage_unknown = False
        self._summary_details_unknown = False
        # Hermes adds a model response's usage to its session counters when it accepts the response, before the
        # agent's next model call. It never adds one it discards, such as a response cut at the output limit. Per
        # invocation: the agent; the usage of its latest response with Hermes' own counts when it arrived, which
        # show at the next call whether Hermes counted it; and what the observer added to the counters itself.
        self._agents: dict[str, Any] = {}
        self._latest_usage: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
        self._added_usage: dict[str, dict[str, int]] = {}
        self._gaps: list[dict[str, Any]] = []
        # Model calls Hermes dropped at its stale timeout, and per invocation how many it dropped in a row.
        self._model_call_timeouts: list[dict[str, Any]] = []
        self._model_calls: dict[str, tuple[int, int]] = {}

    def instrument(self, agent: Any, *, capture_summaries: bool = False) -> "SandboxHermesObserver":
        if capture_summaries:
            import agent.context_compressor as compressor

            _install_summary_capture(compressor)
        self._instrument(agent, "root", wrap_conversation=False)
        return self

    def on_iteration_limit_reached(self, *, invocation_id: str) -> None:
        """Record this invocation's budget stop once, without affecting its parent or summary."""
        with self._lock:
            invocation = self._invocations.get(invocation_id)
            if invocation is None:
                self._gap("hermes_observer_error", invocation_id, "iteration_limit: unknown invocation")
                return
            invocation["stop_reason"] = "max_iterations"
            invocation["status"] = "incomplete"

    def finish(
        self,
        result: dict[str, Any] | None,
        error: BaseException | None,
    ) -> dict[str, Any]:
        self._record_conversation("root", result, error)
        with self._lock:
            for tool in self._tools.values():
                if tool["status"] == "unknown":
                    tool["status"] = "incomplete"
            return {
                "invocations": list(self._invocations.values()),
                "tools": list(self._tools.values()),
                "compactions": list(self._compactions),
                "model_call_timeouts": list(self._model_call_timeouts),
                "gaps": list(self._gaps),
            }

    def _instrument(self, agent: Any, invocation_id: str, *, wrap_conversation: bool) -> None:
        agent._gym_invocation_id = invocation_id
        with self._lock:
            self._agents[invocation_id] = agent
        agent._gym_on_iteration_limit_reached = self.on_iteration_limit_reached
        self._chain_callback(agent, "tool_start_callback", self._tool_started, invocation_id)
        self._chain_callback(agent, "tool_complete_callback", self._tool_completed, invocation_id)
        self._wrap_tool_execution(agent, invocation_id)
        self._wrap_model_calls(agent, invocation_id)
        self._wrap_compaction(agent, invocation_id)

        children = getattr(agent, "_active_children", None)
        if isinstance(children, list):
            agent._active_children = _ObservedChildren(children, self, invocation_id)
        else:
            self._gap("hermes_hook_unavailable", invocation_id, "_active_children")

        if wrap_conversation:
            original = getattr(agent, "run_conversation", None)
            if not callable(original):
                self._gap("hermes_hook_unavailable", invocation_id, "run_conversation")
                return

            def run(*args: Any, **kwargs: Any) -> Any:
                try:
                    child_result = original(*args, **kwargs)
                except BaseException as error:
                    self._record_conversation(invocation_id, None, error)
                    raise
                self._record_conversation(invocation_id, child_result, None)
                return child_result

            agent.run_conversation = run

    def _chain_callback(self, agent: Any, name: str, callback: Any, invocation_id: str) -> None:
        if not hasattr(agent, name):
            self._gap("hermes_hook_unavailable", invocation_id, name)
            return
        previous = getattr(agent, name)

        def chained(*args: Any, **kwargs: Any) -> None:
            try:
                callback(invocation_id, *args, **kwargs)
            except Exception as error:
                self._gap("hermes_observer_error", invocation_id, f"{name}:{type(error).__name__}")
            if callable(previous):
                try:
                    previous(*args, **kwargs)
                except Exception:
                    pass

        setattr(agent, name, chained)

    def _wrap_model_calls(self, agent: Any, invocation_id: str) -> None:
        original = getattr(agent, "_interruptible_api_call", None)
        if not callable(original):
            self._gap("hermes_hook_unavailable", invocation_id, "_interruptible_api_call")
            return

        def call(*args: Any, **kwargs: Any) -> Any:
            # Observation failures must not prevent the underlying model request.
            try:
                self._count_uncounted_usage(invocation_id)
            except Exception as error:
                self._gap("hermes_observer_error", invocation_id, f"model_usage:{type(error).__name__}")
            try:
                # The SDK preserves this on HTTP retries, including attempts without a response ID.
                api_kwargs = dict(args[0] if args else kwargs["api_kwargs"])
                api_kwargs["extra_headers"] = {
                    **(api_kwargs.get("extra_headers") or {}),
                    "x-session-id": invocation_id,
                }
                if args:
                    args = (api_kwargs, *args[1:])
                else:
                    kwargs = {**kwargs, "api_kwargs": api_kwargs}
            except Exception as error:
                self._gap("hermes_observer_error", invocation_id, f"model_headers:{type(error).__name__}")
            started = monotonic()
            dropped_before = self._stale_streak(agent)
            try:
                response = original(*args, **kwargs)
            except BaseException as error:
                # A dropped call surfaces as the transport error of the connection Hermes closed, or as a
                # TimeoutError of its own, so the streak is what tells it from another failure. Hermes' own retry
                # loop decides what follows.
                if not isinstance(error, InterruptedError) and self._stale_streak(agent) > dropped_before:
                    self._model_call_timed_out(invocation_id, error, monotonic() - started)
                raise
            self._model_call_returned(invocation_id)
            try:
                response_id = response.get("id") if isinstance(response, dict) else getattr(response, "id", None)
                if isinstance(response_id, str) and response_id:
                    with self._lock:
                        response_ids = self._invocations[invocation_id]["model_response_ids"]
                        if response_id not in response_ids:
                            response_ids.append(response_id)
                else:
                    self._gap("model_response_id_unavailable", invocation_id)
                usage, counts = _response_usage(response), self._hermes_counts(invocation_id)
                if usage and counts is not None:
                    with self._lock:
                        self._latest_usage[invocation_id] = (usage, counts)
            except Exception as error:
                self._gap("hermes_observer_error", invocation_id, f"model_response:{type(error).__name__}")
            return response

        agent._interruptible_api_call = call

    @staticmethod
    def _stale_streak(agent: Any) -> int:
        streak = getattr(agent, _STALE_STREAK_ATTR, 0)
        return streak if type(streak) is int else 0

    def _model_call_timed_out(self, invocation_id: str, error: BaseException, elapsed_s: float) -> None:
        """Record one model call Hermes gave up waiting for, numbered within the call Hermes then retries."""
        try:
            with self._lock:
                call, dropped = self._model_calls.get(invocation_id, (1, 0))
                self._model_calls[invocation_id] = (call, dropped + 1)
                self._model_call_timeouts.append(
                    {
                        # Fixed here so the adapter reports the same failure however often it reads this output.
                        "event_id": uuid4().hex,
                        "invocation_id": invocation_id,
                        "model_call": call,
                        "attempt": dropped + 1,
                        "observed_at": time(),
                        "elapsed_ms": elapsed_s * 1000,
                        # The error's own text can quote the request, so only its type leaves the sandbox.
                        "error_type": type(error).__name__,
                    }
                )
        except Exception as failure:
            self._gap("hermes_observer_error", invocation_id, f"model_call_timeout:{type(failure).__name__}")

    def _model_call_returned(self, invocation_id: str) -> None:
        with self._lock:
            call, _ = self._model_calls.get(invocation_id, (1, 0))
            self._model_calls[invocation_id] = (call + 1, 0)

    def _wrap_compaction(self, agent: Any, invocation_id: str) -> None:
        original = getattr(agent, _COMPACTION_METHOD, None)
        if not callable(original):
            self._gap("hermes_hook_unavailable", invocation_id, _COMPACTION_METHOD)
            return

        def compact(*args: Any, **kwargs: Any) -> Any:
            compressor = getattr(agent, _CONTEXT_COMPRESSOR_ATTR, None)
            count_before = getattr(compressor, _COMPRESSION_COUNT_ATTR, None)
            response_ids = []
            summaries = []

            def capture_response(response: Any) -> None:
                if response.id:
                    response_ids.append(response.id)
                    self._invocations[invocation_id]["model_response_ids"].append(response.id)
                summaries.append(response.choices[0].message.content)
                usage = response.usage
                if usage is not None:
                    for field in _USAGE_TOTAL_FIELDS:
                        self._add_usage(invocation_id, field, getattr(usage, field, None))
                    for details, key, field in _USAGE_DETAIL_FIELDS:
                        value = getattr(getattr(usage, details, None), key, None)
                        if not self._add_usage(invocation_id, field, value):
                            self._summary_details_unknown = True
                            self._gap("compaction_usage_details_unavailable", invocation_id)
                else:
                    self._summary_usage_unknown = True
                    self._gap("compaction_usage_unavailable", invocation_id)

            def capture(response: Any) -> None:
                try:
                    capture_response(response)
                except Exception as error:
                    self._summary_usage_unknown = True
                    self._gap("hermes_observer_error", invocation_id, f"compaction_response:{type(error).__name__}")

            token = _SUMMARY_CAPTURE.set(capture)
            failed = False
            current = args[0] if args else kwargs.get(_COMPACTION_MESSAGES_ARG, [])
            before = deepcopy(current)
            # Located on the list Hermes passes in, whose messages are still the objects the last compaction kept.
            start, found = (
                _continuation_start(self._history[invocation_id][1], current)
                if invocation_id in self._history and isinstance(current, list)
                else (0, True)
            )
            result = None
            try:
                result = original(*args, **kwargs)
                return result
            except BaseException:
                failed = True
                raise
            finally:
                _SUMMARY_CAPTURE.reset(token)
                count_after = getattr(compressor, _COMPRESSION_COUNT_ATTR, None)
                # Hermes invokes compression even when every message is protected.
                # That no-op is not a completed compaction.
                changed = count_before is not None and count_after != count_before
                if changed and isinstance(result, tuple) and isinstance(result[0], list):
                    if not found:
                        self._gap("compaction_boundary_unavailable", invocation_id)
                    retained = self._history[invocation_id][0] if invocation_id in self._history else []
                    self._history[invocation_id] = (
                        retained + before[start:],
                        [(message, deepcopy(_message_key(message))) for message in result[0]],
                    )
                if failed or changed or response_ids:
                    after = getattr(compressor, _COMPRESSED_TOKENS_ATTR, None)
                    with self._lock:
                        self._compactions.append(
                            {
                                "invocation_id": invocation_id,
                                "observed_at": time(),
                                "trigger": "automatic",
                                "tokens_before": kwargs.get(_COMPACTION_INPUT_TOKENS_ARG),
                                "tokens_after": after if type(after) is int and after >= 0 else None,
                                "outcome": "failed" if failed else "completed",
                                "summary": summaries[-1] if summaries else None,
                                "model_calls": [{"response_id": value} for value in response_ids],
                            }
                        )

        setattr(agent, _COMPACTION_METHOD, compact)

    def _wrap_tool_execution(self, agent: Any, invocation_id: str) -> None:
        original = getattr(agent, "_invoke_tool", None)
        if not callable(original):
            return

        def invoke(*args: Any, **kwargs: Any) -> Any:
            # v0.23.2 supplies a call ID even when middleware rewrites the argument dictionary.
            call_id = args[3] if len(args) > 3 else kwargs.get("tool_call_id")
            key = (invocation_id, str(call_id or ""))
            with self._lock:
                tool = self._tools.get(key)
                if tool is not None:
                    tool.update(started_at=time(), timing_source="executor")
            started = monotonic()
            token = self._executing_tool.set(key)
            try:
                return original(*args, **kwargs)
            finally:
                self._executing_tool.reset(token)
                if tool is not None:
                    with self._lock:
                        tool.update(completed_at=time(), duration_ms=(monotonic() - started) * 1000)

        agent._invoke_tool = invoke

    def _child_added(self, child: Any, parent_id: str) -> None:
        with self._lock:
            self._child_index += 1
            invocation_id = f"{parent_id}.child-{self._child_index}"
            executing = self._executing_tool.get()
            spawned_by = executing[1] if executing and executing[0] == parent_id else None
            self._invocations[invocation_id] = {
                "invocation_id": invocation_id,
                "parent_invocation_id": parent_id,
                "spawned_by_tool_call_id": spawned_by or self._running_delegations.get(parent_id),
                "model_response_ids": [],
                "messages": [],
                "status": "unknown",
            }
            self._children.append(child)
        self._instrument(child, invocation_id, wrap_conversation=True)

    def _add_usage(self, invocation_id: str, field: str, count: Any) -> bool:
        """Add a token count to an invocation's Hermes session counter, when both are readable numbers."""
        agent, counter = self._agents.get(invocation_id), SESSION_TOKEN_COUNTERS[field]
        current = getattr(agent, counter, None)
        if type(count) is not int or type(current) is not int:
            return False
        setattr(agent, counter, current + count)
        with self._lock:
            added = self._added_usage.setdefault(invocation_id, {})
            added[field] = added.get(field, 0) + count
        return True

    def _hermes_counts(self, invocation_id: str) -> dict[str, int] | None:
        """An invocation's session counters without what the observer added: the usage Hermes counted itself."""
        agent = self._agents.get(invocation_id)
        with self._lock:
            added = dict(self._added_usage.get(invocation_id, {}))
        counts = {}
        for field, counter in SESSION_TOKEN_COUNTERS.items():
            current = getattr(agent, counter, None)
            if type(current) is not int:
                return None
            counts[field] = current - added.get(field, 0)
        return counts

    def _count_uncounted_usage(self, invocation_id: str) -> dict[str, int]:
        """Add the usage of an invocation's latest model response to its counters if Hermes did not.

        Returns what was added, by exported result field.
        """
        with self._lock:
            latest = self._latest_usage.pop(invocation_id, None)
        if latest is None:
            return {}
        usage, counts_then = latest
        if self._hermes_counts(invocation_id) != counts_then:
            return {}
        return {field: count for field, count in usage.items() if self._add_usage(invocation_id, field, count)}

    def add_uncounted_usage(self, result: dict[str, Any]) -> dict[str, Any]:
        """Count the model responses Hermes left out of its session counters, so the result covers every model call.

        Hermes counts a response's usage when it accepts the response. It discards a response that was cut at the
        output limit, whether it then retries the call, continues the reply or ends the turn, and never counts
        its usage, although the Model Server served the call. Each invocation's counters are completed here, and
        a count the root agent's result already carries is raised by the same amount.
        """
        with self._lock:
            invocation_ids = list(self._latest_usage)
        for invocation_id in invocation_ids:
            added = self._count_uncounted_usage(invocation_id)
            if invocation_id == "root" and added:
                result = dict(result)
                for field, count in added.items():
                    if type(result.get(field)) is int:
                        result[field] += count
        return result

    def add_delegated_usage(self, result: dict[str, Any]) -> dict[str, Any]:
        """Add the token counts of delegated agents to the root agent's, so the result covers every model call.

        Hermes reports the root agent's own model calls. The agents its delegate_task calls start send their
        requests to the same model server, and each keeps its counts on itself. A count the result has stays unknown
        when a delegated agent's is unreadable, as a sum that leaves one agent out is not the run's usage.
        """
        with self._lock:
            children = list(self._children)
        if not children:
            return result
        result = dict(result)
        for field, counter in SESSION_TOKEN_COUNTERS.items():
            if type(result.get(field)) is not int:
                continue
            counts = [getattr(child, counter, None) for child in children]
            if all(type(count) is int and count >= 0 for count in counts):
                result[field] += sum(counts)
            else:
                result[field] = None
                self._gap("delegated_usage_unavailable", "root", field)
        return result

    def _tool_started(self, invocation_id: str, call_id: Any, name: Any, args: Any) -> None:
        key = (invocation_id, str(call_id or ""))
        with self._lock:
            if name == "delegate_task" and key[1]:
                self._running_delegations[invocation_id] = key[1]
            if key in self._tools:
                self._gap("duplicate_tool_call", invocation_id, key[1])
            self._tools[key] = {
                "invocation_id": invocation_id,
                "tool_call_id": key[1],
                "tool_name": str(name or "") or None,
                "started_at": time(),
                "completed_at": None,
                "duration_ms": None,
                "timing_source": "harness",
                "status": "unknown",
                "error_type": None,
            }
            self._started_ticks[key] = monotonic()

    def _tool_completed(self, invocation_id: str, call_id: Any, name: Any, args: Any, result: Any) -> None:
        key = (invocation_id, str(call_id or ""))
        with self._lock:
            if key not in self._tools:
                self._tool_started(invocation_id, call_id, name, args)
            if self._running_delegations.get(invocation_id) == key[1]:
                del self._running_delegations[invocation_id]
            tool = self._tools[key]
            failed = self._failed_result(name, result)
            started = self._started_ticks.pop(key, None)
            if tool["completed_at"] is None:
                tool["completed_at"] = time()
                tool["duration_ms"] = max(0.0, (monotonic() - started) * 1000) if started is not None else None
            tool["status"] = "failed" if failed else "completed"
            tool["error_type"] = "tool_result" if failed else None

    def restore_messages(self, result: dict[str, Any], *, invocation_id: str = "root") -> dict[str, Any]:
        """Export the executed conversation, retaining history removed from model context."""
        result = dict(result)
        if self._summary_usage_unknown:
            result.update(dict.fromkeys(_USAGE_TOTAL_FIELDS))
        if self._summary_details_unknown or self._summary_usage_unknown:
            result.update(dict.fromkeys(field for _, _, field in _USAGE_DETAIL_FIELDS))
        if invocation_id in self._history:
            messages = result.get("messages") or []
            retained, compacted = self._history[invocation_id]
            start, found = _continuation_start(compacted, messages)
            if not found:
                self._gap("compaction_boundary_unavailable", invocation_id)
            result["messages"] = [*retained, *messages[start:]]
        return result

    def _record_conversation(
        self,
        invocation_id: str,
        result: dict[str, Any] | None,
        error: BaseException | None,
    ) -> None:
        messages = (
            self.restore_messages(result, invocation_id=invocation_id).get("messages")
            if isinstance(result, dict)
            else []
        )
        status = "failed" if error or (result and result.get("error")) else "unknown"
        if isinstance(result, dict) and status != "failed":
            if result.get("interrupted") or result.get("completed") is False:
                status = "incomplete"
            elif result.get("completed") is True or result.get("final_response"):
                status = "completed"
            elif messages:
                status = "incomplete"
        with self._lock:
            self._invocations[invocation_id]["messages"] = messages or []
            self._invocations[invocation_id]["status"] = (
                "incomplete" if self._invocations[invocation_id].get("stop_reason") == "max_iterations" else status
            )

    @staticmethod
    def _failed_result(tool_name: Any, result: Any) -> bool:
        if not isinstance(result, str):
            return False
        value = result.lstrip()
        try:
            payload = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            lower = value[:500].lower()
            return value.startswith("Error") or '"error"' in lower or '"failed"' in lower
        if not isinstance(payload, dict):
            return False
        if tool_name == "terminal" and payload.get("exit_code") not in (None, 0):
            return True
        return payload.get("status") in {"error", "failed"} or bool(payload.get("error"))

    def _gap(self, code: str, invocation_id: str | None, detail: str | None = None) -> None:
        gap = {"code": code, "invocation_id": invocation_id, "detail": detail}
        with self._lock:
            if gap not in self._gaps:
                self._gaps.append(gap)
