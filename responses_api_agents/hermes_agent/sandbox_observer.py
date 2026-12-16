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


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _response_turn_content(response: Any) -> dict[str, Any]:
    """The assistant message of a Chat Completions response, as the turn Hermes took from it.

    Returns nothing for a response in another shape: the turn then has no answer, and the adapter reports no
    trajectory it cannot stand behind. Token arrays and other server fields stay in the captured model call.
    """
    choices = _field(response, "choices")
    if not isinstance(choices, (list, tuple)) or not choices:
        return {}
    message = _field(choices[0], "message")
    if message is None:
        return {}
    answer: dict[str, Any] = {"role": "assistant", "content": _field(message, "content")}
    tool_calls = [
        {
            "id": _field(tool_call, "id"),
            "type": _field(tool_call, "type") or "function",
            "function": {
                "name": _field(_field(tool_call, "function"), "name"),
                "arguments": _field(_field(tool_call, "function"), "arguments"),
            },
        }
        for tool_call in _field(message, "tool_calls") or []
    ]
    if tool_calls:
        answer["tool_calls"] = tool_calls
    reasoning = _field(message, "reasoning_content") or _field(message, "reasoning")
    # Only what the runner can write as JSON leaves the sandbox.
    json.dumps([answer, reasoning])
    return {"answer": answer, "reasoning": reasoning}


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

    def __init__(self, root_invocation_id: str = "root") -> None:
        # A continued session's later activations get their own root ID, so their records and the model calls they
        # label stay apart from earlier activations'.
        self._root = root_invocation_id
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
            root_invocation_id: {
                "invocation_id": root_invocation_id,
                "model_response_ids": [],
                "messages": [],
                "status": "unknown",
            }
        }
        self._compactions: list[dict[str, Any]] = []
        # One entry per model response Hermes received from its own model call, in the order received. The summary
        # calls of a compaction take another path and belong to the compaction record.
        self._turns: list[dict[str, Any]] = []
        # Per invocation: the history compactions removed from model context, then the length and last message of
        # the latest compacted list, which locate where the turns added after it begin.
        self._history: dict[str, tuple[list[dict[str, Any]], int, dict[str, Any] | None]] = {}
        self._summary_usage_unknown = False
        self._summary_details_unknown = False
        self._gaps: list[dict[str, Any]] = []
        # Model calls Hermes dropped at its stale timeout, and per invocation how many it dropped in a row.
        self._model_call_timeouts: list[dict[str, Any]] = []
        self._model_calls: dict[str, tuple[int, int]] = {}

    def instrument(self, agent: Any, *, capture_summaries: bool = False) -> "SandboxHermesObserver":
        if capture_summaries:
            import agent.context_compressor as compressor

            _install_summary_capture(compressor)
        self._instrument(agent, self._root, wrap_conversation=False)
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
        self._record_conversation(self._root, result, error)
        with self._lock:
            for tool in self._tools.values():
                if tool["status"] == "unknown":
                    tool["status"] = "incomplete"
            return {
                "invocations": list(self._invocations.values()),
                "tools": list(self._tools.values()),
                "turns": list(self._turns),
                "compactions": list(self._compactions),
                "model_call_timeouts": list(self._model_call_timeouts),
                "gaps": list(self._gaps),
            }

    def _instrument(self, agent: Any, invocation_id: str, *, wrap_conversation: bool) -> None:
        agent._gym_invocation_id = invocation_id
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
            started_at = time()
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
            turn: dict[str, Any] = {"invocation_id": invocation_id, "timestamp": started_at, "response_id": None}
            try:
                response_id = response.get("id") if isinstance(response, dict) else getattr(response, "id", None)
                if isinstance(response_id, str) and response_id:
                    turn["response_id"] = response_id
                    with self._lock:
                        response_ids = self._invocations[invocation_id]["model_response_ids"]
                        if response_id not in response_ids:
                            response_ids.append(response_id)
                else:
                    self._gap("model_response_id_unavailable", invocation_id)
            except Exception as error:
                self._gap("hermes_observer_error", invocation_id, f"model_response:{type(error).__name__}")
            try:
                turn.update(_response_turn_content(response))
            except Exception as error:
                self._gap("hermes_observer_error", invocation_id, f"model_turn:{type(error).__name__}")
            with self._lock:
                self._turns.append(turn)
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
                        value = getattr(usage, field, None)
                        target = SESSION_TOKEN_COUNTERS[field]
                        current = getattr(agent, target, None)
                        if type(value) is int and type(current) is int:
                            setattr(agent, target, current + value)
                    for details, key, field in _USAGE_DETAIL_FIELDS:
                        value = getattr(getattr(usage, details, None), key, None)
                        target = SESSION_TOKEN_COUNTERS[field]
                        current = getattr(agent, target, None)
                        if type(value) is int and type(current) is int:
                            setattr(agent, target, current + value)
                        else:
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
            before = deepcopy(args[0] if args else kwargs.get(_COMPACTION_MESSAGES_ARG, []))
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
                    retained, start = (
                        (self._history[invocation_id][0], self._continuation_start(invocation_id, before))
                        if invocation_id in self._history
                        else ([], 0)
                    )
                    last = deepcopy(result[0][-1]) if result[0] else None
                    self._history[invocation_id] = (retained + before[start:], len(result[0]), last)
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

    def restore_messages(self, result: dict[str, Any], *, invocation_id: str | None = None) -> dict[str, Any]:
        """Export the executed conversation, retaining history removed from model context."""
        invocation_id = invocation_id or self._root
        result = dict(result)
        if self._summary_usage_unknown:
            result.update(dict.fromkeys(_USAGE_TOTAL_FIELDS))
        if self._summary_details_unknown or self._summary_usage_unknown:
            result.update(dict.fromkeys(field for _, _, field in _USAGE_DETAIL_FIELDS))
        if invocation_id in self._history:
            messages = result.get("messages") or []
            start = self._continuation_start(invocation_id, messages)
            result["messages"] = [*self._history[invocation_id][0], *messages[start:]]
        return result

    def _continuation_start(self, invocation_id: str, messages: list[dict[str, Any]]) -> int:
        """Index of the first message added after the invocation's latest compaction.

        Hermes later merges the summary message into the assistant message after it, so the conversation can be
        shorter than the compacted list was. Find the compacted list's last message instead of trusting its length.
        """
        _, length, last = self._history[invocation_id]
        for index in range(min(length, len(messages)) - 1, -1, -1):
            if messages[index] == last:
                return index + 1
        return length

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
