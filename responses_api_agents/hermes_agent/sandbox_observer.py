# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect Hermes events inside a sandbox without importing NeMo Gym."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from collections.abc import Iterable
from contextvars import ContextVar
from copy import deepcopy
from time import monotonic, time
from typing import Any


# Revalidate these private hooks and session counters when updating the upstream pin.
_COMPACTION_METHOD = "_compress_context"
_CONTEXT_COMPRESSOR_ATTR = "context_compressor"
_COMPRESSION_COUNT_ATTR = "compression_count"
_COMPRESSED_TOKENS_ATTR = "last_prompt_tokens"
_COMPACTION_MESSAGES_ARG = "messages"
_COMPACTION_INPUT_TOKENS_ARG = "approx_tokens"
_SUMMARY_CALL_FUNCTION = "call_llm"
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
        # Per invocation: the history compactions removed from model context, then the length and last message of
        # the latest compacted list, which locate where the turns added after it begin.
        self._history: dict[str, tuple[list[dict[str, Any]], int, dict[str, Any] | None]] = {}
        self._summary_usage_unknown = False
        self._summary_details_unknown = False
        self._gaps: list[dict[str, Any]] = []
        self._terminal_ids = False
        self._turn_calls = False
        # References and hashes only; never retain another SDK response or copy a history per call.
        self._message_calls: dict[int, tuple[dict[str, Any], str, str | None, str | None, float, int]] = {}
        self._message_sequence = 0
        self._call_counts: Counter[tuple[str, str]] = Counter()
        # Retain only the current root message, not another copy of every turn
        # or child transcript. Provider identity arrives through normalize_response.
        self._stored_message: tuple[dict[str, Any], dict[str, Any], str] | None = None

    def instrument(
        self,
        agent: Any,
        *,
        capture_summaries: bool = False,
        terminal_response_ids: bool = False,
        turn_model_calls: bool = False,
        input_message_count: int = 0,
    ) -> "SandboxHermesObserver":
        self._terminal_ids = terminal_response_ids
        self._turn_calls = turn_model_calls
        self._invocations["root"]["input_message_count"] = input_message_count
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
                "gaps": list(self._gaps),
                **({"turns": self._kept_turn_calls()} if self._turn_calls else {}),
            }

    def _instrument(self, agent: Any, invocation_id: str, *, wrap_conversation: bool) -> None:
        agent._gym_invocation_id = invocation_id
        agent._gym_on_iteration_limit_reached = self.on_iteration_limit_reached
        self._chain_callback(agent, "tool_start_callback", self._tool_started, invocation_id)
        self._chain_callback(agent, "tool_complete_callback", self._tool_completed, invocation_id)
        self._wrap_tool_execution(agent, invocation_id)
        self._wrap_model_calls(agent, invocation_id)
        if self._turn_calls or (self._terminal_ids and invocation_id == "root"):
            agent._gym_on_assistant_message = lambda message, response_id: self._remember_assistant_message(
                message, response_id, invocation_id=invocation_id
            )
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
                history = args[2] if len(args) > 2 else kwargs.get("conversation_history")
                self._invocations[invocation_id]["input_message_count"] = (
                    len(history or []) + 1 if args or "user_message" in kwargs else 0
                )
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
            response = original(*args, **kwargs)
            try:
                response_id = response.get("id") if isinstance(response, dict) else getattr(response, "id", None)
                if isinstance(response_id, str) and response_id:
                    with self._lock:
                        response_ids = self._invocations[invocation_id]["model_response_ids"]
                        if response_id not in response_ids:
                            response_ids.append(response_id)
                        if self._turn_calls or (self._terminal_ids and invocation_id == "root"):
                            self._call_counts[invocation_id, response_id] += 1
                else:
                    self._gap("model_response_id_unavailable", invocation_id)
            except Exception as error:
                self._gap("hermes_observer_error", invocation_id, f"model_response:{type(error).__name__}")
            return response

        agent._interruptible_api_call = call

    @staticmethod
    def _answer_fields(message: dict[str, Any]) -> dict[str, Any]:
        return {
            key: message[key]
            for key in ("content", "api_content", "reasoning", "reasoning_content", "reasoning_details", "tool_calls")
            if key in message
        }

    @classmethod
    def _answer_digest(cls, message: dict[str, Any]) -> str | None:
        try:
            fields = cls._answer_fields(message)
            content = fields.get("content")
            # Hermes removes a bare protocol marker beside a tool call after building the message.
            if fields.get("tool_calls") and isinstance(content, str):
                text = content.strip()
                token = text[1:-1] if text.startswith("[") and text.endswith("]") else ""
                if (
                    token
                    and token.isascii()
                    and (token[0].isalpha() or token[0] == "_")
                    and all(char.isalnum() or char in "_.-" for char in token)
                ):
                    fields["content"] = ""
            payload = json.dumps(fields, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            return None
        return hashlib.sha256(payload.encode()).hexdigest()

    def _remember_assistant_message(
        self, message: dict[str, Any], response_id: str | None, *, invocation_id: str = "root"
    ) -> None:
        with self._lock:
            if invocation_id == "root":
                self._stored_message = (
                    (message, deepcopy(self._answer_fields(message)), response_id)
                    if isinstance(response_id, str) and response_id
                    else None
                )
            if self._turn_calls:
                self._message_sequence += 1
                self._message_calls[id(message)] = (
                    message,
                    invocation_id,
                    response_id,
                    self._answer_digest(message),
                    time(),
                    self._message_sequence,
                )

    def _kept_turn_calls(self) -> list[dict[str, Any]]:
        turns = []
        for invocation_id, invocation in self._invocations.items():
            for index, message in enumerate(invocation["messages"]):
                if index < invocation.get("input_message_count", 0):
                    continue
                if message.get("role") != "assistant":
                    continue
                binding = self._message_calls.get(id(message))
                response_id = None
                timestamp = 0.0
                sequence = self._message_sequence + len(turns) + 1
                if binding is not None:
                    original, owner, identity, digest, timestamp, sequence = binding
                    if (
                        original is message
                        and owner == invocation_id
                        and digest is not None
                        and self._answer_digest(message) == digest
                        and isinstance(identity, str)
                        and identity
                        and self._call_counts[invocation_id, identity] == 1
                    ):
                        response_id = identity
                turns.append(
                    {
                        "invocation_id": invocation_id,
                        "message_index": index,
                        "response_id": response_id,
                        "timestamp": timestamp,
                        "sequence": sequence,
                    }
                )
        return sorted(turns, key=lambda turn: turn["sequence"])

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
            original_messages = args[0] if args else kwargs.get(_COMPACTION_MESSAGES_ARG, [])
            before = deepcopy(original_messages)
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
                    if self._turn_calls:
                        # The existing history copy owns these exact pre-compaction messages.
                        for original_message, preserved in zip(original_messages[start:], before[start:]):
                            binding = self._message_calls.pop(id(original_message), None)
                            if binding is not None and binding[0] is original_message:
                                _, owner, identity, digest, observed_at, sequence = binding
                                self._message_calls[id(preserved)] = (
                                    preserved,
                                    owner,
                                    identity,
                                    digest,
                                    observed_at,
                                    sequence,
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
        self._instrument(child, invocation_id, wrap_conversation=True)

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
            start = self._continuation_start(invocation_id, messages)
            result["messages"] = [*self._history[invocation_id][0], *messages[start:]]
        if self._terminal_ids and invocation_id == "root":
            result.pop("terminal_response_id", None)
            final = next(
                (message for message in reversed(result.get("messages") or []) if message.get("role") == "assistant"),
                None,
            )
            with self._lock:
                binding = self._stored_message
                if binding is not None:
                    message, snapshot, response_id = binding
                    digest = self._answer_digest(final)
                    if (
                        message is final
                        and digest is not None
                        and digest == self._answer_digest(snapshot)
                        and self._call_counts[invocation_id, response_id] == 1
                    ):
                        result["terminal_response_id"] = response_id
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
