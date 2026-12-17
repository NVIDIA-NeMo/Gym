# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from responses_api_agents.hermes_agent.sandbox_observer import SandboxHermesObserver


class _Agent:
    tool_start_callback = None
    tool_complete_callback = None

    def __init__(self) -> None:
        self._active_children = []
        self.context_compressor = SimpleNamespace(last_prompt_tokens=4, compression_count=0)

    def _interruptible_api_call(self, kwargs):
        return {"id": "response-1"}

    def _compress_context(self, *args, **kwargs):
        self.context_compressor.compression_count += 1
        return [], "summary"


def test_sandbox_observer_records_model_tool_and_compaction_events() -> None:
    agent = _Agent()
    observer = SandboxHermesObserver().instrument(agent)

    agent.tool_start_callback("call-1", "terminal", {"command": "false"})
    agent._interruptible_api_call({})
    agent._compress_context([], "", approx_tokens=10)
    agent.tool_complete_callback(
        "call-1",
        "terminal",
        {"command": "false"},
        '{"exit_code": 1}',
    )
    observations = observer.finish(
        {"messages": [{"role": "assistant", "content": "done"}], "completed": True},
        None,
    )

    assert observations["invocations"][0]["model_response_ids"] == ["response-1"]
    assert observations["invocations"][0]["status"] == "completed"
    assert observations["tools"][0]["status"] == "failed"
    assert observations["tools"][0]["duration_ms"] >= 0
    assert observations["compactions"][0]["tokens_before"] == 10
    assert observations["compactions"][0]["tokens_after"] == 4


@pytest.mark.parametrize("child_call", [False, True])
@pytest.mark.parametrize("headers", [None, {"custom": "preserved", "x-session-id": "stale"}])
def test_failed_model_call_carries_its_invocation_without_mutating_headers(
    child_call: bool, headers: dict | None
) -> None:
    class FailingAgent(_Agent):
        def _interruptible_api_call(self, api_kwargs):
            self.request_headers = api_kwargs["extra_headers"]
            raise RuntimeError("HTTP 400: rejected")

    agent = FailingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    caller = agent
    if child_call:
        caller = FailingAgent()
        agent._active_children.append(caller)
    api_kwargs = {"extra_headers": headers}

    with pytest.raises(RuntimeError, match="HTTP 400"):
        caller._interruptible_api_call(api_kwargs=api_kwargs)

    invocation_id = "root.child-1" if child_call else "root"
    assert caller.request_headers == {**(headers or {}), "x-session-id": invocation_id}
    assert api_kwargs == {"extra_headers": headers}
    invocation = next(
        item for item in observer.finish(None, None)["invocations"] if item["invocation_id"] == invocation_id
    )
    assert invocation["model_response_ids"] == []


def test_model_calls_dropped_at_the_stale_timeout_are_recorded_and_still_raised() -> None:
    """Hermes counts a call it dropped in its stale streak and raises the closed connection's error or a
    TimeoutError of its own, then retries the call itself. The observer records each drop under the call it belongs
    to and lets the error through; a failure that leaves the streak alone is not a drop."""
    dropped_connection = ConnectionError("Connection error.")
    answers = [dropped_connection, TimeoutError("timed out"), "response-1", dropped_connection, "response-2"]

    class StalledAgent(_Agent):
        _consecutive_stale_streams = 0

        def _interruptible_api_call(self, api_kwargs):
            answer = answers.pop(0)
            if isinstance(answer, BaseException):
                self._consecutive_stale_streams += 1
                raise answer
            self._consecutive_stale_streams = 0
            return {"id": answer}

    agent = StalledAgent()
    observer = SandboxHermesObserver().instrument(agent)
    for expected in (ConnectionError, TimeoutError, None, ConnectionError, None):
        if expected is None:
            agent._interruptible_api_call({})
        else:
            with pytest.raises(expected):
                agent._interruptible_api_call({})

    observations = observer.finish({"messages": [], "completed": True}, None)
    timeouts = observations["model_call_timeouts"]
    assert [(item["invocation_id"], item["model_call"], item["attempt"], item["error_type"]) for item in timeouts] == [
        ("root", 1, 1, "ConnectionError"),
        ("root", 1, 2, "TimeoutError"),
        ("root", 2, 1, "ConnectionError"),
    ]
    assert len({item["event_id"] for item in timeouts}) == 3
    assert all(item["elapsed_ms"] >= 0 for item in timeouts)
    assert observations["invocations"][0]["model_response_ids"] == ["response-1", "response-2"]
    assert observations["gaps"] == []


@pytest.mark.parametrize("error", [RuntimeError("HTTP 400: rejected"), InterruptedError("Agent interrupted")])
def test_other_model_call_errors_are_not_recorded_as_stale_timeouts(error: Exception) -> None:
    """A rejection leaves Hermes' stale streak alone; an interrupted wait can raise it, and is not a drop."""

    class FailingAgent(_Agent):
        _consecutive_stale_streams = 0

        def _interruptible_api_call(self, api_kwargs):
            if isinstance(error, InterruptedError):
                self._consecutive_stale_streams += 1
            raise error

    agent = FailingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    with pytest.raises(type(error)):
        agent._interruptible_api_call({})

    assert observer.finish(None, None)["model_call_timeouts"] == []


@pytest.mark.parametrize("kwargs", [{"changed_argument": {}}, {"api_kwargs": {"extra_headers": 42}}])
def test_header_observation_failure_preserves_original_call(kwargs: dict) -> None:
    calls = []
    response = {"id": "response-1"}

    class ChangedAgent(_Agent):
        def _interruptible_api_call(self, **received):
            calls.append(received)
            return response

    agent = ChangedAgent()
    observer = SandboxHermesObserver().instrument(agent)
    assert agent._interruptible_api_call(**kwargs) is response
    assert calls == [kwargs]
    evidence = observer.finish(None, None)
    assert evidence["invocations"][0]["model_response_ids"] == ["response-1"]
    assert any(gap["code"] == "hermes_observer_error" for gap in evidence["gaps"])


def test_protected_history_noop_does_not_emit_completed_compaction():
    class NoOpAgent(_Agent):
        def _compress_context(self, messages, *args, **kwargs):
            return messages, "system"

    agent = NoOpAgent()
    observer = SandboxHermesObserver().instrument(agent)
    messages = [{"role": "user", "content": "hello"}]
    agent._compress_context(messages, "system", approx_tokens=27000)
    assert observer.finish({"messages": messages, "completed": True}, None)["compactions"] == []


def test_export_keeps_history_and_output_across_multiple_compactions():
    class CompactingAgent(_Agent):
        def _compress_context(self, messages, *args, **kwargs):
            self.context_compressor.compression_count += 1
            return [{"role": "user", "content": "summary"}], "system"

    agent = CompactingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    original = [{"role": "user", "content": "request"}, {"role": "assistant", "content": "first"}]
    compressed, _ = agent._compress_context(original, "system")
    compressed.append({"role": "assistant", "content": "second"})
    compacted_again, _ = agent._compress_context(compressed, "system")
    compacted_again.append({"role": "assistant", "content": "final"})
    result = {"messages": compacted_again, "completed": True}
    expected = original + [{"role": "assistant", "content": "second"}, {"role": "assistant", "content": "final"}]
    assert observer.restore_messages(result)["messages"] == expected
    assert observer.finish(result, None)["invocations"][0]["messages"] == expected
    assert result["messages"] == compacted_again


def test_export_keeps_turns_after_hermes_merges_the_summary_into_the_next_message():
    summary = {"role": "assistant", "content": "[CONTEXT COMPACTION] summary"}
    tail_call = {"role": "assistant", "content": "", "tool_calls": [{"id": "call-2"}]}
    tail = [tail_call, {"role": "tool", "tool_call_id": "call-2", "content": "two"}]
    restated = {"role": "user", "content": "[STILL IN PROGRESS] request"}

    class MergingAgent(_Agent):
        def _compress_context(self, messages, *args, **kwargs):
            self.context_compressor.compression_count += 1
            return [messages[0], summary, *tail, restated], "system"

    agent = MergingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    original = [
        {"role": "user", "content": "request"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1"}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "one"},
        *tail,
    ]
    agent._compress_context(original, "system")
    added = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-3"}]},
        {"role": "tool", "tool_call_id": "call-3", "content": "three"},
        {"role": "assistant", "content": "done"},
    ]
    # Hermes folds the summary into the assistant message that follows it, one message fewer than it returned.
    merged = [original[0], {**tail_call, "content": summary["content"]}, tail[1], restated, *added]
    result = {"messages": merged, "completed": True}
    assert observer.restore_messages(result)["messages"] == original + added


class _ScriptedAgent(_Agent):
    """Returns the compacted lists a test hands it, one per compaction."""

    def __init__(self, *compacted) -> None:
        super().__init__()
        self.compacted = list(compacted)

    def _compress_context(self, messages, *args, **kwargs):
        self.context_compressor.compression_count += 1
        return self.compacted.pop(0), "system"


def _call(call_id: str) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id}]}


def _output(call_id: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": f"output of {call_id}"}


_BOUNDARY_GAP = {"code": "compaction_boundary_unavailable", "invocation_id": "root", "detail": None}


@pytest.mark.parametrize("in_place", [True, False], ids=["same message object", "copy of the message"])
def test_export_keeps_turns_when_hermes_adds_a_field_to_the_last_compacted_message(in_place):
    original = [{"role": "user", "content": "request"}, _call("call-1"), _output("call-1"), _call("call-2")]
    original.append(_output("call-2"))
    summary = {"role": "assistant", "content": "[CONTEXT COMPACTION] summary"}
    restated = {"role": "user", "content": "[STILL IN PROGRESS] request"}
    agent = _ScriptedAgent([original[0], summary, original[3], original[4], restated])
    observer = SandboxHermesObserver().instrument(agent)
    agent._compress_context(original, "system")
    # Hermes merges the summary into the next assistant message and adds a field to the messages it keeps.
    if in_place:
        restated["message_uid"] = "uid-1"
        kept_last = restated
    else:
        kept_last = {**restated, "message_uid": "uid-1"}
    added = [_call("call-3"), _output("call-3"), {"role": "assistant", "content": "done"}]
    merged = [original[0], {**original[3], "content": summary["content"]}, original[4], kept_last, *added]
    result = {"messages": merged, "completed": True}

    # The assistant message of call-3 directly follows the compacted list and must not be dropped.
    assert observer.restore_messages(result)["messages"] == original + added
    assert observer.finish(result, None)["gaps"] == []


def test_export_keeps_turns_across_a_second_compaction_after_hermes_changed_the_first_compacted_list():
    original = [{"role": "user", "content": "request"}, _call("call-1"), _output("call-1"), _call("call-2")]
    original.append(_output("call-2"))
    summaries = [{"role": "assistant", "content": f"[CONTEXT COMPACTION] summary {n}"} for n in (1, 2)]
    restated = [{"role": "user", "content": "[STILL IN PROGRESS] request"} for _ in (1, 2)]
    between = [_call("call-3"), _output("call-3")]
    expected_between = [dict(message) for message in between]
    agent = _ScriptedAgent(
        [original[0], summaries[0], original[3], original[4], restated[0]],
        [original[0], summaries[1], *between, restated[1]],
    )
    observer = SandboxHermesObserver().instrument(agent)
    agent._compress_context(original, "system")
    restated[0]["message_uid"] = "uid-1"
    merged = [original[0], {**original[3], "content": summaries[0]["content"]}, original[4], restated[0], *between]
    agent._compress_context(merged, "system")
    restated[1]["message_uid"] = "uid-2"
    final = {"role": "assistant", "content": "done"}
    merged_again = [original[0], {**between[0], "content": summaries[1]["content"]}, between[1], restated[1], final]
    result = {"messages": merged_again, "completed": True}

    assert observer.restore_messages(result)["messages"] == original + expected_between + [final]
    assert observer.finish(result, None)["gaps"] == []


@pytest.mark.parametrize("recognizable", [True, False], ids=["earlier messages kept", "every message rewritten"])
def test_export_drops_no_turn_and_reports_a_gap_when_the_compacted_list_end_is_not_found(recognizable):
    original = [{"role": "user", "content": "request"}, _call("call-1"), _output("call-1"), _call("call-2")]
    original.append(_output("call-2"))
    summary = {"role": "assistant", "content": "[CONTEXT COMPACTION] summary"}
    restated = {"role": "user", "content": "[STILL IN PROGRESS] request"}
    agent = _ScriptedAgent([original[0], summary, original[3], original[4], restated])
    observer = SandboxHermesObserver().instrument(agent)
    agent._compress_context(original, "system")
    # The compacted list's last message comes back with other content, so nothing marks where that list ended.
    rewritten = {"role": "user", "content": "request, restated differently"}
    kept = [original[0], {**original[3], "content": summary["content"]}, original[4]]
    if not recognizable:
        kept = [{**message, "content": f"rewritten {index}"} for index, message in enumerate(kept)]
    added = [_call("call-3"), _output("call-3"), {"role": "assistant", "content": "done"}]
    result = {"messages": [*kept, rewritten, *added], "completed": True}

    restored = observer.restore_messages(result)["messages"]
    # Everything after the last message still known from the compacted list is kept; with none known, all of it.
    assert restored == original + ([rewritten, *added] if recognizable else [*kept, rewritten, *added])
    assert observer.finish(result, None)["gaps"] == [_BOUNDARY_GAP]


@pytest.mark.parametrize("usage", [True, False])
def test_summary_calls_keep_invocation_identity_and_usage(monkeypatch, usage):
    from types import SimpleNamespace

    from openai.types.chat import ChatCompletion

    from responses_api_agents.hermes_agent.sandbox_observer import _install_summary_capture

    response = ChatCompletion.model_validate(
        {
            "id": "summary-response",
            "object": "chat.completion",
            "created": 0,
            "model": "policy",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Preserve progress."},
                }
            ],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 11,
                "total_tokens": 511,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 0},
            }
            if usage
            else None,
        }
    )
    compressor = SimpleNamespace(call_llm=lambda **kwargs: response)
    _install_summary_capture(compressor)

    class SummarizingAgent(_Agent):
        session_prompt_tokens = 100
        session_completion_tokens = 8
        session_cache_read_tokens = 0
        session_reasoning_tokens = 0

        def _compress_context(self, *args, **kwargs):
            compressor.call_llm(task="compression", messages=[])
            return super()._compress_context(*args, **kwargs)

    agent = SummarizingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    agent._compress_context([], "system")
    result = {
        "messages": [],
        "completed": True,
        "prompt_tokens": agent.session_prompt_tokens,
        "completion_tokens": agent.session_completion_tokens,
    }
    exported = observer.restore_messages(result)
    assert exported["prompt_tokens"] == (600 if usage else None)
    assert exported["completion_tokens"] == (19 if usage else None)
    observations = observer.finish(result, None)
    assert observations["invocations"][0]["model_response_ids"] == ["summary-response"]
    assert observations["compactions"][0]["model_calls"] == [{"response_id": "summary-response"}]
    assert observations["compactions"][0]["summary"] == "Preserve progress."


def _reply(response_id: str, prompt: int, completion: int, *, cached: int = 0, reasoning: int = 0) -> dict:
    return {
        "id": response_id,
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


class _CountingAgent(_Agent):
    """Returns the scripted replies and, like Hermes, counts a reply's usage only when `accept` is called on it."""

    def __init__(self, *replies: dict) -> None:
        super().__init__()
        self.replies = list(replies)
        self.session_prompt_tokens = self.session_completion_tokens = 0
        self.session_cache_read_tokens = self.session_reasoning_tokens = 0

    def _interruptible_api_call(self, kwargs):
        return self.replies.pop(0)

    def accept(self, reply: dict) -> None:
        usage = reply["usage"]
        self.session_prompt_tokens += usage["prompt_tokens"]
        self.session_completion_tokens += usage["completion_tokens"]
        self.session_cache_read_tokens += usage["prompt_tokens_details"]["cached_tokens"]
        self.session_reasoning_tokens += usage["completion_tokens_details"]["reasoning_tokens"]

    def counts(self) -> tuple[int, int, int, int]:
        return (
            self.session_prompt_tokens,
            self.session_completion_tokens,
            self.session_cache_read_tokens,
            self.session_reasoning_tokens,
        )


def test_usage_counts_a_reply_hermes_discarded_before_calling_the_model_again():
    agent = _CountingAgent(
        _reply("r1", 100, 10), _reply("r2", 120, 50, cached=40, reasoning=30), _reply("r3", 120, 20)
    )
    observer = SandboxHermesObserver().instrument(agent)
    agent.accept(agent._interruptible_api_call({}))
    # Cut at the output limit: Hermes discards the reply without counting it and calls the model again.
    agent._interruptible_api_call({})
    agent.accept(agent._interruptible_api_call({}))

    assert agent.counts() == (340, 80, 40, 30)
    # Hermes builds a completed turn's result from its counters, which now hold every call.
    result = {"prompt_tokens": 340, "completion_tokens": 80}
    assert observer.add_uncounted_usage(result) == result
    assert agent.counts() == (340, 80, 40, 30)


@pytest.mark.parametrize("result_has_counts", [False, True])
def test_usage_counts_the_discarded_reply_a_turn_ends_on(result_has_counts):
    agent = _CountingAgent(_reply("r1", 100, 10), _reply("r2", 120, 50, cached=40, reasoning=30))
    observer = SandboxHermesObserver().instrument(agent)
    agent.accept(agent._interruptible_api_call({}))
    agent._interruptible_api_call({})
    result = {"completed": False, **({"prompt_tokens": 100, "completion_tokens": 10} if result_has_counts else {})}

    exported = observer.add_uncounted_usage(result)

    # The worker fills a count the result lacks from the counters, and a count it has is raised with them.
    assert agent.counts() == (220, 60, 40, 30)
    assert exported == {
        "completed": False,
        **({"prompt_tokens": 220, "completion_tokens": 60} if result_has_counts else {}),
    }
    # Reading the usage again adds nothing.
    assert observer.add_uncounted_usage(exported) == exported
    assert agent.counts() == (220, 60, 40, 30)


@pytest.mark.parametrize("counted_by_hermes", [False, True])
def test_usage_counts_a_reply_once_when_a_compaction_follows_it(counted_by_hermes):
    from openai.types.chat import ChatCompletion

    from responses_api_agents.hermes_agent.sandbox_observer import _install_summary_capture

    summary = ChatCompletion.model_validate(
        {
            "id": "summary-response",
            "object": "chat.completion",
            "created": 0,
            "model": "policy",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Summary."}}
            ],
            "usage": {"prompt_tokens": 500, "completion_tokens": 11, "total_tokens": 511},
        }
    )
    compressor = SimpleNamespace(call_llm=lambda **kwargs: summary)
    _install_summary_capture(compressor)

    class SummarizingAgent(_CountingAgent):
        def _compress_context(self, *args, **kwargs):
            compressor.call_llm(task="compression", messages=[])
            return super()._compress_context(*args, **kwargs)

    agent = SummarizingAgent(_reply("r1", 100, 10), _reply("r2", 120, 20))
    observer = SandboxHermesObserver().instrument(agent)
    reply = agent._interruptible_api_call({})
    if counted_by_hermes:
        agent.accept(reply)
    # The summary call's usage, which the observer adds itself, must not pass for Hermes counting the reply.
    agent._compress_context([], "system")
    agent.accept(agent._interruptible_api_call({}))
    observer.add_uncounted_usage({})

    assert agent.counts()[:2] == (720, 41)


def test_usage_counts_the_discarded_reply_of_a_delegated_agent():
    agent = _CountingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    child = _CountingAgent(_reply("c1", 4000, 300))
    agent._active_children.append(child)
    child._interruptible_api_call({})

    result = observer.add_uncounted_usage({"prompt_tokens": 100, "completion_tokens": 7})

    # The delegated agent's reply is counted on that agent, where the sum over delegated agents reads it.
    assert result == {"prompt_tokens": 100, "completion_tokens": 7}
    assert observer.add_delegated_usage(result) == {"prompt_tokens": 4100, "completion_tokens": 307}


def test_worker_attributes_child_and_executor_interval_to_hermes_tool_call_id():
    agent = _Agent()
    agent._invoke_tool = lambda *_: agent._active_children.append(_Agent())
    observer = SandboxHermesObserver().instrument(agent)
    agent.tool_start_callback("d1", "delegate_task", {"goal": "inspect"})
    agent._invoke_tool("delegate_task", {"goal": "inspect"}, "task-id", "d1")
    before_callback = observer.finish({"completed": True}, None)["tools"][0].copy()
    agent.tool_complete_callback("d1", "delegate_task", {}, "done")
    observation = observer.finish({"completed": True}, None)
    assert observation["invocations"][1]["spawned_by_tool_call_id"] == "d1"
    tool = observation["tools"][0]
    assert tool["timing_source"] == "executor"
    assert tool["completed_at"] == before_callback["completed_at"] and tool["duration_ms"] >= 0
    assert tool["status"] == "completed"


def _delegated(prompt: object, completion: object) -> _Agent:
    child = _Agent()
    child.session_prompt_tokens = prompt
    child.session_completion_tokens = completion
    child.session_cache_read_tokens = 0
    child.session_reasoning_tokens = 0
    return child


def test_delegated_agents_token_counts_are_added_at_every_depth() -> None:
    agent = _Agent()
    observer = SandboxHermesObserver().instrument(agent)
    child = _delegated(4000, 300)
    agent._active_children.append(child)
    child._active_children.append(_delegated(50, 5))

    result = {"prompt_tokens": 100, "completion_tokens": 7, "cache_read_tokens": None}
    exported = observer.add_delegated_usage(result)

    assert exported == {"prompt_tokens": 4150, "completion_tokens": 312, "cache_read_tokens": None}
    assert result["prompt_tokens"] == 100
    assert "delegated_usage_unavailable" not in {gap["code"] for gap in observer.finish(None, None)["gaps"]}


def test_a_delegated_agent_without_a_count_leaves_that_count_unknown() -> None:
    agent = _Agent()
    observer = SandboxHermesObserver().instrument(agent)
    agent._active_children.append(_delegated(4000, None))

    exported = observer.add_delegated_usage({"prompt_tokens": 100, "completion_tokens": 7})

    assert exported == {"prompt_tokens": 4100, "completion_tokens": None}
    assert {"code": "delegated_usage_unavailable", "invocation_id": "root", "detail": "completion_tokens"} in (
        observer.finish(None, None)["gaps"]
    )


def test_a_run_without_delegation_keeps_its_result() -> None:
    observer = SandboxHermesObserver().instrument(_Agent())
    result = {"prompt_tokens": 100, "completion_tokens": 7}

    assert observer.add_delegated_usage(result) is result
