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


def _chat_response(response_id, *, as_object: bool, content=None, tool_calls=(), **message_fields):
    """A Chat Completions response as a provider SDK object or as the plain mapping some transports return."""
    calls = [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        for call_id, name, arguments in tool_calls
    ]
    message = {"role": "assistant", "content": content, "tool_calls": calls or None, **message_fields}
    if not as_object:
        return {"id": response_id, "choices": [{"message": message}]}
    message["tool_calls"] = [
        SimpleNamespace(id=call["id"], type="function", function=SimpleNamespace(**call["function"])) for call in calls
    ] or None
    return SimpleNamespace(id=response_id, choices=[SimpleNamespace(message=SimpleNamespace(**message))])


@pytest.mark.parametrize("as_object", [True, False])
def test_each_model_response_is_a_turn_with_its_response_id(as_object: bool) -> None:
    responses = [
        _chat_response(
            "response-1",
            as_object=as_object,
            tool_calls=[("call-1", "terminal", '{"command": "ls"}'), ("call-2", "read_file", "{}")],
            reasoning_content="look first",
            prompt_token_ids=[1, 2],
        ),
        _chat_response("response-2", as_object=as_object, content="done", reasoning="wrap up"),
    ]

    class ChatAgent(_Agent):
        def _interruptible_api_call(self, kwargs):
            return responses.pop(0)

    agent = ChatAgent()
    observer = SandboxHermesObserver().instrument(agent)
    agent._interruptible_api_call({})
    agent._interruptible_api_call({})

    observations = observer.finish({"messages": [], "completed": True}, None)

    first, second = observations["turns"]
    assert [(turn["invocation_id"], turn["response_id"]) for turn in (first, second)] == [
        ("root", "response-1"),
        ("root", "response-2"),
    ]
    # The answer is the assistant message alone: what the model said and the tools it asked for.
    assert first["answer"] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "ls"}'}},
            {"id": "call-2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
        ],
    }
    assert second["answer"] == {"role": "assistant", "content": "done"}
    assert (first["reasoning"], second["reasoning"]) == ("look first", "wrap up")
    assert first["timestamp"] <= second["timestamp"]
    # The turns are the responses the invocation lists, in the order Hermes received them.
    assert observations["invocations"][0]["model_response_ids"] == ["response-1", "response-2"]


def test_a_child_agent_turn_names_the_child_invocation() -> None:
    class ChatAgent(_Agent):
        def _interruptible_api_call(self, api_kwargs):
            return _chat_response("response-child", as_object=True, content="child answer")

    agent = ChatAgent()
    observer = SandboxHermesObserver().instrument(agent)
    child = ChatAgent()
    agent._active_children.append(child)
    child._interruptible_api_call(api_kwargs={})

    turns = observer.finish(None, None)["turns"]

    assert [(turn["invocation_id"], turn["response_id"]) for turn in turns] == [("root.child-1", "response-child")]


@pytest.mark.parametrize(
    ("response", "response_id"),
    [
        pytest.param({"id": "response-1"}, "response-1", id="not a chat completion"),
        pytest.param({"id": "response-1", "choices": []}, "response-1", id="no choice"),
        pytest.param({"choices": [{"message": {"role": "assistant", "content": "hi"}}]}, None, id="no response ID"),
        pytest.param(
            {"id": "response-1", "choices": [{"message": {"role": "assistant", "content": object()}}]},
            "response-1",
            id="content that is not JSON",
        ),
    ],
)
def test_a_response_the_observer_cannot_account_for_is_a_turn_without_its_missing_part(
    response: dict, response_id: str | None
) -> None:
    """The adapter reports no trajectory for such a turn; the model call itself is untouched."""

    class OddAgent(_Agent):
        def _interruptible_api_call(self, kwargs):
            return response

    agent = OddAgent()
    observer = SandboxHermesObserver().instrument(agent)
    assert agent._interruptible_api_call({}) is response

    (turn,) = observer.finish(None, None)["turns"]

    assert turn["response_id"] == response_id
    assert ("answer" in turn) == (response_id is None)


def test_a_failed_model_call_is_not_a_turn() -> None:
    class FailingAgent(_Agent):
        def _interruptible_api_call(self, api_kwargs):
            raise RuntimeError("HTTP 400: rejected")

    agent = FailingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        agent._interruptible_api_call(api_kwargs={})

    assert observer.finish(None, None)["turns"] == []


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
