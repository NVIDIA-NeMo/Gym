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


@pytest.mark.parametrize("damage", [None, "child", "retry", "missing", "duplicate", "edited", "copied", "bookkeeping"])
@pytest.mark.parametrize("terminal_ids,turn_refs", [(True, True), (True, False), (False, True), (False, False)])
def test_terminal_id_crosses_the_real_normalize_build_bridge(damage, terminal_ids, turn_refs):
    from openai.types.chat import ChatCompletion

    from responses_api_agents.hermes_agent.model_kwargs import configure_model_calls

    def reply(identity, text):
        return ChatCompletion.model_validate(
            {
                "id": identity,
                "object": "chat.completion",
                "created": 0,
                "model": "policy",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            }
        )

    class Agent(_Agent):
        api_mode = "chat_completions"

        def __init__(self):
            super().__init__()
            self.transport = SimpleNamespace(
                normalize_response=lambda response: SimpleNamespace(
                    content=response.choices[0].message.content,
                    provider_data={},
                )
            )
            self.response = reply("root-reply", "42")

        def _build_api_kwargs(self, messages, tools_for_api=None):
            return {}

        def _build_assistant_message(self, normalized, finish_reason):
            return {"role": "assistant", "content": normalized.content}

        def _handle_max_iterations(self, messages, count):
            return ""

        def _get_transport(self, api_mode=None):
            return self.transport

        def _interruptible_api_call(self, kwargs):
            return self.response

    agent = Agent()
    configure_model_calls(agent, preserve_reasoning_history=False)
    observer = SandboxHermesObserver().instrument(
        agent, terminal_response_ids=terminal_ids, turn_model_calls=turn_refs
    )
    if damage == "retry":
        agent.response = reply("discarded-retry", "discard me")
        agent._interruptible_api_call({})
        agent.response = reply("root-reply", "42")
    response = agent._interruptible_api_call({})
    if damage == "duplicate":
        agent._interruptible_api_call({})
    if damage == "missing":
        response.id = ""
    normalized = agent._get_transport().normalize_response(response)
    assert normalized is not response.choices[0].message
    message = agent._build_assistant_message(normalized, "stop")
    if damage == "child":
        child = Agent()
        child.response = reply("root-reply", "child answer")
        agent._active_children.append(child)
        child_response = child._interruptible_api_call({})
        child._build_assistant_message(child._get_transport().normalize_response(child_response), "stop")
    elif damage == "edited":
        message["content"] = "A stitched answer"
    elif damage == "copied":
        message = dict(message)
    elif damage == "bookkeeping":
        message.update(timestamp=123, db_message_id=456)
    result = {"messages": [message], "completed": True}
    restored = observer.restore_messages(result)
    expected = None if damage in {"missing", "duplicate", "edited", "copied"} else "root-reply"
    assert restored.get("terminal_response_id") == (expected if terminal_ids else None)
    evidence = observer.finish(result, None)
    if turn_refs:
        [turn] = [turn for turn in evidence["turns"] if turn["invocation_id"] == "root"]
        assert turn["response_id"] == expected
    else:
        assert "turns" not in evidence
    assert "gym_response_id" not in message
    assert result == {"messages": [message], "completed": True}
    assert observer._stored_message is None or observer._stored_message[0] is not response.choices[0].message


@pytest.mark.parametrize("mutation", [False, True])
def test_turn_bindings_survive_compaction_without_retaining_sdk_responses(mutation):
    class RepliesAgent(_Agent):
        replies = iter(("response-1", "response-2"))

        def _interruptible_api_call(self, kwargs):
            return {"id": next(self.replies)}

    agent = RepliesAgent()
    observer = SandboxHermesObserver().instrument(agent, turn_model_calls=True)
    first = {"role": "assistant", "content": "first"}
    agent._interruptible_api_call({})
    agent._gym_on_assistant_message(first, "response-1")
    compressed, _ = agent._compress_context([first], "system")
    final = {"role": "assistant", "content": "final"}
    agent._interruptible_api_call({})
    agent._gym_on_assistant_message(final, "response-2")
    if mutation:
        final["content"] = "edited"
    final["db_row"] = 42  # Bookkeeping is not answer content.
    result = {"messages": [*compressed, final], "completed": True}
    turns = observer.finish(result, None)["turns"]
    assert [turn["response_id"] for turn in turns] == ["response-1", None if mutation else "response-2"]
    assert [turn["sequence"] for turn in turns] == [1, 2]
    assert len(observer._message_calls) == 2
