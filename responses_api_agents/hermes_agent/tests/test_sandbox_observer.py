# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from responses_api_agents.hermes_agent.sandbox_observer import SandboxHermesObserver


class _Agent:
    tool_start_callback = None
    tool_complete_callback = None
    session_id = "session"

    def __init__(self) -> None:
        self._active_children = []
        self.context_compressor = SimpleNamespace(last_prompt_tokens=4, compression_count=0)

    def _interruptible_api_call(self, kwargs):
        return {"id": "response-1"}

    def _compress_context(self, *args, **kwargs):
        self.context_compressor.compression_count += 1
        return [], "summary"


def _respond(observer, agent: _Agent, response_id: str, *call_ids: str) -> list[SimpleNamespace]:
    """Return a model response, then report its normalized message with separate call objects, as Hermes does."""
    agent._interruptible_api_call({"id": response_id, "tool_calls": [{"id": call_id} for call_id in call_ids]})
    calls = [SimpleNamespace(id=call_id) for call_id in call_ids]
    observer.on_model_response(session_id=agent.session_id, assistant_message=SimpleNamespace(tool_calls=calls))
    return calls


class _RespondingAgent(_Agent):
    def _interruptible_api_call(self, kwargs):
        return {"id": kwargs["id"], "choices": [{"message": {"tool_calls": kwargs["tool_calls"]}}]}


def test_tool_requests_keep_their_response_across_parallel_calls_and_retries() -> None:
    agent = _RespondingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    _respond(observer, agent, "r1", "a", "b")
    agent.tool_start_callback("b", "terminal", {})
    agent.tool_start_callback("a", "terminal", {})
    agent.tool_complete_callback("a", "terminal", {}, '{"exit_code": 1}')
    agent.tool_complete_callback("b", "terminal", {}, '{"exit_code": 0}')
    _respond(observer, agent, "r2", "a")
    agent.tool_start_callback("a", "terminal", {})
    agent.tool_complete_callback("a", "terminal", {}, '{"exit_code": 0}')

    tools = observer.finish(None, None)["tools"]
    assert [(t["tool_call_id"], t["status"], t.get("response_id")) for t in tools] == [
        ("b", "completed", "r1"),
        ("a", "failed", "r1"),
        ("a", "completed", "r2"),
    ]


def test_tool_requests_do_not_guess_when_responses_compete_or_lack_evidence() -> None:
    agent = _RespondingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    _respond(observer, agent, "r1", "same", "same")
    for key in ("same", "absent"):
        agent.tool_start_callback(key, "terminal", {})
    raw = observer.finish(None, None)
    assert all(t.get("response_id") is None for t in raw["tools"])
    assert any(g["code"] == "tool_model_call_ambiguous" for g in raw["gaps"])


@pytest.mark.parametrize(
    ("result", "status"),
    [
        ('{"status":"timeout","error":"limit"}', "timeout"),
        # A bounded wait on a background process that is still running did what it was asked to do.
        ('{"status":"timeout","process_running":true,"note":"This is not an error."}', "completed"),
        ('{"status":"cancelled","error":"stop"}', "cancelled"),
        ("Error executing tool 'terminal': timed out after 1.0s", "timeout"),
        ("[Tool execution cancelled — terminal was skipped. Interrupted]", "cancelled"),
        ('{"exit_code":124,"output":"timed out"}', "failed"),
        ('{"exit_code":124,"output":"partial\\n[Command timed out after 5s]"}', "timeout"),
        ('{"exit_code":130,"output":"[Command interrupted]"}', "cancelled"),
        ('{"exit_code":130,"output":"stopped"}', "failed"),
        ('{"exit_code":1,"output":"[Command timed out after 5s]"}', "failed"),
        ('{"exit_code":0,"output":"timed out"}', "completed"),
    ],
)
def test_native_tool_outcome_is_distinct_from_command_output(result, status) -> None:
    agent = _Agent()
    observer = SandboxHermesObserver().instrument(agent)
    agent.tool_start_callback("call", "terminal", {})
    agent.tool_complete_callback("call", "terminal", {}, result)
    (tool,) = observer.finish(None, None)["tools"]
    assert tool["status"] == status


def test_renamed_tool_requests_keep_the_id_the_model_sent() -> None:
    agent = _RespondingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    for response_id, renamed in (("r1", ("x", "x_d2")), ("r2", ("x_d3",))):
        calls = _respond(observer, agent, response_id, *["x"] * len(renamed))
        for call, call_id in zip(calls, renamed, strict=True):
            call.id = call_id
        for call_id in renamed:
            agent.tool_start_callback(call_id, "terminal", {})
            agent.tool_complete_callback(call_id, "terminal", {}, '{"exit_code": 0}')
    raw = observer.finish(None, None)
    assert [(t["tool_call_id"], t.get("native_tool_call_id"), t.get("response_id")) for t in raw["tools"]] == [
        ("x", None, "r1"),
        ("x_d2", "x", "r1"),
        ("x_d3", "x", "r2"),
    ]
    assert not raw["gaps"]


def test_discarded_response_does_not_claim_a_later_call_with_its_id() -> None:
    agent = _RespondingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    # Hermes drops a malformed response without starting its calls, then asks the model again.
    _respond(observer, agent, "discarded", "x")
    _respond(observer, agent, "retry", "x")
    agent.tool_start_callback("x", "terminal", {})
    raw = observer.finish(None, None)
    assert [tool.get("response_id") for tool in raw["tools"]] == ["retry"]
    assert not raw["gaps"]


def test_call_that_never_started_leaves_an_earlier_attempt_unchanged() -> None:
    agent = _RespondingAgent()
    observer = SandboxHermesObserver().instrument(agent)
    _respond(observer, agent, "r1", "x")
    agent.tool_start_callback("x", "read_file", {})
    agent.tool_complete_callback("x", "read_file", {}, "text")
    _respond(observer, agent, "r2", "x")
    # Hermes completes a call that timed out in its queue without starting it.
    agent.tool_complete_callback("x", "read_file", {}, "Error executing tool 'read_file': timed out after 1.0s")
    tools = observer.finish(None, None)["tools"]
    assert [(t["status"], t.get("response_id")) for t in tools] == [("completed", "r1"), ("timeout", "r2")]


def test_completion_without_start_does_not_fabricate_elapsed_time() -> None:
    agent = _Agent()
    observer = SandboxHermesObserver().instrument(agent)
    agent.tool_complete_callback("call", "terminal", {}, "{}")
    (tool,) = observer.finish(None, None)["tools"]
    assert tool["started_at"] is None and tool["duration_ms"] is None
    assert tool["completed_at"] is not None


def test_simultaneous_duplicate_ids_cannot_own_each_others_results() -> None:
    agent = _Agent()
    observer = SandboxHermesObserver().instrument(agent)
    for _ in range(2):
        agent.tool_start_callback("same", "terminal", {})
    agent.tool_complete_callback("same", "terminal", {}, '{"exit_code":1}')
    agent.tool_complete_callback("same", "terminal", {}, '{"exit_code":0}')
    raw = observer.finish(None, None)
    assert len(raw["tools"]) == 2
    assert all(t["status"] == "incomplete" and t["duration_ms"] is None for t in raw["tools"])
    assert any(g["code"] == "duplicate_tool_call" for g in raw["gaps"])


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
