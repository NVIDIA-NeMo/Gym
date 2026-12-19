# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A turn that exhausts max_output_tokens must stay a turn, not end the rollout."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from responses_api_agents.apex_agent import stirrup_runtime


pytest.importorskip("stirrup")

from stirrup.clients.chat_completions_client import ChatCompletionsClient  # noqa: E402
from stirrup.core.models import SystemMessage, UserMessage  # noqa: E402


def _response(finish_reason: str = "stop", content: str = "partial answer", tool_calls=None, reasoning=None):
    response = MagicMock()
    choice = MagicMock()
    choice.finish_reason = finish_reason
    choice.message = MagicMock()
    choice.message.content = content
    choice.message.tool_calls = tool_calls or []
    choice.message.reasoning_content = reasoning
    response.choices = [choice]
    response.usage = MagicMock()
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 7
    response.usage.completion_tokens_details = MagicMock(reasoning_tokens=3)
    return response


def _tool_call(name: str = "finish"):
    tool_call = MagicMock()
    tool_call.id = "call_1"
    tool_call.function = MagicMock()
    tool_call.function.name = name
    tool_call.function.arguments = '{"final_answer": "x", "status": "completed"}'
    return tool_call


def _client(*, kwargs=None, **client_kwargs):
    client_class = stirrup_runtime.make_length_tolerant_client_class(ChatCompletionsClient)
    client = client_class(
        model="m",
        base_url="http://test",
        api_key="k",
        max_tokens=4096,
        kwargs={"temperature": 1.0, "top_p": 1.0} if kwargs is None else kwargs,
        **client_kwargs,
    )
    client._client = MagicMock()
    return client


MESSAGES = [SystemMessage(content="sys"), UserMessage(content="do the task")]


def _text(sent_message) -> str:
    """Stirrup serialises user content as text blocks; compare the joined text."""
    content = sent_message["content"]
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content)


@pytest.mark.asyncio
async def test_length_finish_returns_the_truncated_turn_instead_of_raising() -> None:
    client = _client()
    original_openai_client = client._client
    client._client.chat.completions.create = AsyncMock(return_value=_response("length", reasoning="thinking..."))

    message = await client.generate(MESSAGES, tools={})

    assert message.content == "partial answer"
    assert message.reasoning is not None and message.reasoning.content == "thinking..."
    assert message.tool_calls == []
    assert (message.token_usage.input, message.token_usage.reasoning, message.token_usage.answer) == (10, 3, 4)
    assert client.length_truncations == 1
    assert client._client is original_openai_client


@pytest.mark.asyncio
async def test_max_tokens_finish_reason_is_treated_like_length() -> None:
    client = _client()
    client._client.chat.completions.create = AsyncMock(return_value=_response("max_tokens"))

    message = await client.generate(MESSAGES, tools={})

    assert message.content == "partial answer"
    assert client.length_truncations == 1


@pytest.mark.asyncio
async def test_stop_finish_is_untouched_and_arms_nothing() -> None:
    client = _client()
    fake_create = AsyncMock(return_value=_response("stop"))
    client._client.chat.completions.create = fake_create

    await client.generate(MESSAGES, tools={})
    await client.generate(MESSAGES, tools={})

    assert client.length_truncations == 0
    assert client.recovery_turns == 0
    for call in fake_create.await_args_list:
        sent = call.kwargs
        assert _text(sent["messages"][-1]) == "do the task"
        assert "extra_body" not in sent
        assert sent["max_completion_tokens"] == 4096


@pytest.mark.asyncio
async def test_recovery_turn_adds_a_transient_notice_and_disables_thinking() -> None:
    client = _client()
    fake_create = AsyncMock(side_effect=[_response("length"), _response("stop"), _response("stop")])
    client._client.chat.completions.create = fake_create
    original_kwargs = dict(client._kwargs)
    messages = list(MESSAGES)

    await client.generate(messages, tools={})
    await client.generate(messages, tools={})
    await client.generate(messages, tools={})

    first, recovery, after = (call.kwargs for call in fake_create.await_args_list)
    assert "extra_body" not in first
    assert recovery["messages"][-1]["role"] == "user"
    assert _text(recovery["messages"][-1]) == stirrup_runtime.LENGTH_TRUNCATION_RECOVERY_NUDGE
    assert _text(recovery["messages"][-2]) == "do the task"
    assert recovery["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert recovery["temperature"] == 1.0
    # The notice is transient: it is neither kept in the caller's history nor repeated.
    assert len(messages) == len(MESSAGES)
    assert _text(after["messages"][-1]) == "do the task"
    assert "extra_body" not in after
    assert client._kwargs == original_kwargs
    assert client.recovery_turns == 1


@pytest.mark.asyncio
async def test_recovery_preserves_other_extra_body_settings() -> None:
    client = _client(kwargs={"extra_body": {"chat_template_kwargs": {"foo": 1}, "other": 2}})
    fake_create = AsyncMock(side_effect=[_response("length"), _response("stop")])
    client._client.chat.completions.create = fake_create

    await client.generate(MESSAGES, tools={})
    await client.generate(MESSAGES, tools={})

    recovery = fake_create.await_args_list[1].kwargs
    assert recovery["extra_body"] == {"chat_template_kwargs": {"foo": 1, "enable_thinking": False}, "other": 2}
    assert client._kwargs == {"extra_body": {"chat_template_kwargs": {"foo": 1}, "other": 2}}


@pytest.mark.asyncio
async def test_length_finish_with_a_tool_call_counts_but_does_not_arm_recovery() -> None:
    client = _client()
    fake_create = AsyncMock(side_effect=[_response("length", tool_calls=[_tool_call()]), _response("stop")])
    client._client.chat.completions.create = fake_create

    message = await client.generate(MESSAGES, tools={})
    await client.generate(MESSAGES, tools={})

    assert [tool_call.name for tool_call in message.tool_calls] == ["finish"]
    assert client.length_truncations == 1
    assert client.recovery_turns == 0
    second = fake_create.await_args_list[1].kwargs
    assert _text(second["messages"][-1]) == "do the task"
    assert "extra_body" not in second


@pytest.mark.asyncio
async def test_client_and_kwargs_are_restored_when_the_request_raises() -> None:
    client = _client()
    original_openai_client = client._client
    original_kwargs = client._kwargs
    client._recover_from_truncation = True
    client._client.chat.completions.create = AsyncMock(side_effect=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        await client.generate(MESSAGES, tools={})

    assert client._client is original_openai_client
    assert client._kwargs is original_kwargs
    assert client.length_truncations == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("truncation_recovery", [True, False])
async def test_rollout_can_finish_after_a_truncated_model_turn(monkeypatch, truncation_recovery: bool) -> None:
    from openai.resources.chat.completions import AsyncCompletions
    from stirrup.tools.mcp import MCPToolProvider

    # Only the two external services are simulated: there are no workplace tools for this task.
    monkeypatch.setattr(MCPToolProvider, "__aenter__", AsyncMock(return_value=[]))
    monkeypatch.setattr(MCPToolProvider, "__aexit__", AsyncMock(return_value=None))
    create = AsyncMock(
        side_effect=[_response("length", content="long deliberation"), _response("stop", tool_calls=[_tool_call()])]
    )
    monkeypatch.setattr(AsyncCompletions, "create", create)

    result = await stirrup_runtime.run_stirrup_rollout(
        {
            "model_base_url": "http://test/v1",
            "policy_model": "m",
            "instruction": "do the task",
            "truncation_recovery": truncation_recovery,
            "max_turns": 4,
            "max_output_tokens": 4096,
            "temperature": 1.0,
            "top_p": 1.0,
        },
        gateway_url="http://test",
    )

    assert result["completed"] and result["final_answer"] == "x"
    assert result["n_length_truncations"] == 1
    assert result["n_truncation_recovery_turns"] == int(truncation_recovery)
    second = create.await_args_list[1].kwargs
    if truncation_recovery:
        assert _text(second["messages"][-1]) == stirrup_runtime.LENGTH_TRUNCATION_RECOVERY_NUDGE
        assert second["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    else:
        assert _text(second["messages"][-1]) != stirrup_runtime.LENGTH_TRUNCATION_RECOVERY_NUDGE
        assert "extra_body" not in second
    assert any(turn.get("content") == "long deliberation" for turn in result["trajectory"])
    assert all("SYSTEM NOTICE" not in str(turn.get("content")) for turn in result["trajectory"])
