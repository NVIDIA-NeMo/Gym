# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Terminus-2's recovery from a turn that overflows the model's context window."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.llms.base import ContextLengthExceededError
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext

from responses_api_agents.terminus_2_agent.llm import NemoGymLLM
from responses_api_agents.terminus_2_agent.terminus import StandaloneTerminus2


_WINDOW = 20_000
_TOKENS_PER_MESSAGE = 1_000
_REPLY = json.dumps({"analysis": "a", "plan": "p", "commands": [], "task_complete": False})
_NO_LOGS = (None, None, None)


class _ModelServer:
    """A chat completions endpoint that counts each message as 1,000 tokens and refuses a prompt over its window.

    A refusal is the HTTP 400 that Gym's vLLM model server sends when it propagates the engine's context-length error.
    The messages are a few characters long, so litellm's estimate of them stays far below the server's count.
    """

    def __init__(self) -> None:
        self.window: int | None = _WINDOW
        self.requests: list[list[dict[str, Any]]] = []
        self.refusals = 0
        # Request numbers, counted from 1, answered with this HTTP status instead.
        self.errors: dict[int, int] = {}

    @property
    def request_sizes(self) -> list[int]:
        return [len(messages) for messages in self.requests]

    async def post(self, endpoint: str, json: dict[str, Any], timeout: float) -> httpx.Response:
        request = httpx.Request("POST", endpoint)
        prompt_tokens = _TOKENS_PER_MESSAGE * len(json["messages"])
        self.requests.append(list(json["messages"]))
        if len(self.requests) in self.errors:
            return httpx.Response(self.errors[len(self.requests)], json={"error": {"message": "no"}}, request=request)
        if self.window is not None and prompt_tokens > self.window:
            self.refusals += 1
            message = (
                f"You passed {prompt_tokens} input tokens and requested 0 output tokens. However, the model's context "
                f"length is only {self.window} tokens, resulting in a maximum input length of {self.window} tokens. "
                f"Please reduce the length of the input prompt. (parameter=input_tokens, value={prompt_tokens})"
            )
            error = {
                "message": message,
                "type": "invalid_request_error",
                "param": "input_tokens",
                "code": "context_length_exceeded",
            }
            return httpx.Response(400, json={"error": error}, request=request)
        body = {
            "id": f"chatcmpl-{len(self.requests)}",
            "choices": [{"message": {"content": _REPLY}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": _TOKENS_PER_MESSAGE,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }
        return httpx.Response(200, json=body, request=request)

    async def aclose(self) -> None:
        pass


def _agent(tmp_path: Path) -> tuple[StandaloneTerminus2, _ModelServer]:
    llm = NemoGymLLM(model_name="m", api_base="http://model/v1", model_info={"max_input_tokens": _WINDOW})
    server = _ModelServer()
    llm._http_client = server
    return StandaloneTerminus2(logs_dir=tmp_path, model_name="m", llm=llm), server


async def _chat(agent: StandaloneTerminus2, server: _ModelServer, turns: int) -> Chat:
    """A chat after ``turns`` answered turns, built as Harbor builds it: each turn adds a user and an assistant message.

    The server takes any size while the chat is built, and forgets those requests.
    """
    chat = Chat(agent._llm)
    server.window = None
    for index in range(turns):
        await chat.chat(f"u{index}")
    server.window = _WINDOW
    server.requests.clear()
    return chat


def _session() -> MagicMock:
    session = MagicMock()
    session.capture_pane = AsyncMock(return_value="$ ")
    return session


async def test_an_overflowed_turn_unwinds_enough_pairs_for_the_full_summary_to_fit(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=12)
    first_message = chat.messages[0]

    response = await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())

    # The turn (25 messages) overflows once. Six of the 12 pairs come off, so the summary's three calls and the handoff
    # fit.
    assert server.refusals == 1
    assert server.request_sizes == [25, 13, 1, 15, 4]
    assert response.content == _REPLY
    assert agent.compactions[-1]["outcome"] == "completed"
    assert chat.messages[0] is first_message and len(chat.messages) == 5


async def test_an_overflow_soon_after_a_summary_summarizes_the_earlier_handoff(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=10)
    await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())
    question_prompt = chat.messages[1]

    while len(agent.compactions) < 2 and len(server.requests) < 50:
        await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())

    assert [compaction["outcome"] for compaction in agent.compactions] == ["completed", "completed"]
    assert server.refusals == 2
    # The request after the second refusal is the full summary, which still holds the first summary's handoff.
    second_refusal = [index for index, size in enumerate(server.request_sizes) if size * _TOKENS_PER_MESSAGE > _WINDOW]
    summary_request = server.requests[second_refusal[1] + 1]
    assert summary_request[0] == chat.messages[0] and question_prompt in summary_request


async def test_a_full_summary_that_overflows_restarts_the_chat_from_its_first_message(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=20)
    first_message = chat.messages[0]

    response = await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())

    # The turn and the full summary overflow; the short summary and the handoff on the restarted chat fit.
    assert server.request_sizes == [41, 21, 1, 2]
    assert response.content == _REPLY
    assert agent.compactions[-1]["outcome"] == "failed"
    assert chat.messages[0] is first_message
    assert [message["role"] for message in chat.messages] == ["user", "user", "assistant"]

    await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())
    assert server.refusals == 2


async def test_a_full_summary_that_fails_for_another_reason_keeps_the_unwound_chat(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=15)
    server.errors[2] = 401

    await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())

    # The turn overflows, eight pairs come off, the summary's first call fails with 401, and the short summary's handoff
    # goes on the unwound chat.
    assert server.request_sizes == [31, 15, 1, 15]
    assert agent.compactions[-1]["outcome"] == "failed"
    assert len(chat.messages) == 16


async def test_a_proactive_summary_that_overflows_keeps_the_chat(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=20)
    messages = list(chat.messages)

    with pytest.raises(ContextLengthExceededError):
        await agent._summarize(chat, "task", _session())

    assert chat.messages == messages


async def test_a_proactive_summary_after_a_recovery_keeps_the_chat(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    await agent._query_llm(await _chat(agent, server, turns=12), "next", _NO_LOGS, "task", _session())
    chat = await _chat(agent, server, turns=20)
    messages = list(chat.messages)

    with pytest.raises(ContextLengthExceededError):
        await agent._summarize(chat, "task", _session())

    assert chat.messages == messages


@pytest.mark.parametrize(("turns", "remaining"), [(25, 30), (6, 6), (1, 1)])
async def test_unwinding_removes_ten_pairs_or_half_of_a_shorter_chat_and_keeps_the_first_message(
    tmp_path: Path, turns: int, remaining: int
) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=turns)
    first_message = chat.messages[0]

    # litellm's estimate of these short messages already leaves the target free.
    agent._unwind_messages_to_free_tokens(chat, target_free_tokens=4000)

    assert len(chat.messages) == remaining
    assert chat.messages[0] is first_message


async def test_unwinding_continues_past_the_minimum_until_the_estimate_fits(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=12)
    for message in chat.messages:
        message["content"] = "word " * 1_500

    agent._unwind_messages_to_free_tokens(chat, target_free_tokens=4000)

    assert len(chat.messages) < 12
    assert _WINDOW - Terminus2._count_total_tokens(agent, chat) >= 4000


async def test_unwinding_a_chat_that_never_fits_keeps_the_first_message(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=3)
    first_message = chat.messages[0]

    agent._unwind_messages_to_free_tokens(chat, target_free_tokens=_WINDOW)

    assert chat.messages == [first_message]


async def test_the_token_count_starts_from_the_servers_usage(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=1)

    await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())
    # The three messages sent, then the reply.
    assert agent._count_total_tokens(chat) == 4 * _TOKENS_PER_MESSAGE

    chat.messages.append({"role": "user", "content": "terminal output"})
    assert 4 * _TOKENS_PER_MESSAGE < agent._count_total_tokens(chat) < 4 * _TOKENS_PER_MESSAGE + 50

    chat._messages = chat.messages[:2]
    assert agent._count_total_tokens(chat) == Terminus2._count_total_tokens(agent, chat)

    # As long as the counted chat, but not the same messages: a summary replaced them.
    chat._messages = [chat.messages[0], {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    chat._messages.append({"role": "user", "content": "handoff"})
    assert agent._count_total_tokens(chat) == Terminus2._count_total_tokens(agent, chat)


async def test_proactive_summarization_fires_on_the_servers_count(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = await _chat(agent, server, turns=8)

    await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())
    # The server counts 18,000 tokens, which leaves 2,000 of the 20,000 free, below the 8,000 threshold.
    with patch.object(agent, "_summarize", AsyncMock(return_value=("handoff", None))) as summarize:
        assert await agent._check_proactive_summarization(chat, "task", _session()) == ("handoff", None)
    summarize.assert_awaited_once()


async def test_the_agent_loop_recovers_from_each_overflow(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    session = _session()
    session.is_session_alive = AsyncMock(return_value=True)
    session.get_incremental_output = AsyncMock(return_value="$ ")
    session.send_keys = AsyncMock()
    agent._session = session
    agent._context = AgentContext()
    agent._max_episodes = 60
    agent._proactive_summarization_threshold = 0

    await agent._run_agent_loop("task", Chat(agent._llm), None, "task")

    refused = [size * _TOKENS_PER_MESSAGE > _WINDOW for size in server.request_sizes]
    assert server.refusals >= 2
    assert not any(a and b and c for a, b, c in zip(refused, refused[1:], refused[2:]))
    assert not refused[-1]
