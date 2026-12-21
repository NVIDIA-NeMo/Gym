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

from responses_api_agents.terminus_2_agent.llm import NemoGymLLM
from responses_api_agents.terminus_2_agent.terminus import StandaloneTerminus2


_WINDOW = 20_000
_TOKENS_PER_MESSAGE = 1_000
_REPLY = json.dumps({"analysis": "a", "plan": "p", "commands": [], "task_complete": False})
_NO_LOGS = (None, None, None)


class _ModelServer:
    """A chat completions endpoint that counts each message as 1,000 tokens and refuses a prompt over its window.

    The messages are a few characters long, so litellm's estimate of them stays far below the server's count.
    """

    def __init__(self) -> None:
        self.request_sizes: list[int] = []
        self.refusals = 0

    async def post(self, endpoint: str, json: dict[str, Any], timeout: float) -> httpx.Response:
        request = httpx.Request("POST", endpoint)
        prompt_tokens = _TOKENS_PER_MESSAGE * len(json["messages"])
        self.request_sizes.append(len(json["messages"]))
        if prompt_tokens > _WINDOW:
            self.refusals += 1
            message = (
                f"You passed {prompt_tokens} input tokens and requested 0 output tokens. However, the model's context "
                f"length is only {_WINDOW} tokens, resulting in a maximum input length of {_WINDOW} tokens. Please "
                f"reduce the length of the input prompt. (parameter=input_tokens, value={prompt_tokens})"
            )
            body = {"object": "error", "message": message, "type": "BadRequestError", "param": None, "code": 400}
            return httpx.Response(400, json=body, request=request)
        body = {
            "id": f"chatcmpl-{len(self.request_sizes)}",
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


def _chat(agent: StandaloneTerminus2, pairs: int) -> Chat:
    chat = Chat(agent._llm)
    chat._messages = [{"role": "user", "content": "task"}]
    for index in range(pairs):
        chat._messages += [{"role": "assistant", "content": f"a{index}"}, {"role": "user", "content": f"u{index}"}]
    return chat


def _session() -> MagicMock:
    session = MagicMock()
    session.capture_pane = AsyncMock(return_value="$ ")
    return session


async def test_an_overflowed_turn_unwinds_enough_pairs_for_the_full_summary_to_fit(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = _chat(agent, pairs=12)
    first_message = chat.messages[0]

    response = await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())

    # The turn (26 messages) overflows once. Ten pairs come off, so the summary's three calls and the handoff fit.
    assert server.refusals == 1
    assert server.request_sizes == [26, 6, 1, 8, 4]
    assert response.content == _REPLY
    assert agent.compactions[-1]["outcome"] == "completed"
    assert chat.messages[0] is first_message and len(chat.messages) == 5


async def test_a_full_summary_that_overflows_restarts_the_chat_from_its_first_message(tmp_path: Path) -> None:
    agent, server = _agent(tmp_path)
    chat = _chat(agent, pairs=20)
    first_message = chat.messages[0]

    response = await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())

    # The turn and the full summary overflow; the short summary and the handoff on the restarted chat fit.
    assert server.request_sizes == [42, 22, 1, 2]
    assert response.content == _REPLY
    assert agent.compactions[-1]["outcome"] == "failed"
    assert chat.messages[0] is first_message
    assert [message["role"] for message in chat.messages] == ["user", "user", "assistant"]

    await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())
    assert server.refusals == 2


async def test_a_proactive_summary_that_overflows_keeps_the_chat(tmp_path: Path) -> None:
    agent, _ = _agent(tmp_path)
    chat = _chat(agent, pairs=20)
    messages = list(chat.messages)

    with pytest.raises(ContextLengthExceededError):
        await agent._summarize(chat, "task", _session())

    assert chat.messages == messages


@pytest.mark.parametrize(("pairs", "remaining"), [(15, 11), (1, 1)])
def test_unwinding_removes_at_least_ten_pairs_and_keeps_the_first_message(
    tmp_path: Path, pairs: int, remaining: int
) -> None:
    agent, _ = _agent(tmp_path)
    chat = _chat(agent, pairs=pairs)
    first_message = chat.messages[0]

    # litellm's estimate of these short messages already leaves the target free.
    agent._unwind_messages_to_free_tokens(chat, target_free_tokens=4000)

    assert len(chat.messages) == remaining
    assert chat.messages[0] is first_message


async def test_the_token_count_starts_from_the_servers_usage(tmp_path: Path) -> None:
    agent, _ = _agent(tmp_path)
    chat = _chat(agent, pairs=0)
    estimate_of_first_message = Terminus2._count_total_tokens(agent, chat)

    await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())
    # The two messages sent, then the reply.
    assert agent._count_total_tokens(chat) == 3 * _TOKENS_PER_MESSAGE

    chat.messages.append({"role": "user", "content": "terminal output"})
    assert 3 * _TOKENS_PER_MESSAGE < agent._count_total_tokens(chat) < 3 * _TOKENS_PER_MESSAGE + 50

    chat._messages = chat.messages[:1]
    assert agent._count_total_tokens(chat) == estimate_of_first_message


async def test_proactive_summarization_fires_on_the_servers_count(tmp_path: Path) -> None:
    agent, _ = _agent(tmp_path)
    chat = _chat(agent, pairs=8)

    await agent._query_llm(chat, "next", _NO_LOGS, "task", _session())
    # 19 messages counted by the server leave 1,000 of the 20,000 tokens free, below the 8,000 threshold.
    with patch.object(agent, "_summarize", AsyncMock(return_value=("handoff", None))) as summarize:
        assert await agent._check_proactive_summarization(chat, "task", _session()) == ("handoff", None)
    summarize.assert_awaited_once()
