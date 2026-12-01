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
"""RL mode: each call's output is capped to the room left in the context; a full context stays full."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.core import NeMoGymResponse, NeMoGymResponseFunctionToolCall
from responses_api_agents.nooa_agent.gym_llm import (
    CONTEXT_MARGIN_TOKENS,
    GymResponsesLLM,
    PolicyContextFull,
    RolloutLLMState,
    _estimate_tokens,
)
from responses_api_agents.nooa_agent.tests.window_rl_helpers import FakeHTTPResponse


CAPTURE_PATH = "/ng-rollout/r1/training-token-capture/v1/responses"


def reply(n: int, input_tokens: int, output_tokens: int) -> dict:
    output = NeMoGymResponseFunctionToolCall(id=f"fc-{n}", call_id=f"call-{n}", name="run", arguments="{}")
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    return NeMoGymResponse(
        id=f"response-{n}",
        created_at=0.0,
        model="policy",
        object="response",
        output=[output],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        usage=usage,
    ).model_dump(mode="json")


def make(
    max_context: int, replies: list[Any], max_output: int | None = None, overrides: dict | None = None
) -> tuple[GymResponsesLLM, list[dict]]:
    sent: list[dict] = []

    async def post(*, json: Any, **_: Any) -> FakeHTTPResponse:
        sent.append(json.model_dump(mode="json", exclude_none=True))
        return replies[len(sent) - 1]

    client = MagicMock()
    client.post = AsyncMock(side_effect=post)
    llm = GymResponsesLLM(
        server_client=client,
        model_server_name="policy",
        model_url_path=CAPTURE_PATH,
        state=RolloutLLMState(max_policy_calls=10),
        cookies={},
        max_context_tokens=max_context,
        max_output_tokens=max_output,
        sampling_overrides=overrides,
    )
    return llm, sent


async def turn(llm: GymResponsesLLM, messages: list, output: str = "ok") -> None:
    response = await llm.acall(messages, max_tokens=32768)
    messages += [response, *({"role": "tool", "tool_call_id": c.id, "content": output} for c in response.tool_calls)]


@pytest.mark.asyncio
async def test_output_cap_uses_the_last_calls_usage_plus_an_estimate_of_new_items() -> None:
    llm, sent = make(40_000, [FakeHTTPResponse(reply(1, 20_000, 3_000)), FakeHTTPResponse(reply(2, 1, 1))])
    messages = [{"role": "user", "content": "task"}]
    await turn(llm, messages, output="x" * 3000)
    first_prompt = _estimate_tokens([sent[0]["input"], None, []])
    assert sent[0]["max_output_tokens"] == 32768 > 40_000 - first_prompt - CONTEXT_MARGIN_TOKENS - 32768
    await turn(llm, messages)
    # Call 2 extends call 1: its prompt is call 1's 23,000 tokens (usage) plus the new tool output.
    new_items = sent[1]["input"][len(sent[0]["input"]) + 1 :]
    expected = 40_000 - 23_000 - _estimate_tokens(new_items) - CONTEXT_MARGIN_TOKENS
    assert sent[1]["max_output_tokens"] == expected < 32768


@pytest.mark.asyncio
async def test_too_little_room_is_context_full_without_a_request_and_stays_full() -> None:
    llm, sent = make(25_000, [FakeHTTPResponse(reply(1, 22_500, 1_500))])
    messages = [{"role": "user", "content": "task"}]
    await turn(llm, messages)
    with pytest.raises(PolicyContextFull):
        await turn(llm, messages)  # 25,000 - 24,000 - new items - margin < 1,024
    with pytest.raises(PolicyContextFull):
        await turn(llm, messages)
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_server_context_full_is_not_sent_again() -> None:
    full = FakeHTTPResponse(
        {"object": "error", "message": "Prompt length of 262200 fills or exceeds the context window"}, status=400
    )
    llm, sent = make(131_072, [FakeHTTPResponse(reply(1, 100, 10)), full])
    messages = [{"role": "user", "content": "task"}]
    await turn(llm, messages)
    for _ in range(3):  # NOOA retries the same request
        with pytest.raises(PolicyContextFull):
            await turn(llm, messages)
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_reply_cap_is_min_of_nooa_max_tokens_trainer_override_and_room() -> None:
    # The trainer asks for 32,768 (max_new_tokens override); NOOA's max_tokens 16,384 wins.
    llm, sent = make(
        262_144,
        [
            FakeHTTPResponse(reply(1, 20_000, 3_000)),
            FakeHTTPResponse(reply(2, 250_000, 2_000)),
            FakeHTTPResponse(reply(3, 1, 1)),
        ],
        max_output=16_384,
        overrides={"max_output_tokens": 32_768},
    )
    messages = [{"role": "user", "content": "task"}]
    await turn(llm, messages)
    assert sent[0]["max_output_tokens"] == 16_384
    await turn(llm, messages)
    assert sent[1]["max_output_tokens"] == 16_384  # room ~239k
    await turn(llm, messages)
    # Room after 252,000 tokens: below the cap, so the room is used.
    new_items = sent[2]["input"][len(sent[1]["input"]) + 1 :]
    room = 262_144 - 252_000 - _estimate_tokens(new_items) - CONTEXT_MARGIN_TOKENS
    assert 1024 <= sent[2]["max_output_tokens"] == room < 16_384
