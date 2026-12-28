# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen Code records that hold U+2028, U+2029 or U+0085 stay whole."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY, SandboxSession
from responses_api_agents.qwen_code_agent.conversion import parse_stream
from responses_api_agents.qwen_code_agent.sandbox import QwenArtifacts, QwenSession
from responses_api_agents.qwen_code_agent.tests.test_app import agent, body, seed


SEPARATORS = ["\u0085", "\u2028", "\u2029"]


def stream(answer: str) -> str:
    # ensure_ascii=False writes the separators raw, as JSON.stringify in the pinned CLI does.
    events = [
        {"type": "assistant", "message": {"content": [{"type": "text", "text": answer}]}},
        {"type": "result", "is_error": False, "result": answer, "usage": {"input_tokens": 10, "output_tokens": 5}},
    ]
    return "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events)


@pytest.mark.parametrize("separator", SEPARATORS)
def test_parse_stream_keeps_records_with_unicode_line_separators(separator):
    answer = f"The answer is 42.{separator}Done."
    output, result = parse_stream(stream(answer))
    assert [item.content[0].text for item in output] == [answer]
    assert result is not None and result["result"] == answer


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", [" ", *SEPARATORS])
async def test_successful_run_completes_whatever_separator_the_answer_holds(separator):
    answer = f"The answer is 42.{separator}Done."
    session = SandboxSession(sandbox=AsyncMock(), session_dir="/tmp/s", workdir="/repo", harness="Qwen Code")
    state = QwenSession(request=seed(), provider_name="local", sandbox_id="task", session=session)
    state.activation_request = body()

    async def execute(**_):
        session.cleanup = {"cleanup_confirmed": True, "error": None, "return_code": 0, "timed_out": False}
        return QwenArtifacts(stdout=stream(answer), stderr="", sessions=None)

    with patch.object(SandboxSession, "execute", side_effect=execute):
        response = await agent()._activate(state, state.activation_request)
    assert response.status == "completed", response.metadata.get(AGENT_OUTCOME_METADATA_KEY)
    assert response.output[-1].content[0].text == answer
    assert response.usage is not None
