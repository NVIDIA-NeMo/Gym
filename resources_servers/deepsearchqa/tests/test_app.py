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
from unittest.mock import AsyncMock, MagicMock

import orjson
from pytest import approx

from nemo_gym.base_resources_server import ReverifyMode
from nemo_gym.config_types import ModelServerRef
from nemo_gym.openai_utils import (
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.server_utils import ServerClient
from resources_servers.deepsearchqa.app import (
    DeepSearchQAConfig,
    DeepSearchQAServer,
    DeepSearchQAVerifyRequest,
    parse_judge,
)


def response(text: str) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="response",
        created_at=0,
        model="model",
        object="response",
        output=[
            NeMoGymResponseOutputMessage(
                id="message",
                content=[NeMoGymResponseOutputText(annotations=[], text=text, type="output_text")],
                role="assistant",
                status="completed",
                type="message",
            )
        ],
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
    )


def test_parse_published_output_format() -> None:
    parsed = parse_judge(
        'Here is the evaluation:\n```\n{"Answer Correctness":{"Explanation":"ok","Correctness Details":{"A":true},'
        '"Excessive Answers":[]}}\n```'
    )
    assert parsed["Correctness Details"] == {"A": True}


def test_reverification_is_stateless() -> None:
    assert DeepSearchQAConfig.REVERIFY_MODE is ReverifyMode.STATELESS


async def test_verify_scores_valid_output_and_handles_invalid_output() -> None:
    client = MagicMock(spec=ServerClient)
    judged = response(
        '{"Answer Correctness":{"Explanation":"one missing, one extra",'
        '"Correctness Details":{"A":true,"B":false},"Excessive Answers":["C"]}}'
    )
    http_response = AsyncMock()
    http_response.json = AsyncMock(return_value=judged.model_dump())
    http_response.read = AsyncMock(return_value=orjson.dumps(judged.model_dump()))
    client.post = AsyncMock(return_value=http_response)
    server = DeepSearchQAServer(
        config=DeepSearchQAConfig(
            host="0.0.0.0",
            port=0,
            entrypoint="app.py",
            name="deepsearchqa",
            judge_model_server=ModelServerRef(type="responses_api_models", name="judge"),
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        ),
        server_client=client,
    )
    request = DeepSearchQAVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            input=[NeMoGymEasyInputMessage(role="user", content="question")]
        ),
        example_id="1",
        problem="question",
        answer="A, B",
        answer_type="Set Answer",
        problem_category="test",
        response=response("A and C"),
    )
    result = await server.verify(request)
    assert result.precision == approx(0.5)
    assert result.recall == approx(0.5)
    assert result.f1 == approx(0.5)
    assert result.reward == approx(0.5)

    invalid = response("null")
    http_response.json = AsyncMock(return_value=invalid.model_dump())
    http_response.read = AsyncMock(return_value=orjson.dumps(invalid.model_dump()))
    result = await server.verify(request)

    assert result.reward == 0.0
    assert result.fully_incorrect == 1.0
    assert result.judge_output == {"error": "invalid judge output"}
