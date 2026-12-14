# [CUSTOM] lenient_argument_match (2026-12 code+IF environment audit): BFCL-style equivalent calls pass.
import json
from unittest.mock import MagicMock

import pytest

from nemo_gym.openai_utils import NeMoGymResponse
from nemo_gym.server_utils import ServerClient
from app import XlamFcResourcesServer, XlamFcResourcesServerConfig, XlamFcVerifyRequest


TOOL = {
    "type": "function",
    "name": "get_jokes",
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "topic": {"type": "string"},
            "limit": {"type": "integer", "default": "20"},
            "page": {"type": "integer", "default": 0},
            "safe": {"type": "boolean", "default": "true"},
            "tags": {"type": "array"},
        },
        "required": ["topic"],
    },
}


async def _reward(arguments, expected_arguments, lenient):
    response = NeMoGymResponse(
        id="resp",
        created_at=0.0,
        model="dummy",
        object="response",
        output=[{"call_id": "c1", "name": "get_jokes", "arguments": json.dumps(arguments), "type": "function_call"}],
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
    )
    server = XlamFcResourcesServer(
        config=XlamFcResourcesServerConfig(
            host="0.0.0.0", port=8080, entrypoint="", name="", lenient_argument_match=lenient
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    request = XlamFcVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "Jokes."}], "tools": [TOOL]},
        response=response,
        expected_answers=[{"name": "get_jokes", "arguments": expected_arguments}],
    )
    return (await server.verify(request)).reward


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments,expected,strict_reward,lenient_reward",
    [
        # exact call: passes either way
        ({"topic": "cats"}, {"topic": "cats"}, 1.0, 1.0),
        # string-typed schema default repeated as an integer / boolean
        ({"topic": "cats", "limit": 20}, {"topic": "cats"}, 0.0, 1.0),
        ({"topic": "cats", "safe": True}, {"topic": "cats"}, 0.0, 1.0),
        # the label spells out the default, the call leaves it out
        ({"topic": "cats"}, {"topic": "cats", "page": 0}, 0.0, 1.0),
        ({"topic": "cats"}, {"topic": "cats", "limit": 20}, 0.0, 1.0),
        # case and surrounding whitespace
        ({"topic": "Charizard "}, {"topic": "charizard"}, 0.0, 1.0),
        # number given as a numeric string
        ({"topic": "cats", "page": "2"}, {"topic": "cats", "page": 2}, 0.0, 1.0),
        # extra optional argument left empty
        ({"topic": "cats", "tags": []}, {"topic": "cats"}, 0.0, 1.0),
        # still failing under lenient: wrong value, non-default extra, label value not the default, missing arg
        ({"topic": "dogs"}, {"topic": "cats"}, 0.0, 0.0),
        ({"topic": "cats", "limit": 5}, {"topic": "cats"}, 0.0, 0.0),
        ({"topic": "cats"}, {"topic": "cats", "page": 3}, 0.0, 0.0),
        ({"topic": "cats", "tags": ["x"]}, {"topic": "cats"}, 0.0, 0.0),
        ({"topic": "cat-s"}, {"topic": "cats"}, 0.0, 0.0),
        ({}, {"topic": "cats"}, 0.0, 0.0),
    ],
)
async def test_lenient_argument_match(arguments, expected, strict_reward, lenient_reward):
    assert await _reward(arguments, expected, lenient=False) == strict_reward
    assert await _reward(arguments, expected, lenient=True) == lenient_reward
