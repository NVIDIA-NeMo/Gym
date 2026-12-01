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
import json
from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef, ResourcesServerRef
from nemo_gym.core import (
    NeMoGymEasyInputMessage,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NeMoGymResponseUsage,
)
from responses_api_agents.langgraph_agent.app import aggregate_response_usage, response_output_items
from responses_api_agents.langgraph_agent.orchestrator_agent import (
    OrchestratorAgent,
    OrchestratorAgentConfig,
)
from responses_api_agents.langgraph_agent.parallel_thinking_agent import (
    ParallelThinkingAgent,
    ParallelThinkingAgentConfig,
)
from responses_api_agents.langgraph_agent.reflection_agent import (
    ReflectionAgent,
    ReflectionAgentConfig,
)
from responses_api_agents.langgraph_agent.rewoo_agent import ReWOOAgent, ReWOOAgentConfig


MOCK_RESPONSE = {
    "id": "resp_test123",
    "created_at": 1770000000.0,
    "model": "test-model",
    "object": "response",
    "output": [
        {
            "id": "msg_test123",
            "content": [
                {
                    "annotations": [],
                    "text": "The answer is <answer>42</answer>.",
                    "type": "output_text",
                }
            ],
            "role": "assistant",
            "status": "completed",
            "type": "message",
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}


def _make_config():
    return ReflectionAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        resources_server=ResourcesServerRef(type="resources_servers", name=""),
        model_server=ModelServerRef(type="responses_api_models", name="test_model"),
        max_reflections=2,
    )


def _usage(input_tokens: int, output_tokens: int, reasoning_tokens: int, cached_tokens: int = 0) -> dict:
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens, "audio_tokens": input_tokens % 3},
        "output_tokens": output_tokens,
        "output_tokens_details": {
            "reasoning_tokens": reasoning_tokens,
            "accepted_prediction_tokens": output_tokens % 5,
        },
        "total_tokens": input_tokens + output_tokens,
    }


def _mock_model_response(text: str = "The answer is <answer>42</answer>.", usage: dict | None = None):
    payload = deepcopy(MOCK_RESPONSE)
    payload["output"][0]["content"][0]["text"] = text
    if usage is not None:
        payload["usage"] = usage
    mock = AsyncMock()
    mock.json.return_value = payload
    mock.read.return_value = json.dumps(payload)
    mock.cookies = MagicMock()
    mock.cookies.items.return_value = []
    mock.ok = True
    return mock


class TestReflectionAgent:
    def test_aggregate_response_usage_sums_reasoning_and_provider_details(self) -> None:
        usage = aggregate_response_usage(
            [
                NeMoGymResponseUsage.model_validate(_usage(10, 20, 7, cached_tokens=2)),
                NeMoGymResponseUsage.model_validate(_usage(11, 21, 8, cached_tokens=3)),
            ]
        )

        assert usage is not None
        assert usage.input_tokens == 21
        assert usage.input_tokens_details.cached_tokens == 5
        assert usage.input_tokens_details.audio_tokens == 3
        assert usage.output_tokens == 41
        assert usage.output_tokens_details.reasoning_tokens == 15
        assert usage.output_tokens_details.accepted_prediction_tokens == 1
        assert usage.total_tokens == 62

    def test_response_output_items_drop_internal_input_messages(self) -> None:
        user_prompt = NeMoGymEasyInputMessage(role="user", content="internal prompt")
        assistant_message = NeMoGymResponseOutputMessage(
            id="msg_test",
            content=[NeMoGymResponseOutputText(text="answer", annotations=[])],
        )

        assert response_output_items([user_prompt, assistant_message]) == [assistant_message]

    def test_sanity(self) -> None:
        ReflectionAgent(config=_make_config(), server_client=MagicMock(spec=ServerClient))

    def test_graph_builds(self) -> None:
        agent = ReflectionAgent(config=_make_config(), server_client=MagicMock(spec=ServerClient))
        assert agent.graph is not None

    async def test_responses_stops_on_answer_tag(self) -> None:
        agent = ReflectionAgent(config=_make_config(), server_client=MagicMock(spec=ServerClient))
        app = agent.setup_webserver()
        client = TestClient(app)

        agent.server_client.post.return_value = _mock_model_response()

        res = client.post("/v1/responses", json={"input": [{"role": "user", "content": "What is 6 * 7?"}]})
        assert res.status_code == 200

        output = res.json()["output"]
        assert len(output) > 0
        # Should stop after first generate since response contains <answer>
        assert agent.server_client.post.call_count == 1

    async def test_reflection_model_inputs_are_chronological_without_duplicates(self) -> None:
        agent = ReflectionAgent(config=_make_config(), server_client=MagicMock(spec=ServerClient))
        client = TestClient(agent.setup_webserver())
        agent.server_client.post.side_effect = [
            _mock_model_response("initial draft", _usage(10, 20, 7, cached_tokens=1)),
            _mock_model_response("specific critique", _usage(11, 21, 8, cached_tokens=2)),
            _mock_model_response("revised <answer>42</answer>", _usage(12, 22, 9, cached_tokens=3)),
        ]

        res = client.post("/v1/responses", json={"input": [{"role": "user", "content": "What is 6 * 7?"}]})
        assert res.status_code == 200

        model_inputs = [call.kwargs["json"].input for call in agent.server_client.post.call_args_list]
        assert [[message.role for message in items] for items in model_inputs] == [
            ["user"],
            ["user", "assistant", "user"],
            ["user", "assistant", "user"],
        ]
        assert [message.content for message in model_inputs[2]] == [
            "What is 6 * 7?",
            "initial draft",
            "specific critique",
        ]
        usage = res.json()["usage"]
        assert usage["input_tokens"] == 33
        assert usage["input_tokens_details"]["cached_tokens"] == 6
        assert usage["output_tokens"] == 63
        assert usage["output_tokens_details"]["reasoning_tokens"] == 24
        assert usage["total_tokens"] == 96


@pytest.mark.parametrize(
    ("agent_class", "config_class"),
    [
        (OrchestratorAgent, OrchestratorAgentConfig),
        (ParallelThinkingAgent, ParallelThinkingAgentConfig),
        (ReWOOAgent, ReWOOAgentConfig),
    ],
)
async def test_staged_model_calls_use_only_the_current_prompt(agent_class, config_class) -> None:
    config = config_class(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        resources_server=ResourcesServerRef(type="resources_servers", name=""),
        model_server=ModelServerRef(type="responses_api_models", name="test_model"),
    )
    agent = agent_class(config=config, server_client=MagicMock(spec=ServerClient))
    agent.server_client.post.return_value = _mock_model_response()
    old_output = NeMoGymResponseOutputMessage(
        id="msg_old",
        content=[NeMoGymResponseOutputText(text="old stage", annotations=[])],
    )
    state = {
        "request_body": NeMoGymResponseCreateParamsNonStreaming(input=[]),
        "policy_outputs": [
            NeMoGymEasyInputMessage(role="user", content="old prompt"),
            old_output,
        ],
        "cookies": {},
        "model_url_path": "/v1/responses",
    }

    await agent._call_model(state, "current stage")

    model_input = agent.server_client.post.call_args.kwargs["json"].input
    assert [(message.role, message.content) for message in model_input] == [("user", "current stage")]


async def test_rewoo_falls_back_to_solve_when_plan_has_no_steps() -> None:
    config = ReWOOAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        resources_server=ResourcesServerRef(type="resources_servers", name=""),
        model_server=ModelServerRef(type="responses_api_models", name="test_model"),
    )
    agent = ReWOOAgent(config=config, server_client=MagicMock(spec=ServerClient))
    agent.server_client.post.side_effect = [
        _mock_model_response("I can solve this directly."),
        _mock_model_response("<answer>42</answer>"),
    ]

    client = TestClient(agent.setup_webserver())
    res = client.post("/v1/responses", json={"input": [{"role": "user", "content": "What is 6 * 7?"}]})

    assert res.status_code == 200
    assert agent.server_client.post.call_count == 2
    assert [item["content"][0]["text"] for item in res.json()["output"]] == [
        "I can solve this directly.",
        "<answer>42</answer>",
    ]


async def test_parallel_thinking_aggregates_each_path_and_final_call_usage() -> None:
    config = ParallelThinkingAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        resources_server=ResourcesServerRef(type="resources_servers", name=""),
        model_server=ModelServerRef(type="responses_api_models", name="test_model"),
        num_parallel_paths=2,
    )
    agent = ParallelThinkingAgent(config=config, server_client=MagicMock(spec=ServerClient))
    agent.server_client.post.side_effect = [
        _mock_model_response("path one", _usage(10, 20, 7, cached_tokens=1)),
        _mock_model_response("path two", _usage(11, 21, 8, cached_tokens=2)),
        _mock_model_response("<answer>42</answer>", _usage(12, 22, 9, cached_tokens=3)),
    ]

    client = TestClient(agent.setup_webserver())
    res = client.post("/v1/responses", json={"input": [{"role": "user", "content": "What is 6 * 7?"}]})

    assert res.status_code == 200
    assert agent.server_client.post.call_count == 3
    usage = res.json()["usage"]
    assert usage["input_tokens"] == 33
    assert usage["input_tokens_details"]["cached_tokens"] == 6
    assert usage["output_tokens"] == 63
    assert usage["output_tokens_details"]["reasoning_tokens"] == 24
    assert usage["total_tokens"] == 96


@pytest.mark.parametrize("stage", ["worker", "solve"])
@pytest.mark.parametrize(
    ("tool_inputs", "evidence", "expected"),
    [
        pytest.param(
            [f"Get evidence {i}" for i in range(1, 12)] + ["Compare #E1, #E10, and #E1; leave #E99"],
            [f"result({i})" for i in range(1, 13)],
            "Compare result(1), result(10), and result(1); leave #E99",
            id="multi-digit-references",
        ),
        pytest.param(
            ["Get first evidence", "Get second evidence", "Combine #E1 with #E2; leave #E99"],
            [r"first \1 \g<name> contains #E2", r"second \2", "combined evidence"],
            r"Combine first \1 \g<name> contains #E2 with second \2; leave #E99",
            id="literal-inserted-evidence",
        ),
    ],
)
async def test_rewoo_substitutes_complete_references_once(
    stage: str, tool_inputs: list[str], evidence: list[str], expected: str
) -> None:
    config = ReWOOAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        resources_server=ResourcesServerRef(type="resources_servers", name=""),
        model_server=ModelServerRef(type="responses_api_models", name="test_model"),
    )
    agent = ReWOOAgent(config=config, server_client=MagicMock(spec=ServerClient))
    plan = "\n".join(
        f"Plan: Collect evidence {i}. #E{i} = LLM[{tool_input}]" for i, tool_input in enumerate(tool_inputs, start=1)
    )
    agent.server_client.post.side_effect = [
        _mock_model_response(plan),
        *[_mock_model_response(text) for text in evidence],
        _mock_model_response("<answer>42</answer>"),
    ]
    initial_state = await agent.get_initial_state(
        NeMoGymResponseCreateParamsNonStreaming(input="Compare the evidence."), {}
    )

    final_state = await agent.graph.ainvoke(initial_state)

    assert final_state["current_step"] == len(tool_inputs)
    assert agent.server_client.post.call_count == len(tool_inputs) + 2
    model_inputs = [call.kwargs["json"].input[0].content for call in agent.server_client.post.call_args_list]
    if stage == "worker":
        assert model_inputs[-2] == expected
    else:
        assert f"#E{len(tool_inputs)} = LLM[{expected}]" in model_inputs[-1]


@pytest.mark.parametrize(
    ("agent_class", "config_class"),
    [
        (OrchestratorAgent, OrchestratorAgentConfig),
        (ParallelThinkingAgent, ParallelThinkingAgentConfig),
        (ReflectionAgent, ReflectionAgentConfig),
        (ReWOOAgent, ReWOOAgentConfig),
    ],
)
def test_each_graph_runs_its_loop_without_a_sandbox(agent_class, config_class) -> None:
    # An Environment Server that owns the attempt's sandbox asks this before lending the agent a group; each class
    # must declare it in its own body.
    config = config_class(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        resources_server=ResourcesServerRef(type="resources_servers", name=""),
        model_server=ModelServerRef(type="responses_api_models", name="test_model"),
    )
    agent = agent_class(config=config, server_client=MagicMock(spec=ServerClient))

    res = TestClient(agent.setup_webserver()).get("/v1/agent_sessions/capabilities")

    assert res.status_code == 200
    assert res.json()["runs_loop_without_sandbox"] is True
