# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import logging
import uuid
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.core import (
    NeMoGymEasyInputMessage,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
)
from responses_api_agents.aviary_agent.app import (
    AviaryAgent,
    AviaryAgentConfig,
    AviaryAgentRunRequest,
    ModelServerRef,
    ResourcesServerRef,
)
from tests.helpers.run_token import reply_to_a_call_with_the_run_token


def _usage(input_tokens: int, output_tokens: int, *, cached: int = 0, reasoning: int = 0) -> dict:
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": input_tokens + output_tokens,
    }


class TestApp:
    def test_lifecycle(self) -> None:
        config = AviaryAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my model name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="my resources name",
            ),
            max_steps=1,
        )
        server = AviaryAgent(config=config, server_client=MagicMock(spec=ServerClient))
        app = server.setup_webserver()
        client = TestClient(app)

        mock_seed_session_data = {
            "env_id": str(uuid.uuid4()),
            "obs": [{"role": "user", "content": "world"}],
            "tools": [],
        }
        mock_response_data = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                NeMoGymResponseFunctionToolCall(
                    call_id="abc123",
                    name="get_weather",
                    arguments=json.dumps({"city": "San Francisco"}),
                ).model_dump(),
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        mock_step_data = {
            "obs": [{"role": "user", "content": "hello"}],
            "reward": 0.0,
            "done": False,
        }
        dotjson_mock = AsyncMock()
        dotjson_mock.json.side_effect = [mock_seed_session_data, mock_response_data, mock_step_data]
        dotjson_mock.raise_for_status = MagicMock()
        dotjson_mock.cookies = None
        server.server_client.post = AsyncMock(return_value=dotjson_mock)

        # No model provided should use the one from the config
        res_no_model = client.post(
            "/v1/responses",
            json={
                "task_idx": 0,
                "responses_create_params": {"input": [{"role": "user", "content": "hello"}]},
            },
        )
        assert res_no_model.status_code == 200

        calls = server.server_client.post.await_args_list
        assert len(calls) == 4

        assert calls[0] == call(server_name="my resources name", url_path="/seed_session", json={"task_idx": 0})

        assert calls[1][1]["server_name"] == "my model name"
        assert calls[1][1]["url_path"] == "/v1/responses"
        model_input = calls[1][1]["json"].input
        assert len(model_input) == 2
        assert model_input[0].content == "hello"
        assert model_input[1].content == "world"

        assert calls[2][1]["server_name"] == "my resources name"
        assert calls[2][1]["url_path"] == "/step"
        assert calls[2][1]["json"]["action"][0]["call_id"] == "abc123"
        assert calls[2][1]["json"]["env_id"] == mock_seed_session_data["env_id"]

        assert calls[3] == call(
            server_name="my resources name", url_path="/close", json={"env_id": mock_seed_session_data["env_id"]}
        )

    def test_sanity(self) -> None:
        config = AviaryAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="",
            ),
            model_server=ModelServerRef(
                type="responses_api_models",
                name="",
            ),
        )
        AviaryAgent(config=config, server_client=MagicMock(spec=ServerClient))

    async def test_responses_done_if_no_tool_calls_true(self) -> None:
        config = AviaryAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my model name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="my resources name",
            ),
            done_if_no_tool_calls=True,
        )
        agent = AviaryAgent(config=config, server_client=MagicMock(spec=ServerClient))

        mock_seed_session_data = {
            "env_id": str(uuid.uuid4()),
            "obs": [{"role": "user", "content": "Initial observation"}],
            "tools": [],
        }
        mock_response_data = {
            "id": "resp_123",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_123",
                    "content": [{"annotations": [], "text": "I don't need to call any tools", "type": "output_text"}],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        mock_close_data = {"message": "Success", "success": True}

        dotjson_mock = AsyncMock()
        dotjson_mock.json.side_effect = [mock_seed_session_data, mock_response_data, mock_close_data]
        dotjson_mock.raise_for_status = MagicMock()
        dotjson_mock.cookies = None
        agent.server_client.post = AsyncMock(return_value=dotjson_mock)

        request = AviaryAgentRunRequest(
            task_idx=0, responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[])
        )
        response = await agent.responses(request)

        assert response.env_id == mock_seed_session_data["env_id"]
        assert response.group_id == "0"

        agent.server_client.post.assert_has_awaits(
            [
                call(server_name="my resources name", url_path="/seed_session", json={"task_idx": 0}),
                call(
                    server_name="my model name",
                    url_path="/v1/responses",
                    json=NeMoGymResponseCreateParamsNonStreaming.model_validate(
                        {"input": [{"role": "user", "content": "Initial observation"}], "tools": []}
                    ),
                    cookies=None,
                ),
                call(
                    server_name="my resources name",
                    url_path="/close",
                    json={"env_id": mock_seed_session_data["env_id"]},
                ),
            ]
        )

    async def test_responses_multi_step(self) -> None:
        config = AviaryAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my model name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="my resources name",
            ),
        )
        agent = AviaryAgent(config=config, server_client=MagicMock(spec=ServerClient))

        env_id = str(uuid.uuid4())
        mock_seed_session_data = {"env_id": env_id, "obs": [{"role": "user", "content": "Step 0"}], "tools": []}

        mock_response_1 = {
            "id": "resp_1",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                NeMoGymResponseFunctionToolCall(
                    call_id="call_1", name="tool_1", arguments=json.dumps({"arg": "val1"})
                ).model_dump()
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": _usage(300, 1400, cached=100, reasoning=1200),
        }
        mock_step_1 = {
            "obs": [{"type": "function_call_output", "call_id": "call_1", "output": "Result 1"}],
            "reward": 0.0,
            "done": False,
        }

        mock_response_2 = {
            "id": "resp_2",
            "created_at": 1753983921.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                NeMoGymResponseFunctionToolCall(
                    call_id="call_2", name="tool_2", arguments=json.dumps({"arg": "val2"})
                ).model_dump()
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": _usage(1818, 24, cached=300, reasoning=0),
        }
        mock_step_2 = {
            "obs": [{"type": "function_call_output", "call_id": "call_2", "output": "Result 2"}],
            "reward": 1.0,
            "done": True,
        }

        mock_close_data = {"message": "Success", "success": True}

        dotjson_mock = AsyncMock()
        dotjson_mock.json.side_effect = [
            mock_seed_session_data,
            mock_response_1,
            mock_step_1,
            mock_response_2,
            mock_step_2,
            mock_close_data,
        ]
        dotjson_mock.raise_for_status = MagicMock()
        dotjson_mock.cookies = MagicMock()
        agent.server_client.post = AsyncMock(return_value=dotjson_mock)

        request = AviaryAgentRunRequest(
            task_idx=42, responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[])
        )
        response = await agent.responses(request)

        assert response.env_id == env_id
        assert response.group_id == "42"
        assert len(response.output) == 2
        # Usage covers every model call in the episode, not just the last one.
        expected_usage = _usage(2118, 1424, cached=400, reasoning=1200)
        expected_usage["input_tokens_details"]["cache_write_tokens"] = None
        assert response.usage.model_dump() == expected_usage

        calls = agent.server_client.post.await_args_list
        assert len(calls) == 6
        assert calls[0] == call(server_name="my resources name", url_path="/seed_session", json={"task_idx": 42})
        assert calls[1][1]["server_name"] == "my model name"
        assert calls[1][1]["url_path"] == "/v1/responses"
        assert calls[2][1]["server_name"] == "my resources name"
        assert calls[2][1]["url_path"] == "/step"
        assert calls[2][1]["json"]["action"][0]["call_id"] == "call_1"
        assert calls[3][1]["server_name"] == "my model name"
        assert calls[3][1]["url_path"] == "/v1/responses"
        assert calls[4][1]["server_name"] == "my resources name"
        assert calls[4][1]["url_path"] == "/step"
        assert calls[4][1]["json"]["action"][0]["call_id"] == "call_2"
        assert calls[5] == call(server_name="my resources name", url_path="/close", json={"env_id": env_id})

    @pytest.mark.parametrize("return_transitions", [False, True])
    @pytest.mark.parametrize("generate_final_response, env_done", [(True, True), (False, True), (True, False)])
    async def test_responses_generates_final_response_after_environment_done(
        self, return_transitions: bool, generate_final_response: bool, env_done: bool
    ) -> None:
        config = AviaryAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my model name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="my resources name",
            ),
            max_steps=1,
            return_transitions=return_transitions,
            generate_final_response_after_done=generate_final_response,
        )
        agent = AviaryAgent(config=config, server_client=MagicMock(spec=ServerClient))

        env_id = str(uuid.uuid4())
        mock_seed_session_data = {
            "env_id": env_id,
            "obs": [{"role": "user", "content": "Initial observation"}],
            "tools": [],
        }
        mock_terminal_response = {
            "id": "resp_terminal",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                NeMoGymResponseFunctionToolCall(
                    call_id="submit_call",
                    name="submit_answer",
                    arguments=json.dumps({"answer": "The answer is 42"}),
                ).model_dump()
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": _usage(500, 40),
        }
        mock_terminal_step = {
            "obs": [
                {
                    "type": "function_call_output",
                    "call_id": "submit_call",
                    "output": "Answer submitted.",
                }
            ],
            "reward": 1.0,
            "done": env_done,
        }
        mock_final_response = {
            "id": "resp_final",
            "created_at": 1753983921.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_final",
                    "content": [{"annotations": [], "text": "The answer is 42", "type": "output_text"}],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "tools": [],
            "usage": _usage(600, 8),
        }
        mock_close_data = {"message": "Success", "success": True}

        dotjson_mock = AsyncMock()
        dotjson_mock.json.side_effect = [
            mock_seed_session_data,
            mock_terminal_response,
            mock_terminal_step,
            mock_final_response,
            mock_close_data,
        ]
        dotjson_mock.raise_for_status = MagicMock()
        dotjson_mock.cookies = MagicMock()
        agent.server_client.post = AsyncMock(return_value=dotjson_mock)

        request = AviaryAgentRunRequest(
            task_idx=42,
            capture_rollout_id="final-response-test",
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        )
        response = await agent.responses(request)

        output = response.output[-1][1:] if return_transitions else response.output
        expected_types = ["function_call", "function_call_output"]
        has_final_response = generate_final_response and env_done
        if has_final_response:
            expected_types.append("message")
            assert output[-1].content[0].text == "The answer is 42"
        assert [item.type for item in output] == expected_types
        assert response.contains_transitions is return_transitions
        if return_transitions:
            assert len(response.output) == (2 if has_final_response else 1)
        # The post-terminal model call is billed like any other turn.
        expected_usage = _usage(1100, 48) if has_final_response else _usage(500, 40)
        expected_usage["input_tokens_details"]["cache_write_tokens"] = None
        assert response.usage.model_dump() == expected_usage

        calls = agent.server_client.post.await_args_list
        model_path = agent.url_path_for_run("/v1/responses", request)
        paths = ["/seed_session", model_path, "/step"]
        if has_final_response:
            paths.append(model_path)
        assert [request_call.kwargs["url_path"] for request_call in calls] == [*paths, "/close"]
        assert calls[0].kwargs["json"].get("suppress_answer_feedback", False) is generate_final_response

        if has_final_response:
            final_model_input = calls[3].kwargs["json"]
            assert final_model_input.tools == []
            assert final_model_input.tool_choice == "none"
            assert final_model_input.input[-1].type == "function_call_output"
            assert final_model_input.input[-1].output == "Answer submitted."
            assert calls[3].kwargs["cookies"] is dotjson_mock.cookies

    async def test_responses_return_transitions_false(self) -> None:
        config = AviaryAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my model name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="my resources name",
            ),
            return_transitions=False,
        )
        agent = AviaryAgent(config=config, server_client=MagicMock(spec=ServerClient))

        env_id = str(uuid.uuid4())
        mock_seed_session_data = {"env_id": env_id, "obs": [{"role": "user", "content": "Step 0"}], "tools": []}

        mock_response_1 = {
            "id": "resp_1",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                NeMoGymResponseFunctionToolCall(
                    call_id="call_1", name="tool_1", arguments=json.dumps({"arg": "val1"})
                ).model_dump()
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        mock_step_1 = {
            "obs": [{"type": "function_call_output", "call_id": "call_1", "output": "Result 1"}],
            "reward": 0.0,
            "done": False,
        }

        mock_response_2 = {
            "id": "resp_2",
            "created_at": 1753983921.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                NeMoGymResponseFunctionToolCall(
                    call_id="call_2", name="tool_2", arguments=json.dumps({"arg": "val2"})
                ).model_dump()
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        mock_step_2 = {
            "obs": [{"type": "function_call_output", "call_id": "call_2", "output": "Result 2"}],
            "reward": 1.0,
            "done": True,
        }

        mock_close_data = {"message": "Success", "success": True}

        dotjson_mock = AsyncMock()
        dotjson_mock.json.side_effect = [
            mock_seed_session_data,
            mock_response_1,
            mock_step_1,
            mock_response_2,
            mock_step_2,
            mock_close_data,
        ]
        dotjson_mock.raise_for_status = MagicMock()
        dotjson_mock.cookies = MagicMock()
        agent.server_client.post = AsyncMock(return_value=dotjson_mock)

        request = AviaryAgentRunRequest(
            task_idx=42, responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[])
        )
        response = await agent.responses(request)

        assert response.env_id == env_id
        assert response.group_id == "42"
        assert response.contains_transitions is False
        assert len(response.output) == 4
        assert response.output[0].type == "function_call"
        assert response.output[0].call_id == "call_1"
        assert response.output[1].type == "function_call_output"
        assert response.output[1].call_id == "call_1"
        assert response.output[2].type == "function_call"
        assert response.output[2].call_id == "call_2"
        assert response.output[3].type == "function_call_output"
        assert response.output[3].call_id == "call_2"

    async def test_responses_collapse_old_env_states(self) -> None:
        config = AviaryAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my model name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="my resources name",
            ),
            collapse_old_env_states=True,
            old_env_state_message="[Hidden env state]",
        )
        agent = AviaryAgent(config=config, server_client=MagicMock(spec=ServerClient))

        env_id = str(uuid.uuid4())
        mock_seed_session_data = {
            "env_id": env_id,
            "obs": [{"role": "user", "content": "Initial env state", "is_env_state": True}],
            "tools": [],
        }

        mock_response_1 = {
            "id": "resp_1",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                NeMoGymResponseFunctionToolCall(
                    call_id="call_1", name="tool_1", arguments=json.dumps({"arg": "val"})
                ).model_dump()
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        mock_step_1 = {
            "obs": [{"role": "user", "content": "New env state after step 1", "is_env_state": True}],
            "reward": 0.0,
            "done": False,
        }

        mock_response_2 = {
            "id": "resp_2",
            "created_at": 1753983921.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                NeMoGymResponseFunctionToolCall(
                    call_id="call_2", name="tool_2", arguments=json.dumps({"arg": "val2"})
                ).model_dump()
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        mock_step_2 = {"obs": [{"role": "user", "content": "Final observation"}], "reward": 1.0, "done": True}

        mock_close_data = {"message": "Success", "success": True}

        dotjson_mock = AsyncMock()
        dotjson_mock.json.side_effect = [
            mock_seed_session_data,
            mock_response_1,
            mock_step_1,
            mock_response_2,
            mock_step_2,
            mock_close_data,
        ]
        dotjson_mock.raise_for_status = MagicMock()
        dotjson_mock.cookies = None
        agent.server_client.post = AsyncMock(return_value=dotjson_mock)

        request = AviaryAgentRunRequest(
            task_idx=0, responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[])
        )
        await agent.responses(request)

        calls = agent.server_client.post.await_args_list
        second_model_call = calls[3]
        second_model_input = second_model_call[1]["json"].input

        has_hidden_message = any(
            isinstance(msg, NeMoGymEasyInputMessage) and msg.content == "[Hidden env state]"
            for msg in second_model_input
        )
        assert has_hidden_message, "Old env state should be collapsed to hidden message"

        old_env_state_present = any(
            isinstance(msg, dict) and msg.get("content") == "Initial env state" for msg in second_model_input
        )
        assert not old_env_state_present, "Old env state content should not be present"

    async def test_a_failed_model_call_keeps_the_runs_token_out_of_the_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Every ServerClient call carries the run's token, and an aiohttp error keeps its request's headers: the
        warning logged for a model call that failed keeps its status, and not the token."""
        config = AviaryAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(type="responses_api_models", name="my model name"),
            resources_server=ResourcesServerRef(type="resources_servers", name="my resources name"),
        )
        agent = AviaryAgent(config=config, server_client=MagicMock(spec=ServerClient))
        env_id = str(uuid.uuid4())
        replies = {
            "/seed_session": {"env_id": env_id, "obs": [{"role": "user", "content": "Step 0"}], "tools": []},
            "/v1/responses": {
                "id": "resp_1",
                "created_at": 1753983920.0,
                "model": "dummy_model",
                "object": "response",
                "output": [
                    NeMoGymResponseFunctionToolCall(call_id="call_1", name="tool_1", arguments="{}").model_dump()
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
            "/step": {
                "obs": [{"type": "function_call_output", "call_id": "call_1", "output": "Result 1"}],
                "reward": 0.0,
                "done": False,
            },
            "/close": {"message": "Success", "success": True},
        }
        token = "fake-run-token-for-tests"
        model_calls = []
        async with reply_to_a_call_with_the_run_token(token, 500, {"detail": "the model is overloaded"}) as rejected:

            async def post(*, server_name: str, url_path: str, json: object = None, cookies: object = None) -> object:
                if url_path == "/v1/responses":
                    model_calls.append(1)
                    if len(model_calls) > 1:
                        return rejected
                reply = AsyncMock(cookies=None)
                reply.json.return_value = replies[url_path]
                return reply

            agent.server_client.post = AsyncMock(side_effect=post)
            with caplog.at_level(logging.WARNING):
                response = await agent.responses(
                    AviaryAgentRunRequest(
                        task_idx=0, responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[])
                    )
                )

        assert len(model_calls) == 2 and response.env_id == env_id
        assert "Error calling /v1/responses" in caplog.text and "status=500" in caplog.text
        assert token not in caplog.text

    async def test_run_workflow(self) -> None:
        config = AviaryAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my model name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="my resources name",
            ),
        )
        agent = AviaryAgent(config=config, server_client=MagicMock(spec=ServerClient))

        env_id = str(uuid.uuid4())
        mock_seed_session_data = {"env_id": env_id, "obs": [{"role": "user", "content": "obs"}], "tools": []}

        mock_response_data = {
            "id": "resp_1",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                NeMoGymResponseFunctionToolCall(
                    call_id="call_1", name="tool_1", arguments=json.dumps({"arg": "val"})
                ).model_dump()
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        mock_step_data = {
            "obs": [{"type": "function_call_output", "call_id": "call_1", "output": "result"}],
            "reward": 1.0,
            "done": True,
        }
        mock_verify_data = {
            "reward": 1.0,
            "success": True,
            "task_idx": 0,
            "responses_create_params": {"input": []},
            "response": {
                "id": "resp_1",
                "created_at": 1753983920.0,
                "model": "dummy_model",
                "object": "response",
                "env_id": env_id,
                "group_id": "0",
                "contains_transitions": True,
                # AviaryResourcesServer.verify echoes the request back through model_dump(),
                # so every item in a transition carries its `type` field.
                "output": [
                    [
                        {"role": "user", "content": "obs", "type": "message"},
                        {
                            "call_id": "call_1",
                            "name": "tool_1",
                            "arguments": '{"arg": "val"}',
                            "type": "function_call",
                        },
                        {"call_id": "call_1", "output": "result", "type": "function_call_output"},
                    ]
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        }

        dotjson_mock = AsyncMock()
        dotjson_mock.json.side_effect = [
            mock_seed_session_data,
            mock_response_data,
            mock_step_data,
            mock_verify_data,
        ]
        dotjson_mock.raise_for_status = MagicMock()
        dotjson_mock.cookies = None
        agent.server_client.post = AsyncMock(return_value=dotjson_mock)

        request = AviaryAgentRunRequest(
            task_idx=0, responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[])
        )
        verify_response = await agent.run(request)

        assert verify_response.reward == 1.0
        assert verify_response.success is True
        assert verify_response.response.contains_transitions is True
        assert [item.type for item in verify_response.response.output[0]] == [
            "message",
            "function_call",
            "function_call_output",
        ]

        agent.server_client.post.assert_has_awaits(
            [
                call(server_name="my resources name", url_path="/seed_session", json={"task_idx": 0}),
                call(
                    server_name="my model name",
                    url_path="/v1/responses",
                    json=NeMoGymResponseCreateParamsNonStreaming.model_validate(
                        {"input": [{"role": "user", "content": "obs"}], "tools": []}
                    ),
                    cookies=None,
                ),
                call(
                    server_name="my resources name",
                    url_path="/step",
                    json={
                        "action": [
                            {
                                "call_id": "call_1",
                                "name": "tool_1",
                                "arguments": '{"arg": "val"}',
                                "type": "function_call",
                                "id": None,
                                "status": None,
                                "namespace": None,
                                "caller": None,
                            }
                        ],
                        "env_id": env_id,
                    },
                ),
                call(server_name="my resources name", url_path="/close", json={"env_id": env_id}),
            ]
        )
