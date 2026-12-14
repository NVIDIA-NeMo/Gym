# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, fields
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, call
from uuid import uuid4

import httpx
import orjson
import pytest
from aiohttp import ClientResponseError, RequestInfo
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from multidict import CIMultiDict, CIMultiDictProxy
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict
from pytest import MonkeyPatch
from yarl import URL

from nemo_gym.agents import (
    AGENT_ACTIVATION_HEADER,
    AGENT_EPISODE_STEP_LIMIT_HEADER,
    AGENT_OUTCOME_METADATA_KEY,
    AGENT_SESSION_COOKIE_KEY,
    AgentCloseSessionRequest,
    AgentOutcome,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    check_agent_seed_rejected,
    raises_agent_failure,
)
from nemo_gym.client import (
    MODEL_RESPONSE_TIMEOUT_REASON,
    SESSION_ID_KEY,
    NeMoGymAsyncOpenAI,
    PermanentEndpointError,
    ServerClient,
)
from nemo_gym.config import (
    AGENT_REF_KEY_NAME,
    ATTEMPT_INDEX_KEY_NAME,
    ROLLOUT_ID_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
)
from nemo_gym.core import (
    AGENT_ROUTE_FAILED,
    MODEL_POLICY_RESPONSE_TIMEOUT,
    MODEL_REQUEST_ERROR,
    MODEL_SERVER_QUEUE_TIMEOUT,
    SAVED_FAILURE_REPORT_KEY,
    EpisodeId,
    FailureBoundary,
    FailureEvent,
    FailureHeader,
    FailureReport,
    ModelFailureDetails,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NgFailureEvent,
    RequestFailureLog,
    SdkErrorDetails,
    TaskId,
    failure_report_for,
    observe_scored_despite_failure,
)
from nemo_gym.rollouts.trajectory_builder import _attach_trajectory_record
from nemo_gym.server_runtime import (
    END_ACTIVATION_HEADER,
    TOOL_CALL_ID_HEADER,
    TOOL_ERROR_HEADER,
    AgentContext,
    AgentContextArtifact,
    AgentSessionParticipant,
    AgentSessionRecord,
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    CheckpointRequest,
    CommitRequest,
    DirectHTTPToolAccess,
    EnvironmentParticipant,
    MCPStreamableHTTPConnection,
    MCPToolAccess,
    ParticipantControlPlane,
    RestoredAgentSession,
    RestoreRequest,
    RolloutIdRequiredError,
    SimpleResourcesServer,
    StaleAttemptError,
    seed_restarts,
)
from nemo_gym.trajectory import AgentObservationBundle, TrajectoryRecord
from responses_api_agents.simple_agent.app import (
    POLICY_TIMEOUT_OPERATION,
    ModelServerRef,
    ResourcesServerRef,
    SimpleAgent,
    SimpleAgentConfig,
    SimpleAgentLoopState,
    SimpleAgentRunRequest,
    SimpleAgentSessionState,
    SimpleAgentVerifyRequest,
    _policy_request_timed_out,
)


def _drop_nulls(value):
    """Remove dictionary entries with a value of ``None`` recursively.

    SDK releases can add optional response fields at any depth.
    Exact comparisons should ignore these unset fields.
    Expected non-null values remain part of the comparison.
    """
    if isinstance(value, dict):
        return {k: _drop_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_nulls(v) for v in value]
    return value


def _make_agent(
    observability_enabled: bool, agent_type: type[SimpleAgent] = SimpleAgent
) -> tuple[SimpleAgent, MagicMock]:
    config = SimpleAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="simple",
        model_server=ModelServerRef(type="responses_api_models", name="model"),
        resources_server=ResourcesServerRef(type="resources_servers", name="resources"),
    )
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = {"observability_enabled": observability_enabled}
    return agent_type(config=config, server_client=server_client), server_client


def _mock_response(payload=None, *, status=200, content="", headers=None) -> MagicMock:
    response = MagicMock(status=status, cookies={}, ok=status < 400, headers=headers or {})
    response.read = AsyncMock(return_value=json.dumps(payload or {}))
    response.content.read = AsyncMock(return_value=content.encode())
    return response


class TestApp:
    def test_resource_only_metadata_is_not_sent_to_policy(self) -> None:
        body = NeMoGymResponseCreateParamsNonStreaming(
            input="hello",
            metadata={"baseline_response": "reference", "keep": "value"},
        )

        stripped = SimpleAgent._strip_resource_only_metadata(body)

        assert stripped.metadata == {"keep": "value"}
        assert body.metadata["baseline_response"] == "reference"

    def test_sanity(self) -> None:
        config = SimpleAgentConfig(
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
        SimpleAgent(config=config, server_client=MagicMock(spec=ServerClient))

    async def test_responses(self, monkeypatch: MonkeyPatch) -> None:
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my server name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="",
            ),
        )
        server = SimpleAgent(config=config, server_client=MagicMock(spec=ServerClient))
        server.server_client.global_config_dict = {"observability_enabled": True}
        app = server.setup_webserver()
        client = TestClient(app)

        mock_response_data = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "content": [
                        {
                            "annotations": [],
                            "text": "Hello! How can I help you today?",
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

        dotjson_mock = AsyncMock()
        dotjson_mock.read.return_value = json.dumps(mock_response_data)
        dotjson_mock.cookies = MagicMock()
        server.server_client.post.return_value = dotjson_mock

        # No model provided should use the one from the config
        res_no_model = client.post("/v1/responses", json={"input": [{"role": "user", "content": "hello"}]})
        assert res_no_model.status_code == 200
        server.server_client.post.assert_called_with(
            server_name="my server name",
            url_path="/v1/responses",
            json=NeMoGymResponseCreateParamsNonStreaming(
                input=[NeMoGymEasyInputMessage(content="hello", role="user", type="message")]
            ),
            cookies=None,
        )

        actual_responses_dict = res_no_model.json()
        expected_responses_dict = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "metadata": None,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "content": [
                        {
                            "annotations": [],
                            "text": "Hello! How can I help you today?",
                            "type": "output_text",
                            "logprobs": None,
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            "parallel_tool_calls": True,
            "temperature": None,
            "tool_choice": "auto",
            "tools": [],
            "top_p": None,
            "background": None,
            "max_output_tokens": None,
            "max_tool_calls": None,
            "previous_response_id": None,
            "prompt": None,
            "reasoning": None,
            "service_tier": None,
            "status": None,
            "text": None,
            "top_logprobs": None,
            "truncation": None,
            "usage": None,
            "user": None,
            "conversation": None,
            "prompt_cache_key": None,
            "safety_identifier": None,
        }
        assert _drop_nulls(expected_responses_dict) == _drop_nulls(actual_responses_dict)

        prefixed_response = client.post(
            "/ng-rollout/0-0/v1/responses", json={"input": [{"role": "user", "content": "hello"}]}
        )
        assert prefixed_response.status_code == 200
        assert prefixed_response.json()["_ng_trajectory"]["rollout_id"] == "0-0"

    @pytest.mark.parametrize("error_result", [False, True], ids=["result", "error-result"])
    @pytest.mark.parametrize("observability_enabled", [False, True])
    async def test_agent_session_uses_seeded_direct_http_tool_access(
        self, monkeypatch: MonkeyPatch, observability_enabled: bool, error_result: bool
    ) -> None:
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="simple",
            model_server=ModelServerRef(type="responses_api_models", name="model"),
        )
        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {"observability_enabled": observability_enabled}
        server = SimpleAgent(config=config, server_client=server_client)

        response_base = {
            "created_at": 1.0,
            "model": "model",
            "object": "response",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        server_client.post = AsyncMock(
            side_effect=[
                _mock_response(
                    response_base
                    | {
                        "id": "resp-tool",
                        "output": [
                            {
                                "id": "fc-1",
                                "call_id": "call-1",
                                "name": "get_weather",
                                "arguments": '{"city":"San Francisco"}',
                                "type": "function_call",
                                "status": "completed",
                            }
                        ],
                    }
                ),
                _mock_response(
                    response_base
                    | {
                        "id": "resp-final",
                        "output": [
                            {
                                "id": "msg-1",
                                "content": [{"annotations": [], "text": "Cold.", "type": "output_text"}],
                                "role": "assistant",
                                "status": "completed",
                                "type": "message",
                            }
                        ],
                    }
                ),
            ]
        )
        # A tool's error result is a 200 over direct HTTP, so only the header marks it.
        tool_response = _mock_response(
            content='{"city":"San Francisco","weather_description":"cold"}',
            headers={TOOL_ERROR_HEADER: "true"} if error_result else {},
        )
        tool_response.cookies = {"session_id": MagicMock(value="updated-resource-cookie")}
        direct_request = AsyncMock(return_value=tool_response)
        monkeypatch.setattr("responses_api_agents.simple_agent.app.http_request", direct_request)

        app = server.setup_webserver()
        client = TestClient(app)
        episode_id = EpisodeId(rollout_id="rollout", attempt=0)
        seed = client.post(
            "/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=episode_id,
                task_id=TaskId(taskset="example", task_id="0"),
                tool_accesses=[
                    DirectHTTPToolAccess(
                        name="weather.direct_http",
                        required=True,
                        base_url="http://resources:8000",
                        cookies={"session_id": "seeded-resource-cookie"},
                        headers={"X-Scoped-Access": "token"},
                    )
                ],
            ).model_dump(mode="json"),
        )
        assert seed.status_code == 200

        # The Environment Server calls the attempt-qualified route, which enables trajectory collection.
        result = client.post(
            "/ng-rollout/rollout/v1/responses" if observability_enabled else "/v1/responses",
            json={
                "input": [{"role": "user", "content": "weather?"}],
                "tools": [
                    {
                        "type": "function",
                        "name": "get_weather",
                        "description": "",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                            "additionalProperties": False,
                        },
                        "strict": True,
                    }
                ],
            },
        )
        assert result.status_code == 200
        assert result.json()["output"][-1]["content"][0]["text"] == "Cold."
        direct_request.assert_awaited_once_with(
            method="POST",
            url="http://resources:8000/get_weather",
            json={"city": "San Francisco"},
            cookies={"session_id": "seeded-resource-cookie"},
            headers={"X-Scoped-Access": "token", TOOL_CALL_ID_HEADER: "call-1"},
            _internal=True,
        )
        assert [item.kwargs["server_name"] for item in server_client.post.await_args_list] == ["model", "model"]

        close = client.post(
            "/v1/agent_sessions/close",
            json=AgentCloseSessionRequest(
                agent_session_id=seed.json()["agent_session_id"],
                episode_id=episode_id,
            ).model_dump(mode="json"),
        )
        assert close.status_code == 200
        assert close.json()["resources_cookies"] == {"session_id": "updated-resource-cookie"}
        # A session returns its agent evidence at close, which becomes the episode's ng_agent_observations.
        observations = close.json()["agent_observations"]
        if observability_enabled:
            assert [record["kind"] for record in observations["records"]] == ["agent_invocation", "tool_call"]
            tool = observations["records"][1]
            assert tool["tool_name"] == "get_weather"
            assert (tool["status"], tool["error_type"]) == (
                ("failed", "tool_error") if error_result else ("completed", None)
            )
            assert tool["invocation_id"] == observations["records"][0]["invocation_id"]
            assert observations["source"] == "simple_agent"
        else:
            assert observations is None

    async def test_a_tool_reply_that_ends_the_activation_skips_the_next_model_call(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """The response's other tool calls still run, and the activation returns without calling the model again."""
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="simple",
            model_server=ModelServerRef(type="responses_api_models", name="model"),
            max_steps=10,
        )
        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {}
        server = SimpleAgent(config=config, server_client=server_client)
        calls = [
            {
                "id": f"fc-{name}",
                "call_id": f"call-{name}",
                "name": name,
                "arguments": "{}",
                "type": "function_call",
                "status": "completed",
            }
            for name in ("submit_sql", "ask_user")
        ]
        server_client.post = AsyncMock(
            return_value=_mock_response(
                {
                    "id": "resp-submit",
                    "status": "completed",
                    "created_at": 1.0,
                    "model": "model",
                    "object": "response",
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": calls,
                }
            )
        )
        replies = {
            "submit_sql": _mock_response(content='"graded"', headers={END_ACTIVATION_HEADER: "true"}),
            "ask_user": _mock_response(content='"SQL submitted. Awaiting result."'),
        }
        direct_request = AsyncMock(side_effect=lambda **kwargs: replies[kwargs["url"].rsplit("/", 1)[-1]])
        monkeypatch.setattr("responses_api_agents.simple_agent.app.http_request", direct_request)

        client = TestClient(server.setup_webserver())
        seed = client.post(
            "/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=EpisodeId(rollout_id="rollout", attempt=0),
                task_id=TaskId(taskset="example", task_id="0"),
                tool_accesses=[
                    DirectHTTPToolAccess(name="env.direct_http", required=True, base_url="http://env:8000")
                ],
            ).model_dump(mode="json"),
        )
        assert seed.status_code == 200

        result = client.post("/v1/responses", json={"input": [{"role": "user", "content": "the question"}]})

        assert result.status_code == 200
        assert server_client.post.await_count == 1
        assert [call.kwargs["url"] for call in direct_request.await_args_list] == [
            "http://env:8000/submit_sql",
            "http://env:8000/ask_user",
        ]
        body = result.json()
        assert body["status"] == "completed"
        assert [(item["type"], item["call_id"]) for item in body["output"]] == [
            ("function_call", "call-submit_sql"),
            ("function_call", "call-ask_user"),
            ("function_call_output", "call-submit_sql"),
            ("function_call_output", "call-ask_user"),
        ]

    async def test_agent_session_returns_observations_from_every_activation(self) -> None:
        server, server_client = _make_agent(True)
        response_base = {
            "created_at": 1.0,
            "model": "model",
            "object": "response",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        def message_response(response_id: str, text: str) -> MagicMock:
            return _mock_response(
                response_base
                | {
                    "id": response_id,
                    "output": [
                        {
                            "id": f"msg-{response_id}",
                            "content": [{"annotations": [], "text": text, "type": "output_text"}],
                            "role": "assistant",
                            "status": "completed",
                            "type": "message",
                        }
                    ],
                }
            )

        server_client.post = AsyncMock(
            side_effect=[message_response("resp-1", "First."), message_response("resp-2", "Second.")]
        )
        client = TestClient(server.setup_webserver())
        episode_id = EpisodeId(rollout_id="rollout", attempt=0)
        seed = client.post(
            "/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=episode_id,
                task_id=TaskId(taskset="example", task_id="0"),
            ).model_dump(mode="json"),
        )
        assert seed.status_code == 200

        for question in ("first?", "second?"):
            result = client.post("/ng-rollout/rollout/v1/responses", json={"input": question})
            assert result.status_code == 200

        close = client.post(
            "/v1/agent_sessions/close",
            json=AgentCloseSessionRequest(
                agent_session_id=seed.json()["agent_session_id"], episode_id=episode_id
            ).model_dump(mode="json"),
        )

        assert close.status_code == 200
        records = close.json()["agent_observations"]["records"]
        assert [record["invocation_id"] for record in records] == ["root", "activation-2"]
        assert [record["model_calls"][0]["response_id"] for record in records] == ["resp-1", "resp-2"]

    @pytest.mark.parametrize(("steps", "limit", "last_status"), [(3, 5, "completed"), (3, 3, "incomplete")])
    async def test_a_session_whose_steps_a_caller_drives_keeps_one_invocation_as_the_agents_own_loop(
        self, monkeypatch: MonkeyPatch, steps: int, limit: int, last_status: str
    ) -> None:
        """With AGENT_EPISODE_STEP_LIMIT_HEADER the caller owns the episode's step limit: each activation is one step,
        whatever max_steps says (unset here), and extends the episode's invocation instead of recording an incomplete
        run of its own, and only a step at the caller's limit stops the episode short, as the agent's own max_steps
        would."""
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="simple",
            model_server=ModelServerRef(type="responses_api_models", name="model"),
        )
        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {"observability_enabled": True}
        server = SimpleAgent(config=config, server_client=server_client)
        response_base = {
            "created_at": 1.0,
            "model": "model",
            "object": "response",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        def tool_call(step: int) -> MagicMock:
            call = {
                "id": f"fc-{step}",
                "call_id": f"call-{step}",
                "name": "get_weather",
                "arguments": "{}",
                "type": "function_call",
                "status": "completed",
            }
            return _mock_response(response_base | {"id": f"resp-{step}", "output": [call]})

        server_client.post = AsyncMock(side_effect=[tool_call(step) for step in range(1, steps + 1)])
        monkeypatch.setattr(
            "responses_api_agents.simple_agent.app.http_request", AsyncMock(return_value=_mock_response(content="{}"))
        )
        client = TestClient(server.setup_webserver())
        episode_id = EpisodeId(rollout_id="rollout", attempt=0)
        seed = client.post(
            "/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=episode_id,
                task_id=TaskId(taskset="example", task_id="0"),
                tool_accesses=[
                    DirectHTTPToolAccess(name="weather.direct_http", required=True, base_url="http://resources:8000")
                ],
            ).model_dump(mode="json"),
        )
        assert seed.status_code == 200

        conversation: list = [{"role": "user", "content": "weather?"}]
        for step in range(1, steps + 1):
            result = client.post(
                "/ng-rollout/rollout/v1/responses",
                json={"input": conversation},
                headers={AGENT_ACTIVATION_HEADER: str(step), AGENT_EPISODE_STEP_LIMIT_HEADER: str(limit)},
            )
            assert result.status_code == 200
            # The caller sends the whole conversation with each step.
            conversation = [*conversation, *result.json()["output"]]

        close = client.post(
            "/v1/agent_sessions/close",
            json=AgentCloseSessionRequest(agent_session_id="agent-session", episode_id=episode_id).model_dump(
                mode="json"
            ),
        )

        records = close.json()["agent_observations"]["records"]
        assert [record["kind"] for record in records] == ["agent_invocation"] + ["tool_call"] * steps
        invocation = records[0]
        assert invocation["invocation_id"] == "root"
        assert invocation["status"] == last_status
        assert [call["response_id"] for call in invocation["model_calls"]] == [
            f"resp-{n}" for n in range(1, steps + 1)
        ]
        # The last step's conversation, which holds every step, once.
        assert len(invocation["conversation"]) == 1 + 2 * steps
        assert {record["invocation_id"] for record in records[1:]} == {"root"}

    async def test_an_episode_step_limit_that_is_not_a_positive_integer_is_refused(self) -> None:
        server, _ = _make_agent(False)
        client = TestClient(server.setup_webserver())
        seed = client.post(
            "/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=EpisodeId(rollout_id="rollout", attempt=0),
                task_id=TaskId(taskset="example", task_id="0"),
            ).model_dump(mode="json"),
        )
        assert seed.status_code == 200

        result = client.post(
            "/ng-rollout/rollout/v1/responses", json={"input": "q"}, headers={AGENT_EPISODE_STEP_LIMIT_HEADER: "0"}
        )

        assert result.status_code == 422
        assert AGENT_EPISODE_STEP_LIMIT_HEADER in result.text

    async def test_a_session_activation_creates_its_episode_with_the_session_state(self) -> None:
        """Subclasses that keep task context in the session state read it here; the sessionless path skips it."""
        seen_states = []

        class _StatefulAgent(SimpleAgent):
            async def _create_session_episode(self, state, body, **kwargs):
                seen_states.append(state)
                return await super()._create_session_episode(state, body, **kwargs)

        server, server_client = _make_agent(False, _StatefulAgent)
        reply = {
            "id": "resp-1",
            "created_at": 1.0,
            "model": "model",
            "object": "response",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "id": "msg-1",
                    "content": [{"annotations": [], "text": "Done.", "type": "output_text"}],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
        }
        server_client.post = AsyncMock(side_effect=lambda **kwargs: _mock_response(reply))
        client = TestClient(server.setup_webserver())

        assert client.post("/v1/responses", json={"input": "no session"}).status_code == 200
        assert seen_states == []

        episode_id = EpisodeId(rollout_id="rollout", attempt=0)
        seed = AgentSeedSessionRequest(
            agent_session_id="agent-session", episode_id=episode_id, task_id=TaskId(taskset="example", task_id="0")
        )
        assert client.post("/v1/agent_sessions", json=seed.model_dump(mode="json")).status_code == 200
        assert client.post("/ng-rollout/rollout/v1/responses", json={"input": "question?"}).status_code == 200

        [state] = seen_states
        assert state is server._session_state("agent-session")
        assert server_client.post.await_count == 2

    async def test_checkpoint_restore_rebuilds_typed_agent_context(self) -> None:
        class FigureContext(BaseModel):
            model_config = ConfigDict(extra="forbid")

            media: AgentContextArtifact
            tag: str

        @dataclass
        class FigureState(SimpleAgentSessionState):
            context: FigureContext | None = None

        class FigureAgent(SimpleAgent):
            agent_context_model = FigureContext

            def _new_session_state(self, body: AgentSeedSessionRequest) -> FigureState:
                state = super()._new_session_state(body)
                inherited = {field.name: getattr(state, field.name) for field in fields(state)}
                return FigureState(**inherited, context=self.parse_agent_context(body))

        server, _ = _make_agent(False, FigureAgent)
        seed = AgentSeedSessionRequest(
            agent_session_id="agent-session",
            episode_id=EpisodeId(rollout_id="rollout"),
            task_id=TaskId(taskset="example", task_id="0"),
            agent_context=AgentContext(values={"tag": "figqa2"}, artifacts={"media": {"path": "figs/1"}}),
        )
        client = TestClient(server.setup_webserver())
        assert client.post("/v1/agent_sessions", json=seed.model_dump(mode="json")).status_code == 200
        exported = (await server.export_agent_sessions(["agent-session"], checkpoint_id="c"))["agent-session"]
        restored, _ = _make_agent(False, FigureAgent)
        replacement = EpisodeId(rollout_id="rollout", attempt=1)

        await restored.restore_agent_sessions(
            [RestoredAgentSession(session_key="agent-session", episode_id=replacement, session=exported)]
        )

        state = restored._session_state("agent-session")
        assert isinstance(state, FigureState)
        assert state.request.agent_context == seed.agent_context
        assert state.context == FigureContext(media=AgentContextArtifact(path="figs/1"), tag="figqa2")
        assert state.request.episode_id == replacement
        assert exported["request"]["agent_context"] == seed.agent_context.model_dump(mode="json")
        assert exported["request"]["episode_id"] == seed.episode_id.model_dump(mode="json")

    async def test_agent_session_can_return_unresolved_tool_calls(self) -> None:
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="simple",
            model_server=ModelServerRef(type="responses_api_models", name="model"),
            execute_tools=False,
        )
        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {"observability_enabled": False}
        server_client.post = AsyncMock(
            return_value=_mock_response(
                {
                    "id": "resp-tool",
                    "created_at": 1.0,
                    "model": "model",
                    "object": "response",
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": [
                        {
                            "id": "fc-1",
                            "call_id": "call-1",
                            "name": "get_weather",
                            "arguments": '{"city":"San Francisco"}',
                            "type": "function_call",
                            "status": "completed",
                        }
                    ],
                }
            )
        )
        client = TestClient(SimpleAgent(config=config, server_client=server_client).setup_webserver())
        seed = client.post(
            "/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=EpisodeId(rollout_id="rollout", attempt=0),
                task_id=TaskId(taskset="example", task_id="0"),
            ).model_dump(mode="json"),
        )
        assert seed.status_code == 200

        result = client.post("/v1/responses", json={"input": "weather?"})

        assert result.status_code == 200
        assert [item["type"] for item in result.json()["output"]] == ["function_call"]
        assert result.json()["output"][0]["call_id"] == "call-1"
        server_client.post.assert_awaited_once()
        assert server_client.post.await_args.kwargs["server_name"] == "model"

    def test_execute_tools_defaults_to_true(self) -> None:
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="simple",
            model_server=ModelServerRef(type="responses_api_models", name="model"),
        )

        assert config.execute_tools is True
        assert "agent-session" in SimpleAgentConfig.model_fields["execute_tools"].description

    async def test_execute_tools_false_is_rejected_outside_agent_session(self) -> None:
        server, server_client = _make_agent(False)
        server = type(server)(
            config=server.config.model_copy(update={"execute_tools": False}), server_client=server_client
        )
        request = MagicMock(session={}, path_params={}, cookies={})
        error = "execute_tools=false is supported only for agent-session requests"

        with pytest.raises(ValueError, match=error):
            await server.responses(
                request,
                Response(),
                NeMoGymResponseCreateParamsNonStreaming(input="question"),
            )
        with pytest.raises(ValueError, match=error):
            await server.run(request, SimpleAgentRunRequest(responses_create_params={"input": "question"}))
        server_client.post.assert_not_called()

    async def test_agent_session_rejects_required_mcp_access(self) -> None:
        server, _ = _make_agent(False)
        request = MagicMock(session={})
        body = AgentSeedSessionRequest(
            agent_session_id="agent-session",
            episode_id=EpisodeId(rollout_id="rollout", attempt=0),
            task_id=TaskId(taskset="example", task_id="0"),
            tool_accesses=[
                MCPToolAccess(
                    name="resources",
                    required=True,
                    connection=MCPStreamableHTTPConnection(url="http://resources:8000/mcp"),
                )
            ],
        )

        with pytest.raises(ValueError, match="does not support required MCP"):
            await server.seed_agent_session(request, body)

    @pytest.mark.parametrize(
        ("unsupported", "reason"),
        [
            (
                {
                    "tool_accesses": [
                        MCPToolAccess(
                            name="resources",
                            required=True,
                            connection=MCPStreamableHTTPConnection(url="http://resources:8000/mcp"),
                        )
                    ]
                },
                "Simple Agent does not support required MCP tool access: resources",
            ),
            (
                {
                    "tool_accesses": [
                        DirectHTTPToolAccess(name=name, required=True, base_url=f"http://{name}:8000")
                        for name in ("first", "second")
                    ]
                },
                "Simple Agent supports at most one direct HTTP tool access per session",
            ),
        ],
    )
    def test_unsupported_seed_is_refused_with_a_terminal_422(self, unsupported: dict, reason: str) -> None:
        server, _ = _make_agent(False)
        body = AgentSeedSessionRequest(
            agent_session_id="agent-session",
            episode_id=EpisodeId(rollout_id="rollout", attempt=0),
            task_id=TaskId(taskset="example", task_id="0"),
            **unsupported,
        )

        assert check_agent_seed_rejected(server.setup_webserver(), body) == reason

    async def test_several_workers_seed_sessions(self) -> None:
        """Session routing sends a session's later requests to the worker that seeded it."""
        server, _ = _make_agent(False)
        server = type(server)(
            config=server.config.model_copy(update={"num_workers": 2}), server_client=server.server_client
        )
        body = AgentSeedSessionRequest(
            agent_session_id="agent-session",
            episode_id=EpisodeId(rollout_id="rollout", attempt=0),
            task_id=TaskId(taskset="example", task_id="0"),
        )

        request = MagicMock(session={})
        await server.seed_agent_session(request, body)

        assert server._require_agent_session("agent-session").request == body
        assert request.session[AGENT_SESSION_COOKIE_KEY] == "agent-session"

    async def test_agent_session_without_a_grant_refuses_tool_calls(self, monkeypatch: MonkeyPatch) -> None:
        # The configured resources_server has no session for this episode, so a tool call must not fall back to it.
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="simple",
            resources_server=ResourcesServerRef(type="resources_servers", name="resources"),
            model_server=ModelServerRef(type="responses_api_models", name="model"),
            # The model keeps calling the tool; a step limit ends the loop if a regression falls back.
            max_steps=2,
        )
        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {}
        server_client.post = AsyncMock(
            return_value=_mock_response(
                {
                    "id": "resp-tool",
                    "created_at": 1.0,
                    "model": "model",
                    "object": "response",
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": [
                        {
                            "id": "fc-1",
                            "call_id": "call-1",
                            "name": "get_weather",
                            "arguments": '{"city":"San Francisco"}',
                            "type": "function_call",
                            "status": "completed",
                        }
                    ],
                }
            )
        )
        direct_request = AsyncMock()
        monkeypatch.setattr("responses_api_agents.simple_agent.app.http_request", direct_request)
        client = TestClient(SimpleAgent(config=config, server_client=server_client).setup_webserver())

        seed = client.post(
            "/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=EpisodeId(rollout_id="rollout", attempt=0),
                task_id=TaskId(taskset="example", task_id="0"),
            ).model_dump(mode="json"),
        )
        assert seed.status_code == 200

        with raises_agent_failure(RuntimeError, match="no direct HTTP tool access"):
            client.post("/v1/responses", json={"input": [{"role": "user", "content": "weather?"}]})
        assert [call.kwargs["server_name"] for call in server_client.post.await_args_list] == ["model"]
        direct_request.assert_not_awaited()

    async def test_agent_session_without_a_grant_closes_without_a_resources_cookie_jar(self) -> None:
        # The session never held the Resources cookie, so close must not report an empty jar.
        # An empty jar would replace the seed's cookie that the Environment Server sends to verify.
        server, server_client = _make_agent(False)
        server_client.post = AsyncMock(
            return_value=_mock_response(
                {
                    "id": "resp-final",
                    "created_at": 1.0,
                    "model": "model",
                    "object": "response",
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": [
                        {
                            "id": "msg-1",
                            "content": [{"annotations": [], "text": "42", "type": "output_text"}],
                            "role": "assistant",
                            "status": "completed",
                            "type": "message",
                        }
                    ],
                }
            )
        )
        client = TestClient(server.setup_webserver())
        episode_id = EpisodeId(rollout_id="rollout", attempt=0)
        seed = client.post(
            "/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=episode_id,
                task_id=TaskId(taskset="example", task_id="0"),
            ).model_dump(mode="json"),
        )
        assert seed.status_code == 200

        result = client.post("/v1/responses", json={"input": [{"role": "user", "content": "answer?"}]})
        assert result.status_code == 200

        close = client.post(
            "/v1/agent_sessions/close",
            json=AgentCloseSessionRequest(agent_session_id="agent-session", episode_id=episode_id).model_dump(
                mode="json"
            ),
        )
        assert close.status_code == 200
        assert close.json()["resources_cookies"] is None

    async def test_agent_session_seed_and_close_are_idempotent(self) -> None:
        server, _ = _make_agent(False)
        request = MagicMock(session={})
        body = AgentSeedSessionRequest(
            agent_session_id="agent-session",
            episode_id=EpisodeId(rollout_id="rollout", attempt=0),
            task_id=TaskId(taskset="example:test", task_id="0"),
        )

        first = await server.seed_agent_session(request, body)
        second = await server.seed_agent_session(request, body)
        assert first == second

        close_body = AgentCloseSessionRequest(
            agent_session_id=body.agent_session_id,
            episode_id=body.episode_id,
        )
        first_close = await server.close_agent_session(request, close_body)
        second_close = await server.close_agent_session(request, close_body)
        assert second_close == first_close

        # The base session bookkeeping rejects a seed after close with a conflict, which callers do not retry.
        with pytest.raises(HTTPException) as error:
            await server.seed_agent_session(request, body)
        assert error.value.status_code == 409

    @pytest.mark.parametrize("resolved", [False, None])
    async def test_run_emits_standard_turns_and_tool_observation(self, resolved: bool | None) -> None:
        server, server_client = _make_agent(True)
        response_base = {
            "created_at": 1.0,
            "model": "model",
            "object": "response",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        model_payloads = iter(
            (
                response_base
                | {
                    "id": "resp-tool",
                    "output": [
                        {
                            "id": "reasoning-1",
                            "summary": [{"text": "look up the answer", "type": "summary_text"}],
                            "status": "completed",
                            "type": "reasoning",
                        },
                        {
                            "id": "fc-1",
                            "call_id": "call-1",
                            "name": "lookup",
                            "arguments": '{"q":"x"}',
                            "type": "function_call",
                            "status": "completed",
                        },
                    ],
                },
                response_base
                | {
                    "id": "resp-final",
                    "created_at": 2.0,
                    "output": [
                        {
                            "id": "msg-1",
                            "content": [{"annotations": [], "text": "done", "type": "output_text"}],
                            "role": "assistant",
                            "status": "completed",
                            "type": "message",
                        }
                    ],
                },
            )
        )

        async def post(*, server_name, url_path, **kwargs):
            if url_path == "/seed_session":
                return _mock_response()
            if server_name == "simple":
                nested_request = MagicMock(cookies=kwargs["cookies"], path_params={"rollout_id": "4-1"})
                model_response = await server.responses(nested_request, Response(), kwargs["json"])
                return _mock_response(model_response.model_dump(mode="json"))
            if server_name == "model":
                return _mock_response(next(model_payloads))
            if url_path == "/lookup":
                return _mock_response(status=422, content="bad input")
            assert url_path == "/verify"
            result = kwargs["json"] | {"reward": 0.0}
            if resolved is not None:
                result["resolved"] = resolved
            return _mock_response(result)

        server_client.post = AsyncMock(side_effect=post)
        body = SimpleAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": [{"role": "user", "content": "question"}]},
                "instance_id": 0,
                "_ng_task_index": 4,
                "_ng_rollout_index": 1,
            }
        )
        request = MagicMock()
        request.cookies = {}
        result = await server.run(request, body)

        assert [
            (item.kwargs["server_name"], item.kwargs["url_path"]) for item in server_client.post.await_args_list
        ] == [
            ("resources", "/seed_session"),
            ("simple", "/ng-rollout/4-1/v1/responses"),
            ("model", "/ng-rollout/4-1/v1/responses"),
            ("resources", "/lookup"),
            ("model", "/ng-rollout/4-1/v1/responses"),
            ("resources", "/verify"),
        ]

        result_data = result.model_dump(mode="json")
        result_data["ng_model_call_capture"] = {
            "calls": [
                {
                    "model_call_id": f"model-call-{index}",
                    "response_id": response_id,
                    "request": {"input": f"model-visible-input-{index}"},
                    "response": {"status": "completed", "output": f"model-visible-output-{index}"},
                }
                for index, response_id in enumerate(("resp-tool", "resp-final"), start=1)
            ]
        }
        row = {TASK_INDEX_KEY_NAME: 4, ROLLOUT_INDEX_KEY_NAME: 1, "instance_id": 0}
        _attach_trajectory_record(row, result_data)
        serialized = orjson.loads(orjson.dumps(result_data))
        trajectory = TrajectoryRecord.model_validate(serialized["ng_trajectory"])

        assert trajectory.schema_version == "1.0"
        assert [call.response_metadata.response_id for call in trajectory.model_calls] == ["resp-tool", "resp-final"]
        assert all(call.response_metadata.response_status == "completed" for call in trajectory.model_calls)
        assert trajectory.model_calls[0].request == {"input": "model-visible-input-1"}
        assert trajectory.model_calls[0].response == {"status": "completed", "output": "model-visible-output-1"}
        assert trajectory.invocations[0].conversation[-1].type == "message"
        turns = trajectory.turns
        assert [(turn.task_id, turn.rollout_id, turn.turn_no, turn.step_count) for turn in turns] == [
            ("0", "4-1", 1, 1),
            ("0", "4-1", 2, 1),
        ]
        assert all(turn.timestamp > 0 for turn in turns)
        assert [turn.model_calls[0].response_id for turn in turns] == ["resp-tool", "resp-final"]
        assert _drop_nulls(turns[0].model_dump(mode="json")["question"]) == [
            {"role": "user", "content": "question", "type": "message"}
        ]
        assert [item["type"] for item in turns[1].model_dump(mode="json")["question"]] == [
            "message",
            "reasoning",
            "function_call",
            "function_call_output",
        ]
        assert [item["type"] for item in turns[0].model_dump(mode="json")["answer"]] == ["function_call"]
        assert turns[0].reasoning_content[0]["summary"][0]["text"] == "look up the answer"
        assert turns[-1].resolved is resolved
        assert ("resolution_unavailable" in {gap.code for gap in trajectory.gaps}) is (resolved is None)
        [tool] = trajectory.tool_calls
        assert (tool.output, tool.status, tool.error_type) == ("bad input", "failed", "http_422")
        assert tool.started_at is not None and tool.completed_at is not None and tool.duration_ms is not None

    @pytest.mark.parametrize(("capture_enabled", "override_responses"), ((False, False), (True, False), (True, True)))
    async def test_run_preserves_self_dispatch(self, capture_enabled: bool, override_responses: bool) -> None:
        agent_type = SimpleAgent
        if override_responses:

            async def overridden_responses(*args, **kwargs):
                raise AssertionError("run must preserve self-dispatch for responses overrides")

            agent_type = type("OverriddenSimpleAgent", (SimpleAgent,), {"responses": overridden_responses})
        server, server_client = _make_agent(capture_enabled, agent_type)

        model_response = {
            "id": "response-1",
            "created_at": 1.0,
            "model": "model",
            "object": "response",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        async def post(*, url_path, **kwargs):
            if url_path == "/seed_session":
                return _mock_response()
            if url_path.endswith("/v1/responses"):
                return _mock_response(model_response)
            assert url_path == "/verify"
            return _mock_response(kwargs["json"] | {"reward": 1.0})

        server_client.post = AsyncMock(side_effect=post)
        body = SimpleAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": "question"},
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
        )
        request = MagicMock(cookies={})

        result = await server.run(request, body)

        assert [call.kwargs["url_path"] for call in server_client.post.await_args_list] == [
            "/seed_session",
            "/ng-rollout/0-0/v1/responses" if capture_enabled else "/v1/responses",
            "/verify",
        ]
        assert "ng_trajectory" not in result.model_dump(mode="json")

    async def test_run_sends_legacy_equivalent_verify_payload(self) -> None:
        server, server_client = _make_agent(True)
        response_payload = NeMoGymResponse.model_validate(
            {
                "id": "response-1",
                "created_at": 1.0,
                "model": "model",
                "object": "response",
                "output": [
                    {
                        "id": "message-1",
                        "content": [{"annotations": [], "text": "answer", "type": "output_text"}],
                        "role": "assistant",
                        "status": "completed",
                        "type": "message",
                        "prompt_token_ids": [10, 11],
                        "generation_token_ids": [12, 13],
                        "generation_log_probs": [-0.1, -0.2],
                        "routed_experts": [[[0, 1]], [[1, 0]]],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            }
        ).model_dump(mode="json")
        response_with_trajectory = response_payload | {
            "_ng_trajectory": TrajectoryRecord(task_id="unscoped", rollout_id="unscoped").model_dump(mode="json")
        }

        async def post(*, url_path, **kwargs):
            if url_path == "/seed_session":
                return _mock_response()
            if url_path.endswith("/v1/responses"):
                return _mock_response(response_with_trajectory)
            assert url_path == "/verify"
            return _mock_response(kwargs["json"] | {"reward": 1.0, "resolved": True})

        server_client.post = AsyncMock(side_effect=post)
        run_payload = {
            "responses_create_params": {
                "input": [{"role": "user", "content": "question"}],
                "max_output_tokens": 128,
                "metadata": {"extra_body": '{"seed": 7}'},
                "temperature": 0.25,
            },
            "verifier_metadata": {"expected_answer": "answer", "weight": 2},
            "task_id": "task-7",
            "dataset_field": {"nested": ["value"]},
            TASK_INDEX_KEY_NAME: 7,
            ROLLOUT_INDEX_KEY_NAME: 3,
            ATTEMPT_INDEX_KEY_NAME: 2,
            ROLLOUT_ID_KEY_NAME: "explicit-rollout",
            AGENT_REF_KEY_NAME: {"type": "responses_api_agents", "name": "simple"},
            TASK_SOURCE_KEY_NAME: "resources",
        }
        body = SimpleAgentRunRequest.model_validate(run_payload)
        body_before = body.model_dump()

        result = await server.run(MagicMock(cookies={}), body)

        verify_payload = server_client.post.await_args_list[-1].kwargs["json"]
        legacy_payload = SimpleAgentVerifyRequest.model_validate(
            body_before | {"response": response_payload}
        ).model_dump()
        assert verify_payload == legacy_payload
        assert verify_payload["responses_create_params"] == body_before["responses_create_params"]
        assert verify_payload["verifier_metadata"] == run_payload["verifier_metadata"]
        assert verify_payload["task_id"] == "task-7"
        assert verify_payload["dataset_field"] == {"nested": ["value"]}
        assert verify_payload["response"] == response_payload
        assert verify_payload["response"]["output"][0]["generation_token_ids"] == [12, 13]
        assert {
            key: verify_payload[key]
            for key in (
                TASK_INDEX_KEY_NAME,
                ROLLOUT_INDEX_KEY_NAME,
                ATTEMPT_INDEX_KEY_NAME,
                AGENT_REF_KEY_NAME,
                TASK_SOURCE_KEY_NAME,
            )
        } == {
            key: body_before[key]
            for key in (
                TASK_INDEX_KEY_NAME,
                ROLLOUT_INDEX_KEY_NAME,
                ATTEMPT_INDEX_KEY_NAME,
                AGENT_REF_KEY_NAME,
                TASK_SOURCE_KEY_NAME,
            )
        }
        assert "_ng_trajectory" not in verify_payload["response"]
        assert "ng_trajectory" not in verify_payload
        assert result.ng_trajectory is not None
        assert result.ng_trajectory["rollout_id"] == "explicit-rollout-a2"
        assert body.model_dump() == body_before

    async def test_run_preserves_response_aliases_in_verify_payload(self) -> None:
        server, server_client = _make_agent(False)
        json_schema_format = {
            "type": "json_schema",
            "name": "answer",
            "schema": {"type": "object", "properties": {"answer": {"type": "string"}}},
            "strict": True,
        }
        # FastAPI serializes the model server response by alias, so the wire field is `schema`, not `schema_`.
        response_payload = NeMoGymResponse.model_validate(
            {
                "id": "response-1",
                "created_at": 1.0,
                "model": "model",
                "object": "response",
                "output": [
                    {
                        "id": "message-1",
                        "content": [{"annotations": [], "text": '{"answer": "yes"}', "type": "output_text"}],
                        "role": "assistant",
                        "status": "completed",
                        "type": "message",
                    }
                ],
                "parallel_tool_calls": True,
                "text": {"format": json_schema_format},
                "tool_choice": "auto",
                "tools": [],
            }
        ).model_dump(mode="json", by_alias=True)

        async def post(*, url_path, **kwargs):
            if url_path == "/seed_session":
                return _mock_response()
            if url_path.endswith("/v1/responses"):
                return _mock_response(response_payload)
            assert url_path == "/verify"
            return _mock_response(kwargs["json"] | {"reward": 1.0})

        server_client.post = AsyncMock(side_effect=post)
        body = SimpleAgentRunRequest.model_validate(
            {"responses_create_params": {"input": "question", "text": {"format": json_schema_format}}}
        )

        await server.run(MagicMock(cookies={}), body)

        verify_payload = server_client.post.await_args_list[-1].kwargs["json"]
        assert verify_payload["response"]["text"]["format"]["schema"] == json_schema_format["schema"]
        assert "schema_" not in verify_payload["response"]["text"]["format"]
        verify_request = SimpleAgentVerifyRequest.model_validate(verify_payload)
        assert verify_request.response.text.format.schema_ == json_schema_format["schema"]

    async def test_responses_continues_on_malformed_tool_call_arguments(self, monkeypatch: MonkeyPatch) -> None:
        """Malformed JSON in a tool-call's arguments must not crash the rollout.

        The agent should surface the parse error back to the model as a
        function_call_output and let the loop continue (ultimately terminating
        on a normal assistant message).
        """
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my server name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="my resources server",
            ),
        )
        server = SimpleAgent(config=config, server_client=MagicMock(spec=ServerClient))
        app = server.setup_webserver()
        client = TestClient(app)

        mock_response_bad_tool_call = {
            "id": "resp_bad_tool_call",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "my_tool",
                    # Not valid JSON.
                    "arguments": "{not json",
                    "type": "function_call",
                    "status": "completed",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        mock_response_chat_data = {
            "id": "resp_final",
            "created_at": 1753983921.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_final",
                    "content": [
                        {
                            "annotations": [],
                            "text": "Sorry, I'll stop calling that tool.",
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

        dotjson_mock = AsyncMock()
        dotjson_mock.read.side_effect = [
            json.dumps(mock_response_bad_tool_call),
            json.dumps(mock_response_chat_data),
        ]
        dotjson_mock.cookies = MagicMock()
        server.server_client.post.return_value = dotjson_mock

        res = client.post("/v1/responses", json={"input": [{"role": "user", "content": "hello"}]})
        assert res.status_code == 200

        # The resources server must not be called for a malformed tool call —
        # only the two model calls should hit server_client.post.
        post_call_kwargs = [c.kwargs for c in server.server_client.post.call_args_list]
        server_names_called = [kw["server_name"] for kw in post_call_kwargs]
        assert server_names_called == ["my server name", "my server name"]

        # The second model call's input must include the original function_call
        # plus a function_call_output describing the parse error.
        second_call_input = post_call_kwargs[1]["json"].input
        assert any(
            isinstance(item, NeMoGymResponseFunctionToolCall) and item.call_id == "call_1"
            for item in second_call_input
        )
        error_outputs = [
            item
            for item in second_call_input
            if isinstance(item, NeMoGymFunctionCallOutput) and item.call_id == "call_1"
        ]
        assert len(error_outputs) == 1
        error_payload = json.loads(error_outputs[0].output)
        assert "error" in error_payload
        assert "Invalid tool call arguments" in error_payload["error"]
        # The exception type must be visible to the model — repr(e) on a
        # JSONDecodeError starts with the class name.
        assert "JSONDecodeError" in error_payload["error"]

    @pytest.mark.parametrize("empty_output", [False, True])
    async def test_responses_stops_without_message_or_tool_calls(self, caplog, empty_output) -> None:
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my server name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="",
            ),
        )
        server = SimpleAgent(config=config, server_client=MagicMock(spec=ServerClient))
        app = server.setup_webserver()
        client = TestClient(app)

        mock_response_reasoning_data = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "summary": [
                        {
                            "text": "I'm thinking how to respond",
                            "type": "summary_text",
                        }
                    ],
                    "status": "completed",
                    "type": "reasoning",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        if empty_output:
            mock_response_reasoning_data["output"] = []
        mock_response_reasoning_data["status"] = "completed"
        mock_response_reasoning_data["metadata"] = {"existing_key": "preserved"}
        dotjson_mock = AsyncMock()
        dotjson_mock.read.side_effect = [json.dumps(mock_response_reasoning_data)]
        dotjson_mock.cookies = {}
        server.server_client.post.return_value = dotjson_mock

        res = client.post("/v1/responses", json={"input": [{"role": "user", "content": "hello"}]})

        assert res.status_code == 200
        server.server_client.post.assert_awaited_once()
        assert res.json()["status"] == "incomplete"
        assert res.json()["incomplete_details"] is None
        assert res.json()["metadata"]["existing_key"] == "preserved"
        assert res.json()["metadata"]["ng_termination_reason"] == (
            "empty_output" if empty_output else "incomplete_reasoning"
        )
        assert res.json()["metadata"]["ng_termination_message"] in caplog.text
        assert [item["type"] for item in res.json()["output"]] == ([] if empty_output else ["reasoning"])
        if not empty_output:
            assert res.json()["output"][0]["summary"] == mock_response_reasoning_data["output"][0]["summary"]
        assert "Ending trajectory" in caplog.text
        assert "finish_reason='stop'" in caplog.text
        assert "finish_reason='length', handled separately" in caplog.text
        assert "badly trained model requiring training-level fixes" in caplog.text
        assert "bug in the inference engine" in caplog.text
        assert mock_response_reasoning_data["id"] in caplog.text

    async def test_reasoning_only_trajectory_is_incomplete(self) -> None:
        server, server_client = _make_agent(True)
        payload = {
            "id": "reasoning-response",
            "created_at": 1.0,
            "model": "model",
            "object": "response",
            "output": [{"id": "reasoning-1", "type": "reasoning", "summary": []}],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 3,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 5,
                "output_tokens_details": {"reasoning_tokens": 5},
                "total_tokens": 8,
            },
        }
        server_client.post = AsyncMock(return_value=_mock_response(payload))

        response, trajectory, _, _ = await server._create_episode(
            NeMoGymResponseCreateParamsNonStreaming(input="question"),
            model_url_path="/v1/responses",
            rollout_id="reasoning-rollout",
            collect_trajectory=True,
        )

        server_client.post.assert_awaited_once()
        assert response.usage.total_tokens == 8
        assert [item.type for item in response.output] == ["reasoning"]
        assert trajectory.invocations[0].status == "incomplete"
        assert len(trajectory.turns) == 1
        assert trajectory.turns[0].answer == []
        assert trajectory.turns[0].reasoning_content[0]["id"] == "reasoning-1"
        assert trajectory.tool_calls == []

    @pytest.mark.parametrize("with_compaction", [False, True])
    @pytest.mark.parametrize("skip_verification", [False, True])
    async def test_termination_metadata_survives_run(self, with_compaction, skip_verification) -> None:
        from responses_api_agents.simple_agent_with_compaction.app import (
            SimpleAgentWithCompaction,
            SimpleAgentWithCompactionConfig,
            SimpleAgentWithCompactionRunRequest,
        )

        agent_cls = SimpleAgentWithCompaction if with_compaction else SimpleAgent
        config_cls = SimpleAgentWithCompactionConfig if with_compaction else SimpleAgentConfig
        request_cls = SimpleAgentWithCompactionRunRequest if with_compaction else SimpleAgentRunRequest
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {
            "observability_enabled": False,
            "token_id_capture": {"enabled": with_compaction},
        }
        server = agent_cls(
            config=config_cls(
                host="localhost",
                port=8080,
                entrypoint="",
                name="agent",
                model_server=ModelServerRef(type="responses_api_models", name="model"),
                resources_server=ResourcesServerRef(type="resources_servers", name="resources"),
                skip_verification=skip_verification,
            ),
            server_client=client,
        )
        payload = {
            "id": "reasoning-response",
            "created_at": 1.0,
            "model": "model",
            "object": "response",
            "output": [{"id": "reasoning-1", "type": "reasoning", "summary": []}],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "status": "completed",
        }
        request = MagicMock(cookies={})

        async def post(*, server_name, url_path, **kwargs):
            if url_path == "/seed_session":
                return _mock_response()
            if url_path == "/close_session":
                return _mock_response({})
            if server_name == "agent":
                response = await server.responses(request, Response(), kwargs["json"])
                return _mock_response(response.model_dump(mode="json"))
            if server_name == "model":
                return _mock_response(payload)
            assert url_path == "/verify"
            assert kwargs["json"]["response"]["metadata"]["ng_termination_reason"] == "incomplete_reasoning"
            return _mock_response(kwargs["json"] | {"reward": 0.0})

        client.post = AsyncMock(side_effect=post)
        result = await server.run(
            request,
            request_cls.model_validate(
                {"responses_create_params": {"input": "question"}, "_ng_rollout_id": "termination"}
            ),
        )
        saved = json.loads(result.model_dump_json())
        assert "ng_trajectory" not in saved
        assert saved["response"]["status"] == "incomplete"
        assert saved["response"]["metadata"]["ng_termination_reason"] == "incomplete_reasoning"
        assert "training-level fixes" in saved["response"]["metadata"]["ng_termination_message"]
        assert sum(call.kwargs["server_name"] == "model" for call in client.post.await_args_list) == 1

    async def test_usage_sanity(self, monkeypatch: MonkeyPatch) -> None:
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my server name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="",
            ),
            max_steps=3,
        )
        server = SimpleAgent(config=config, server_client=MagicMock(spec=ServerClient))
        app = server.setup_webserver()
        client = TestClient(app)

        mock_response_data = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "my_tool",
                    "arguments": "{invalid json",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        response_1 = mock_response_data | {
            "usage": {
                "input_tokens": 1,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 2,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 3,
            },
        }
        response_2 = mock_response_data | {"usage": None}
        response_3 = mock_response_data | {
            "usage": {
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 200,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 300,
            },
        }

        dotjson_mock = AsyncMock()
        dotjson_mock.read.side_effect = [json.dumps(response_1), json.dumps(response_2), json.dumps(response_3)]
        dotjson_mock.cookies = MagicMock()
        server.server_client.post.return_value = dotjson_mock

        # No model provided should use the one from the config
        res_no_model = client.post("/v1/responses", json={"input": [{"role": "user", "content": "hello"}]})
        assert res_no_model.status_code == 200

        actual_responses_dict = res_no_model.json()
        actual_usage_dict = actual_responses_dict["usage"]
        expected_usage_dict = {
            "input_tokens": 101,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": None},
            "output_tokens": 202,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 303,
        }
        assert expected_usage_dict == actual_usage_dict

    def _step_cap_client(self, outputs: list, max_steps: int = 2) -> TestClient:
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(type="responses_api_models", name="my server name"),
            resources_server=ResourcesServerRef(type="resources_servers", name=""),
            max_steps=max_steps,
        )
        server = SimpleAgent(config=config, server_client=MagicMock(spec=ServerClient))
        base = {
            "id": "resp_1",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        model_replies = iter(json.dumps(base | {"output": output}) for output in outputs)

        async def post(*, server_name: str, url_path: str, json=None, cookies=None, **kwargs) -> MagicMock:
            if server_name == "my server name":
                reply = _mock_response()
                reply.read = AsyncMock(return_value=next(model_replies))
                return reply
            return _mock_response(content="tool output")  # the resources server answers the tool call

        server.server_client.post = AsyncMock(side_effect=post)
        app = server.setup_webserver()
        server.setup_exception_middleware(app)  # `run_webserver` installs it; it opens the failure log of a request
        return TestClient(app)

    def test_a_run_ended_by_max_steps_is_recorded_as_scored_despite_failure(self) -> None:
        tool_call = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "my_tool",
            "arguments": "{bad",
        }
        client = self._step_cap_client([[tool_call], [tool_call]])

        res = client.post("/v1/responses", json={"input": [{"role": "user", "content": "hello"}]})

        # The response is returned as before; the cap is recorded beside it.
        assert res.status_code == 200
        report = FailureHeader.decode(res.headers)
        (recorded,) = [event for event in report.events.values() if event.operation == "scored_despite_failure"]
        assert (recorded.boundary.value, recorded.failure_kind, recorded.stage) == ("agent", "agent_limit", "agent")
        assert "max_steps (2)" in recorded.failure_reason

    def test_a_run_that_finishes_before_max_steps_is_not_recorded(self) -> None:
        answer = {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"annotations": [], "text": "42", "type": "output_text"}],
        }
        client = self._step_cap_client([[answer]])

        res = client.post("/v1/responses", json={"input": [{"role": "user", "content": "hello"}]})

        assert res.status_code == 200
        report = FailureHeader.decode(res.headers)
        assert report is None or all(event.operation != "scored_despite_failure" for event in report.events.values())

    async def test_incomplete_details(self, monkeypatch: MonkeyPatch, caplog) -> None:
        await self._test_incomplete_details_helper(monkeypatch, {"reason": "max_output_tokens"})
        await self._test_incomplete_details_helper(monkeypatch, {"reason": "content_filter"})
        assert "Ending trajectory" not in caplog.text

    async def _test_incomplete_details_helper(self, monkeypatch: MonkeyPatch, incomplete_details) -> None:
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my server name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="",
            ),
        )
        server = SimpleAgent(config=config, server_client=MagicMock(spec=ServerClient))
        app = server.setup_webserver()
        client = TestClient(app)

        mock_response_reasoning_data = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "summary": [
                        {
                            "text": "I'm thinking how to respond",
                            "type": "summary_text",
                        }
                    ],
                    "status": "completed",
                    "type": "reasoning",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "incomplete_details": incomplete_details,
        }

        mock_response_chat_data = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "content": [
                        {
                            "annotations": [],
                            "text": "Hello! How can I help you today?",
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

        dotjson_mock = AsyncMock()
        dotjson_mock.read.side_effect = [json.dumps(mock_response_reasoning_data), json.dumps(mock_response_chat_data)]
        dotjson_mock.cookies = MagicMock()
        server.server_client.post.return_value = dotjson_mock

        # No model provided should use the one from the config
        res_no_model = client.post("/v1/responses", json={"input": [{"role": "user", "content": "hello"}]})
        assert res_no_model.status_code == 200

        expected_calls = [
            call(
                server_name="my server name",
                url_path="/v1/responses",
                json=NeMoGymResponseCreateParamsNonStreaming(
                    input=[NeMoGymEasyInputMessage(content="hello", role="user", type="message")]
                ),
                cookies=None,
            ),
            call().ok.__bool__(),
            call().read(),
            call().cookies.items(),
            call().cookies.items().__iter__(),
            call().cookies.items().__len__(),
        ]
        server.server_client.post.assert_has_calls(expected_calls)

        actual_responses_dict = res_no_model.json()
        expected_responses_dict = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "error": None,
            "incomplete_details": incomplete_details,
            "instructions": None,
            "metadata": None,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "content": None,
                    "encrypted_content": None,
                    "summary": [
                        {
                            "text": "I'm thinking how to respond",
                            "type": "summary_text",
                        }
                    ],
                    "type": "reasoning",
                },
            ],
            "parallel_tool_calls": True,
            "temperature": None,
            "tool_choice": "auto",
            "tools": [],
            "top_p": None,
            "background": None,
            "max_output_tokens": None,
            "max_tool_calls": None,
            "previous_response_id": None,
            "prompt": None,
            "reasoning": None,
            "service_tier": None,
            "status": None,
            "text": None,
            "top_logprobs": None,
            "truncation": None,
            "usage": None,
            "user": None,
            "conversation": None,
            "prompt_cache_key": None,
            "safety_identifier": None,
        }
        assert _drop_nulls(expected_responses_dict) == _drop_nulls(actual_responses_dict)

    async def test_run_skip_verification_uses_configured_reward(self) -> None:
        config = SimpleAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="simple_agent",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my model server",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="my resources server",
            ),
            skip_verification=True,
            skip_verification_reward=0.25,
        )
        server = SimpleAgent(config=config, server_client=MagicMock(spec=ServerClient))
        app = server.setup_webserver()
        client = TestClient(app)

        seed_response = AsyncMock()
        seed_response.ok = True
        seed_response.cookies = {"session": "seeded"}
        seed_response.headers = {"x-ng-checkpoint-resources-session-id": "seeded-sid"}

        model_response_payload = {
            "id": "response_id",
            "created_at": 1,
            "model": "dummy_model",
            "object": "response",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        model_response = AsyncMock()
        model_response.ok = True
        model_response.cookies = {"session": "model"}
        model_response.read.return_value = json.dumps(model_response_payload).encode()

        close_response = AsyncMock()
        close_response.ok = True

        server.server_client.post.side_effect = [seed_response, model_response, close_response]

        response = client.post(
            "/run",
            json={"responses_create_params": {"input": [{"role": "user", "content": "hello"}]}},
        )

        assert response.status_code == 200
        response_json = response.json()
        assert response_json["reward"] == 0.25
        assert response_json["verification_skipped"] is True
        assert response_json["response"]["id"] == "response_id"

        post_call_kwargs = [post_call.kwargs for post_call in server.server_client.post.call_args_list]
        assert [kwargs["url_path"] for kwargs in post_call_kwargs] == [
            "/seed_session",
            "/v1/responses",
            "/close_session",
        ]
        assert post_call_kwargs[0]["server_name"] == "my resources server"
        assert post_call_kwargs[1]["server_name"] == "simple_agent"
        assert post_call_kwargs[1]["cookies"] == {"session": "seeded"}
        assert post_call_kwargs[2]["server_name"] == "my resources server"
        assert post_call_kwargs[2]["cookies"] == {"session": "model"}
        assert post_call_kwargs[2]["json"]["resources_session_id"] == "seeded-sid"


class _RecordingActivation:
    """Stands in for a checkpoint activation: supplies a continuation and records boundaries."""

    def __init__(self, continuation=None) -> None:
        self.continuation = continuation
        self.snapshots: list = []
        self.eager: list[dict] = []

    async def boundary(self, snapshot) -> None:
        # Keep the lazy snapshot and also evaluate it now, to check that evaluating it later agrees.
        self.snapshots.append(snapshot)
        self.eager.append(snapshot())

    @property
    def boundaries(self) -> list[dict]:
        return [snapshot() for snapshot in self.snapshots]

    @asynccontextmanager
    async def awaiting_model(self):
        yield


_TOOL_CALL_RESPONSE = {
    "id": "response-1",
    "created_at": 1.0,
    "model": "model",
    "object": "response",
    "output": [
        {
            "type": "function_call",
            "call_id": "call-1",
            "name": "get_weather",
            "arguments": '{"city": "SF"}',
            "id": "fc-1",
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}
_FINAL_RESPONSE = _TOOL_CALL_RESPONSE | {
    "id": "response-2",
    "output": [
        {
            "type": "message",
            "id": "msg-1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "cold", "annotations": []}],
        }
    ],
}


class TestCheckpointContinuation:
    async def test_boundaries_capture_a_resumable_loop_and_resume_skips_regeneration(self) -> None:
        server, server_client = _make_agent(False)
        calls: list[str] = []
        # The first model call asks for the tool; every later one answers.
        model_calls = 0

        async def post(*, server_name, url_path, **kwargs):
            nonlocal model_calls
            calls.append(url_path)
            if url_path == "/get_weather":
                return _mock_response(content="cold")
            model_calls += 1
            return _mock_response(_TOOL_CALL_RESPONSE if model_calls == 1 else _FINAL_RESPONSE)

        server_client.post = AsyncMock(side_effect=post)
        body = NeMoGymResponseCreateParamsNonStreaming(input="weather?")
        original = _RecordingActivation()
        first, *_ = await server._create_episode(body, model_url_path="/v1/responses", activation=original)

        # Snapshots evaluated after the loop finished still describe their own boundary.
        assert original.boundaries == original.eager
        # The boundary after the first model response has its tool call pending.
        pending = next(state for state in original.boundaries if state["pending_tools"])
        assert pending["step"] == 1 and calls[:2] == ["/v1/responses", "/get_weather"]

        calls.clear()
        resumed_activation = _RecordingActivation(continuation=pending)
        resumed, *_ = await server._create_episode(body, model_url_path="/v1/responses", activation=resumed_activation)

        assert calls == ["/get_weather", "/v1/responses"]
        assert resumed.model_dump(mode="json")["output"] == first.model_dump(mode="json")["output"]
        assert resumed.usage.total_tokens == first.usage.total_tokens == 30

    async def test_a_boundary_leaves_out_turn_questions_and_a_resumed_loop_rebuilds_them(self) -> None:
        """Each turn's question repeats the input and the earlier outputs, so a boundary keeps only their count."""
        server, server_client = _make_agent(True)
        model_calls = 0

        async def post(*, server_name, url_path, **kwargs):
            nonlocal model_calls
            if url_path == "/get_weather":
                return _mock_response(content="cold")
            model_calls += 1
            return _mock_response(_TOOL_CALL_RESPONSE if model_calls < 3 else _FINAL_RESPONSE)

        server_client.post = AsyncMock(side_effect=post)
        body = NeMoGymResponseCreateParamsNonStreaming(input="weather?")
        original = _RecordingActivation()
        _, trajectory, *_ = await server._create_episode(
            body, model_url_path="/v1/responses", collect_trajectory=True, activation=original
        )
        turns = [turn.model_dump(mode="json") for turn in trajectory.turns]

        resumed_from = [state for state in original.boundaries if state["turns"]]
        for boundary in resumed_from:
            # The loop had made one model call per step when it recorded the boundary.
            model_calls = boundary["step"]
            _, resumed, *_ = await server._create_episode(
                body,
                model_url_path="/v1/responses",
                collect_trajectory=True,
                activation=_RecordingActivation(continuation=boundary),
            )
            restored = len(boundary["turns"])
            resumed_turns = [turn.model_dump(mode="json") for turn in resumed.turns]

            assert all("question" not in turn for turn in boundary["turns"])
            # The restored turns are the ones the loop recorded, questions included.
            assert resumed_turns[:restored] == turns[:restored]
            assert [turn["question"] for turn in resumed_turns] == [turn["question"] for turn in turns]
        # After each of the two tool-calling responses, and after each tool round.
        assert len(resumed_from) == 4

    async def test_restored_legacy_run_skips_resources_seeding(self) -> None:
        # Observability is off: checkpointing alone must key the legacy /run by its rollout.
        server, server_client = _make_agent(False)
        participant = AgentSessionParticipant(server)
        server._checkpoint_participant = participant
        await participant.install(
            [
                AgentSessionRecord(
                    session_key="run:0-0",
                    episode_id=EpisodeId(rollout_id="0-0"),
                    session={},
                    boundary={"step": 0},
                    episode={"next": "loop", "cookies": {}},
                )
            ],
            [EpisodeId(rollout_id="0-0")],
        )

        async def post(*, url_path, **kwargs):
            if url_path.endswith("/v1/responses"):
                return _mock_response(_FINAL_RESPONSE)
            assert url_path == "/verify"
            return _mock_response(kwargs["json"] | {"reward": 1.0})

        server_client.post = AsyncMock(side_effect=post)
        body = SimpleAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": "question"},
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                ATTEMPT_INDEX_KEY_NAME: 1,
            }
        )

        await server.run(MagicMock(cookies={}), body)

        assert [call.kwargs["url_path"] for call in server_client.post.await_args_list] == [
            "/ng-rollout/0-0-a1/v1/responses",
            "/verify",
        ]

    @pytest.mark.parametrize("reported, blocks_while_verifying", [("replay", False), (None, True)])
    async def test_legacy_resources_verify_step_type_comes_from_the_seed_reply(
        self, reported: str | None, blocks_while_verifying: bool
    ) -> None:
        server, server_client = _make_agent(False)
        participant = AgentSessionParticipant(server)
        server._checkpoint_participant = participant
        blocked_during_verify: list[bool] = []

        async def post(*, url_path, **kwargs):
            if url_path == "/seed_session":
                response = _mock_response({})
                response.headers = {"x-ng-checkpoint-verify": reported} if reported else {}
                return response
            if url_path.endswith("/v1/responses"):
                return _mock_response(_FINAL_RESPONSE)
            if url_path == "/close_session":
                return _mock_response({})
            # A replayed verification does not hold a checkpoint; a waited-on one does.
            blocked_during_verify.append(not participant.readiness().ready)
            return _mock_response(kwargs["json"] | {"reward": 1.0})

        server_client.post = AsyncMock(side_effect=post)
        body = SimpleAgentRunRequest.model_validate(
            {"responses_create_params": {"input": "question"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        )

        await server.run(MagicMock(cookies={}), body)

        assert blocked_during_verify == [blocks_while_verifying]

    async def test_a_legacy_run_on_a_resources_server_that_cannot_capture_it_is_a_restart(self) -> None:
        server, server_client = _make_agent(False)
        participant = AgentSessionParticipant(server)
        server._checkpoint_participant = participant
        during_verify: list[tuple[bool, list[str], int]] = []

        async def post(*, url_path, **kwargs):
            if url_path == "/seed_session":
                response = _mock_response({})
                response.headers = {"x-ng-checkpoint-restart": "1"}
                return response
            if url_path.endswith("/v1/responses"):
                return _mock_response(_FINAL_RESPONSE)
            # Its verification would hold up a checkpoint, but nothing of a restart is in one.
            report = participant.readiness()
            during_verify.append(
                (report.ready, report.restarts, len(await participant.export(None, checkpoint_id="c")))
            )
            return _mock_response(kwargs["json"] | {"reward": 1.0})

        server_client.post = AsyncMock(side_effect=post)
        body = SimpleAgentRunRequest.model_validate(
            {"responses_create_params": {"input": "question"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        )

        await server.run(MagicMock(cookies={}), body)

        assert during_verify == [(True, ["0-0"], 0)]

    async def test_direct_legacy_responses_call_leaves_no_session(self) -> None:
        server, server_client = _make_agent(False)
        participant = AgentSessionParticipant(server)
        server._checkpoint_participant = participant
        server_client.post = AsyncMock(return_value=_mock_response(_FINAL_RESPONSE))
        request = MagicMock(path_params={"rollout_id": "direct-1"}, cookies={}, session={})

        await server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))

        assert participant.readiness().counts["sessions"] == 0


def _message_response(response_id: str) -> MagicMock:
    return _mock_response(
        {
            "id": response_id,
            "created_at": 1.0,
            "model": "model",
            "object": "response",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "id": f"msg-{response_id}",
                    "content": [{"annotations": [], "text": "Done.", "type": "output_text"}],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
        }
    )


async def _session_after_two_activations() -> tuple[str, dict]:
    """Seed a session, run two activations, and export it as a checkpoint would."""
    server, server_client = _make_agent(True)
    server_client.post = AsyncMock(side_effect=[_message_response("resp-1"), _message_response("resp-2")])
    client = TestClient(server.setup_webserver())
    seed = client.post(
        "/v1/agent_sessions",
        json=AgentSeedSessionRequest(
            agent_session_id="agent-session",
            episode_id=EpisodeId(rollout_id="rollout", attempt=0),
            task_id=TaskId(taskset="example", task_id="0"),
        ).model_dump(mode="json"),
    )
    for question in ("first?", "second?"):
        assert client.post("/ng-rollout/rollout/v1/responses", json={"input": question}).status_code == 200
    session_id = seed.json()["agent_session_id"]
    return session_id, (await server.export_agent_sessions([session_id], checkpoint_id="c"))[session_id]


async def _restore_and_activate(session_id: str, session: dict, boundary: dict | None) -> list[str]:
    """Restore the session into a fresh server, run one activation, and return the invocation IDs at close."""
    server, server_client = _make_agent(True)
    participant = AgentSessionParticipant(server)
    server._checkpoint_participant = participant
    await participant.install(
        [
            AgentSessionRecord(
                session_key=session_id, episode_id=EpisodeId(rollout_id="rollout"), session=session, boundary=boundary
            )
        ],
        [EpisodeId(rollout_id="rollout")],
    )
    server_client.post = AsyncMock(return_value=_message_response("resp-3"))
    request = MagicMock(cookies={}, session={AGENT_SESSION_COOKIE_KEY: session_id}, headers={})
    request.path_params = {"rollout_id": "rollout-a1"}
    await server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="third?"))
    return [record.invocation_id for record in server._session_state(session_id).observations.records]


async def test_a_session_without_a_resources_cookie_jar_restores_without_one() -> None:
    """A session with no direct tool grant holds no resources cookie jar, and a restore must not invent one."""
    session_id, session = await _session_after_two_activations()
    assert session["resources_cookies"] is None

    server, _ = _make_agent(True)
    participant = AgentSessionParticipant(server)
    server._checkpoint_participant = participant
    await participant.install(
        [AgentSessionRecord(session_key=session_id, episode_id=EpisodeId(rollout_id="rollout"), session=session)],
        [EpisodeId(rollout_id="rollout")],
    )

    # Close then reports no jar, so the environment server keeps the cookie from its resources seed.
    assert server._session_state(session_id).resources_cookies is None


class TestRestoredSessionActivations:
    async def test_the_next_activation_of_a_restored_session_does_not_reuse_an_invocation_id(self) -> None:
        session_id, session = await _session_after_two_activations()

        invocation_ids = await _restore_and_activate(session_id, session, boundary=None)

        assert invocation_ids == ["root", "activation-2", "activation-3"]

    async def test_an_activation_continued_from_its_restored_boundary_keeps_its_invocation_id(self) -> None:
        session_id, session = await _session_after_two_activations()
        # The checkpoint caught a third activation before its first model call.
        session = session | {"activations": 3}
        boundary = SimpleAgentLoopState(
            step=0,
            pending_tools=False,
            new_outputs=[],
            usage=None,
            last_model_response=None,
            model_server_cookies={},
            resources_server_cookies={},
            turns=[],
            question_outputs=[],
            tool_records=[],
            model_calls=[],
            gaps=[],
        ).model_dump(mode="json")

        invocation_ids = await _restore_and_activate(session_id, session, boundary=boundary)

        assert invocation_ids == ["root", "activation-2", "activation-3"]


async def _until(condition) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


def _checkpoint(checkpoint_id: str, **extra) -> dict:
    return {"checkpoint_id": checkpoint_id, "deadline_ts": time.time() + 5, **extra}


_SESSION_ID = "agent-session"
_STEP_ZERO = SimpleAgentLoopState(
    step=0,
    pending_tools=False,
    new_outputs=[],
    usage=None,
    last_model_response=None,
    model_server_cookies={},
    resources_server_cookies={},
    turns=[],
    question_outputs=[],
    tool_records=[],
    model_calls=[],
    gaps=[],
).model_dump(mode="json")


async def _restored_session(server: SimpleAgent, *, activations: int, boundary: dict | None) -> MagicMock:
    """Restore one agent session into ``server`` and return a request that activates it."""
    participant = AgentSessionParticipant(server)
    server._checkpoint_participant = participant
    seed = AgentSeedSessionRequest(
        agent_session_id=_SESSION_ID,
        episode_id=EpisodeId(rollout_id="rollout"),
        task_id=TaskId(taskset="example", task_id="0"),
    )
    session = {
        "request": seed.model_dump(mode="json"),
        "resources_cookies": {},
        "observations": None,
        "activations": activations,
        "completed_activation": activations - 1 if boundary is not None else activations,
        "completed_reply": None,
    }
    await participant.install(
        [
            AgentSessionRecord(
                session_key=_SESSION_ID, episode_id=EpisodeId(rollout_id="rollout"), session=session, boundary=boundary
            )
        ],
        [EpisodeId(rollout_id="rollout")],
    )
    await participant.open_admission()
    request = MagicMock(cookies={}, session={AGENT_SESSION_COOKIE_KEY: _SESSION_ID}, headers={})
    request.path_params = {"rollout_id": "rollout-a1"}
    return request


def _held_model(server_client: MagicMock, payload: dict) -> tuple[list[str], asyncio.Event]:
    """Answer model calls with ``payload`` once the returned event is set; record each call."""
    calls: list[str] = []
    reply = asyncio.Event()

    async def post(*, url_path, **kwargs):
        calls.append(url_path)
        await reply.wait()
        return _mock_response(payload)

    server_client.post = AsyncMock(side_effect=post)
    return calls, reply


class TestCheckpointAcrossModelCalls:
    async def test_a_restored_activation_keeps_its_boundary_through_a_second_checkpoint(self) -> None:
        server, server_client = _make_agent(False)
        # A checkpoint caught the session's first activation before its model call.
        request = await _restored_session(server, activations=1, boundary=_STEP_ZERO)
        participant = server.checkpoint_participant
        controller = ParticipantControlPlane(participant, instance_name="agent", lease_grace_seconds=60)
        calls, reply = _held_model(server_client, _FINAL_RESPONSE)
        activation = asyncio.create_task(
            server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))
        )
        await _until(lambda: calls)
        # A second checkpoint while the restored activation waits on its model call.
        prepared = await controller.prepare(CheckpointRequest(**_checkpoint("c2")))
        [record] = await participant.export(None, checkpoint_id="c")
        await controller.resume(CheckpointRequest(**_checkpoint("c2")))
        reply.set()
        await asyncio.wait_for(activation, 5)

        assert prepared["phase"] == "prepared"
        assert record.boundary == _STEP_ZERO
        assert server._session_state(_SESSION_ID).activations == 1

    async def test_a_model_reply_that_arrives_after_prepare_is_held_at_the_boundary_before_the_call(
        self, tmp_path
    ) -> None:
        server, server_client = _make_agent(False)
        request = await _restored_session(server, activations=0, boundary=None)
        participant = server.checkpoint_participant
        controller = ParticipantControlPlane(participant, instance_name="agent", lease_grace_seconds=60)
        calls, reply = _held_model(server_client, _FINAL_RESPONSE)
        held = asyncio.Event()
        park = participant.park

        async def signalling_park(session) -> None:
            held.set()
            await park(session)

        participant.park = signalling_park
        activation = asyncio.create_task(
            server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))
        )
        await _until(lambda: calls)
        prepared = await controller.prepare(CheckpointRequest(**_checkpoint("c1")))
        # The model server delivered the reply before its own prepare; the agent reads it only now.
        reply.set()
        await asyncio.wait_for(held.wait(), 5)
        ready_with_the_reply = participant.ready()
        committed = await controller.commit(CommitRequest(**_checkpoint("c1", checkpoint_dir=str(tmp_path))))
        [record] = await participant.export(None, checkpoint_id="c")
        await controller.resume(CheckpointRequest(**_checkpoint("c1")))
        result = await asyncio.wait_for(activation, 5)

        assert prepared["phase"] == "prepared" and ready_with_the_reply
        assert committed["phase"] == "committed"
        # The boundary before the call: a restore calls the model again from there.
        assert record.boundary == _STEP_ZERO
        # After resume the activation continues with the reply it held.
        assert len(calls) == 1
        assert result.output[0].content[0].text == "cold"

    async def test_a_reply_whose_headers_arrived_before_prepare_and_whose_body_is_held_does_not_hold_up_prepare(
        self,
    ) -> None:
        server, server_client = _make_agent(False)
        request = await _restored_session(server, activations=0, boundary=None)
        participant = server.checkpoint_participant
        controller = ParticipantControlPlane(participant, instance_name="agent", lease_grace_seconds=60)
        # The model server prepared first: its gate sent the reply's headers and holds the body until it resumes.
        model_server_resumed = asyncio.Event()
        reading_body = asyncio.Event()

        async def read() -> bytes:
            reading_body.set()
            await model_server_resumed.wait()
            return json.dumps(_FINAL_RESPONSE).encode()

        reply = _mock_response()
        reply.read = AsyncMock(side_effect=read)
        server_client.post = AsyncMock(return_value=reply)
        activation = asyncio.create_task(
            server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))
        )
        await asyncio.wait_for(reading_body.wait(), 5)
        # The agent server prepares after the headers arrived, while the body is still held.
        prepared = await controller.prepare(CheckpointRequest(**_checkpoint("c1") | {"deadline_ts": time.time() + 1}))
        [record] = await participant.export(None, checkpoint_id="c")
        await controller.resume(CheckpointRequest(**_checkpoint("c1")))
        model_server_resumed.set()
        result = await asyncio.wait_for(activation, 5)

        assert prepared["phase"] == "prepared"
        # The boundary before the call: a restore calls the model again from there.
        assert record.boundary == _STEP_ZERO
        assert server_client.post.await_count == 1
        assert result.output[0].content[0].text == "cold"

    async def test_an_activation_already_completed_is_answered_with_its_reply_without_running_again(self) -> None:
        server, server_client = _make_agent(True)
        server_client.global_config_dict = {
            "observability_enabled": True,
            "checkpoint": {"enabled": True, "control_auth_token": "t"},
        }
        server_client.post = AsyncMock(
            side_effect=lambda **kwargs: _message_response(f"resp-{server_client.post.await_count}")
        )
        app = server.setup_webserver()
        seed = AgentSeedSessionRequest(
            agent_session_id=_SESSION_ID,
            episode_id=EpisodeId(rollout_id="rollout"),
            task_id=TaskId(taskset="example", task_id="0"),
        )
        path = "/ng-rollout/rollout/v1/responses"

        def activation(index: int) -> dict:
            return {"json": {"input": "q"}, "headers": {AGENT_ACTIVATION_HEADER: str(index)}}

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
            assert (await http.post("/v1/agent_sessions", json=seed.model_dump(mode="json"))).status_code == 200
            first = await http.post(path, **activation(1))
            state = server._session_state(_SESSION_ID)
            observations = state.observations.model_dump(mode="json")
            # The environment server was restored from a checkpoint taken before it received the reply.
            again = await http.post(path, **activation(1))
            calls_after_again = server_client.post.await_count
            unchanged = (state.observations.model_dump(mode="json"), state.activations) == (observations, 1)
            ahead = await http.post(path, **activation(3))
            second = await http.post(path, **activation(2))
            behind = await http.post(path, **activation(1))
            unnumbered = await http.post(path, json={"input": "q"})

        assert first.status_code == again.status_code == 200
        assert again.json() == first.json()
        assert calls_after_again == 1 and unchanged
        assert ahead.status_code == 409 and ahead.json()["error"]["code"] == "checkpoint_activation_out_of_order"
        assert second.status_code == 200 and second.json()["id"] == "resp-2"
        assert behind.status_code == 409 and behind.json()["error"]["code"] == "checkpoint_activation_out_of_order"
        # Without the header every invocation is a new activation, as before.
        assert unnumbered.status_code == 200 and unnumbered.json()["id"] == "resp-3"

    async def test_a_replayed_reply_carries_the_step_limit_event_without_running_again(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        tool_response = _mock_response(content='{"weather_description":"cold"}')
        monkeypatch.setattr(
            "responses_api_agents.simple_agent.app.http_request", AsyncMock(return_value=tool_response)
        )
        server, server_client = _make_agent(True)
        server.config.max_steps = 1
        server_client.global_config_dict = {
            "observability_enabled": True,
            "checkpoint": {"enabled": True, "control_auth_token": "t"},
        }
        server_client.post = AsyncMock(side_effect=lambda **kwargs: _mock_response(_TOOL_CALL_RESPONSE))
        app = server.setup_webserver()
        server.setup_exception_middleware(app)  # `run_webserver` installs it; it opens the failure log of a request
        seed = AgentSeedSessionRequest(
            agent_session_id=_SESSION_ID,
            episode_id=EpisodeId(rollout_id="rollout"),
            task_id=TaskId(taskset="example", task_id="0"),
            tool_accesses=[
                DirectHTTPToolAccess(name="weather.direct_http", required=True, base_url="http://resources:8000")
            ],
        )
        path = "/ng-rollout/rollout/v1/responses"
        weather_tool = {
            "type": "function",
            "name": "get_weather",
            "description": "",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            "strict": False,
        }
        activation = {
            "json": {"input": "q", "tools": [weather_tool]},
            "headers": {AGENT_ACTIVATION_HEADER: "1"},
        }

        def limits(reply) -> dict:
            report = FailureHeader.decode(reply.headers)
            events = report.events if report is not None else {}
            assert report is None or report.failure_id is None
            return {i: e.failure_kind for i, e in events.items() if e.operation == "scored_despite_failure"}

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
            await http.post("/v1/agent_sessions", json=seed.model_dump(mode="json"))
            first = await http.post(path, **activation)
            calls = server_client.post.await_count
            replayed = await http.post(path, **activation)
            # A checkpoint exported after the reply, restored into a new agent that was never run.
            exported = (await server.export_agent_sessions([_SESSION_ID], checkpoint_id="c"))[_SESSION_ID]
            session_cookies = dict(http.cookies)  # the caller's session cookie names the session after a restore

        restored, restored_client = _make_agent(True)
        restored_client.global_config_dict = server_client.global_config_dict
        restored_client.post = AsyncMock(side_effect=AssertionError("a restored reply must not run again"))
        restored_app = restored.setup_webserver()
        restored.setup_exception_middleware(restored_app)
        episode_id = EpisodeId(rollout_id="rollout")
        await restored.checkpoint_participant.install(
            [AgentSessionRecord(session_key=_SESSION_ID, episode_id=episode_id, session=exported, episode=None)],
            [episode_id],
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=restored_app), base_url="http://agent", cookies=session_cookies
        ) as http:
            # The replacement attempt calls under its own rollout path.
            replacement = EpisodeId(rollout_id="rollout", attempt=1).capture_key
            after_restore = await http.post(f"/ng-rollout/{replacement}/v1/responses", **activation)

        [(event_id, kind)] = limits(first).items()
        assert kind == "agent_limit"
        # Replaying adds no model or tool call and no new event: the one the first reply carried, under its own id.
        assert server_client.post.await_count == calls
        assert limits(replayed) == limits(after_restore) == {event_id: "agent_limit"}
        assert after_restore.json() == first.json()


@pytest.mark.parametrize("stage", ["verify", "return"])
async def test_a_legacy_run_restored_at_verify_or_return_still_reports_its_trajectory(stage: str) -> None:
    trajectory = TrajectoryRecord(task_id="0", rollout_id="0-0").model_dump(mode="json")
    closes: list[dict] = []

    async def post(*, url_path, **kwargs):
        if url_path == "/seed_session":
            return _mock_response(
                {},
                headers={
                    "x-ng-checkpoint-verify": "replay",
                    "x-ng-checkpoint-resources-session-id": "resources-session",
                },
            )
        if url_path.endswith("/v1/responses"):
            return _mock_response(_FINAL_RESPONSE | {"_ng_trajectory": trajectory})
        if url_path == "/close_session":
            closes.append(kwargs["json"])
            return _mock_response({})
        return _mock_response(kwargs["json"] | {"reward": 1.0})

    def run_request(attempt: int) -> SimpleAgentRunRequest:
        return SimpleAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": "question"},
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                ATTEMPT_INDEX_KEY_NAME: attempt,
            }
        )

    server, server_client = _make_agent(True)
    participant = AgentSessionParticipant(server)
    server._checkpoint_participant = participant
    server_client.post = AsyncMock(side_effect=post)
    boundaries: list[dict] = []
    record_boundary = participant.legacy_episodes.boundary

    async def recording(key: str, state: dict) -> None:
        boundaries.append(state)
        await record_boundary(key, state)

    participant.legacy_episodes.boundary = recording
    with RequestFailureLog.capture() as first:
        # An event the turn loop's reply carried into this request, for example a step limit.
        observe_scored_despite_failure(boundary="agent", failure_kind="agent_limit", failure_reason="cap")
        await server.run(MagicMock(cookies={}), run_request(0))
    [episode] = [state for state in boundaries if state["next"] == stage]
    [(event_id, _)] = first.report.events.items()
    assert list(episode[SAVED_FAILURE_REPORT_KEY]["events"]) == [event_id]
    assert episode["resources_session_id"] == "resources-session"

    restored, restored_client = _make_agent(True)
    restored_participant = AgentSessionParticipant(restored)
    restored._checkpoint_participant = restored_participant
    restored_client.post = AsyncMock(side_effect=post)
    await restored_participant.install(
        [
            AgentSessionRecord(
                session_key="run:0-0", episode_id=EpisodeId(rollout_id="0-0"), session={}, episode=episode
            )
        ],
        [EpisodeId(rollout_id="0-0")],
    )
    with RequestFailureLog.capture() as replacement:
        result = await restored.run(MagicMock(cookies={}), run_request(1))

    assert result.model_dump()["ng_trajectory"]["rollout_id"] == "0-0-a1"
    # The replacement observes the loop's event again, under its own id, and selects no failure.
    assert list(replacement.report.events) == [event_id] and replacement.report.failure_id is None
    assert [close["resources_session_id"] for close in closes] == ["resources-session", "resources-session"]
    assert [close["episode_id"]["attempt"] for close in closes] == [0, 1]


def _legacy_run_request(attempt: int) -> SimpleAgentRunRequest:
    return SimpleAgentRunRequest.model_validate(
        {
            "responses_create_params": {"input": "weather?"},
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            ATTEMPT_INDEX_KEY_NAME: attempt,
        }
    )


def _route_legacy_run(server: SimpleAgent, server_client: MagicMock, calls: list[str], after_turn_loop=None) -> None:
    """Answer a legacy /run's calls, sending its self-dispatch to ``server.responses``.

    The turn loop asks the model, calls one tool, and asks the model again.
    ``after_turn_loop`` runs once the self-dispatched activation has replied, before /run reads the reply.
    """
    model_calls = 0

    async def post(*, server_name, url_path, **kwargs):
        nonlocal model_calls
        calls.append(f"{server_name} {url_path}")
        if server_name == "model":
            model_calls += 1
            return _mock_response(_TOOL_CALL_RESPONSE if model_calls == 1 else _FINAL_RESPONSE)
        if url_path.endswith("/get_weather"):
            return _mock_response(content="cold")
        if url_path == "/seed_session":
            return _mock_response({})
        if url_path == "/close_session":
            return _mock_response({})
        if url_path == "/verify":
            return _mock_response(kwargs["json"] | {"reward": 1.0})
        request = MagicMock(
            path_params={"rollout_id": url_path.split("/")[2]},
            cookies=kwargs.get("cookies") or {},
            session={},
            headers=kwargs.get("headers") or {},
        )
        reply = await server.responses(request, Response(), kwargs["json"])
        payload = json.loads(reply.body) if isinstance(reply, JSONResponse) else reply.model_dump(mode="json")
        if after_turn_loop is not None:
            await after_turn_loop()
        return _mock_response(payload)

    server_client.post = AsyncMock(side_effect=post)


def _checkpoint_agent(
    agent_type: type[SimpleAgent] = SimpleAgent,
) -> tuple[SimpleAgent, MagicMock, ParticipantControlPlane]:
    server, server_client = _make_agent(False, agent_type)
    server._checkpoint_participant = AgentSessionParticipant(server)
    controller = ParticipantControlPlane(server.checkpoint_participant, instance_name="agent", lease_grace_seconds=60)
    return server, server_client, controller


async def test_a_restore_after_the_legacy_turn_loop_replied_gives_its_reply_without_running_it_again(
    tmp_path,
) -> None:
    """A checkpoint after the self-dispatched turn loop replied, before /run recorded its next boundary.

    The replacement /run continues at the loop step.
    It gets the loop's reply again, without calling the model or repeating the tool call.
    """
    server, server_client, controller = _checkpoint_agent()
    committed: list[dict] = []

    async def checkpoint() -> None:
        await controller.prepare(CheckpointRequest(**_checkpoint("c1")))
        committed.append(await controller.commit(CommitRequest(**_checkpoint("c1", checkpoint_dir=str(tmp_path)))))
        await controller.resume(CheckpointRequest(**_checkpoint("c1")))

    first_calls: list[str] = []
    _route_legacy_run(server, server_client, first_calls, after_turn_loop=checkpoint)
    first = await server.run(MagicMock(cookies={}), _legacy_run_request(0))

    restored, restored_client, restored_controller = _checkpoint_agent()
    scope = [EpisodeId(rollout_id="0-0")]
    await restored_controller.restore(
        RestoreRequest(**_checkpoint("r1", checkpoint_dir=str(tmp_path), episode_ids=scope))
    )
    await restored_controller.resume(CheckpointRequest(**_checkpoint("r1")))
    calls: list[str] = []
    _route_legacy_run(restored, restored_client, calls)
    result = await restored.run(MagicMock(cookies={}), _legacy_run_request(1))

    assert committed[0]["episode_ids"] == ["0-0"]
    assert (
        first_calls.count("model /ng-rollout/0-0/v1/responses") == 2
        and "resources /ng-rollout/0-0/get_weather" in first_calls
    )
    assert calls == ["simple /ng-rollout/0-0-a1/v1/responses", "resources /verify"]
    assert result.response.output == first.response.output and result.reward == 1.0


async def test_a_request_for_an_activation_still_running_waits_for_it_and_gets_its_reply() -> None:
    server, server_client = _make_agent(False)
    server_client.global_config_dict = {"checkpoint": {"enabled": True, "control_auth_token": "t"}}
    calls, reply = _held_model(server_client, _FINAL_RESPONSE)
    app = server.setup_webserver()
    seed = AgentSeedSessionRequest(
        agent_session_id=_SESSION_ID,
        episode_id=EpisodeId(rollout_id="rollout"),
        task_id=TaskId(taskset="example", task_id="0"),
    )
    index_reads: list[int] = []
    activation_index = server._activation_index

    def counting_activation_index(request):
        index_reads.append(1)
        return activation_index(request)

    server._activation_index = counting_activation_index
    path = "/ng-rollout/rollout/v1/responses"
    activation = {"json": {"input": "q"}, "headers": {AGENT_ACTIVATION_HEADER: "1"}}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
        assert (await http.post("/v1/agent_sessions", json=seed.model_dump(mode="json"))).status_code == 200
        first = asyncio.create_task(http.post(path, **activation))
        await _until(lambda: calls)
        # The environment server sends the same activation again, for example after its connection dropped.
        second = asyncio.create_task(http.post(path, **activation))
        await _until(lambda: len(index_reads) == 2)
        reply.set()
        first, second = await asyncio.wait_for(asyncio.gather(first, second), 5)

    assert first.status_code == 200, first.json()
    assert second.status_code == 200, second.json()
    assert second.json() == first.json()
    assert len(calls) == 1


@pytest.mark.parametrize("index", [1, 2])
async def test_a_request_on_the_replaced_attempt_s_path_is_refused_for_the_restored_session(index: int) -> None:
    """A harness of the crashed attempt calls the restored session with the replaced attempt's rollout prefix.

    Activation 1 already completed, so index 1 would replay its reply and index 2 would start a new activation.
    """
    server, server_client = _make_agent(False)
    request = await _restored_session(server, activations=1, boundary=None)
    server._session_state(_SESSION_ID).completed_reply = {"response": _FINAL_RESPONSE, "cookies": {}}
    server_client.post = AsyncMock(return_value=_mock_response(_FINAL_RESPONSE))
    request.path_params = {"rollout_id": "rollout"}
    request.headers = {AGENT_ACTIVATION_HEADER: str(index)}

    with pytest.raises(StaleAttemptError):
        await server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))

    assert server_client.post.await_count == 0
    assert server._session_state(_SESSION_ID).completed_activation == 1


@pytest.mark.parametrize("index", [None, 1, 2])
async def test_an_activation_without_a_rollout_prefix_is_refused_for_the_restored_session(index: int | None) -> None:
    """A harness of the crashed attempt calls the restored session with its cookie and no rollout prefix.

    The restore already rewrote the session's own episode to the replacement attempt,
    so the session cannot tell whose call this is.
    Activation 1 already completed, so index 1 would replay its reply and claim the session,
    and index 2 or no index would start a new activation.
    """
    server, server_client = _make_agent(False)
    request = await _restored_session(server, activations=1, boundary=None)
    participant = server.checkpoint_participant
    server._session_state(_SESSION_ID).completed_reply = {"response": _FINAL_RESPONSE, "cookies": {}}
    server_client.post = AsyncMock(return_value=_mock_response(_FINAL_RESPONSE))
    request.headers = {AGENT_ACTIVATION_HEADER: str(index)} if index is not None else {}
    body = NeMoGymResponseCreateParamsNonStreaming(input="q")

    request.path_params = {}
    with pytest.raises(RolloutIdRequiredError):
        await server.responses(request, Response(), body)
    pending_after_unprefixed = [episode.capture_key for episode in await participant.unclaimed()]
    request.path_params = {"rollout_id": "rollout"}
    with pytest.raises(StaleAttemptError):
        await server.responses(request, Response(), body)
    model_calls_after_refusals = server_client.post.await_count
    completed_after_refusals = server._session_state(_SESSION_ID).completed_activation
    # The replacement attempt's own call still continues the session.
    request.path_params = {"rollout_id": "rollout-a1"}
    reply = await server.responses(request, Response(), body)

    assert pending_after_unprefixed == ["rollout-a1"]
    assert model_calls_after_refusals == 0 and completed_after_refusals == 1
    assert await participant.unclaimed() == []
    if index == 1:
        assert json.loads(reply.body)["id"] == _FINAL_RESPONSE["id"] and server_client.post.await_count == 0
    else:
        assert reply.id == _FINAL_RESPONSE["id"] and server_client.post.await_count == 1


@pytest.mark.parametrize("checkpointing", [True, False])
async def test_an_activation_without_a_rollout_prefix_is_refused_only_with_checkpointing(checkpointing: bool) -> None:
    """A session seeded in this process takes no unprefixed activation while checkpointing is on.

    Without checkpointing nothing records attempts, so the session's cookie alone still activates it.
    """
    server, server_client = _make_agent(False)
    if checkpointing:
        server_client.global_config_dict = {"checkpoint": {"enabled": True, "control_auth_token": "t"}}
    server_client.post = AsyncMock(side_effect=lambda **kwargs: _mock_response(_FINAL_RESPONSE))
    app = server.setup_webserver()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
        await _seeded_session(http)
        unprefixed = await http.post("/v1/responses", json={"input": "q"}, headers={AGENT_ACTIVATION_HEADER: "1"})
        model_calls_after_unprefixed = server_client.post.await_count
        prefixed = await http.post(
            "/ng-rollout/rollout/v1/responses", json={"input": "q"}, headers={AGENT_ACTIVATION_HEADER: "1"}
        )

    assert prefixed.status_code == 200, prefixed.json()
    if checkpointing:
        assert unprefixed.status_code == 400 and unprefixed.json()["error"]["code"] == "checkpoint_rollout_id_required"
        # The refused call started nothing, so the prefixed call is still activation 1.
        assert model_calls_after_unprefixed == 0 and server_client.post.await_count == 1
    else:
        assert unprefixed.status_code == 200 and model_calls_after_unprefixed == 1


class _RestartOnlySimpleAgent(SimpleAgent):
    """Simple Agent as an agent without session hooks would be installed: restart-only."""

    checkpoint_mode = "restart_only"


@pytest.mark.parametrize("agent_type", [SimpleAgent, _RestartOnlySimpleAgent])
async def test_a_direct_responses_call_is_a_restart_and_one_without_a_rollout_is_refused(
    agent_type: type[SimpleAgent], tmp_path
) -> None:
    """A /v1/responses call with neither an agent session nor a legacy /run, on both kinds of agent."""
    server, server_client = _make_agent(False, agent_type)
    server_client.global_config_dict = {"checkpoint": {"enabled": True, "control_auth_token": "t"}}
    calls, _ = _held_model(server_client, _FINAL_RESPONSE)
    app = server.setup_webserver()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agent", headers={"Authorization": "Bearer t"}
    ) as http:
        direct = asyncio.create_task(http.post("/ng-rollout/direct-1/v1/responses", json={"input": "q"}))
        await _until(lambda: calls)
        prepared = await http.post("/ng-control/v1/checkpoint/prepare", json=_checkpoint("c1"))
        unattributed = await asyncio.wait_for(http.post("/v1/responses", json={"input": "q"}), 5)
        refused = await http.post(
            "/ng-control/v1/checkpoint/commit",
            json=_checkpoint("c1", checkpoint_dir=str(tmp_path), episode_ids=[{"rollout_id": "direct-1"}]),
        )
        await http.post("/ng-control/v1/checkpoint/resume", json=_checkpoint("c1"))
        retired = await http.post(
            "/ng-control/v1/checkpoint/retire", json=_checkpoint("retire", episode_ids=[{"rollout_id": "direct-1"}])
        )
        # The retire replied after the call it retired had stopped.
        stopped = direct.done()

    assert prepared.json()["phase"] == "prepared"
    assert prepared.json()["report"]["restarts"] == ["direct-1"] and prepared.json()["report"]["blockers"] == []
    assert unattributed.status_code == 400 and unattributed.json()["error"]["code"] == "checkpoint_rollout_id_required"
    assert refused.json()["error"]["code"] == "checkpoint_restart_in_scope"
    assert retired.status_code == 200 and stopped
    assert len(calls) == 1


async def test_an_activation_without_an_index_keeps_no_reply() -> None:
    """Only a caller that sends the activation index can ask for a reply again, so no other reply is kept."""
    server, server_client = _make_agent(False)
    request = await _restored_session(server, activations=0, boundary=None)
    server_client.post = AsyncMock(return_value=_message_response("resp-1"))

    await server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))

    state = server._session_state(_SESSION_ID)
    assert state.completed_activation == 1 and state.completed_reply is None


async def test_a_restored_session_answered_with_its_reply_survives_a_commit_that_leaves_its_episode_out(
    tmp_path,
) -> None:
    """The replayed reply claims the restored session for the live episode, so a commit no longer releases it."""
    server, server_client = _make_agent(False)
    request = await _restored_session(server, activations=1, boundary=None)
    participant = server.checkpoint_participant
    controller = ParticipantControlPlane(participant, instance_name="agent", lease_grace_seconds=60)
    server._session_state(_SESSION_ID).completed_reply = {"response": _FINAL_RESPONSE, "cookies": {}}
    server_client.post = AsyncMock(return_value=_mock_response(_FINAL_RESPONSE))
    request.headers = {AGENT_ACTIVATION_HEADER: "1"}

    reply = await server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))
    pending = await participant.unclaimed()
    # Another participant reports the episode as a restart, so the commit leaves it out.
    await controller.prepare(CheckpointRequest(**_checkpoint("c1")))
    await controller.commit(CommitRequest(**_checkpoint("c1", checkpoint_dir=str(tmp_path), episode_ids=[])))
    await controller.resume(CheckpointRequest(**_checkpoint("c1")))

    assert json.loads(reply.body)["id"] == _FINAL_RESPONSE["id"]
    assert pending == []
    assert server._session_state(_SESSION_ID) is not None and participant.has_session(_SESSION_ID)
    assert server_client.post.await_count == 0


class _SlowCloseAgent(SimpleAgent):
    """A Simple Agent whose close hook awaits, as one that stops a sandbox does."""

    closing: Any = None
    release: Any = None
    events: Any = None

    async def _close_agent_session_state(self, state):
        self.events.append("cleanup")
        self.closing.set()
        await self.release.wait()
        return await super()._close_agent_session_state(state)


def _slow_close_agent() -> tuple[_SlowCloseAgent, MagicMock]:
    server, server_client = _make_agent(False, _SlowCloseAgent)
    server.closing, server.release, server.events = asyncio.Event(), asyncio.Event(), []
    return server, server_client


def _close(server: SimpleAgent):
    request = MagicMock(session={AGENT_SESSION_COOKIE_KEY: _SESSION_ID})
    body = AgentCloseSessionRequest(
        agent_session_id=_SESSION_ID, episode_id=EpisodeId(rollout_id="rollout", attempt=1)
    )
    return server.close_agent_session(request, body)


async def test_a_close_that_arrives_after_prepare_waits_for_resume_and_the_commit_exports_its_session(
    tmp_path,
) -> None:
    server, _ = _slow_close_agent()
    await _restored_session(server, activations=1, boundary=None)
    participant = server.checkpoint_participant
    controller = ParticipantControlPlane(participant, instance_name="agent", lease_grace_seconds=60)

    prepared = await controller.prepare(CheckpointRequest(**_checkpoint("c1")))
    closing = asyncio.create_task(_close(server))
    await _until(lambda: server._session_records[_SESSION_ID].lock.locked())
    committed = await controller.commit(CommitRequest(**_checkpoint("c1", checkpoint_dir=str(tmp_path))))
    closed_before_resume = closing.done() or server.closing.is_set()
    await controller.resume(CheckpointRequest(**_checkpoint("c1")))
    server.release.set()
    closed = await asyncio.wait_for(closing, 5)

    assert prepared["phase"] == "prepared"
    assert committed["episode_ids"] == ["rollout-a1"]
    assert not closed_before_resume
    assert closed.agent_session_id == _SESSION_ID and not participant.has_session(_SESSION_ID)


def _model_that_unwinds_slowly(server_client: MagicMock, events: list[str]) -> tuple[asyncio.Event, asyncio.Event]:
    """A model call that returns a tool call once ``reply`` is set, and whose cancellation waits for ``unwound``."""
    reply, unwound = asyncio.Event(), asyncio.Event()

    async def post(*, server_name, url_path, **kwargs):
        events.append(f"{server_name} {url_path}")
        if server_name != "model":
            return _mock_response(content="cold")
        try:
            await reply.wait()
        except asyncio.CancelledError:
            await unwound.wait()
            raise
        return _mock_response(_TOOL_CALL_RESPONSE)

    server_client.post = AsyncMock(side_effect=post)
    return reply, unwound


async def test_a_close_stops_the_activation_before_its_cleanup_starts() -> None:
    server, server_client = _slow_close_agent()
    request = await _restored_session(server, activations=0, boundary=None)
    reply, unwound = _model_that_unwinds_slowly(server_client, server.events)
    activation = asyncio.create_task(
        server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))
    )
    await _until(lambda: server.events)

    closing = asyncio.create_task(_close(server))
    await _until(lambda: server.closing.is_set() or activation.cancelling())
    # The model replies now: an activation still running would go on to call the tool.
    reply.set()
    unwound.set()
    await asyncio.wait([activation], timeout=5)
    server.release.set()
    await asyncio.wait_for(closing, 5)

    assert activation.cancelled()
    assert server.events == ["model /ng-rollout/rollout-a1/v1/responses", "cleanup"]


async def test_a_close_cancelled_while_it_stops_the_activation_runs_the_cleanup_once_when_retried() -> None:
    server, server_client = _slow_close_agent()
    server.release.set()
    request = await _restored_session(server, activations=0, boundary=None)
    _, unwound = _model_that_unwinds_slowly(server_client, server.events)
    activation = asyncio.create_task(
        server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))
    )
    await _until(lambda: server.events)

    # The caller disconnects while the close waits for the activation to stop.
    first = asyncio.create_task(_close(server))
    await _until(lambda: activation.cancelling())
    first.cancel()
    await asyncio.wait([first])
    unwound.set()
    await asyncio.wait([activation], timeout=5)
    closed = await asyncio.wait_for(_close(server), 5)

    assert first.cancelled() and activation.cancelled()
    assert closed.agent_session_id == _SESSION_ID
    assert server.events.count("cleanup") == 1


async def test_a_retire_that_releases_a_session_while_its_close_waits_leaves_no_fence_behind(
    monkeypatch: MonkeyPatch,
) -> None:
    server, server_client = _make_agent(False)
    request = await _restored_session(server, activations=0, boundary=None)
    participant = server.checkpoint_participant
    events: list[str] = []
    _, unwound = _model_that_unwinds_slowly(server_client, events)
    activation = asyncio.create_task(
        server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="q"))
    )
    await _until(lambda: events)
    attempt = EpisodeId(rollout_id="rollout", attempt=1)
    await participant.mark_retired([attempt])
    retiring = asyncio.create_task(participant.retire(attempt))
    await _until(lambda: activation.cancelling())
    closing = asyncio.create_task(_close(server))
    await _until(lambda: server._session_records[_SESSION_ID].lock.locked())
    unwound.set()
    await asyncio.wait([activation, retiring, closing], timeout=5)

    # Long after the receipt would have expired, an unrelated seed sweeps the expired receipts.
    later = time.monotonic() + 3600
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: later)
    other = AgentSeedSessionRequest(
        agent_session_id="other-session",
        episode_id=EpisodeId(rollout_id="other"),
        task_id=TaskId(taskset="example", task_id="1"),
    )
    seeded = await server.seed_agent_session(MagicMock(session={}), other, Response())

    assert retiring.done() and retiring.exception() is None
    assert isinstance(closing.exception(), StaleAttemptError)
    assert _SESSION_ID not in server._session_records and _SESSION_ID not in server._fenced_session_records
    assert seeded.agent_session_id == "other-session"


_RESTORED_ATTEMPT = EpisodeId(rollout_id="rollout", attempt=1)


async def test_an_environment_episode_s_cleanup_close_finishes_before_the_agent_stage_of_prepare(tmp_path) -> None:
    """Prepare runs environment servers first, and a finishing episode blocks them until its cleanup ends.

    So the cleanup's agent close always reaches an agent whose admission is still open.
    """
    server, _ = _slow_close_agent()
    await _restored_session(server, activations=1, boundary=None)
    agent = ParticipantControlPlane(server.checkpoint_participant, instance_name="agent", lease_grace_seconds=60)
    environment = EnvironmentParticipant(mode="exported")
    environment_plane = ParticipantControlPlane(environment, instance_name="env", lease_grace_seconds=60)
    environment.begin(_RESTORED_ATTEMPT, {"task": 0}, None)
    await environment.boundary(_RESTORED_ATTEMPT, {"next": "return"})

    async def final_cleanup() -> None:
        environment.finishing(_RESTORED_ATTEMPT)
        await _close(server)
        await environment.end(_RESTORED_ATTEMPT)

    cleanup = asyncio.create_task(final_cleanup())
    await _until(lambda: server.closing.is_set())
    environment_prepare = asyncio.create_task(environment_plane.prepare(CheckpointRequest(**_checkpoint("c1"))))
    await _until(lambda: environment.steps.closed)
    # The finishing episode blocks the environment server, so prepare cannot reach the agent stage.
    environment_waited = not environment.ready() and not environment_prepare.done()
    server.release.set()
    prepared_environment = await asyncio.wait_for(environment_prepare, 5)
    closed_before_agent_stage = cleanup.done()
    prepared_agent = await asyncio.wait_for(agent.prepare(CheckpointRequest(**_checkpoint("c1"))), 5)

    assert environment_waited and closed_before_agent_stage
    assert prepared_environment["phase"] == prepared_agent["phase"] == "prepared"


async def test_a_cleanup_close_of_a_parked_episode_after_the_agent_stage_waits_without_holding_up_prepare(
    tmp_path,
) -> None:
    """An environment episode cancelled while parked, for example by a client disconnect, closes its agent session.

    The environment still exports the episode at its boundary until it ends, so the agent must export the session.
    """
    server, _ = _slow_close_agent()
    server.release.set()
    await _restored_session(server, activations=1, boundary=None)
    agent = ParticipantControlPlane(server.checkpoint_participant, instance_name="agent", lease_grace_seconds=60)
    environment = EnvironmentParticipant(mode="exported")
    environment_plane = ParticipantControlPlane(environment, instance_name="env", lease_grace_seconds=60)
    environment.begin(_RESTORED_ATTEMPT, {"task": 0}, None)
    await environment.boundary(_RESTORED_ATTEMPT, {"next": "close_agent"})

    async def episode() -> None:
        try:
            await environment.boundary(_RESTORED_ATTEMPT, {"next": "close_agent"})
        finally:
            environment.finishing(_RESTORED_ATTEMPT)
            await _close(server)
            await environment.end(_RESTORED_ATTEMPT)

    await environment_plane.prepare(CheckpointRequest(**_checkpoint("c1")))
    running = asyncio.create_task(episode())
    await _until(lambda: environment.steps.blocker_count() == 0 and not running.done())
    prepared_agent = await asyncio.wait_for(agent.prepare(CheckpointRequest(**_checkpoint("c1"))), 5)
    running.cancel()
    await _until(lambda: server._session_records[_SESSION_ID].lock.locked())
    still_ready = server.checkpoint_participant.ready() and environment.ready()
    environment_records = environment.export_records(None)
    agent_committed = await agent.commit(CommitRequest(**_checkpoint("c1", checkpoint_dir=str(tmp_path))))
    await agent.resume(CheckpointRequest(**_checkpoint("c1")))
    await environment_plane.resume(CheckpointRequest(**_checkpoint("c1")))
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, 5)

    assert prepared_agent["phase"] == "prepared" and still_ready
    assert [record.episode_id for record in environment_records] == [_RESTORED_ATTEMPT]
    assert agent_committed["episode_ids"] == ["rollout-a1"]
    assert server.events == ["cleanup"]


def _observed_checkpoint_agent() -> tuple[SimpleAgent, MagicMock, Any]:
    """A Simple Agent with checkpointing and observability on, whose model answers every call at once."""
    server, server_client = _make_agent(True)
    server_client.global_config_dict = {
        "observability_enabled": True,
        "checkpoint": {"enabled": True, "control_auth_token": "t"},
    }
    server_client.post = AsyncMock(side_effect=lambda **kwargs: _mock_response(_FINAL_RESPONSE))
    return server, server_client, server.setup_webserver()


async def _seeded_session(http: httpx.AsyncClient) -> None:
    seed = AgentSeedSessionRequest(
        agent_session_id=_SESSION_ID,
        episode_id=EpisodeId(rollout_id="rollout"),
        task_id=TaskId(taskset="example", task_id="0"),
    )
    assert (await http.post("/v1/agent_sessions", json=seed.model_dump(mode="json"))).status_code == 200


async def test_an_indexed_session_reply_and_its_replay_carry_no_trajectory_and_neither_does_the_export() -> None:
    """The session's evidence comes back at close, so the reply a checkpoint keeps holds no second copy of it."""
    server, _, app = _observed_checkpoint_agent()
    path = "/ng-rollout/rollout/v1/responses"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
        await _seeded_session(http)
        original = await http.post(path, json={"input": "q"}, headers={AGENT_ACTIVATION_HEADER: "1"})
        replayed = await http.post(path, json={"input": "q"}, headers={AGENT_ACTIVATION_HEADER: "1"})
        # A caller that sends no index, such as the UserSim environment server, still reads the trajectory.
        unindexed = await http.post(path, json={"input": "q"})
    exported = await server.export_agent_sessions([_SESSION_ID], checkpoint_id="c")

    assert original.status_code == 200 and "_ng_trajectory" not in original.json()
    assert replayed.content == original.content
    assert "_ng_trajectory" not in json.dumps(exported)
    # The evidence is still there, for the close to return.
    assert [record.invocation_id for record in server._session_state(_SESSION_ID).observations.records] == [
        "root",
        "activation-2",
    ]
    assert unindexed.json()["_ng_trajectory"]["rollout_id"] == "rollout"


async def test_an_indexed_reply_is_kept_unserialized_until_a_replay_or_an_export_needs_it() -> None:
    server, _, app = _observed_checkpoint_agent()
    path = "/ng-rollout/rollout/v1/responses"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
        await _seeded_session(http)
        original = await http.post(path, json={"input": "q"}, headers={AGENT_ACTIVATION_HEADER: "1"})
        kept = server._session_state(_SESSION_ID).completed_reply["response"]
        replayed = await http.post(path, json={"input": "q"}, headers={AGENT_ACTIVATION_HEADER: "1"})
    exported = (await server.export_agent_sessions([_SESSION_ID], checkpoint_id="c"))[_SESSION_ID]["completed_reply"]

    # The normal path keeps the response object; nothing is dumped until a replay or an export.
    assert isinstance(kept, NeMoGymResponse)
    assert replayed.content == original.content
    assert exported["response"] == original.json() == kept.model_dump(mode="json")


async def test_a_checkpoint_of_a_legacy_run_parked_at_verify_holds_its_reply_once_and_a_restore_still_replies(
    tmp_path,
) -> None:
    """The verify boundary holds the turn loop's reply, so the session no longer exports its own copy."""
    verifying, release = asyncio.Event(), asyncio.Event()

    def route(server: SimpleAgent, server_client: MagicMock) -> None:
        calls: list[str] = []
        _route_legacy_run(server, server_client, calls)
        answer = server_client.post.side_effect

        async def post(*, server_name, url_path, **kwargs):
            if url_path == "/seed_session":
                reply = _mock_response({})
                # A replayable verification, which a checkpoint does not wait for.
                reply.headers = {"x-ng-checkpoint-verify": "replay"}
                return reply
            if url_path == "/verify":
                verifying.set()
                await release.wait()
            return await answer(server_name=server_name, url_path=url_path, **kwargs)

        server_client.post = AsyncMock(side_effect=post)

    def observed_agent() -> tuple[SimpleAgent, MagicMock, ParticipantControlPlane]:
        server, server_client = _make_agent(True)
        server._checkpoint_participant = AgentSessionParticipant(server)
        controller = ParticipantControlPlane(
            server.checkpoint_participant, instance_name="agent", lease_grace_seconds=60
        )
        route(server, server_client)
        return server, server_client, controller

    server, _, controller = observed_agent()
    running = asyncio.create_task(server.run(MagicMock(cookies={}), _legacy_run_request(0)))
    await asyncio.wait_for(verifying.wait(), 5)
    await controller.prepare(CheckpointRequest(**_checkpoint("c1")))
    await controller.commit(CommitRequest(**_checkpoint("c1", checkpoint_dir=str(tmp_path))))
    [path] = (tmp_path / "gym" / "agent").glob("**/records-*.jsonl")
    [record] = [json.loads(line) for line in path.read_text().splitlines()]
    await controller.resume(CheckpointRequest(**_checkpoint("c1")))
    release.set()
    first = await running

    restored, _, restored_controller = observed_agent()
    scope = [EpisodeId(rollout_id="0-0")]
    await restored_controller.restore(
        RestoreRequest(**_checkpoint("r1", checkpoint_dir=str(tmp_path), episode_ids=scope))
    )
    await restored_controller.resume(CheckpointRequest(**_checkpoint("r1")))
    result = await restored.run(MagicMock(cookies={}), _legacy_run_request(1))

    assert record["episode"]["next"] == "verify"
    assert record["session"] == {}
    assert json.dumps(record).count('"_ng_trajectory"') == 1
    assert result.response.output == first.response.output and result.reward == 1.0
    assert result.model_dump()["ng_trajectory"]["rollout_id"] == "0-0-a1"


class _WeatherResources(SimpleResourcesServer):
    """A resources server that exports a per-session count of the tool calls it served."""

    checkpoint_mode: ClassVar[str] = "exported"
    calls: dict[str, int] = {}

    def setup_webserver(self) -> Any:
        app = super().setup_webserver()
        app.post("/get_weather")(self.get_weather)
        return app

    async def seed_session(self, request: Request, body: BaseSeedSessionRequest) -> BaseSeedSessionResponse:
        self.calls.setdefault(request.session[SESSION_ID_KEY], 0)
        return BaseSeedSessionResponse()

    async def get_weather(self, request: Request) -> dict:
        self.calls[request.session[SESSION_ID_KEY]] += 1
        return {"weather": "cold"}

    async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
        return BaseVerifyResponse(**body.model_dump(), reward=1.0)

    async def export_session_states(self, session_ids: list[str], *, checkpoint_id: str) -> dict:
        return {session_id: self.calls[session_id] for session_id in session_ids if session_id in self.calls}

    async def restore_session_states(self, states: dict) -> None:
        self.calls.update(states)

    async def retire_session_state(self, session_id: str) -> None:
        self.calls.pop(session_id, None)


def _weather_resources() -> tuple[_WeatherResources, httpx.AsyncClient]:
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = OmegaConf.create({"checkpoint": {"enabled": True, "control_auth_token": "t"}})
    config = BaseResourcesServerConfig(host="", port=0, entrypoint="", name="weather")
    server = _WeatherResources(config=config, server_client=server_client, calls={})
    app = server.setup_webserver()
    return server, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://resources:8000")


_RESOURCES_AUTH = {"authorization": "Bearer t"}


async def test_a_restored_session_s_direct_http_tool_calls_reach_the_restored_resources_session(
    monkeypatch: MonkeyPatch, tmp_path
) -> None:
    """A continuation through Simple Agent whose tool call reaches the restored session under the replacement's prefix.

    The grant still names the attempt that seeded the session, which the restore replaced.
    """
    resources, client = _weather_resources()
    async with client:
        await client.post("/ng-rollout/rollout/seed_session", json={})
        await client.post("/ng-rollout/rollout/get_weather", json={})
        cookies = dict(client.cookies)
        await client.post("/ng-control/v1/checkpoint/prepare", json=_checkpoint("c1"), headers=_RESOURCES_AUTH)
        await client.post(
            "/ng-control/v1/checkpoint/commit",
            json=_checkpoint("c1", checkpoint_dir=str(tmp_path)),
            headers=_RESOURCES_AUTH,
        )

    restored_resources, fresh = _weather_resources()
    server, server_client = _make_agent(False)
    participant = AgentSessionParticipant(server)
    server._checkpoint_participant = participant
    grant = DirectHTTPToolAccess(
        name="weather.direct_http",
        required=True,
        base_url="http://resources:8000/ng-rollout/rollout",
        cookies=cookies,
    )
    seed = AgentSeedSessionRequest(
        agent_session_id=_SESSION_ID,
        episode_id=EpisodeId(rollout_id="rollout"),
        task_id=TaskId(taskset="example", task_id="0"),
        tool_accesses=[grant],
    )
    session = {
        "request": seed.model_dump(mode="json"),
        "resources_cookies": cookies,
        "observations": None,
        "activations": 0,
        "completed_activation": 0,
        "completed_reply": None,
    }
    await participant.install(
        [AgentSessionRecord(session_key=_SESSION_ID, episode_id=EpisodeId(rollout_id="rollout"), session=session)],
        [EpisodeId(rollout_id="rollout")],
    )
    await participant.open_admission()
    server_client.post = AsyncMock(side_effect=[_mock_response(_TOOL_CALL_RESPONSE), _mock_response(_FINAL_RESPONSE)])
    paths: list[str] = []

    async def resources_request(*, method: str, url: str, json: Any, cookies: Any, headers: Any, _internal: bool):
        path = url.removeprefix("http://resources:8000")
        paths.append(path)
        fresh.cookies.clear()
        fresh.cookies.update(cookies or {})
        reply = await fresh.request(method, path, json=json, headers=headers)
        response = MagicMock(status=reply.status_code, cookies={})
        response.content.read = AsyncMock(return_value=reply.content)
        return response

    monkeypatch.setattr("responses_api_agents.simple_agent.app.http_request", resources_request)
    async with fresh:
        await fresh.post(
            "/ng-control/v1/checkpoint/restore",
            json=_checkpoint("r1", checkpoint_dir=str(tmp_path), episode_ids=[{"rollout_id": "rollout"}]),
            headers=_RESOURCES_AUTH,
        )
        await fresh.post("/ng-control/v1/checkpoint/resume", json=_checkpoint("r1"), headers=_RESOURCES_AUTH)
        request = MagicMock(cookies={}, session={AGENT_SESSION_COOKIE_KEY: _SESSION_ID}, headers={})
        request.path_params = {"rollout_id": "rollout-a1"}
        await server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="weather?"))

    assert paths == ["/ng-rollout/rollout-a1/get_weather"]
    # The restored count of one, and the replacement's call.
    assert list(restored_resources.calls.values()) == [2]


@pytest.mark.parametrize("resources_verify_step_type, closes", [("replay", True), ("wait", False)])
@pytest.mark.parametrize("resources_session_id", [None, "resources-session"])
async def test_a_legacy_run_closes_its_resources_session_after_a_verification_a_checkpoint_does_not_wait_for(
    resources_verify_step_type: str, closes: bool, resources_session_id: str | None
) -> None:
    server, server_client = _make_agent(False)
    server._checkpoint_participant = AgentSessionParticipant(server)
    calls: list[tuple[str, dict]] = []

    async def post(*, url_path, **kwargs):
        calls.append((url_path, kwargs))
        if url_path == "/seed_session":
            response = _mock_response({})
            response.headers = {"x-ng-checkpoint-verify": resources_verify_step_type}
            if resources_session_id is not None:
                response.headers["x-ng-checkpoint-resources-session-id"] = resources_session_id
            response.cookies = {"session": MagicMock(value="resources-cookie")}
            return response
        if url_path.endswith("/v1/responses"):
            # The turn loop hands the resources cookie back to /run.
            response = _mock_response(_FINAL_RESPONSE)
            response.cookies = {"session": MagicMock(value="resources-cookie")}
            return response
        if url_path == "/close_session":
            return _mock_response({"resources_session_id": kwargs["json"]["resources_session_id"]})
        return _mock_response(kwargs["json"] | {"reward": 1.0})

    server_client.post = AsyncMock(side_effect=post)

    result = await server.run(MagicMock(cookies={}), _legacy_run_request(0))

    [verify] = [kwargs for path, kwargs in calls if path == "/verify"]
    closes_seen = [kwargs for path, kwargs in calls if path == "/close_session"]
    assert result.reward == 1.0
    # The resources server keeps a session whose caller says it closes it, so a restore can verify again.
    assert verify["headers"] == ({"x-ng-checkpoint-close-follows": "1"} if closes else {})
    if closes:
        [close] = closes_seen
        assert close["cookies"] == {"session": "resources-cookie"}
        assert close["json"]["episode_id"] == {"rollout_id": "0-0", "attempt": 0}
        assert close["json"]["resources_session_id"] == (resources_session_id or "run:0-0")
        assert [path for path, _ in calls][-1] == "/close_session"
    else:
        assert closes_seen == []


async def test_a_skip_verification_run_parks_at_its_return_boundary_until_resume(tmp_path) -> None:
    """With ``skip_verification``, prepare can finish while the self-dispatched turn loop's reply is on its way back.

    The /run then parks at a return boundary that holds the configured reward instead of finishing,
    so the commit still holds its episode until resume.
    A restore from that commit returns the reward without running the model or the tool loop again.
    """

    def skipping_agent() -> tuple[SimpleAgent, MagicMock, ParticipantControlPlane]:
        server, server_client, controller = _checkpoint_agent()
        server.config.skip_verification = True
        server.config.skip_verification_reward = 0.25
        return server, server_client, controller

    server, server_client, controller = skipping_agent()
    participant = server.checkpoint_participant
    prepared: list[dict] = []

    async def checkpoint() -> None:
        # The turn loop has replied, and its reply has not reached /run yet.
        prepared.append(await controller.prepare(CheckpointRequest(**_checkpoint("c1"))))

    first_calls: list[str] = []
    _route_legacy_run(server, server_client, first_calls, after_turn_loop=checkpoint)
    running = asyncio.create_task(server.run(MagicMock(cookies={}), _legacy_run_request(0)))

    def parked_at_return() -> bool:
        return (participant.legacy_episodes.exported().get("run:0-0") or {}).get("next") == "return"

    await _until(lambda: running.done() or parked_at_return())
    assert prepared[0]["phase"] == "prepared"
    # Parked, so its legacy session is still exported.
    assert not running.done() and participant.has_session("run:0-0")
    commit = await controller.commit(
        CommitRequest(**_checkpoint("c1", checkpoint_dir=str(tmp_path), episode_ids=[{"rollout_id": "0-0"}]))
    )
    [path] = (tmp_path / "gym" / "agent").glob("**/records-*.jsonl")
    [record] = [json.loads(line) for line in path.read_text().splitlines()]
    await controller.resume(CheckpointRequest(**_checkpoint("c1")))
    first = await running

    restored, restored_client, restored_controller = skipping_agent()
    scope = [EpisodeId(rollout_id="0-0")]
    await restored_controller.restore(
        RestoreRequest(**_checkpoint("r1", checkpoint_dir=str(tmp_path), episode_ids=scope))
    )
    await restored_controller.resume(CheckpointRequest(**_checkpoint("r1")))
    calls: list[str] = []
    _route_legacy_run(restored, restored_client, calls)
    result = await restored.run(MagicMock(cookies={}), _legacy_run_request(1))

    assert commit["episode_ids"] == ["0-0"]
    assert record["episode"]["next"] == "return" and record["episode"]["result"]["reward"] == 0.25
    assert first.reward == 0.25 and first.verification_skipped
    assert "resources /verify" not in first_calls
    assert "resources /close_session" in first_calls
    # Restored at its return step: no seed, model call, tool call, or verification runs again; only closes the session.
    assert calls == ["resources /close_session"]
    assert result.reward == 0.25 and result.response.output == first.response.output


_ATTEMPTS = {
    # (failure_reason, exception type, HTTP status) as the policy model server's client records each outcome.
    "response_timeout": (MODEL_RESPONSE_TIMEOUT_REASON, "TimeoutError", None),
    "connect_timeout": ("Model request transport failed", "TimeoutError", None),
    "connection_timeout_error": (
        "Model request transport failed",
        "aiohttp.client_exceptions.ConnectionTimeoutError",
        None,
    ),
    "refused": ("Model request transport failed", "aiohttp.client_exceptions.ClientConnectorError", None),
    "http_500": ("HTTP 500 from the model server", None, 500),
}


def _model_attempt(
    outcome: str, *, operation_id: str = "final-call", queue: tuple[int, int] | None = None
) -> FailureEvent:
    """One failed attempt of the model call ``operation_id`` as the policy model server's client reports it."""
    reason, exception_type, http_status = _ATTEMPTS[outcome]
    return FailureEvent(
        boundary=FailureBoundary.MODEL,
        failure_kind=MODEL_REQUEST_ERROR,
        failure_reason=reason,
        operation="model_request",
        operation_id=operation_id,
        http_status=http_status,
        attempt_id=uuid4().hex,
        details=ModelFailureDetails(
            request_upload_complete=True if outcome == "response_timeout" else None,
            server_requests_waiting=queue[0] if queue is not None else None,
            server_requests_running=queue[1] if queue is not None else None,
        ),
        foreign_error=SdkErrorDetails(exception_type=exception_type, message="") if exception_type else None,
    )


def _policy_report(attempts: list[FailureEvent], *, ended_on: FailureEvent | None = None) -> FailureReport:
    """The policy model server's reply report: every observed attempt, and the attempt its failure ended on."""
    return FailureReport(
        failure_id=ended_on.event_id if ended_on is not None else None,
        events={event.event_id: event for event in attempts},
    )


def _timed_out_report(*queues: tuple[int, int] | None) -> FailureReport:
    """Three timed-out attempts of the final call; ``queues`` gives each attempt's server queue reading."""
    attempts = [_model_attempt("response_timeout", queue=queue) for queue in (queues or (None, None, None))]
    return _policy_report(attempts, ended_on=attempts[-1])


def _failed_reply(report: FailureReport) -> MagicMock:
    """A 500 reply from another Gym server whose failure report travels in its header, as on the wire."""
    request_info = SimpleNamespace(url="http://server", method="POST", headers={}, real_url="http://server")
    error = ClientResponseError(
        request_info, (), status=500, message="Internal Server Error", headers=FailureHeader.encode(report)
    )
    response = MagicMock(status=500, ok=False, cookies={})
    response.content.read = AsyncMock(return_value=b"Internal Server Error")
    response.raise_for_status = MagicMock(side_effect=error)
    return response


def _timeout_agent(**config) -> tuple[SimpleAgent, MagicMock]:
    server, server_client = _make_agent(False)
    return type(server)(
        config=SimpleAgentConfig.model_validate(
            server.config.model_dump(exclude={"outcome_policy"}, exclude_none=True) | config
        ),
        server_client=server_client,
    ), server_client


class TestFinalOnModelTimeout:
    @pytest.mark.parametrize(
        ("earlier", "final", "timed_out"),
        [
            pytest.param([], ["response_timeout"] * 3, True, id="every-attempt-waited-for-the-response"),
            pytest.param(["http_500", "refused"], ["response_timeout"] * 2, True, id="an-earlier-call-does-not-count"),
            pytest.param([], ["connect_timeout"] * 3, False, id="never-connected"),
            pytest.param([], ["connection_timeout_error"] * 3, False, id="connect-timeout"),
            pytest.param([], ["response_timeout", "connect_timeout"], False, id="one-attempt-never-connected"),
            pytest.param([], ["response_timeout", "http_500"], False, id="one-attempt-answered-an-http-error"),
            pytest.param([], ["response_timeout", "refused"], False, id="refused"),
        ],
    )
    def test_a_policy_request_timed_out_only_when_every_attempt_of_its_final_call_did(
        self, earlier: list[str], final: list[str], timed_out: bool
    ) -> None:
        earlier_attempts = [_model_attempt(outcome, operation_id="earlier-call") for outcome in earlier]
        final_attempts = [_model_attempt(outcome) for outcome in final]
        report = _policy_report(earlier_attempts + final_attempts, ended_on=final_attempts[-1])
        error = _failed_reply(report).raise_for_status.side_effect

        assert _policy_request_timed_out(error) is timed_out

    @pytest.mark.parametrize(
        "case", ["ended-on-no-model-attempt", "ended-on-another-failure", "omitted", "no-report", "no-attempt"]
    )
    def test_a_policy_reply_that_does_not_show_its_final_attempt_is_not_a_timeout(self, case: str) -> None:
        # A recovered attempt timed out; the reply's failure is something the model client did not raise from one,
        # such as a 400 it returned at once or a response body the model server rejected.
        attempts = [_model_attempt("response_timeout") for _ in range(2)]
        other = FailureEvent(
            boundary=FailureBoundary.AGENT, failure_kind=AGENT_ROUTE_FAILED, failure_reason="x", operation="o"
        )
        report = {
            "ended-on-no-model-attempt": _policy_report(attempts),
            "ended-on-another-failure": FailureReport(
                failure_id=other.event_id, events={e.event_id: e for e in [other, *attempts]}
            ),
            "omitted": _policy_report(attempts, ended_on=attempts[-1]).model_copy(update={"omitted": True}),
            "no-attempt": FailureReport(),
        }.get(case)
        error = _failed_reply(report or FailureReport()).raise_for_status.side_effect
        if case == "no-report":
            error.headers = {}

        assert _policy_request_timed_out(error) is False

    @pytest.mark.parametrize(
        "missing", ["upload", "attempt", "operation", "unknown-peer-operation", "duplicate-attempt"]
    )
    def test_missing_or_ambiguous_attempt_evidence_cannot_qualify(self, missing):
        report = _timed_out_report()
        events = list(report.events.values())
        target = events[0]
        update = {
            "upload": {"details": ModelFailureDetails()},
            "attempt": {"attempt_id": None},
            "operation": {"operation_id": None},
            "unknown-peer-operation": {"operation_id": None},
            "duplicate-attempt": {"attempt_id": events[-1].attempt_id},
        }[missing]
        # A missing operation identifier on a peer cannot silently remove that attempt from the final operation.
        if missing == "operation":
            target = events[-1]
        changed = target.model_copy(update=update)
        altered = report.model_copy(update={"events": report.events | {changed.event_id: changed}})
        assert not _policy_request_timed_out(_failed_reply(altered).raise_for_status.side_effect)

    @pytest.mark.parametrize("enabled", [True, False])
    async def test_a_policy_timeout_is_classified_independently_of_the_compatibility_policy(
        self, enabled: bool
    ) -> None:
        server, server_client = _timeout_agent(final_on_model_timeout=enabled)
        server_client.post = AsyncMock(return_value=_failed_reply(_timed_out_report()))
        request = MagicMock(session={}, path_params={}, cookies={})

        with pytest.raises(NgFailureEvent) as raised:
            await server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="question"))

        assert (raised.value.boundary, raised.value.failure_kind, raised.value.operation) == (
            FailureBoundary.AGENT,
            MODEL_POLICY_RESPONSE_TIMEOUT,
            POLICY_TIMEOUT_OPERATION,
        )
        # One policy call: the model server's attempts are its own, and nothing here adds one.
        assert server_client.post.await_count == 1

    async def test_a_policy_http_error_stays_a_retryable_failure_when_enabled(self) -> None:
        server, server_client = _timeout_agent(final_on_model_timeout=True)
        attempt = _model_attempt("http_500")
        server_client.post = AsyncMock(return_value=_failed_reply(_policy_report([attempt], ended_on=attempt)))
        request = MagicMock(session={}, path_params={}, cookies={})

        with pytest.raises(ClientResponseError):
            await server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="question"))

    @pytest.mark.parametrize("enabled", [True, False])
    async def test_run_ends_a_policy_timeout_as_a_final_row_only_when_enabled(self, enabled: bool) -> None:
        server, server_client = _timeout_agent(final_on_model_timeout=enabled)
        policy_timeout = NgFailureEvent(
            boundary=FailureBoundary.AGENT,
            failure_kind=MODEL_POLICY_RESPONSE_TIMEOUT,
            failure_reason="Policy model request timed out on every attempt",
            operation=POLICY_TIMEOUT_OPERATION,
        )
        route_failure = NgFailureEvent(
            boundary=FailureBoundary.AGENT,
            failure_kind=AGENT_ROUTE_FAILED,
            failure_reason="Agent route failed",
            operation="agent.responses",
        )
        route_failure.__cause__ = policy_timeout
        report = failure_report_for(route_failure)

        async def post(*, url_path, **kwargs):
            if url_path == "/seed_session":
                return _mock_response()
            if url_path == "/close_session":
                return _mock_response({})
            assert url_path.endswith("/v1/responses"), "the rollout must not be verified"
            return _failed_reply(report)

        server_client.post = AsyncMock(side_effect=post)
        body = SimpleAgentRunRequest.model_validate({"responses_create_params": {"input": "question"}})

        response = await server.run(MagicMock(cookies={}), body)
        assert isinstance(response, JSONResponse)
        row = json.loads(response.body)
        assert row["_ng_failure_terminal"] is enabled
        assert row["_ng_failure_counts_as_zero"] is enabled
        assert "reward" not in row
        assert row["failure_kind"] == MODEL_POLICY_RESPONSE_TIMEOUT
        assert row["_ng_failure_id"] == policy_timeout.event_id
        assert row["_ng_failure_events"][policy_timeout.event_id] == report.events[policy_timeout.event_id].model_dump(
            mode="json"
        )
        assert [c.kwargs["url_path"] for c in server_client.post.await_args_list] == [
            "/seed_session",
            "/v1/responses",
            "/close_session",
        ]

    async def test_run_keeps_other_policy_failures_retryable(self) -> None:
        server, server_client = _timeout_agent(final_on_model_timeout=True)
        attempt = _model_attempt("http_500")

        async def post(*, url_path, **kwargs):
            if url_path == "/seed_session":
                return _mock_response()
            return _failed_reply(_policy_report([attempt], ended_on=attempt))

        server_client.post = AsyncMock(side_effect=post)

        with pytest.raises(ClientResponseError):
            await server.run(
                MagicMock(cookies={}),
                SimpleAgentRunRequest.model_validate({"responses_create_params": {"input": "q"}}),
            )


class TestServerQueueTimeout:
    """A policy timeout on a model server that was queueing requests is the server's capacity, not the model."""

    @pytest.mark.parametrize(
        ("queues", "kind"),
        [
            pytest.param(
                ((62, 1), (61, 1), (60, 1)), MODEL_SERVER_QUEUE_TIMEOUT, id="every-attempt-waited-in-the-queue"
            ),
            pytest.param(((0, 4), (0, 4), (0, 4)), MODEL_POLICY_RESPONSE_TIMEOUT, id="idle-server-slow-model"),
            pytest.param(((62, 1), (0, 1), (60, 1)), MODEL_POLICY_RESPONSE_TIMEOUT, id="one-attempt-was-not-queued"),
            pytest.param(((62, 1), None, (60, 1)), MODEL_POLICY_RESPONSE_TIMEOUT, id="one-attempt-has-no-reading"),
            pytest.param((None, None, None), MODEL_POLICY_RESPONSE_TIMEOUT, id="no-readings"),
        ],
    )
    async def test_only_a_timeout_queued_on_every_attempt_is_the_servers(self, queues, kind) -> None:
        server, server_client = _timeout_agent()
        server_client.post = AsyncMock(return_value=_failed_reply(_timed_out_report(*queues)))
        request = MagicMock(session={}, path_params={}, cookies={})

        with pytest.raises(NgFailureEvent) as raised:
            await server.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="question"))

        assert (raised.value.boundary, raised.value.failure_kind, raised.value.operation) == (
            FailureBoundary.AGENT,
            kind,
            POLICY_TIMEOUT_OPERATION,
        )

    async def test_run_retries_a_queued_timeout_even_when_timeouts_count_as_zero(self) -> None:
        server, server_client = _timeout_agent(final_on_model_timeout=True)
        assert server.config.outcome_policy.by_failure_kind[MODEL_POLICY_RESPONSE_TIMEOUT] == "count_as_zero"
        queued = NgFailureEvent(
            boundary=FailureBoundary.AGENT,
            failure_kind=MODEL_SERVER_QUEUE_TIMEOUT,
            failure_reason="Policy model request timed out on every attempt while the model server queued requests",
            operation=POLICY_TIMEOUT_OPERATION,
        )
        route_failure = NgFailureEvent(
            boundary=FailureBoundary.AGENT,
            failure_kind=AGENT_ROUTE_FAILED,
            failure_reason="Agent route failed",
            operation="agent.responses",
        )
        route_failure.__cause__ = queued

        async def post(*, url_path, **kwargs):
            if url_path == "/seed_session":
                return _mock_response()
            if url_path == "/close_session":
                return _mock_response({})
            assert url_path.endswith("/v1/responses"), "the rollout must not be verified"
            return _failed_reply(failure_report_for(route_failure))

        server_client.post = AsyncMock(side_effect=post)

        # Not a final row: the failure travels on as a retryable error, so it is retried and never scored zero.
        with pytest.raises(ClientResponseError) as raised:
            await server.run(
                MagicMock(cookies={}),
                SimpleAgentRunRequest.model_validate({"responses_create_params": {"input": "q"}}),
            )
        assert (
            FailureHeader.decode(raised.value.headers).events[queued.event_id].failure_kind
            == MODEL_SERVER_QUEUE_TIMEOUT
        )


def _model_http_error(status: int, *, headers: dict[str, str] | None = None) -> MagicMock:
    response = _mock_response(status=status, content='{"error":{"message":"controlled model failure"}}')
    url = URL("http://model/v1/responses")
    response.raise_for_status.side_effect = ClientResponseError(
        RequestInfo(url, "POST", CIMultiDictProxy(CIMultiDict()), url),
        (),
        status=status,
        message="model failure",
        headers=CIMultiDictProxy(CIMultiDict(headers or {})),
    )
    return response


@pytest.mark.parametrize("status", [408, 425, 429, 500, 503])
async def test_model_http_retries_keep_one_decision(status: int, monkeypatch: MonkeyPatch) -> None:
    server, client = _make_agent(True)
    client.post = AsyncMock(
        side_effect=[_model_http_error(status), _model_http_error(status), _message_response("ok")]
    )
    sleep = AsyncMock()
    monkeypatch.setattr("responses_api_agents.simple_agent.app.asyncio.sleep", sleep)

    response, trajectory, _, _ = await server._create_episode(
        NeMoGymResponseCreateParamsNonStreaming(input="hello"),
        model_url_path="/ng-rollout/rollout/v1/responses",
        in_session=True,
        collect_trajectory=True,
    )

    assert response.output[-1].content[0].text == "Done."
    assert client.post.await_count == 3
    requests = [call.kwargs for call in client.post.await_args_list]
    assert requests[0] == requests[1] == requests[2]
    assert requests[0]["headers"] == {"x-session-id": "root"}
    assert len(trajectory.turns) == 1
    assert trajectory.invocations[0].status == "completed"
    assert [ref.response_id for ref in trajectory.invocations[0].model_calls] == ["ok"]
    assert sleep.await_args_list == [call(0.5), call(1.0)]


@pytest.mark.parametrize(
    ("status", "retries", "attempts"), [(400, 2, 1), (401, 2, 1), (422, 2, 1), (429, 0, 1), (500, 2, 3)]
)
async def test_terminal_model_http_error_returns_cause_and_zero_usage(
    status: int, retries: int, attempts: int, monkeypatch: MonkeyPatch
) -> None:
    server, client = _make_agent(True)
    server.config.max_model_retries = retries
    client.post = AsyncMock(side_effect=[_model_http_error(status) for _ in range(attempts)])
    monkeypatch.setattr("responses_api_agents.simple_agent.app.asyncio.sleep", AsyncMock())

    response, trajectory, _, _ = await server._create_episode(
        NeMoGymResponseCreateParamsNonStreaming(input="hello"),
        model_url_path="/ng-rollout/rollout/v1/responses",
        in_session=True,
        collect_trajectory=True,
    )

    assert client.post.await_count == attempts
    assert response.status == "failed"
    assert "controlled model failure" in response.error.message
    assert AgentOutcome.model_validate_json(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == AgentOutcome(
        failure_kind="model_request_error", status_code=status
    )
    assert response.output == [] and response.usage.total_tokens == 0
    assert trajectory.turns == [] and trajectory.tool_calls == []
    invocation = trajectory.invocations[0]
    assert invocation.status == "failed" and invocation.error_type == "model_request_error"
    assert invocation.model_calls == []  # The rejected attempts have no provider response IDs.


async def test_a_spent_key_keeps_its_stated_429_through_the_agent_with_retries_disabled(
    monkeypatch: MonkeyPatch,
) -> None:
    """The outcome and the selected failure both state 429, which the environment server needs to retry the rollout."""
    body = b'{"error":{"message":"Budget has been exceeded!","type":"budget_exceeded","code":"422"}}'
    provider = SimpleNamespace(status=422, headers={}, content=SimpleNamespace(read=AsyncMock(return_value=body)))
    monkeypatch.setattr("nemo_gym.client.openai_client.request", AsyncMock(return_value=provider))
    with pytest.raises(PermanentEndpointError) as tripped:
        await NeMoGymAsyncOpenAI(api_key="k", base_url="http://model.test/v1").create_response(input="x")
    server, client = _make_agent(True)
    server.config.max_model_retries = 0
    # The model server forwards the stopped key as 429 with the client's failure report.
    forwarded = FailureHeader.encode(failure_report_for(tripped.value))
    client.post = AsyncMock(return_value=_model_http_error(tripped.value.status, headers=forwarded))

    response, _, _, _ = await server._create_episode(
        NeMoGymResponseCreateParamsNonStreaming(input="hello"),
        model_url_path="/ng-rollout/rollout/v1/responses",
        in_session=True,
        collect_trajectory=True,
    )

    outcome = AgentOutcome.model_validate_json(response.metadata[AGENT_OUTCOME_METADATA_KEY])
    report = FailureReport.model_validate(response.failure_report)
    selected = report.events[report.failure_id]
    assert client.post.await_count == 1
    assert (selected.failure_kind, selected.http_status) == (outcome.failure_kind, outcome.status_code)
    assert outcome == AgentOutcome(failure_kind="model_request_error", status_code=429)
    assert report.events[selected.cause_id].http_status == 422


@pytest.mark.parametrize("has_usage", [False, True])
async def test_exhausted_model_retries_preserve_partial_work_without_repeating_tools(
    has_usage: bool, monkeypatch: MonkeyPatch
) -> None:
    server, client = _make_agent(True)
    tool_response = {
        "id": "tool-response",
        "created_at": 1,
        "model": "model",
        "object": "response",
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {
                "type": "function_call",
                "id": "tool-1",
                "call_id": "tool-1",
                "name": "bash",
                "arguments": '{"command":"printf done"}',
            }
        ],
    }
    if has_usage:
        tool_response["usage"] = {
            "input_tokens": 20,
            "output_tokens": 8,
            "total_tokens": 28,
            "input_tokens_details": {"cached_tokens": 3},
            "output_tokens_details": {"reasoning_tokens": 2},
        }
    client.post = AsyncMock(side_effect=[_mock_response(tool_response), *[_model_http_error(500) for _ in range(3)]])
    tool = AsyncMock(return_value=_mock_response(content="done"))
    monkeypatch.setattr("responses_api_agents.simple_agent.app.http_request", tool)
    monkeypatch.setattr("responses_api_agents.simple_agent.app.asyncio.sleep", AsyncMock())

    response, trajectory, _, _ = await server._create_episode(
        NeMoGymResponseCreateParamsNonStreaming(input="hello"),
        model_url_path="/ng-rollout/rollout/v1/responses",
        in_session=True,
        tool_access=DirectHTTPToolAccess(name="resources", base_url="http://resources", required=True),
        collect_trajectory=True,
    )

    assert response.status == "failed"
    assert client.post.await_count == 4
    assert tool.await_count == 1
    requests = [entry.kwargs["json"].model_dump() for entry in client.post.await_args_list]
    assert requests[1] == requests[2] == requests[3]
    assert requests[1]["input"][-1]["output"] == "done"
    assert response.output[-1].output == "done"
    assert len(trajectory.turns) == len(trajectory.tool_calls) == 1
    assert trajectory.tool_calls[0].status == "completed"
    assert [ref.response_id for ref in trajectory.invocations[0].model_calls] == ["tool-response"]
    if has_usage:
        assert response.usage.total_tokens == 28
    else:
        assert response.usage is None


def _body_failure_report(http_status: int) -> FailureReport:
    attempt = FailureEvent(
        boundary=FailureBoundary.MODEL,
        failure_kind="model_request_error",
        failure_reason="Model response body read failed",
        operation="model_request",
        operation_id="op",
        attempt_id="op-1",
        http_status=http_status,
    )
    return _policy_report([attempt], ended_on=attempt)


@pytest.mark.parametrize("in_session", [True, False])
async def test_a_selected_model_body_failure_gets_no_resend_and_no_session_reply(
    in_session: bool, monkeypatch: MonkeyPatch
) -> None:
    server, client = _make_agent(True)
    report = _body_failure_report(200)
    client.post = AsyncMock(side_effect=[_failed_reply(report), _message_response("ok")])
    monkeypatch.setattr("responses_api_agents.simple_agent.app.asyncio.sleep", AsyncMock())

    with pytest.raises(ClientResponseError) as caught:
        await server._create_episode(
            NeMoGymResponseCreateParamsNonStreaming(input="hello"),
            model_url_path="/ng-rollout/rollout/v1/responses",
            in_session=in_session,
            collect_trajectory=True,
        )
    assert client.post.await_count == 1, "the provider may have generated an answer; it is not asked again"
    assert FailureHeader.decode(caught.value.headers).failure_id == report.failure_id


@pytest.mark.parametrize(
    "header",
    [
        pytest.param(FailureHeader.encode(_body_failure_report(503)), id="pre-answer-503"),
        pytest.param(
            FailureHeader.encode(
                _body_failure_report(503).merged(FailureReport(events=_body_failure_report(200).events))
            ),
            id="unselected-recovered-200-body-event-beside-a-selected-503",
        ),
        pytest.param(
            FailureHeader.encode(FailureReport(events=_body_failure_report(200).events)),
            id="only-recovered-observations",
        ),
        pytest.param({}, id="no-report"),
    ],
)
async def test_other_model_failures_keep_their_retry_and_session_handling(
    header: dict, monkeypatch: MonkeyPatch
) -> None:
    server, client = _make_agent(True)
    failed = _failed_reply(FailureReport())
    failed.raise_for_status.side_effect.headers = header
    client.post = AsyncMock(side_effect=[failed, _message_response("ok")])
    monkeypatch.setattr("responses_api_agents.simple_agent.app.asyncio.sleep", AsyncMock())

    response, _, _, _ = await server._create_episode(
        NeMoGymResponseCreateParamsNonStreaming(input="hello"),
        model_url_path="/ng-rollout/rollout/v1/responses",
        in_session=True,
        collect_trajectory=True,
    )
    assert client.post.await_count == 2
    assert response.output[-1].content[0].text == "Done."


@pytest.mark.parametrize("in_session", [True, False])
@pytest.mark.parametrize(
    "value",
    [
        pytest.param('{"failure_id": "a", "events": {"a": {"cause_id": "a"}}}', id="invalid"),
        pytest.param('{"omitted": true}', id="omitted"),
        pytest.param("not json", id="malformed"),
    ],
)
async def test_an_unreadable_selected_failure_gets_no_resend_and_no_session_reply(
    value: str, in_session: bool, monkeypatch: MonkeyPatch
) -> None:
    server, client = _make_agent(True)
    failed = _failed_reply(FailureReport())
    failed.raise_for_status.side_effect.headers = {FailureHeader.NAME: value}
    client.post = AsyncMock(side_effect=[failed, _message_response("ok")])
    monkeypatch.setattr("responses_api_agents.simple_agent.app.asyncio.sleep", AsyncMock())

    with pytest.raises(ClientResponseError) as caught:
        await server._create_episode(
            NeMoGymResponseCreateParamsNonStreaming(input="hello"),
            model_url_path="/ng-rollout/rollout/v1/responses",
            in_session=in_session,
            collect_trajectory=True,
        )
    assert client.post.await_count == 1
    assert caught.value.headers[FailureHeader.NAME] == value, "the original report travels on unchanged"


def test_tool_output_images_reach_the_model_in_user_messages_after_the_turn_s_tool_outputs() -> None:
    """A tool reply's images leave its function_call_output and follow all of the turn's outputs, as user messages."""
    server, server_client = _make_agent(False)
    image_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="

    def model_reply(response_id: str, output: list[dict]) -> MagicMock:
        return _mock_response(
            {
                "id": response_id,
                "created_at": 0,
                "model": "m",
                "object": "response",
                "output": output,
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
            }
        )

    def function_call(call_id: str, name: str) -> dict:
        return {
            "type": "function_call",
            "id": f"fc_{call_id}",
            "call_id": call_id,
            "name": name,
            "arguments": json.dumps({"image_index": 0}),
            "status": "completed",
        }

    replies = {
        # Some backends emit several calls in one turn even with parallel_tool_calls off.
        "/v1/responses": [
            model_reply("first", [function_call("call_1", "grayscale"), function_call("call_2", "invert")]),
            _message_response("second"),
        ],
        "/grayscale": [
            _mock_response(
                content=json.dumps(
                    {
                        "ok": True,
                        "new_image_index": 1,
                        "tool_output_images": [{"image_url": image_url, "label": "Image 1"}],
                    }
                )
            )
        ],
        "/invert": [_mock_response(content=json.dumps({"ok": False, "error": "no such image"}))],
    }
    server_client.post.side_effect = lambda *, url_path, **_: replies[url_path].pop(0)

    response = TestClient(server.setup_webserver()).post(
        "/v1/responses", json={"input": [{"role": "user", "content": "Look closer."}]}
    )

    assert response.status_code == 200, response.text
    model_calls = [c.kwargs for c in server_client.post.call_args_list if c.kwargs["url_path"] == "/v1/responses"]
    turn = [item.model_dump(exclude_none=True) for item in model_calls[1]["json"].input[1:]]
    assert [(item["type"], item.get("call_id") or item.get("role")) for item in turn] == [
        ("function_call", "call_1"),
        ("function_call", "call_2"),
        ("function_call_output", "call_1"),
        ("function_call_output", "call_2"),
        ("message", "user"),
    ]
    assert json.loads(turn[2]["output"]) == {"ok": True, "new_image_index": 1}
    assert json.loads(turn[3]["output"]) == {"ok": False, "error": "no such image"}
    assert turn[4]["content"] == [
        {"type": "input_text", "text": "Image 1"},
        {"type": "input_image", "image_url": image_url, "detail": "auto"},
    ]
    # The reply keeps the images too, so a trainer sees what the model saw.
    assert response.json()["output"][-2]["content"][1]["image_url"] == image_url


@pytest.mark.parametrize(
    "tool_output",
    ["grep: tool_output_images: No such file or directory", '{\n  "stdout": "tool_output_images"\n}'],
)
def test_a_tool_output_that_only_names_the_image_key_stays_unchanged(tool_output: str) -> None:
    from responses_api_agents.simple_agent.app import _split_tool_output_images

    assert _split_tool_output_images(tool_output) == (tool_output, [])


def test_a_tool_output_with_images_keeps_the_json_format_of_a_reply_without_images() -> None:
    from nemo_gym.core import TOOL_OUTPUT_IMAGES_KEY
    from responses_api_agents.simple_agent.app import _split_tool_output_images

    rest, images = _split_tool_output_images(
        json.dumps({"ok": False, "error": "图像 index 7", TOOL_OUTPUT_IMAGES_KEY: None})
    )
    assert (rest, images) == ('{"ok":false,"error":"图像 index 7"}', [])


def _seed_continuation(client: TestClient, **seed_fields: Any) -> httpx.Response:
    return client.post(
        "/v1/agent_sessions",
        json=AgentSeedSessionRequest(
            agent_session_id="agent-session",
            episode_id=EpisodeId(rollout_id="rollout", attempt=0),
            task_id=TaskId(taskset="example", task_id="0"),
            continuation={"observations": ["trajectory", "timing"]},
            **seed_fields,
        ).model_dump(mode="json"),
    )


class TestContinuationSessions:
    async def test_each_activation_sends_the_conversation_and_close_returns_every_turn(self) -> None:
        server, server_client = _make_agent(True)
        server_client.post = AsyncMock(side_effect=[_message_response("resp-1"), _message_response("resp-2")])
        client = TestClient(server.setup_webserver())
        seed = _seed_continuation(client)
        assert seed.json()["capabilities"]["mode"] == "resume_harness_session"

        first = client.post(
            "/ng-rollout/rollout/v1/responses",
            json={
                "input": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "first?"}],
                "tools": [{"type": "function", "name": "lookup", "parameters": {}, "strict": True}],
                "metadata": {"turn": "1"},
            },
            headers={AGENT_ACTIVATION_HEADER: "1"},
        )
        second = client.post(
            "/ng-rollout/rollout/v1/responses",
            json={"input": [{"role": "user", "content": "second?"}], "metadata": {"turn": "2"}},
            headers={AGENT_ACTIVATION_HEADER: "2"},
        )
        close = client.post(
            "/v1/agent_sessions/close",
            json={"agent_session_id": "agent-session", "episode_id": {"rollout_id": "rollout", "attempt": 0}},
        )

        assert first.status_code == second.status_code == close.status_code == 200
        second_request = _drop_nulls(server_client.post.await_args_list[1].kwargs["json"].model_dump(mode="json"))
        assert [item.get("content") for item in second_request["input"]] == [
            "Be brief.",
            "first?",
            [{"annotations": [], "text": "Done.", "type": "output_text"}],
            "second?",
        ]
        # The second activation keeps the tools of the first, which did not send them again.
        assert [tool["name"] for tool in second_request["tools"]] == ["lookup"]
        # Every model call stays on the rollout's route, and each activation sends its own metadata.
        calls = server_client.post.await_args_list
        assert [call.kwargs["url_path"] for call in calls] == ["/ng-rollout/rollout/v1/responses"] * 2
        assert [call.kwargs["json"].metadata for call in calls] == [{"turn": "1"}, {"turn": "2"}]
        trajectory = TrajectoryRecord.model_validate(close.json()["trajectory"])
        assert [(invocation.invocation_id, invocation.activation_id) for invocation in trajectory.invocations] == [
            ("root", 1),
            ("activation-2", 2),
        ]
        assert all(invocation.duration_ms is not None for invocation in trajectory.invocations)

    async def test_a_continuation_activation_runs_through_the_subclass_s_session_hook(self) -> None:
        """A subclass whose task context lives in its session state gets it on every activation, the first and the next."""
        seen_states: list[Any] = []

        class _StatefulAgent(SimpleAgent):
            continuation_supported = True

            async def _create_session_episode(self, state, body, **kwargs):  # noqa: ANN001, ANN003, ANN202
                seen_states.append(state)
                return await super()._create_session_episode(state, body, **kwargs)

        server, server_client = _make_agent(False, _StatefulAgent)
        server_client.post = AsyncMock(side_effect=[_message_response("resp-1"), _message_response("resp-2")])
        client = TestClient(server.setup_webserver())
        _seed_continuation(client)

        for activation in ("1", "2"):
            reply = client.post(
                "/v1/responses", json={"input": "next?"}, headers={AGENT_ACTIVATION_HEADER: activation}
            )
            assert reply.status_code == 200

        assert len(seen_states) == 2 and seen_states[0] is seen_states[1]

    @pytest.mark.parametrize(
        "changed, field",
        [
            pytest.param({"tools": [{"type": "function", "name": "x", "parameters": {}, "strict": True}]}, "tools"),
            pytest.param({"tool_choice": "none"}, "tool_choice"),
            pytest.param({"temperature": 0.0}, "temperature"),
        ],
    )
    async def test_a_later_activation_cannot_change_the_session_settings(
        self, changed: dict[str, Any], field: str
    ) -> None:
        """Every activation runs with the first one's settings, so a changed one is refused, not silently dropped."""
        server, server_client = _make_agent(False)
        server_client.post = AsyncMock(return_value=_message_response("resp-1"))
        client = TestClient(server.setup_webserver())
        _seed_continuation(client)
        client.post(
            "/v1/responses",
            json={"input": "first?", "tools": [], "temperature": 1.0},
            headers={AGENT_ACTIVATION_HEADER: "1"},
        )

        refused = client.post(
            "/v1/responses", json={"input": "second?"} | changed, headers={AGENT_ACTIVATION_HEADER: "2"}
        )
        same = client.post(
            "/v1/responses",
            json={"input": "second?", "tools": [], "temperature": 1.0},
            headers={AGENT_ACTIVATION_HEADER: "2"},
        )

        assert refused.status_code == 422 and f"cannot change session {field}" in refused.json()["detail"]
        assert same.status_code == 200
        assert server_client.post.await_count == 2

    async def test_a_retried_activation_gets_its_reply_without_another_model_call(self) -> None:
        server, server_client = _make_agent(False)
        server_client.post = AsyncMock(return_value=_message_response("resp-1"))
        client = TestClient(server.setup_webserver())
        _seed_continuation(client)

        replies = [
            client.post("/v1/responses", json={"input": "first?"}, headers={AGENT_ACTIVATION_HEADER: "1"})
            for _ in range(2)
        ]

        assert [reply.json()["id"] for reply in replies] == ["resp-1", "resp-1"]
        assert server_client.post.await_count == 1

    async def test_with_checkpointing_a_continuation_seed_is_accepted_and_restarts_its_episode(self) -> None:
        """A checkpoint does not export the conversation, so the seed reply makes the episode a restart."""
        server, _ = _make_agent(False)
        server._checkpoint_participant = AgentSessionParticipant(server)
        app = server.setup_webserver()
        one_turn = AgentSeedSessionRequest(
            agent_session_id="one-turn",
            episode_id=EpisodeId(rollout_id="one-turn", attempt=0),
            task_id=TaskId(taskset="example", task_id="0"),
        )

        # Each seed comes from its own client, since a seed's reply sets the session cookie.
        continuation = _seed_continuation(TestClient(app))
        single = TestClient(app).post("/v1/agent_sessions", json=one_turn.model_dump(mode="json"))

        assert continuation.status_code == single.status_code == 200
        assert [seed_restarts(reply.headers) for reply in (continuation, single)] == [True, False]

    async def test_without_checkpointing_a_continuation_seed_does_not_restart(self) -> None:
        server, _ = _make_agent(False)

        seed = _seed_continuation(TestClient(server.setup_webserver()))

        assert seed.status_code == 200 and not seed_restarts(seed.headers)

    async def test_a_session_restored_without_its_conversation_refuses_its_next_activation(self) -> None:
        server, _ = _make_agent(False)
        state = server._new_session_state(
            AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=EpisodeId(rollout_id="rollout", attempt=0),
                task_id=TaskId(taskset="example", task_id="0"),
                continuation={"observations": ["trajectory"]},
            )
        )
        state.activations = 1

        with pytest.raises(AgentSessionConflictError) as refused:
            server._validate_agent_activation(state, NeMoGymResponseCreateParamsNonStreaming(input="second?"))

        assert refused.value.status_code == 409

    async def test_without_observability_the_close_still_returns_the_trajectory(self) -> None:
        """The seed confirms the trajectory and timing, so a continuation session collects them regardless."""
        server, server_client = _make_agent(False)
        server_client.post = AsyncMock(side_effect=[_message_response("resp-1"), _message_response("resp-2")])
        client = TestClient(server.setup_webserver())
        _seed_continuation(client)
        for index, text in enumerate(("first?", "second?"), start=1):
            client.post("/v1/responses", json={"input": text}, headers={AGENT_ACTIVATION_HEADER: str(index)})

        close = client.post(
            "/v1/agent_sessions/close",
            json={"agent_session_id": "agent-session", "episode_id": {"rollout_id": "rollout", "attempt": 0}},
        )

        trajectory = TrajectoryRecord.model_validate(close.json()["trajectory"])
        assert [invocation.activation_id for invocation in trajectory.invocations] == [1, 2]
        assert [turn.activation_id for turn in trajectory.turns] == [1, 2]
        # Each invocation keeps only its activation's input and output; each turn's question keeps the whole prefix.
        assert [
            [_drop_nulls(item.model_dump(mode="json")).get("content") for item in invocation.conversation]
            for invocation in trajectory.invocations
        ] == [
            ["first?", [{"annotations": [], "text": "Done.", "type": "output_text"}]],
            ["second?", [{"annotations": [], "text": "Done.", "type": "output_text"}]],
        ]
        assert any(
            record.kind == "agent_invocation"
            for record in AgentObservationBundle.model_validate(close.json()["agent_observations"]).records
        )

    async def test_a_failed_activation_stays_in_the_trajectory(self) -> None:
        server, server_client = _make_agent(False)
        server_client.post = AsyncMock(side_effect=[_message_response("resp-1"), RuntimeError("model down")])
        client = TestClient(server.setup_webserver(), raise_server_exceptions=False)
        _seed_continuation(client)
        client.post("/v1/responses", json={"input": "first?"}, headers={AGENT_ACTIVATION_HEADER: "1"})
        failed = client.post("/v1/responses", json={"input": "second?"}, headers={AGENT_ACTIVATION_HEADER: "2"})

        close = client.post(
            "/v1/agent_sessions/close",
            json={"agent_session_id": "agent-session", "episode_id": {"rollout_id": "rollout", "attempt": 0}},
        )

        assert failed.status_code >= 500
        trajectory = TrajectoryRecord.model_validate(close.json()["trajectory"])
        assert [(i.invocation_id, i.status, i.error_type) for i in trajectory.invocations] == [
            ("root", "completed", None),
            ("activation-2", "failed", "RuntimeError"),
        ]
        assert ("agent_activation_interrupted", "activation-2") in {
            (gap.code, gap.invocation_id) for gap in trajectory.gaps
        }

    async def test_a_later_activation_resends_the_earlier_token_ids_and_model_cookies(self) -> None:
        """Multi-turn training needs the earlier turns' token IDs, and the model server its session cookie."""
        server, server_client = _make_agent(False)
        first = _message_response("resp-1")
        payload = json.loads(first.read.return_value)
        payload["output"][0] |= {
            "prompt_token_ids": [10, 11],
            "generation_token_ids": [12, 13],
            "generation_log_probs": [-0.1, -0.2],
        }
        first.read = AsyncMock(return_value=json.dumps(payload))
        first.cookies = {"model_session": MagicMock(value="model-cookie")}
        server_client.post = AsyncMock(side_effect=[first, _message_response("resp-2")])
        client = TestClient(server.setup_webserver())
        _seed_continuation(client)
        for index, text in enumerate(("first?", "second?"), start=1):
            client.post("/v1/responses", json={"input": text}, headers={AGENT_ACTIVATION_HEADER: str(index)})

        second_call = server_client.post.await_args_list[1].kwargs
        earlier_output = second_call["json"].model_dump(mode="json")["input"][1]
        assert (
            earlier_output["prompt_token_ids"],
            earlier_output["generation_token_ids"],
            earlier_output["generation_log_probs"],
        ) == ([10, 11], [12, 13], [-0.1, -0.2])
        assert second_call["cookies"] == {"model_session": "model-cookie"}

    async def test_a_subclass_supports_continuation_only_if_it_says_so(self) -> None:
        """A subclass may replace the turn loop, as DeepAgentsAgent replaces responses()."""

        class _Replaced(SimpleAgent):
            pass

        class _Kept(SimpleAgent):
            continuation_supported = True

        assert _make_agent(False, _Replaced)[0]._agent_continuation_capabilities() is None
        assert _make_agent(False, _Kept)[0]._agent_continuation_capabilities() is not None
        replaced, _ = _make_agent(False, _Replaced)
        assert _seed_continuation(TestClient(replaced.setup_webserver())).status_code == 422

    @pytest.mark.parametrize("execute_tools", [True, False])
    async def test_a_call_cut_off_before_its_tools_ran_is_not_sent_to_the_next_activation(
        self, execute_tools: bool
    ) -> None:
        """With execute_tools on, a call without its output is not valid input. With it off, the Environment Server
        sends the outputs in the next activation, so the call stays."""
        server, server_client = _make_agent(False)
        server.config.execute_tools = execute_tools
        cut_off = _mock_response(
            {
                "id": "resp-1",
                "created_at": 1.0,
                "model": "model",
                "object": "response",
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [
                    {
                        "id": "fc-1",
                        "call_id": "call-1",
                        "name": "lookup",
                        "arguments": "{",
                        "type": "function_call",
                        "status": "completed",
                    }
                ],
            }
        )
        server_client.post = AsyncMock(side_effect=[cut_off, _message_response("resp-2")])
        client = TestClient(server.setup_webserver())
        _seed_continuation(client)

        client.post("/v1/responses", json={"input": "first?"}, headers={AGENT_ACTIVATION_HEADER: "1"})
        second = client.post("/v1/responses", json={"input": "second?"}, headers={AGENT_ACTIVATION_HEADER: "2"})

        assert second.status_code == 200
        sent = server_client.post.await_args_list[1].kwargs["json"].model_dump(mode="json")["input"]
        assert [item.get("type") for item in sent] == (
            ["message", "message"] if execute_tools else ["message", "function_call", "message"]
        )

    async def test_a_close_during_an_activation_records_it_as_incomplete(self) -> None:
        """An Environment Server ends a turn at its deadline by closing the session while the activation runs."""
        server, server_client = _make_agent(False)
        model_called = asyncio.Event()

        async def blocked_model(**_: Any) -> MagicMock:
            model_called.set()
            await asyncio.Event().wait()

        server_client.post = AsyncMock(side_effect=blocked_model)
        session_id = {"agent_session_id": "agent-session", "episode_id": {"rollout_id": "rollout", "attempt": 0}}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.setup_webserver(), raise_app_exceptions=False),
            base_url="http://agent",
        ) as http:
            seed = AgentSeedSessionRequest(
                agent_session_id="agent-session",
                episode_id=EpisodeId(rollout_id="rollout", attempt=0),
                task_id=TaskId(taskset="example", task_id="0"),
                continuation={"observations": ["trajectory", "timing"]},
            )
            assert (await http.post("/v1/agent_sessions", json=seed.model_dump(mode="json"))).status_code == 200
            activation = asyncio.create_task(
                http.post("/v1/responses", json={"input": "first?"}, headers={AGENT_ACTIVATION_HEADER: "1"})
            )
            await asyncio.wait_for(model_called.wait(), 5)
            close = await asyncio.wait_for(http.post("/v1/agent_sessions/close", json=session_id), 10)
            # In process, the cancelled activation's request raises CancelledError instead of returning a reply.
            (cancelled,) = await asyncio.wait_for(asyncio.gather(activation, return_exceptions=True), 10)

        assert isinstance(cancelled, asyncio.CancelledError)
        assert close.status_code == 200, close.text
        trajectory = TrajectoryRecord.model_validate(close.json()["trajectory"])
        assert [(i.invocation_id, i.status, i.error_type) for i in trajectory.invocations] == [
            ("root", "incomplete", "CancelledError")
        ]
        assert ("agent_activation_interrupted", "root") in {(gap.code, gap.invocation_id) for gap in trajectory.gaps}

    async def test_an_activation_without_new_input_is_refused(self) -> None:
        server, server_client = _make_agent(False)
        server_client.post = AsyncMock(return_value=_message_response("resp-1"))
        client = TestClient(server.setup_webserver())
        _seed_continuation(client)

        refused = client.post("/v1/responses", json={"input": []}, headers={AGENT_ACTIVATION_HEADER: "1"})

        assert refused.status_code == 422 and "requires new input" in refused.json()["detail"]
        assert server_client.post.await_count == 0

    async def test_the_model_server_cookie_holds_while_a_later_reply_sets_none(self) -> None:
        server, server_client = _make_agent(False)
        first = _message_response("resp-1")
        first.cookies = {"model_session": MagicMock(value="model-cookie")}
        server_client.post = AsyncMock(side_effect=[first, _message_response("resp-2"), _message_response("resp-3")])
        client = TestClient(server.setup_webserver())
        _seed_continuation(client)

        for index in (1, 2, 3):
            client.post("/v1/responses", json={"input": "next?"}, headers={AGENT_ACTIVATION_HEADER: str(index)})

        assert [call.kwargs["cookies"] for call in server_client.post.await_args_list[1:]] == [
            {"model_session": "model-cookie"}
        ] * 2

    async def test_tool_cookies_and_evidence_carry_from_one_activation_to_the_next(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """The tools' cookies reach the next activation, and close returns the tool calls and observation records of
        every activation."""
        server, server_client = _make_agent(False)

        def tool_call_reply(response_id: str) -> MagicMock:
            return _mock_response(
                {
                    "id": response_id,
                    "created_at": 1.0,
                    "model": "model",
                    "object": "response",
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": [
                        {
                            "id": f"fc-{response_id}",
                            "call_id": f"call-{response_id}",
                            "name": "lookup",
                            "arguments": "{}",
                            "type": "function_call",
                            "status": "completed",
                        }
                    ],
                }
            )

        server_client.post = AsyncMock(
            side_effect=[
                tool_call_reply("resp-1"),
                _message_response("resp-2"),
                tool_call_reply("resp-3"),
                _message_response("resp-4"),
            ]
        )
        tool_reply = _mock_response(content='"found"')
        tool_reply.cookies = {"resources_session": MagicMock(value="resources-cookie")}
        direct_request = AsyncMock(return_value=tool_reply)
        monkeypatch.setattr("responses_api_agents.simple_agent.app.http_request", direct_request)
        client = TestClient(server.setup_webserver())
        _seed_continuation(
            client,
            tool_accesses=[DirectHTTPToolAccess(name="env.direct_http", required=True, base_url="http://env:8000")],
        )
        for index, text in enumerate(("first?", "second?"), start=1):
            reply = client.post("/v1/responses", json={"input": text}, headers={AGENT_ACTIVATION_HEADER: str(index)})
            assert reply.status_code == 200
        close = client.post(
            "/v1/agent_sessions/close",
            json={"agent_session_id": "agent-session", "episode_id": {"rollout_id": "rollout", "attempt": 0}},
        )

        assert [call.kwargs["cookies"] for call in direct_request.await_args_list] == [
            {},
            {"resources_session": "resources-cookie"},
        ]
        trajectory = TrajectoryRecord.model_validate(close.json()["trajectory"])
        assert [call.tool_call_id for call in trajectory.tool_calls] == ["call-resp-1", "call-resp-3"]
        records = AgentObservationBundle.model_validate(close.json()["agent_observations"]).records
        assert [record.tool_call_id for record in records if record.kind == "tool_call"] == [
            "call-resp-1",
            "call-resp-3",
        ]


async def test_run_skip_verification_closes_seeded_session_and_keeps_concurrent_session_open() -> None:
    server, server_client = _make_agent(False)
    server.config.skip_verification = True
    server.config.skip_verification_reward = 0.5
    server_client.global_config_dict = {"observability_enabled": True}

    open_sessions: dict[str, str] = {}
    closes: list[dict] = []
    next_id = 0
    both_seeded = asyncio.Event()
    second_waiting = asyncio.Event()
    release_second = asyncio.Event()

    async def post(*, server_name, url_path, json=None, cookies=None, **kwargs):
        nonlocal next_id
        if url_path == "/seed_session":
            next_id += 1
            sid = f"simple-sid-{next_id}"
            cookie_val = f"simple-cookie-{next_id}"
            open_sessions[sid] = cookie_val
            if len(open_sessions) == 2:
                both_seeded.set()
            resp = _mock_response({}, headers={"x-ng-checkpoint-resources-session-id": sid})
            resp.cookies = {"resources_session": MagicMock(value=cookie_val)}
            return resp
        if url_path.endswith("/v1/responses"):
            await both_seeded.wait()
            if "/2-0/" in url_path:
                second_waiting.set()
                await release_second.wait()
            payload = dict(_FINAL_RESPONSE)
            payload["id"] = f"resp-{url_path}"
            resp = _mock_response(payload)
            resp.cookies = dict(cookies or {})
            return resp
        if url_path == "/close_session":
            closes.append({"server_name": server_name, "json": json, "cookies": dict(cookies or {})})
            sid = json["resources_session_id"]
            assert open_sessions.get(sid) == (cookies or {}).get("resources_session")
            del open_sessions[sid]
            return _mock_response({"resources_session_id": sid})
        raise AssertionError(f"Unexpected path {url_path}")

    server_client.post = AsyncMock(side_effect=post)
    body_1 = SimpleAgentRunRequest.model_validate(
        {"responses_create_params": {"input": "q1"}, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0}
    )
    body_2 = SimpleAgentRunRequest.model_validate(
        {"responses_create_params": {"input": "q2"}, TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0}
    )

    task_1 = asyncio.create_task(server.run(MagicMock(cookies={}), body_1))
    task_2 = asyncio.create_task(server.run(MagicMock(cookies={}), body_2))

    await asyncio.wait_for(second_waiting.wait(), timeout=5)
    result_1 = await asyncio.wait_for(task_1, timeout=5)

    assert result_1.reward == 0.5
    assert result_1.verification_skipped is True
    assert result_1.response.id == "resp-/ng-rollout/1-0/v1/responses"
    assert len(closes) == 1
    assert closes[0]["json"]["episode_id"] == {"rollout_id": "1-0", "attempt": 0}
    assert len(open_sessions) == 1
    assert closes[0]["json"]["resources_session_id"] not in open_sessions

    release_second.set()
    result_2 = await asyncio.wait_for(task_2, timeout=5)

    assert result_2.reward == 0.5
    assert result_2.verification_skipped is True
    assert result_2.response.id == "resp-/ng-rollout/2-0/v1/responses"
    assert open_sessions == {}
    assert len(closes) == 2
    assert closes[1]["json"]["episode_id"] == {"rollout_id": "2-0", "attempt": 0}
    assert closes[0]["json"]["resources_session_id"] != closes[1]["json"]["resources_session_id"]
    assert closes[0]["cookies"] != closes[1]["cookies"]


@pytest.mark.parametrize("skip_verification", [True, False])
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("close_fails", [False, True])
async def test_run_closes_seeded_session_on_error_and_cancellation(
    skip_verification: bool, error_type: type[BaseException], close_fails: bool
) -> None:
    server, server_client = _make_agent(False)
    server.config.skip_verification = skip_verification
    server_client.global_config_dict = {"observability_enabled": True}
    closes: list[dict] = []
    started = asyncio.Event()

    async def post(*, server_name, url_path, json=None, cookies=None, **kwargs):
        if url_path == "/seed_session":
            resp = _mock_response({}, headers={"x-ng-checkpoint-resources-session-id": "simple-err-sid"})
            resp.cookies = {"session": MagicMock(value="simple-err-cookie")}
            return resp
        if url_path.endswith("/v1/responses"):
            if error_type is asyncio.CancelledError:
                started.set()
                await asyncio.Event().wait()
            raise RuntimeError("loop boom")
        if url_path == "/close_session":
            closes.append({"json": json, "cookies": dict(cookies or {})})
            if close_fails:
                raise ConnectionError("close boom")
            return _mock_response({})
        raise AssertionError(f"Unexpected path {url_path}")

    server_client.post = AsyncMock(side_effect=post)
    body = SimpleAgentRunRequest.model_validate(
        {"responses_create_params": {"input": "q"}, TASK_INDEX_KEY_NAME: 3, ROLLOUT_INDEX_KEY_NAME: 2}
    )

    if error_type is asyncio.CancelledError:
        task = asyncio.create_task(server.run(MagicMock(cookies={}), body))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(RuntimeError, match="loop boom"):
            await server.run(MagicMock(cookies={}), body)

    assert closes == [
        {
            "json": {"resources_session_id": "simple-err-sid", "episode_id": {"rollout_id": "3-2", "attempt": 0}},
            "cookies": {"session": "simple-err-cookie"},
        }
    ]


async def test_run_does_not_close_session_when_seed_fails() -> None:
    server, server_client = _make_agent(False)
    server.config.skip_verification = True
    calls: list[str] = []

    async def post(*, url_path, **kwargs):
        calls.append(url_path)
        raise RuntimeError("seed boom")

    server_client.post = AsyncMock(side_effect=post)
    body = SimpleAgentRunRequest.model_validate({"responses_create_params": {"input": "q"}})

    with pytest.raises(RuntimeError, match="seed boom"):
        await server.run(MagicMock(cookies={}), body)

    assert calls == ["/seed_session"]
