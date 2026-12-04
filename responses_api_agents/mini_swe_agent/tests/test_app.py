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
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from environment_servers.mini_swe.app import MiniSWETrialConfig, MiniSWEWorkspaces
from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    ModelCallSampling,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponseCreateParamsNonStreaming,
    RequestFailureLog,
    encode_model_sampling,
)
from responses_api_agents.mini_swe_agent.app import (
    MiniSWEAgent,
    MiniSWEAgentConfig,
    MiniSWEAgentRunRequest,
    MiniSWEAgentVerifyResponse,
)
from responses_api_agents.mini_swe_agent.utils import MiniSWEAgentUtils


DEFAULT_RUN_SWEGYM_RESULT = {
    "test_instance_123": {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Fix this bug."},
            {"role": "assistant", "content": "I'll help you fix the bug."},
            {"role": "user", "content": "Thank you!"},
        ],
        "responses": [
            {
                "choices": [],
                "provider_specific_fields": {
                    "prompt_token_ids": [],
                    "generation_token_ids": [],
                    "generation_log_probs": [],
                },
            }
        ],
        "eval_report": {
            "eval_report": {
                "test_instance_123": {
                    "resolved": True,
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": ["test1"], "failure": []},
                        "PASS_TO_PASS": {"success": ["test2"], "failure": []},
                    },
                }
            }
        },
    }
}

DEFAULT_CONFIG_YAML = """
model:
  model_kwargs:
    temperature: 0.5
    top_p: 0.8
"""

DEFAULT_CHAT_COMPLETION = {
    "id": "chatcmpl-123",
    "object": "chat.completion",
    "created": 1677652288,
    "model": "test_model",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello! How can I help you today?",
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21},
}


def create_test_config(
    host: str = "0.0.0.0",
    port: int = 8080,
    model_name: str = "test_model",
    env: str = "singularity",
    cache_dir_template: str = "/tmp/cache/gym.sif",
) -> MiniSWEAgentConfig:
    return MiniSWEAgentConfig(
        name="mini_swe_agent",
        host=host,
        port=port,
        entrypoint="",
        model_server=ModelServerRef(
            type="responses_api_models",
            name=model_name,
        ),
        env=env,
        concurrency=1,
        cache_dir_template=cache_dir_template,
    )


def setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict):
    mock_server_client.global_config_dict = {"policy_model_name": "test_model"}

    mock_get_first_server_config_dict.return_value = {
        "host": "0.0.0.0",
        "port": 8080,
    }


def setup_config_path_mock(mock_get_config_path, config_yaml: str = DEFAULT_CONFIG_YAML):
    mock_config_path = MagicMock()
    mock_config_path.read_text.return_value = config_yaml
    mock_get_config_path.return_value = mock_config_path


def setup_run_swegym_mock(
    mock_to_thread,
    mock_runner_ray_remote,
    run_swegym_result: Dict[str, Any] = None,
):
    """Setup mock for Ray-based run_swegym execution"""
    if run_swegym_result is None:
        run_swegym_result = DEFAULT_RUN_SWEGYM_RESULT

    # Mock the Ray remote function to return a future-like object
    mock_future = MagicMock()
    mock_runner_ray_remote.remote.return_value = mock_future

    # Mock asyncio.to_thread (which calls ray.get) to return the result
    mock_to_thread.return_value = run_swegym_result


def create_run_request(
    instance_id: str = "test_instance_123",
    temperature: float = 0.5,
    top_p: float = 0.8,
    subset: str = "gym",
    split: str = "train",
    input_data: list = None,
) -> MiniSWEAgentRunRequest:
    """Create a test run request with default values."""
    if input_data is None:
        input_data = []

    return MiniSWEAgentRunRequest(
        instance_id=instance_id,
        subset=subset,
        split=split,
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            temperature=temperature, top_p=top_p, input=input_data
        ),
    )


def create_chat_completion_request(
    model: str = "test_model",
    messages: list = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
) -> NeMoGymChatCompletionCreateParamsNonStreaming:
    if messages is None:
        messages = [{"role": "user", "content": "Hello!"}]

    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    return NeMoGymChatCompletionCreateParamsNonStreaming(**kwargs)


def assert_run_response(
    response: MiniSWEAgentVerifyResponse,
    expected_reward: float = 1.0,
    expected_temperature: float = 0.5,
    expected_top_p: float = 0.8,
    expected_input_length: int = 2,
):
    assert isinstance(response, MiniSWEAgentVerifyResponse)
    assert response.reward == expected_reward
    assert response.responses_create_params.temperature == expected_temperature
    assert response.responses_create_params.top_p == expected_top_p
    assert len(response.responses_create_params.input) == expected_input_length

    if expected_input_length >= 2:
        assert response.responses_create_params.input[0]["role"] == "system"
        assert response.responses_create_params.input[1]["role"] == "user"


def assert_run_swegym_called(
    mock_to_thread,
    subset: str = "gym",
    split: str = "train",
    instance_id: str = "test_instance_123",
):
    mock_to_thread.assert_called_once()
    call_args = mock_to_thread.call_args
    args = call_args[0]
    assert len(args) >= 1


class TestApp:
    def test_sanity(self) -> None:
        config = create_test_config(model_name="", cache_dir_template="/")
        MiniSWEWorkspaces(
            config=MiniSWETrialConfig(**config.model_dump(), results_dir=Path.cwd() / "results"),
            server_client=MagicMock(spec=ServerClient),
        )

    @patch("environment_servers.mini_swe.app.get_first_server_config_dict")
    @patch("environment_servers.mini_swe.app.get_config_path")
    @patch("environment_servers.mini_swe.app.runner_ray_remote")
    @patch("asyncio.to_thread")
    async def test_run_successful_execution(
        self,
        mock_to_thread,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
    ) -> None:
        """Test successful execution of the run method with mocked run_swegym."""

        config = create_test_config()
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEWorkspaces(
            config=MiniSWETrialConfig(**config.model_dump(), results_dir=Path.cwd() / "results"),
            server_client=mock_server_client,
        )

        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)
        setup_run_swegym_mock(mock_to_thread, mock_runner_ray_remote)

        run_request = create_run_request()

        run_request.responses_create_params.max_output_tokens = 32
        with pytest.raises(HTTPException, match="max_output_tokens") as refused:
            await server.run(run_request)
        assert refused.value.status_code == 422
        mock_get_config_path.assert_not_called()
        mock_runner_ray_remote.remote.assert_not_called()
        mock_to_thread.assert_not_called()

        run_request.responses_create_params.max_output_tokens = None
        response = await server.run(run_request)

        assert_run_response(response)

        assert_run_swegym_called(mock_to_thread)

    @pytest.mark.parametrize("sampled", [False, True])
    @patch("environment_servers.mini_swe.app.get_first_server_config_dict")
    @patch("environment_servers.mini_swe.app.get_config_path")
    @patch("environment_servers.mini_swe.app.runner_ray_remote")
    @patch("asyncio.to_thread")
    async def test_run_puts_the_rollouts_sampling_values_in_the_model_url(
        self,
        mock_to_thread,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
        sampled,
    ) -> None:
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEWorkspaces(
            config=MiniSWETrialConfig(**create_test_config().model_dump(), results_dir=Path.cwd() / "results"),
            server_client=mock_server_client,
        )
        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)
        setup_run_swegym_mock(mock_to_thread, mock_runner_ray_remote)
        sampling = ModelCallSampling(temperature=1.0, top_p=1.0, max_output_tokens=8192)
        run_request = create_run_request()
        if sampled:
            run_request = run_request.model_copy(update={"model_sampling": sampling})

        await server.run(run_request)

        params = mock_runner_ray_remote.remote.call_args.args[1]
        segment = f"/ng-sampling/{encode_model_sampling(sampling)}" if sampled else ""
        assert params["base_url"] == f"http://0.0.0.0:8080{segment}/v1"

    def test_chat_cmp_to_responses_preserves_routed_experts(self) -> None:
        routed_experts = [
            [[0, 1]],
            [[2, 3]],
            [[4, 5]],
        ]
        messages = [
            {"role": "user", "content": "Fix this."},
            {"role": "assistant", "content": "Done."},
        ]
        responses = [
            {
                "provider_specific_fields": {
                    "prompt_token_ids": [1, 2],
                    "generation_token_ids": [3],
                    "generation_log_probs": [-0.1],
                    "routed_experts": routed_experts,
                }
            }
        ]

        output = MiniSWEAgentUtils.chat_cmp_to_responses(messages, responses)

        assert output[1]["routed_experts"] == routed_experts

    @patch("environment_servers.mini_swe.app.get_first_server_config_dict")
    @patch("environment_servers.mini_swe.app.get_config_path")
    @patch("environment_servers.mini_swe.app.runner_ray_remote")
    @patch("asyncio.to_thread")
    async def test_run_failed_execution(
        self,
        mock_to_thread,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
    ) -> None:
        """Test run method when run_swegym fails."""

        config = create_test_config(env="docker")
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEWorkspaces(
            config=MiniSWETrialConfig(**config.model_dump(), results_dir=Path.cwd() / "results"),
            server_client=mock_server_client,
        )

        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)

        # Mock Ray remote function
        mock_future = MagicMock()
        mock_runner_ray_remote.remote.return_value = mock_future

        # Mock asyncio.to_thread (ray.get) to raise an exception
        mock_to_thread.side_effect = Exception("run_swegym failed")

        run_request = create_run_request(instance_id="test_instance_456", temperature=0.3, top_p=0.95)

        with RequestFailureLog.capture() as log:
            response = await server.run(run_request)

        assert_run_response(
            response,
            expected_reward=0.0,
            expected_temperature=0.3,
            expected_top_p=0.95,
            expected_input_length=0,
        )

        (recorded,) = [e for e in log.report.events.values() if e.operation == "scored_despite_failure"]
        assert (recorded.boundary.value, recorded.failure_kind, recorded.stage) == (
            "agent",
            "agent_run_error",
            "agent",
        )
        assert "run_swegym failed" in recorded.failure_reason
        assert log.report.failure_id is None

        assert_run_swegym_called(mock_to_thread, instance_id="test_instance_456")

    @patch("environment_servers.mini_swe.app.get_first_server_config_dict")
    @patch("environment_servers.mini_swe.app.get_config_path")
    @patch("environment_servers.mini_swe.app.runner_ray_remote")
    @patch("asyncio.to_thread")
    async def test_a_cached_crash_is_recorded_again(
        self,
        mock_to_thread,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
        tmp_path,
        monkeypatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        config = create_test_config(env="docker").model_copy(update={"skip_if_exists": True})
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEWorkspaces(
            config=MiniSWETrialConfig(**config.model_dump(), results_dir=Path.cwd() / "results"),
            server_client=mock_server_client,
        )
        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)
        mock_to_thread.side_effect = Exception("run_swegym failed")
        run_request = create_run_request(instance_id="cached_instance")

        with RequestFailureLog.capture() as first:
            await server.run(run_request)
        mock_to_thread.reset_mock()
        with RequestFailureLog.capture() as replay:
            replayed = await server.run(run_request)

        # The run is not repeated; the cached result is returned with the event it was first saved with.
        mock_to_thread.assert_not_called()
        assert replayed.reward == 0.0
        assert "ng_saved_failure_report" not in replayed.model_dump()
        original = [e for e in first.report.events.items() if e[1].operation == "scored_despite_failure"]
        cached = [e for e in replay.report.events.items() if e[1].operation == "scored_despite_failure"]
        assert len(cached) == 1 and cached == original
        assert replay.report.failure_id is None

    @patch("environment_servers.mini_swe.app.get_first_server_config_dict")
    @patch("environment_servers.mini_swe.app.get_config_path")
    @patch("environment_servers.mini_swe.app.runner_ray_remote")
    @patch("asyncio.to_thread")
    async def test_run_swegym_not_found(
        self,
        mock_to_thread,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
    ) -> None:
        config = create_test_config(env="docker")
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEWorkspaces(
            config=MiniSWETrialConfig(**config.model_dump(), results_dir=Path.cwd() / "results"),
            server_client=mock_server_client,
        )

        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)

        # Mock Ray remote function
        mock_future = MagicMock()
        mock_runner_ray_remote.remote.return_value = mock_future

        # Mock asyncio.to_thread (ray.get) to raise FileNotFoundError
        mock_to_thread.side_effect = FileNotFoundError("run_swegym not found")

        run_request = create_run_request(instance_id="test_instance_789", temperature=0.2, top_p=1.0)

        response = await server.run(run_request)

        assert_run_response(
            response,
            expected_reward=0.0,
            expected_temperature=0.2,
            expected_top_p=1.0,
            expected_input_length=0,
        )

        assert_run_swegym_called(mock_to_thread, instance_id="test_instance_789")

    async def test_responses_without_an_agent_session_have_no_host_path(self) -> None:
        config = create_test_config(env="docker")
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        request_body = NeMoGymResponseCreateParamsNonStreaming(temperature=0.7, top_p=0.9, input="task")

        with pytest.raises(HTTPException, match="require an agent session") as error:
            await server.responses(SimpleNamespace(session={}, path_params={}), request_body)
        assert error.value.status_code == 422

    async def test_run_without_env_is_refused_before_starting_ray(self) -> None:
        config = create_test_config(env=None)
        server = MiniSWEAgent(config=config, server_client=MagicMock(spec=ServerClient))

        with patch("environment_servers.mini_swe.app.runner_ray_remote") as mock_runner_ray_remote:
            with pytest.raises(HTTPException, match="requires env") as error:
                await server.run(SimpleNamespace(), create_run_request())
        assert error.value.status_code == 422
        mock_runner_ray_remote.remote.assert_not_called()

    def test_endpoints_registration(self) -> None:
        config = create_test_config(env="docker")
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        app = server.setup_webserver()
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post("/v1/responses", json={"temperature": 0.7, "top_p": 0.9, "input": "task"})
        assert response.status_code == 422

        run_response = client.post("/run", json={})
        assert run_response.status_code != 404
        paths = {route.path for route in app.routes}
        assert {"/v1/agent_sessions", "/v1/agent_sessions/close", "/ng-rollout/{rollout_id}/v1/responses"} <= paths
