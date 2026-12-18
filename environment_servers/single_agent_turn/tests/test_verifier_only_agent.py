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

from pathlib import Path

import pytest

from environment_servers.single_agent_turn.app import SingleAgentTurnEnvironmentServer
from nemo_gym.core import NgFailureEvent
from tests.helpers.single_agent_turn import _environment_server, _request


def _server(agent: str = "simple_agent", entrypoint: str = "app.py") -> SingleAgentTurnEnvironmentServer:
    server, client = _environment_server()
    client.global_config_dict.agent.responses_api_agents = {
        agent: {"entrypoint": entrypoint, "model_server": {"name": "policy_model", "type": "responses_api_models"}}
    }
    client.global_config_dict.policy_model = {
        "responses_api_models": {"vllm_model": {"extra_body": {"temperature": 0.1}}}
    }
    return server


@pytest.mark.parametrize(
    ("agent", "entrypoint"),
    [
        ("simple_agent", "app.py"),
        ("langgraph_agent", "reflection_agent.py"),
        ("langgraph_agent", "rewoo_agent.py"),
        ("langgraph_agent", "parallel_thinking_agent.py"),
        ("langgraph_agent", "orchestrator_agent.py"),
    ],
)
def test_builtin_model_only_turn_accepts_inline_messages(agent: str, entrypoint: str) -> None:
    request = _request()
    task = request.task.task_input
    task.responses_create_params = type(task.responses_create_params).model_validate(
        {
            "input": [{"role": "user", "content": "How many sides does a triangle have?"}],
            "metadata": {"extra_body": '{"temperature":0.1}'},
        }
    )
    _server(agent, entrypoint).check_verifier_only_agent(request)


@pytest.mark.parametrize(
    "override",
    [
        {"tools": [{"type": "function", "name": "lookup", "parameters": {}, "strict": False}]},
        {"tool_choice": "required"},
        {"previous_response_id": "prior_response"},
        {"conversation": "prior_conversation"},
        {"prompt": {"id": "stored_prompt"}},
        {"input": [{"type": "function_call_output", "call_id": "old", "output": "cached"}]},
        {"metadata": {"extra_body": '{"tools":[{"type":"function","name":"lookup"}]}'}},
        {"metadata": {"extra_body": "[]"}},
    ],
)
def test_verifier_only_refuses_tool_settings_or_saved_context(override: dict) -> None:
    request = _request()
    task = request.task.task_input
    task.responses_create_params = type(task.responses_create_params).model_validate({"input": "hello"} | override)
    with pytest.raises(NgFailureEvent, match="verifier_sandbox"):
        _server().check_verifier_only_agent(request)


@pytest.mark.parametrize("key", ["extra_body", "request_overrides", "sampling_overrides"])
def test_verifier_only_rejects_tools_from_bound_model_configuration(key: str) -> None:
    server = _server()
    config = server.server_client.global_config_dict.policy_model.responses_api_models.vllm_model
    config[key] = {"tools": [{"type": "function", "name": "lookup"}]}
    with pytest.raises(NgFailureEvent, match=key):
        server.check_verifier_only_agent(_request())


def test_an_external_component_with_the_same_name_is_not_a_builtin_entrypoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replacement = tmp_path / "responses_api_agents" / "simple_agent"
    replacement.mkdir(parents=True)
    (replacement / "pyproject.toml").touch()
    (replacement / "app.py").touch()
    monkeypatch.setenv("NEMO_GYM_EXTRA_ROOTS", str(tmp_path))
    with pytest.raises(NgFailureEvent, match="reviewed built-in model-only agent entrypoint"):
        _server().check_verifier_only_agent(_request())


def test_verifier_only_rejects_unknown_agent_or_model_configuration() -> None:
    with pytest.raises(NgFailureEvent, match="reviewed built-in model-only agent entrypoint"):
        _server("langgraph_agent", "app.py").check_verifier_only_agent(_request())
    server = _server()
    del server.server_client.global_config_dict.policy_model
    with pytest.raises(NgFailureEvent, match="configured model server"):
        server.check_verifier_only_agent(_request())
