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

import asyncio
import json
from http.cookies import SimpleCookie
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import BaseModel

from environment_servers.single_agent_turn.app import (
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig, get_first_server_config_dict
from nemo_gym.rollouts import RolloutCollectionConfig, RolloutCollectionHelper
from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import (
    capture_observations,
    rejected_events,
    seed,
    setup,  # noqa: F401
)


class _Response:
    def __init__(self, payload: dict, cookies: dict[str, str] | None = None) -> None:
        self.payload = payload
        self.cookies = SimpleCookie(cookies or {})
        self.headers = {}
        self.ok = True
        self.status = 200

    async def read(self) -> bytes:
        return json.dumps(self.payload).encode()


def _resolved_config():
    return GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [
                        "resources_servers/swebench_pro/configs/swebench_pro.yaml",
                        "responses_api_agents/opencode_agent/configs/opencode_agent.yaml",
                        "environment_servers/single_agent_turn/configs/single_agent_turn.yaml",
                    ],
                    "policy_model": {"responses_api_models": {"dummy_model": {"entrypoint": "app.py"}}},
                    "policy_model_name": "test-model",
                    "environment_routing_mode": "taskset",
                    "environment_server_routes": {"swebench_pro:smoke": "swebench_pro_opencode"},
                    "swebench_pro_opencode_resources_server": {"_inherit_from": "swebench_pro_resources_server"},
                    "swebench_pro_opencode_agent": {"_inherit_from": "opencode_agent"},
                    "swebench_pro_opencode": {
                        "_inherit_from": "single_agent_turn",
                        "environment_servers": {
                            "single_agent_turn": {
                                "resources_server": {
                                    "type": "resources_servers",
                                    "name": "swebench_pro_opencode_resources_server",
                                },
                                "agent_server": {
                                    "type": "responses_api_agents",
                                    "name": "swebench_pro_opencode_agent",
                                },
                            }
                        },
                    },
                }
            ),
        )
    )


@pytest.mark.parametrize("outcome", ["completed", "initial-rejection", "later-rejection"])
async def test_session_composition_routes_collector_through_environment_and_responses(
    setup, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str
):
    agent, sandbox = setup
    if outcome != "completed":
        sandbox.events = rejected_events(after_work=outcome == "later-rejection")
        sandbox.result["return_code"] = 1
        capture_observations(sandbox, tmp_path)
    reward = {"completed": 1.0, "initial-rejection": 0.0, "later-rejection": 0.5}[outcome]
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    # The benchmark's existing allowlist is unchanged; this integration is opt-in.
    monkeypatch.setenv("NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING", "1")
    config = _resolved_config()
    agent_name = "swebench_pro_opencode_agent"
    resources_name = "swebench_pro_opencode_resources_server"
    environment_name = config.environment_server_routes["swebench_pro:smoke"]
    assert environment_name == "swebench_pro_opencode"
    agent.config = OpenCodeAgentConfig.model_validate(
        OmegaConf.to_container(get_first_server_config_dict(config, agent_name), resolve=True) | {"name": agent_name}
    )
    # Session routing must not require an execution-mode override.
    assert "execution_mode" not in type(agent.config).model_fields
    assert agent.config.opencode_config["permission"]["bash"]["*git submodule update*"] == "deny"
    agent.server_client.global_config_dict = config
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = config
    client._resolve_base_url.side_effect = lambda name: f"http://{name}:8000"
    environment = SingleAgentTurnEnvironmentServer(
        config=SingleAgentTurnEnvironmentServerConfig.model_validate(
            OmegaConf.to_container(get_first_server_config_dict(config, environment_name), resolve=True)
            | {"name": environment_name}
        ),
        server_client=client,
    )
    calls = []
    seed_id = None
    responses_body = None
    with (
        TestClient(agent.setup_webserver()) as agent_http,
        TestClient(environment.setup_webserver()) as environment_http,
    ):

        async def dispatch(*, server_name, url_path, json, cookies=None, headers=None, _on_transport_failure=None):
            nonlocal seed_id, responses_body
            body = json.model_dump(mode="json") if isinstance(json, BaseModel) else json
            calls.append((server_name, url_path, body))
            if server_name == environment_name:
                assert url_path == "/run"
                response = await asyncio.to_thread(environment_http.post, url_path, json=body)
                assert response.status_code == 200, response.text
                return _Response(response.json())
            if server_name == agent_name:
                assert url_path != "/run", "Environment collection must not call agent /run"
                agent_http.cookies.clear()
                agent_http.cookies.update(cookies or {})
                response = await asyncio.to_thread(agent_http.post, url_path, json=body, headers=headers)
                assert response.status_code == 200, response.text
                if url_path == "/v1/agent_sessions":
                    seed_id = body["agent_session_id"]
                    assert response.json()["agent_session_id"] == seed_id
                elif url_path.endswith("/v1/responses"):
                    responses_body = response.json()
                elif url_path == "/v1/agent_sessions/close":
                    assert body["agent_session_id"] == seed_id
                return _Response(response.json(), dict(response.cookies))
            assert server_name == resources_name
            if url_path == "/seed_session":
                assert body["task_data"]["patch"] == "grader-only"
                return _Response(
                    {
                        "resources_session_id": body["resources_session_id"],
                        "sandbox_access": seed().sandbox_access.model_dump(mode="json"),
                    },
                    {"session": "resources-cookie"},
                )
            assert cookies == {"session": "resources-cookie"}
            if url_path == "/verify":
                sandbox.disconnect.assert_awaited_once()
                assert body["response"] == responses_body
                return _Response({**body, "reward": reward, "evaluation_completed": True, "mask_sample": False})
            assert url_path == "/close_session"
            return _Response({"resources_session_id": body["resources_session_id"]})

        client.post = AsyncMock(side_effect=dispatch)
        monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", lambda *args, **kwargs: client)
        materialized = {
            "task_id": {"taskset": "swebench_pro:smoke", "task_id": "case-1"},
            "task_input": {
                "responses_create_params": {"input": "Fix the code"},
                "task_data": {"instance_id": "case-1", "patch": "grader-only"},
            },
        }
        collection_config = RolloutCollectionConfig(
            input_jsonl_fpath="unused.jsonl",
            output_jsonl_fpath="unused-output.jsonl",
            environment_routing_mode=config.environment_routing_mode,
            environment_server_routes=dict(config.environment_server_routes),
            num_repeats=1,
        )
        rows = RolloutCollectionHelper._preprocess_raw_rows(
            [(0, json.dumps(materialized), materialized)], collection_config
        )
        _, result = await next(RolloutCollectionHelper().run_examples(rows))
    assert result["failure"] is None, result
    assert result["result"]["reward"] == reward
    assert result["result"]["evaluation_completed"] is True
    assert result["result"]["mask_sample"] is False
    assert [path for _, path, _ in calls] == [
        "/run",
        "/seed_session",
        "/v1/agent_sessions",
        "/ng-rollout/0-0/v1/responses",
        "/v1/agent_sessions/close",
        "/verify",
        "/close_session",
    ]
    assert calls[0][0] == environment_name
    assert calls[3][2]["input"] == "Fix the code"
    assert "grader-only" not in json.dumps(calls[3][2])
    assert responses_body["status"] == ("completed" if outcome == "completed" else "failed")
    if outcome == "initial-rejection":
        assert responses_body["output"] == []
        assert responses_body["usage"]["total_tokens"] == 0
    else:
        assert responses_body["output"][-1]["content"][0]["text"] == "Fixed"
        assert responses_body["usage"]["total_tokens"] == 16
    assert not any(record.state is not None for record in agent._session_records.values())
    sandbox.stop.assert_not_awaited()
