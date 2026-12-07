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
"""Shared fakes for the window-RL tests (long-poll /run)."""

import json
from http.cookies import SimpleCookie
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponse
from nemo_gym.trajectory import AgentEpisode, AgentObservationBundle
from responses_api_agents.nooa_agent.app import NOOAAgentRunRequest
from responses_api_agents.nooa_agent.config import NOOAAgentConfig


class FakeHTTPResponse:
    def __init__(self, payload: dict, *, status: int = 200, cookie: tuple[str, str] | None = None) -> None:
        self._payload = json.dumps(payload).encode()
        self.status = status
        self.ok = status < 400
        self.content = SimpleNamespace(read=self.read)
        self.cookies = SimpleCookie()
        if cookie:
            self.cookies[cookie[0]] = cookie[1]

    async def read(self) -> bytes:
        return self._payload

    def raise_for_status(self) -> None:
        if not self.ok:
            raise aiohttp.ClientResponseError(
                request_info=MagicMock(real_url="http://resources.test"),
                history=(),
                status=self.status,
                message=f"HTTP {self.status}",
            )


def config(**overrides: object) -> NOOAAgentConfig:
    values: dict[str, object] = {
        "name": "nooa_agent",
        "host": "127.0.0.1",
        "port": 9000,
        "entrypoint": "app.py",
        "resources_server": {"type": "resources_servers", "name": "resources"},
        "model_server": {"type": "responses_api_models", "name": "policy"},
        "nooa": {
            "agent_class": "responses_api_agents.nooa_agent.example_agent:GymResourceAgent",
            "invocation_adapter": "responses_api_agents.nooa_agent.tests.test_runner:invoke_policy",
        },
        # The first rollout pays a one-time NOOA startup cost; keep the episode budget above it.
        "window_episode_timeout_secs": 15,
    }
    values.update(overrides)
    return NOOAAgentConfig.model_validate(values)


def body(**extras: object) -> NOOAAgentRunRequest:
    return NOOAAgentRunRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "Weather in Paris?"}]},
            "task_id": "task-1",
        }
        | extras
    )


def request(cookie: str = "incoming") -> SimpleNamespace:
    return SimpleNamespace(cookies={"session": cookie}, path_params={}, url=SimpleNamespace(path="/run"))


def episode() -> AgentEpisode:
    return AgentEpisode(
        response=NeMoGymResponse(
            id="nooa-test",
            created_at=0,
            model="nooa",
            object="response",
            output=[],
            parallel_tool_calls=False,
            tool_choice="none",
            tools=[],
        ),
        observations=AgentObservationBundle(source="nooa", records=[], gaps=[]),
    )


def server_client() -> ServerClient:
    return ServerClient.model_construct(head_server_config=MagicMock(), global_config_dict={})
