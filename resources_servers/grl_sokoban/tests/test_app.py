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
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from nemo_gym.openai_utils import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_utils import SESSION_ID_KEY, ServerClient
from resources_servers.grl_sokoban.app import (
    GrlSokobanResourcesServer,
    GrlSokobanResourcesServerConfig,
    SokobanSessionState,
)
from resources_servers.gymnasium import EnvResetRequest, EnvStepRequest


_RESET_CREATE_PARAMS = NeMoGymResponseCreateParamsNonStreaming(input="placeholder")


def _reset_payload(**metadata) -> dict:
    return EnvResetRequest(responses_create_params=_RESET_CREATE_PARAMS, **metadata).model_dump(mode="json")


def _step_payload(action_text: str, **metadata) -> dict:
    return {
        "responses_create_params": _RESET_CREATE_PARAMS.model_dump(mode="json"),
        "response": {
            "id": "resp_test",
            "object": "response",
            "created_at": 0.0,
            "status": "completed",
            "output": [
                {
                    "id": "msg_test",
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                    "content": [{"annotations": [], "text": action_text, "type": "output_text"}],
                }
            ],
            "model": "gpt-4.1",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        },
        **metadata,
    }


class TestApp:
    def test_sanity(self) -> None:
        config = GrlSokobanResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
        )
        GrlSokobanResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    def test_reset_and_step_flow(self) -> None:
        config = GrlSokobanResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        server = GrlSokobanResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        class FakeEnv:
            ACTION_LOOKUP = {1: "Up"}

            def reset(self, seed=None):  # noqa: ARG002
                return "Initial observation"

            def step(self, action):
                assert action == 1
                return "Next observation", 1.0, True, {"success": True}

            def close(self):
                pass

        with patch("resources_servers.grl_sokoban.app.SokobanEnv", return_value=FakeEnv()):
            app = server.setup_webserver()
            client = TestClient(app)

            response = client.post("/reset", json=_reset_payload(seed=123))
            assert response.status_code == 200
            assert "Initial observation" in response.json()["observation"]

            cookies = response.cookies
            response = client.post("/step", json=_step_payload("<action>Up</action>"), cookies=cookies)
            payload = response.json()
            assert response.status_code == 200
            assert payload["reward"] == 1.0
            assert payload["terminated"] is True
            assert payload["info"]["success"] is True
            assert payload["info"]["action_label"] == "Up"
            assert payload["info"]["total_reward"] == 1.0

    def test_reset_merges_metadata_into_env_config(self) -> None:
        config = GrlSokobanResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        server = GrlSokobanResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        class FakeEnv:
            ACTION_LOOKUP = {1: "Up"}

            def __init__(self, config):
                self.config = config

            def reset(self, seed=None):  # noqa: ARG002
                return "Board"

            def close(self):
                pass

        with patch("resources_servers.grl_sokoban.app.SokobanEnv", side_effect=FakeEnv) as env_ctor:
            app = server.setup_webserver()
            client = TestClient(app)
            response = client.post("/reset", json=_reset_payload(seed=7, dim_room=[5, 5], num_boxes=2))
            assert response.status_code == 200
            env_config = env_ctor.call_args.args[0]
            assert env_config["dim_room"] == [5, 5]
            assert env_config["num_boxes"] == 2

    def test_step_accepts_action_words_without_tags(self) -> None:
        config = GrlSokobanResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        server = GrlSokobanResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        class FakeEnv:
            ACTION_LOOKUP = {1: "Up", 2: "Down"}

            def reset(self, seed=None):  # noqa: ARG002
                return "Init"

            def step(self, action):
                assert action == 2
                return "Obs", 0.5, False, {"success": False}

            def close(self):
                pass

        with patch("resources_servers.grl_sokoban.app.SokobanEnv", return_value=FakeEnv()):
            app = server.setup_webserver()
            client = TestClient(app)

            seed_resp = client.post("/reset", json=_reset_payload())
            cookies = seed_resp.cookies
            resp = client.post("/step", json=_step_payload("I choose down."), cookies=cookies)
            payload = resp.json()
            assert resp.status_code == 200
            assert payload["terminated"] is False
            assert payload["reward"] == 0.5
            assert payload["info"]["action_label"] == "Down"

    def test_step_invalid_action_raises(self) -> None:
        config = GrlSokobanResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        server = GrlSokobanResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        class FakeEnv:
            ACTION_LOOKUP = {1: "Up"}

            def reset(self, seed=None):  # noqa: ARG002
                return "Init"

            def close(self):
                pass

        with patch("resources_servers.grl_sokoban.app.SokobanEnv", return_value=FakeEnv()):
            app = server.setup_webserver()
            client = TestClient(app)

            seed_resp = client.post("/reset", json=_reset_payload())
            cookies = seed_resp.cookies
            resp = client.post("/step", json=_step_payload("Move diagonally"), cookies=cookies)
            assert resp.status_code == 400
            assert resp.json()["detail"].startswith("Unable to parse action")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("terminated", "truncated"), [(True, False), (False, True)])
    async def test_terminal_step_releases_session_state(self, terminated: bool, truncated: bool) -> None:
        config = GrlSokobanResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        server = GrlSokobanResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        env = MagicMock()
        server.session_id_to_state["sid"] = SokobanSessionState(env=env, observation="board")

        with patch.object(type(server), "step", new=AsyncMock(return_value=(None, 0.0, terminated, truncated, {}))):
            response = await server._step_endpoint(
                EnvStepRequest.model_validate(_step_payload("<action>Up</action>")),
                SimpleNamespace(session={SESSION_ID_KEY: "sid"}),
            )

        assert response.terminated is terminated
        assert response.truncated is truncated
        assert "sid" not in server.session_id_to_state
        env.close.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_cleanup_is_idempotent_under_concurrent_calls(self) -> None:
        config = GrlSokobanResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        server = GrlSokobanResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        env = MagicMock()
        server.session_id_to_state["sid"] = SokobanSessionState(env=env, observation="board")
        both_steps_started = asyncio.Event()
        started = 0

        async def finish_together(*_args, **_kwargs):
            nonlocal started
            started += 1
            if started == 2:
                both_steps_started.set()
            await both_steps_started.wait()
            return None, 0.0, True, False, {}

        request = EnvStepRequest.model_validate(_step_payload("<action>Up</action>"))
        http_request = SimpleNamespace(session={SESSION_ID_KEY: "sid"})
        with patch.object(type(server), "step", new=finish_together):
            responses = await asyncio.gather(
                server._step_endpoint(request, http_request),
                server._step_endpoint(request, http_request),
            )
        await server.close_session("sid")

        assert all(response.terminated for response in responses)
        assert "sid" not in server.session_id_to_state
        env.close.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_reset_releases_replaced_environment(self) -> None:
        config = GrlSokobanResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
        server = GrlSokobanResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        old_env = MagicMock()
        new_env = MagicMock()
        new_env.reset.return_value = "new board"
        server.session_id_to_state["sid"] = SokobanSessionState(env=old_env, observation="old board")

        with patch("resources_servers.grl_sokoban.app.SokobanEnv", return_value=new_env):
            await server.reset({}, "sid")

        old_env.close.assert_called_once_with()
        assert server.session_id_to_state["sid"].env is new_env
