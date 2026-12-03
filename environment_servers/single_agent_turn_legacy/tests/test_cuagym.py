# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import asyncio
import runpy
from pathlib import Path

import orjson
import pytest
from omegaconf import OmegaConf
from pydantic import ConfigDict

from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServerConfig
from environment_servers.single_agent_turn_legacy.cuagym import CuaGymEnvironmentServer
from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from nemo_gym.core import NeMoGymResponse
from nemo_gym.server_runtime import SimpleServer


@pytest.mark.parametrize("worker_import", [False, True])
def test_cuagym_entrypoint_uses_existing_component_environment(monkeypatch, worker_import):
    worker_app = object()
    started = []
    monkeypatch.setattr("nemo_gym.utils.server_process.is_nemo_gym_fastapi_entrypoint", lambda _: worker_import)

    def run_webserver(cls):
        started.append(cls.__name__)
        return worker_app

    monkeypatch.setattr(SimpleServer, "run_webserver", classmethod(run_webserver))
    namespace = runpy.run_path(
        str(Path(__file__).parents[1] / "cuagym.py"),
        run_name="environment_servers.single_agent_turn_legacy.worker_test",
    )
    assert started == (["CuaGymEnvironmentServer"] if worker_import else [])
    assert (namespace.get("app") is worker_app) == worker_import


class Reply:
    ok = True
    cookies = {}
    headers = {}

    def __init__(self, body):
        self.body = orjson.dumps(body)

    async def read(self):
        return self.body


class Client(ServerClient):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    calls: list = []
    fail_activation: bool = False
    lose_finalize_reply: bool = False

    def _resolve_base_url(self, name):
        return f"http://{name}:8000"

    async def post(self, server_name, url_path, **kwargs):
        self.calls.append((url_path, kwargs))
        body = kwargs.get("json")
        if url_path == "/seed_session":
            return Reply(
                {
                    "env_id": "browser",
                    "obs": [
                        {
                            "role": "user",
                            "content": "screen",
                            "is_env_state": True,
                            "step": 3,
                            "tab_context": {"active_tab": "tab-one"},
                        }
                    ],
                    "tools": [],
                }
            )
        if url_path == "/v1/agent_sessions":
            return Reply({"agent_session_id": body["agent_session_id"]})
        if url_path.endswith("/v1/responses"):
            if self.fail_activation:
                raise RuntimeError("agent transport failed")
            return Reply(
                NeMoGymResponse(
                    id="r1",
                    created_at=0,
                    model="m",
                    object="response",
                    output=[],
                    tool_choice="auto",
                    parallel_tool_calls=False,
                    tools=[],
                ).model_dump(mode="json")
            )
        if url_path == "/v1/agent_sessions/close":
            return Reply({"agent_session_id": body["agent_session_id"], "cleanup_confirmed": True})
        if url_path == "/finalize":
            if self.lose_finalize_reply:
                self.lose_finalize_reply = False
                import aiohttp

                raise aiohttp.ClientConnectionError("ack lost")
            return Reply(body | {"reward": 1.0, "evaluator_details": {"verified": True}})
        if url_path == "/close":
            return Reply({"success": True})
        raise AssertionError(url_path)


def server(fail=False):
    client = Client(
        head_server_config=BaseServerConfig(host="head", port=1),
        calls=[],
        fail_activation=fail,
        global_config_dict=OmegaConf.create(
            {
                "resources": {"resources_servers": {"cuagym": {"entrypoint": "app.py", "host": "r", "port": 1}}},
                "agent": {
                    "responses_api_agents": {"webarena_agent": {"entrypoint": "app.py", "host": "a", "port": 2}}
                },
            }
        ),
    )
    config = SingleAgentTurnLegacyEnvironmentServerConfig(
        name="environment",
        host="e",
        port=3,
        entrypoint="cuagym.py",
        resources_server={"type": "resources_servers", "name": "resources"},
        agent_server={"type": "responses_api_agents", "name": "agent"},
        resources_tool_transports=["direct_http"],
        default_episode_timeout_seconds=10,
    )
    return CuaGymEnvironmentServer(config=config, server_client=client), client


def row():
    return {
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "_ng_attempt_index": 0,
        "task_payload": {
            "task_id": "task",
            "sites": ["shopping"],
            "start_urls": ["http://shopping.test"],
            "intent": "complete task",
            "eval": {"eval_types": ["string_match"]},
        },
        "responses_create_params": {"input": "instruction"},
    }


@pytest.mark.asyncio
async def test_environment_owns_seed_agent_close_finalize_and_browser_cleanup():
    environment, client = server()
    result = await asyncio.wait_for(environment.run_legacy(row()), 5)
    paths = [path for path, _ in client.calls]
    assert paths[0:2] == ["/seed_session", "/v1/agent_sessions"]
    assert paths[-3:] == ["/v1/agent_sessions/close", "/finalize", "/close"]
    assert result["reward"] == 1.0
    assert result["evaluator_details"] == {"verified": True}
    seed = client.calls[1][1]["json"]
    assert seed["agent_context"]["values"]["env_id"] == "browser"
    assert seed["tool_accesses"][0]["base_url"].startswith("http://resources:8000")
    assert "task" not in seed
    activation = next(kwargs["json"] for path, kwargs in client.calls if path.endswith("/v1/responses"))
    activation = activation.model_dump(mode="json")
    assert activation["input"][-1]["step"] == 3
    assert activation["input"][-1]["tab_context"] == {"active_tab": "tab-one"}
    assert environment.checkpoint_mode_in_effect() == "restart_only"


@pytest.mark.asyncio
async def test_activation_failure_still_closes_agent_and_browser_without_verifying():
    environment, client = server(True)
    await asyncio.wait_for(environment.run_legacy(row()), 5)
    paths = [path for path, _ in client.calls]
    assert "/v1/agent_sessions/close" in paths
    assert paths[-1] == "/close"
    assert "/finalize" not in paths


@pytest.mark.asyncio
async def test_finalization_ack_loss_reuses_the_same_operation_id():
    environment, client = server()
    client.lose_finalize_reply = True
    result = await asyncio.wait_for(environment.run_legacy(row()), 5)
    finalizations = [kwargs["json"] for path, kwargs in client.calls if path == "/finalize"]
    assert len(finalizations) == 2
    assert finalizations[0] == finalizations[1]
    assert result["reward"] == 1.0
    assert client.calls[-1][0] == "/close"
