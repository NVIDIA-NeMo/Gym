# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public session API, including retries, refused grants, and closed activation."""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from responses_api_agents.agentvista_agent.app import AgentVistaAgent, AgentVistaConfig
from responses_api_agents.agentvista_agent.runtime import HARNESS_VERSION


@pytest.mark.parametrize("harness", ["default", "opencode"])
def test_session_activation_is_ungraded_replayed_and_closed(tmp_path, monkeypatch, harness):
    from types import SimpleNamespace

    import nemo_gym.config.global_config as global_config
    from environment_servers.agentvista.app import AgentVistaWorkspaceConfig, AgentVistaWorkspaces
    from nemo_gym.config import GlobalConfigDictParser, get_first_server_config_dict
    from nemo_gym.server_runtime.workspace_trials import WORKSPACE_TRIAL_TOKEN_ENV

    cfg = OmegaConf.create(
        {
            "observability_enabled": False,
            "agentvista_agent": {
                "responses_api_agents": {
                    "agentvista_agent": {
                        "host": "127.0.0.1",
                        "port": 18182,
                        "entrypoint": "app.py",
                        "source_root": str(tmp_path),
                        "dataset": str(tmp_path / "tasks.json"),
                        "image_folder": str(tmp_path),
                        "output_root": str(tmp_path / "outputs"),
                        "model_name": "fixture",
                        "harness": harness,
                        "model_server": {"type": "responses_api_models", "name": "policy_model"},
                    }
                }
            },
        }
    )
    original = AgentVistaWorkspaceConfig(
        name="agentvista_agent", **get_first_server_config_dict(cfg, "agentvista_agent")
    ).model_dump(exclude={"agent_name"})
    GlobalConfigDictParser().place_workspace_servers(cfg)
    monkeypatch.setattr(global_config, "_GLOBAL_CONFIG_DICT", cfg)
    monkeypatch.setenv(WORKSPACE_TRIAL_TOKEN_ENV, "fixture-owner-token")
    client = ServerClient(head_server_config=BaseServerConfig(host="127.0.0.1", port=18181), global_config_dict=cfg)
    public = get_first_server_config_dict(cfg, "agentvista_agent")
    owner_name = public.workspace_environment.name
    owner_data = dict(get_first_server_config_dict(cfg, owner_name))
    owner_data["port"] = 18183
    owner = AgentVistaWorkspaces(config=AgentVistaWorkspaceConfig(name=owner_name, **owner_data), server_client=client)
    # Check persisted bytes as well as values: JSON integers and floats yield different cache keys.
    import json

    assert json.dumps(owner._binding_config(), sort_keys=True) == json.dumps(original, sort_keys=True)
    agent = AgentVistaAgent(config=AgentVistaConfig(name="agentvista_agent", **public), server_client=client)
    monkeypatch.setattr(AgentVistaAgent, "resolve_model_base_url", lambda *args: "http://model.invalid/v1")
    raw = {
        "artifacts": str(tmp_path),
        "verification_pending": True,
        "mask_sample": True,
        "verify": {"status": "ERROR"},
        "judge_responses": ["<answer>42</answer>"],
        "agent_output": "42",
    }
    execute = AsyncMock(return_value=raw)
    monkeypatch.setattr(AgentVistaWorkspaces, "_execute", execute)
    service = TestClient(owner.setup_webserver())

    async def post_to_owner(self, *, server_name, url_path, headers, json, **options):
        assert server_name == owner_name and not options["_resend_after_disconnect"]
        reply = service.post(url_path, headers=headers, json=json)
        assert reply.status_code == 200, reply.text
        return SimpleNamespace(
            ok=reply.is_success,
            status=reply.status_code,
            headers=reply.headers,
            read=AsyncMock(return_value=reply.content),
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(ServerClient, "post", post_to_owner)
    metadata = {
        "task_id": "task",
        "category_id": "fixture",
        "source_sha256": "hash",
        "harness_version": HARNESS_VERSION,
    }
    seed = {
        "agent_session_id": "session-1",
        "episode_id": {"rollout_id": "rollout-1"},
        "task_id": {"taskset": "fixture", "task_id": "task"},
        "agent_context": {"values": {"verifier_metadata": metadata}},
    }
    with service, TestClient(agent.setup_webserver()) as api:
        assert service.post("/close", json={"agent_session_id": "unknown"}).status_code == 403
        assert api.post("/v1/responses", json={"input": "Act"}).status_code == 409
        for _ in range(2):
            response = api.post("/v1/agent_sessions", json=seed)
            assert response.status_code == 200, response.text
        response = api.post("/v1/responses", json={"input": "Act"})
        assert response.status_code == 200, response.text
        assert response.json()["agentvista_result"]["verification_pending"] is True
        assert response.json()["agentvista_result"]["mask_sample"] is True
        assert execute.await_args.args[0].capture_rollout_id == "rollout-1"
        close = {"agent_session_id": "session-1", "episode_id": seed["episode_id"]}
        first = api.post("/v1/agent_sessions/close", json=close)
        second = api.post("/v1/agent_sessions/close", json=close)
        assert first.status_code == second.status_code == 200
        assert first.json() == second.json()
        assert first.json()["agent_observations"]["gaps"]
        assert first.json()["cleanup_confirmed"] is True
        assert api.post("/v1/responses", json={"input": "Act"}).status_code == 409
        assert api.post("/v1/agent_sessions", json=seed).status_code == 409
        assert execute.await_count == 1
        assert "session-1" in owner._closed and not owner._activations
        assert execute.await_args.kwargs["model_url"] == "http://model.invalid/v1"
