# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from fastapi import HTTPException
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.agents.workspace_trial import WorkspaceTrialAgentConfig
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import WORKSPACE_TRIAL_TOKEN_ENV, BaseServerConfig
from nemo_gym.core.episode_context import current_rollout_id
from nemo_gym.core.model_call_sampling import current_model_sampling_segment, decode_model_sampling
from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime.workspace_trials import WorkspaceTrialServer
from responses_api_agents.anyterminal_agent.app import AnyTerminalAgent
from responses_api_agents.anyterminal_agent.models import AnyTerminalRunRequest, AnyTerminalVerifyResponse


class Trial(WorkspaceTrialServer[AnyTerminalRunRequest]):
    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        return NeMoGymResponse(
            id="result",
            model="fixture",
            object="response",
            created_at=1,
            output=[],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
        )

    async def run(self, body: AnyTerminalRunRequest, capture_tokens: bool = False) -> AnyTerminalVerifyResponse:
        if body.responses_create_params.input == "unavailable":
            raise HTTPException(503, detail="fixture unavailable", headers={"x-ng-trial-id": "attempt"})
        return AnyTerminalVerifyResponse(
            response=await self.responses(body.responses_create_params),
            responses_create_params=body.responses_create_params,
            reward=1.0,
            instance_config={
                "rollout": current_rollout_id(),
                "capture": capture_tokens,
                "temperature": decode_model_sampling(current_model_sampling_segment()).temperature,
            },
        )


def test_public_trial_keeps_policy_correlation_and_failure_evidence(monkeypatch):
    monkeypatch.setenv(WORKSPACE_TRIAL_TOKEN_ENV, "trial-credential")
    address = BaseServerConfig(host="127.0.0.1", port=1)
    config = OmegaConf.create({"token_id_capture": {"enabled": True, "all_agents": True}})
    client = ServerClient(head_server_config=address, global_config_dict=config)
    agent_config = WorkspaceTrialAgentConfig(
        name="trial",
        host=address.host,
        port=1,
        entrypoint="app.py",
        workspace_environment={"name": "owner", "type": "environment_servers"},
    )
    owner = Trial(config=agent_config, server_client=client).setup_webserver()
    public = AnyTerminalAgent(config=agent_config, server_client=client).setup_webserver()
    sent = []

    async def post(
        self, *, server_name, url_path, params, cookies, data, headers, allow_redirects, _resend_after_disconnect
    ):
        assert server_name == "owner"
        assert not allow_redirects and not _resend_after_disconnect
        sent.append(data)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=owner), base_url="http://owner") as session:
            result = await session.post(url_path, params=params, content=data, headers=headers)
        return SimpleNamespace(
            read=AsyncMock(return_value=result.content), headers=result.headers, status=result.status_code
        )

    monkeypatch.setattr(ServerClient, "post", post)
    with TestClient(owner) as private, TestClient(public) as interface:
        row = {
            "_ng_rollout_id": "7-2",
            "_ng_model_sampling": {"temperature": 0.3},
            "responses_create_params": {"input": "fixture"},
        }
        assert private.post("/run", json=row).status_code == 403
        schema = interface.get("/openapi.json").json()["paths"]["/run"]["post"]["responses"]["200"]
        assert "AnyTerminalVerifyResponse" in schema["content"]["application/json"]["schema"]["$ref"]
        for skip in (False, True):
            row["_ng_skip_token_capture"] = skip
            raw = json.dumps(row, indent=2).encode()
            result = interface.post("/run?capture_tokens=1", content=raw, headers={"Content-Type": "application/json"})
            assert result.status_code == 200, result.text
            assert result.json()["reward"] == 1.0
            assert result.json()["instance_config"] == {"rollout": "7-2", "capture": not skip, "temperature": 0.3}
            assert sent[-1] == raw

        row["responses_create_params"]["input"] = "unavailable"
        failure = interface.post("/run", json=row)
        assert failure.status_code == 503
        assert failure.headers["x-ng-trial-id"] == "attempt"
        assert failure.json() == {"detail": "fixture unavailable"}
        assert len(sent) == 3
