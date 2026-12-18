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
"""Exercise reward projection, judge retries and configuration at the real verifier."""

import sys
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from resources_servers.saas_bench.app import SaasResources, SaasResourcesConfig
from resources_servers.saas_bench.schemas import SaasVerifyRequest
from responses_api_agents.saas_bench_agent.response import actor_response
from responses_api_agents.saas_bench_agent.schemas import SaasBenchRunRequest
from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE


@pytest.fixture
def server(tmp_path, monkeypatch):
    for name in list(sys.modules):
        if name == "saas_bench" or name.startswith("saas_bench."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(RELEASE))
    monkeypatch.setattr(SaasResources, "_prepare_runtime", lambda self: None)
    return SaasResources(
        config=SaasResourcesConfig(
            host="127.0.0.1",
            port=1234,
            name="saas",
            entrypoint="app.py",
            domain="agent",
            verified=False,
            description="SaaS grading",
            model_name="policy",
            output_root=str(tmp_path),
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def request(result):
    row = SaasBenchRunRequest.model_validate(
        {
            "responses_create_params": {"input": "task"},
            "_ng_rollout_id": "rollout-1",
            "verifier_metadata": {
                "task_id": "fixture",
                "category_id": "Fixture",
                "source_sha256": "source",
                "benchmark_version": "v1.1",
                "purpose": "evaluation",
            },
        }
    )
    response = actor_response(row, result, harness="opencode_browser_use_mcp", model_name="policy")
    response = type(response).model_validate(
        {**response.model_dump(mode="json"), "id": "actor-terminal", "saas_bench_result": result}
    )
    return SaasVerifyRequest.model_validate(
        {**row.model_dump(mode="json"), "_ng_rollout_id": "rollout-1", "response": response}
    )


@pytest.mark.parametrize("reward", [0.0, 0.25, 1.0])
def test_live_worker_verdict_reaches_http_result_without_trajectory(server, reward):
    result = {
        "status": "completed",
        "mask_sample": False,
        "artifacts": "/episode",
        "verify": {"status": "PASS" if reward == 1 else "FAIL", "score": reward},
        "agent_output": "done",
        "native_trajectory": [{"type": "text", "part": {"text": "done"}}],
    }
    response = TestClient(server.setup_webserver()).post("/verify", json=request(result).model_dump(mode="json"))
    assert response.status_code == 200, response.text
    output = response.json()
    assert output["reward"] == reward and not output["mask_sample"]
    assert output["response"]["id"] == "actor-terminal"
    assert "ng_trajectory" not in output


@pytest.mark.parametrize("missing", ["training_capture_root", "llm_rubric_manifest", "llm_judge_config_path"])
def test_grpo_requires_each_judge_input(server, missing):
    values = {
        **server.config.model_dump(),
        "purpose": "grpo",
        "training_capture_root": "capture",
        "llm_rubric_manifest": "rubrics",
        "llm_judge_config_path": "judge",
    }
    values[missing] = None
    with pytest.raises(ValueError, match="GRPO verification requires"):
        SaasResourcesConfig.model_validate(values)


@pytest.mark.asyncio
async def test_failed_judgments_are_masked_and_retried_success_is_reused(server, tmp_path, monkeypatch):
    server.config.purpose = "grpo"
    server.config.training_capture_root = str(tmp_path)
    for name in ["rubrics", "judge"]:
        (tmp_path / name).write_text("{}")
    server.config.llm_rubric_manifest = str(tmp_path / "rubrics")
    server.config.llm_judge_config_path = str(tmp_path / "judge")
    calls = []

    def judge(*args):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("judge 503")
        return {"reward": 0.25, "mask_sample": False}

    monkeypatch.setattr(SaasResources, "_judge", judge)
    row = request(
        {
            "status": "completed",
            "training_judge_pending": True,
            "mask_sample": True,
            "failure_kind": "saas_bench:training_pending",
            "artifacts": "/episode",
            "agent_output": "done",
            "native_trajectory": [{"type": "text", "part": {"text": "done"}}],
        }
    )
    first = await server.verify(row)
    assert first.mask_sample and first.failure_kind
    assert not list(tmp_path.rglob("judgment.json"))
    second = await server.verify(row)
    assert not second.mask_sample and second.reward == 0.25
    third = await server.verify(row)
    assert third.reward == 0.25 and len(calls) == 2
    assert third.response.output == row.response.output


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_fails", [False, True])
async def test_standard_environment_orders_real_agent_and_verifier_routes(server, monkeypatch, tmp_path, worker_fails):
    """Exercise the shipped episode owner, real HTTP routes and attempt identity."""
    from http.cookies import SimpleCookie
    from types import SimpleNamespace
    from urllib.parse import urlsplit

    import httpx
    from aiohttp import ClientResponseError
    from omegaconf import OmegaConf
    from yarl import URL

    from environment_servers.single_agent_turn_legacy.app import (
        SingleAgentTurnLegacyEnvironmentServer,
        SingleAgentTurnLegacyEnvironmentServerConfig,
    )
    from nemo_gym.client import server_client as transport
    from nemo_gym.config import AgentServerRef, BaseServerConfig, ResourcesServerRef
    from responses_api_agents.saas_bench_agent.tests.test_v11 import configuration
    from responses_api_agents.saas_bench_agent.v11_app import SaasV11Agent

    events = []
    monkeypatch.setattr(SaasV11Agent, "_prepare_runtime", lambda self: None)

    async def execute(self, row):
        events.append(("actor", row.capture_rollout_id))
        if worker_fails:
            raise OSError("worker unavailable")
        return {
            "status": "completed",
            "mask_sample": False,
            "artifacts": "/episode",
            "verify": {"status": "FAIL", "score": 0.25},
            "agent_output": "done",
            "native_trajectory": [],
        }

    monkeypatch.setattr(SaasV11Agent, "_execute", execute)
    close = SaasV11Agent._close_agent_session_state

    async def record_close(self, state):
        events.append(("close", state.request.episode_id.capture_key))
        return await close(self, state)

    monkeypatch.setattr(SaasV11Agent, "_close_agent_session_state", record_close)
    project = SaasResources._response

    def record_grade(self, body, result):
        events.append(("grade", body.capture_rollout_id))
        return project(self, body, result)

    monkeypatch.setattr(SaasResources, "_response", record_grade)
    global_config = OmegaConf.create(
        {
            "observability_enabled": True,
            "agent": {
                "responses_api_agents": {
                    "saas_bench_agent": {"host": "agent", "port": 8000, "entrypoint": "v11_app.py"}
                }
            },
            "resources": {
                "resources_servers": {"saas_bench": {"host": "resources", "port": 8000, "entrypoint": "app.py"}}
            },
        }
    )
    client = ServerClient(head_server_config=BaseServerConfig(host="head", port=1), global_config_dict=global_config)
    actor_config = configuration(tmp_path)
    actor_config.name = "agent"
    actor = SaasV11Agent(config=actor_config, server_client=client)
    server.server_client = client
    apps = {"agent": actor.setup_webserver(), "resources": server.setup_webserver()}

    class Reply:
        def __init__(self, reply):
            self.reply = reply
            self.ok = reply.status_code < 400
            self.status = reply.status_code
            self.headers = reply.headers
            self.cookies = SimpleCookie()
            for key, value in reply.cookies.items():
                self.cookies[key] = value
            self.content = self
            self.request_info = SimpleNamespace(
                url=URL(str(reply.url)), real_url=URL(str(reply.url)), method="POST", headers={}
            )

        async def read(self):
            return self.reply.content

        def raise_for_status(self):
            if not self.ok:
                raise ClientResponseError(
                    self.request_info, (), status=self.status, message=self.reply.reason_phrase, headers=self.headers
                )

    async def send(method, url, **kwargs):
        name = urlsplit(url).hostname
        options = {key: value for key, value in kwargs.items() if not key.startswith("_")}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=apps[name]), base_url=f"http://{name}:8000"
        ) as http:
            return Reply(await http.request(method, url, **options))

    monkeypatch.setattr(transport, "request", send)
    environment = SingleAgentTurnLegacyEnvironmentServer(
        config=SingleAgentTurnLegacyEnvironmentServerConfig(
            name="environment",
            host="environment",
            port=8000,
            entrypoint="app.py",
            agent_server=AgentServerRef(type="responses_api_agents", name="agent"),
            resources_server=ResourcesServerRef(type="resources_servers", name="resources"),
            default_episode_timeout_seconds=10,
            cleanup_timeout_seconds=10,
        ),
        server_client=client,
    )
    row = request_row = request({"agent_output": "done", "native_trajectory": []}).model_dump(mode="json")
    row.pop("response")
    row.update(task_id="fixture", _ng_rollout_id="integration", _ng_attempt_index=2)
    row["agent_context"] = {
        "agent": {
            "values": {"row": {key: request_row[key] for key in ["responses_create_params", "verifier_metadata"]}}
        }
    }
    result = await environment.run_legacy(row)
    if worker_fails:
        assert result["_ng_failure_terminal"] is False, result
        assert events == [("actor", "integration-a2"), ("close", "integration-a2")]
    else:
        assert result["reward"] == 0.25 and not result["mask_sample"], result
        assert events == [("actor", "integration-a2"), ("close", "integration-a2"), ("grade", "integration-a2")]
        assert result["native_diagnostics"]["rollout_id"] == "integration-a2"


def test_judge_reads_closed_worker_evidence_and_configured_model(server, tmp_path, monkeypatch):
    import base64
    import hashlib
    import importlib
    import json

    verifier = importlib.import_module("saas_bench.v5_exploration_guided.llm_verifier")
    rollout_id = "rollout-1"
    identity = hashlib.sha256(rollout_id.encode()).hexdigest()
    episode = tmp_path / identity
    (episode / "browser").mkdir(parents=True)
    (episode / "browser/observation.json").write_text('{"url":"http://app"}')
    rubric = tmp_path / "rubric.json"
    rubric.write_text(json.dumps({"task": {"id": "fixture"}}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "fixture": {
                    "path": str(rubric),
                    "sha256": hashlib.sha256(rubric.read_bytes()).hexdigest(),
                    "source_sha256": "source",
                }
            }
        )
    )
    judge = tmp_path / "judge.json"
    judge.write_text(json.dumps({"models": {"judge": {"model": "configured-vision-judge"}}}))
    server.config.training_capture_root = str(tmp_path)
    server.config.llm_rubric_manifest = str(manifest)
    server.config.llm_judge_config_path = str(judge)
    image = "data:image/png;base64," + base64.b64encode(b"screenshot").decode()
    call = {
        "rollout_id": rollout_id,
        "request": {
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}]}],
            "tools": [
                {
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": ["string", "null"]}, "b": {"type": {"const": "object"}}},
                    }
                }
            ],
        },
        "response": {"choices": [{"message": {"content": "done"}}]},
    }
    (tmp_path / (identity + ".jsonl")).write_text(json.dumps(call) + "\n")
    observations = []

    def score(task, rubric, evidence, images, output, *, config):
        observations.append((evidence, images, config))
        return {"reward": 0.5, "mask_sample": False}

    monkeypatch.setattr(verifier, "score", score)
    result = {"artifacts": str(episode), "native_trajectory": [{"type": "text", "part": {"text": "done"}}]}
    verdict = server._judge(request(result), result, tmp_path / "judgments/result", rollout_id)
    assert verdict == {"reward": 0.5, "mask_sample": False}
    evidence, images, config = observations[0]
    assert evidence["complete"] and evidence["image_count"] == len(images) == 1
    assert evidence["browser_observations"][0]["observation"]["url"] == "http://app"
    assert config["models"]["judge"]["model"] == "configured-vision-judge"


@pytest.mark.asyncio
async def test_committed_verifier_fixtures():
    from nemo_gym.verification import exercise_verifier_fixture
    from resources_servers.saas_bench.app import VERIFIER_FIXTURE

    results = await exercise_verifier_fixture(
        VERIFIER_FIXTURE, reward_range=(0.0, 1.0), higher_is_better=True, determinism="stochastic"
    )
    assert {result.kind for result in results} == {"full_reward", "zero_reward", "malformed"}
