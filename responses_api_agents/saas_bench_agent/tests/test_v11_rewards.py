# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check reward attribution against real served-call/witness helpers."""

import hashlib
import json
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.client import ServerClient
from responses_api_agents.saas_bench_agent.app import SaasBenchAgent
from responses_api_agents.saas_bench_agent.schemas import SaasBenchRunRequest
from responses_api_agents.saas_bench_agent.tests.test_v11 import configuration
from responses_api_agents.saas_bench_agent.v11_app import SaasV11Agent
from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE


@pytest.fixture
def agent(tmp_path, monkeypatch):
    # Production servers isolate releases in separate processes. A shared test
    # interpreter may already hold the other benchmark release.
    for name in list(sys.modules):
        if name == "saas_bench" or name.startswith("saas_bench."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(RELEASE))
    return SaasV11Agent(
        config=configuration(
            tmp_path,
            purpose="grpo",
            training_capture_root=str(tmp_path / "capture"),
            llm_rubric_manifest="rubrics.json",
            llm_judge_config_path="judge.json",
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def body():
    return SaasBenchRunRequest.model_validate(
        {
            "responses_create_params": {"input": "Create a record"},
            "_ng_rollout_id": "rollout-1",
            "_ng_model_sampling": {"temperature": 1, "top_p": 1, "max_output_tokens": 16384},
            "verifier_metadata": {
                "task_id": "fixture",
                "category_id": "Fixture",
                "source_sha256": "source",
                "harness_version": "opencode-browser-use-mcp-2.0.0",
                "benchmark_version": "v1.1",
                "purpose": "grpo",
            },
        }
    )


def episode(agent, judgment):
    capture = __import__("pathlib").Path(agent.config.training_capture_root)
    capture.mkdir()
    content = "I created the record"
    completion = {
        "id": "chatcmpl-actor",
        "object": "chat.completion",
        "created": 1,
        "model": "policy",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
    }
    call = {"rollout_id": "rollout-1", "wrapper_role": "actor", "response": completion, "capture_response": completion}
    (capture / (hashlib.sha256(b"rollout-1").hexdigest() + ".jsonl")).write_text(json.dumps(call) + "\n")
    return {
        "status": "completed",
        "training_judge_pending": True,
        "mask_sample": True,
        "failure_kind": "saas_bench:training_pending",
        "artifacts": "/episode",
        "agent_output": content,
        "native_trajectory": [{"type": "text", "part": {"text": content}}],
        "inner_model_witnesses": [
            {
                "response_id": "chatcmpl-actor",
                "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
                "tool_call_ids": [],
            }
        ],
        "llm_judgment": judgment,
    }


@pytest.mark.parametrize("reward", [0.0, 0.25, 1.0])
def test_measured_rewards_bind_inner_actor_and_diagnostics(agent, reward):
    result = episode(agent, {"reward": reward, "mask_sample": False})
    response = agent._response(body(), result)
    assert response.reward == reward and response.mask_sample is False
    assert response.response.id == "chatcmpl-actor"
    assert response.native_metrics["weighted_score"] == reward
    assert response.native_diagnostics["graded_response_id"] == response.response.id
    assert response.native_diagnostics["verifier"]["reward_source"] == "llm_judge"
    assert response.failure_kind is None


@pytest.mark.parametrize("judgment", [None, {"reward": 0.0, "mask_sample": True, "failure_reason": "provider_failed"}])
def test_judge_fault_is_masked_preserving_inner_output(agent, judgment):
    response = agent._response(body(), episode(agent, judgment))
    assert response.mask_sample and response.reward == 0
    assert response.verify_status == "JUDGE_ERROR"
    assert response.response.id == "chatcmpl-actor"
    assert not response.native_metrics and not response.native_diagnostics


@pytest.mark.parametrize("fault", ["witness", "cross_rollout", "missing"])
def test_unbound_capture_never_reports_measured_reward(agent, fault):
    result = episode(agent, {"reward": 1.0, "mask_sample": False})
    if fault == "witness":
        result["inner_model_witnesses"][0]["response_id"] = "unrelated"
    else:
        path = next(__import__("pathlib").Path(agent.config.training_capture_root).glob("*.jsonl"))
        if fault == "missing":
            path.unlink()
        else:
            path.write_text(path.read_text().replace("rollout-1", "rollout-other"))
    response = agent._response(body(), result)
    assert response.mask_sample and response.reward == 0
    assert response.verify_status == "CAPTURE_ERROR"
    assert not response.native_metrics and not response.native_diagnostics


@pytest.mark.asyncio
async def test_judge_exception_preserves_completed_actor_and_fault_receipt(agent, tmp_path, monkeypatch):
    result = episode(agent, None)
    result.pop("llm_judgment")
    output = tmp_path / "episode"
    output.mkdir()
    monkeypatch.setattr(SaasBenchAgent, "_episode", AsyncMock(return_value=result))

    def unavailable(*args):
        raise RuntimeError("provider_failed")

    monkeypatch.setattr(SaasV11Agent, "_judge", unavailable)
    outcome = await agent._episode(body(), output, "fingerprint", "rollout-1")
    assert outcome["status"] == "completed"
    assert outcome["llm_judgment"]["mask_sample"]
    assert (output / "result.json").exists()
    assert json.loads((output / "result.json").read_text())["agent_output"] == "I created the record"


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value", [("purpose", "evaluation"), ("benchmark_version", "v1.0")])
async def test_cross_version_or_mode_rows_rejected_before_actor(agent, field, value):
    request = body()
    request.verifier_metadata[field] = value
    with pytest.raises(ValueError, match=field):
        await agent._execute(request)


@pytest.mark.parametrize("reward", [0.0, 0.25, 1.0])
def test_http_aggregation_preserves_model_stop_rewards_with_partial_health(agent, reward):
    from fastapi.testclient import TestClient

    row = {
        "reward": reward,
        "mask_sample": False,
        "verify_status": "JUDGED",
        "category_id": "Fixture",
        "execution_health": {"termination": "final_response", "execution_healthy": True},
    }
    missing = {
        "reward": 0.0,
        "mask_sample": True,
        "verify_status": "ERROR",
        "category_id": "Fixture",
        "execution_health": {"termination": "native_error", "execution_healthy": False},
    }
    client = TestClient(agent.setup_webserver())
    response = client.post("/aggregate_metrics", json={"verify_responses": [row, missing]})
    assert response.status_code == 200, response.text
    metrics = response.json()["agent_metrics"]
    assert metrics["saas_bench/mean_score"] == reward
    assert metrics["saas_bench/pass_rate"] == float(reward == 1.0)
    assert metrics["saas_bench/num_scored"] == 1 and metrics["saas_bench/num_masked"] == 1
    assert metrics["saas_bench/tool_calls_unobserved_total"] == 2
    assert "saas_bench/tool_calls" not in metrics and "saas_bench/tool_errors" not in metrics
