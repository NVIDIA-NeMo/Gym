# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError

from environment_servers.benchcad_v2_1 import app
from nemo_gym.client import ServerClient
from nemo_gym.config import AggregateMetricsRequest


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> app.BenchCADEnvironmentServer:
    root = Path(__file__).resolve().parents[3]
    cfg = OmegaConf.load(root / "benchmarks/benchcad_v2_1/config.yaml")
    cfg.benchcad.checkout = str(tmp_path)
    cfg.benchcad.data = str(tmp_path / "core")
    cfg.benchcad.use_api_meter = False
    cfg.benchcad.sandbox_config = "sandbox.yaml"
    cfg.output_jsonl_fpath = str(tmp_path / "results.jsonl")
    cfg.policy_model_name = "example"
    name = cfg.environment_server_routes.benchcad_v2_1
    settings = cfg[name].environment_servers.benchcad_v2_1
    config = app.BenchCADConfig(name=name, host="127.0.0.1", port=1, **OmegaConf.to_container(settings, resolve=True))
    monkeypatch.setattr(app, "get_server_url", lambda name: f"http://{name}")
    return app.BenchCADEnvironmentServer(
        config=config, server_client=ServerClient(head_server_config=config, global_config_dict=cfg)
    )


def episode(case: str, **inputs: str) -> app.BenchCADRequest:
    return app.BenchCADRequest.model_validate(
        {
            "episode_id": {"rollout_id": "1-0", "attempt": 1},
            "task": {"task_id": {"taskset": "benchcad_v2_1", "task_id": case}, "task_input": inputs},
        }
    )


async def test_invalid_task_cannot_start_a_sandbox(
    server: app.BenchCADEnvironmentServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = AsyncMock()
    monkeypatch.setattr(app.opencode, "run", trial)
    with pytest.raises(ValidationError, match="extra_forbidden"):
        episode("task1/case1", split="core", checkout="/tmp/other")
    result = await server.run_request(episode("task1/invalid", split="public"))
    assert result.failure.terminal and result.result is None
    trial.assert_not_awaited()


async def test_example_retry_keeps_session_evidence_and_excludes_release_data(
    server: app.BenchCADEnvironmentServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial = AsyncMock(
        return_value={
            "status": "no_submission",
            "responses_create_params": {"input": "Make the circuit."},
            "response": {"id": "reply", "output": []},
            "verifier_exit_code": 0,
            "score": 0,
            "agent_observations": {"source": "opencode", "records": []},
        }
    )
    monkeypatch.setattr(app.opencode, "run", trial)
    reply = await server.run_request(episode("task6/case1", split="examples"))
    assert reply.failure is None
    assert reply.result.reward == 0 and not reply.result.mask_sample
    assert reply.result.verifier_exit_code == 0 and reply.result.response["id"] == "reply"
    assert reply.result.ng_agent_observations.source == "opencode"
    assert trial.await_args.kwargs["data"] is None
    assert trial.await_args.kwargs["rollout_id"] == "1-0-a1"
    assert trial.await_args.kwargs["model_url"].endswith("/1-0-a1")


async def test_aggregate_refuses_a_mixed_split(server: app.BenchCADEnvironmentServer) -> None:
    rows = [
        {"task_id": case, "verifier_metadata": {"split": split}, "reward": 1.0, "mask_sample": False}
        for case, split in (("task1/case1", "public"), ("task1/case2", "core"))
    ]
    with pytest.raises(ValueError, match="same split"):
        await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))
