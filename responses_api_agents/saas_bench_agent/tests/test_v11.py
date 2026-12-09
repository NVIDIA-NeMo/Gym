# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Versioned flat-row configuration and private judge input isolation."""

from unittest.mock import MagicMock

import pytest

from environment_servers.saas_bench.app import SaasBenchEnvironmentServer
from environment_servers.saas_bench.app import SaasEnvironmentConfig as SaasV11Config
from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef


def configuration(tmp_path, **values):
    return SaasV11Config(
        host="127.0.0.1",
        port=1234,
        entrypoint="app.py",
        name="v11",
        source_root=str(tmp_path / "source"),
        cache_root=str(tmp_path / "cache"),
        output_root=str(tmp_path / "episodes"),
        app_images_dir=str(tmp_path / "images"),
        enroot_helper_dir=str(tmp_path / "helpers"),
        agent_server={"type": "responses_api_agents", "name": "saas_bench_agent"},
        model_name="policy",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        **values,
    )


@pytest.mark.parametrize("purpose", ["evaluation", "grpo"])
@pytest.mark.parametrize(
    "profile,context,output", [("teammate", 65536, 4096), ("legacy", 65536, 16384), ("experimental", 131072, 32768)]
)
def test_four_profiles_choose_actor_budgets_and_worker_contract(tmp_path, purpose, profile, context, output):
    options = {"purpose": purpose, "token_profile": profile}
    if purpose == "grpo":
        options.update(
            training_capture_root=str(tmp_path / "capture"),
            llm_rubric_manifest="private-rubrics.json",
            llm_judge_config_path="private-judge.json",
            llm_judge_secret_file="private-secret.env",
        )
    config = configuration(tmp_path, **options)
    assert (config.context_tokens, config.output_tokens) == (context, output)
    agent = SaasBenchEnvironmentServer(config=config, server_client=MagicMock(spec=ServerClient))
    assert agent._harness_version() == "opencode-browser-use-mcp-2.0.0"
    assert agent._worker_module() == "responses_api_agents.saas_bench_agent.v11_worker"
    visible = agent._worker_config(config.model_dump())
    assert not set(visible) & {
        "llm_rubric_manifest",
        "llm_judge_config_path",
        "llm_judge_secret_file",
        "training_capture_root",
    }
    assert visible["training_reward_mode"] == ("llm_judge" if purpose == "grpo" else "native")
    assert not visible["opencode_compaction_auto"] and not visible["opencode_compaction_prune"]
    env = agent._worker_environment(
        {
            "NVIDIA_API_KEY": "private-judge-key",
            "HF_TOKEN": "private-model-token",
            "PATH": "/bin",
            "PMI_FD": "17",
            "PMIX_SERVER_URI2": "stale-trainer-uri",
            "SLURM_MPI_TYPE": "pmix",
        }
    )
    if purpose == "grpo":
        assert "NVIDIA_API_KEY" not in env and "HF_TOKEN" not in env
    assert env["SAAS_NRT_ENROOT"] == "1"
    assert "OPENSANDBOX_API_KEY" not in env
    assert "PMI_FD" not in env and "PMIX_SERVER_URI2" not in env
    assert env["SLURM_MPI_TYPE"] == "none"


def test_profile_mismatch_and_missing_grpo_inputs_fail_before_apps(tmp_path):
    with pytest.raises(ValueError, match="named actor profile"):
        configuration(tmp_path, token_profile="experimental", context_tokens=65536)
    with pytest.raises(ValueError, match="frozen rubric"):
        configuration(tmp_path, purpose="grpo")
