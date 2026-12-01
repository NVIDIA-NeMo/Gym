# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve all four presets through Gym's actual config parser."""

import pytest
from omegaconf import OmegaConf

from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from responses_api_agents.saas_bench_agent.v11_app import SaasV11Config


@pytest.mark.parametrize(
    "path,purpose,profile,budgets",
    [
        ("benchmarks/saas_bench_v11/config.yaml", "evaluation", "teammate", (65536, 4096)),
        ("benchmarks/saas_bench_v11/legacy.yaml", "evaluation", "legacy", (65536, 16384)),
        ("benchmarks/saas_bench_v11/experimental.yaml", "evaluation", "experimental", (131072, 32768)),
        ("benchmarks/saas_bench_v11/opensandbox.yaml", "evaluation", "experimental", (131072, 32768)),
        ("benchmarks/saas_bench_v11/opensandbox-legacy.yaml", "evaluation", "legacy", (65536, 16384)),
        (
            "responses_api_agents/saas_bench_agent/configs/saas_v11_grpo_opensandbox_legacy.yaml",
            "grpo",
            "legacy",
            (65536, 16384),
        ),
        (
            "responses_api_agents/saas_bench_agent/configs/saas_v11_grpo_opensandbox.yaml",
            "grpo",
            "experimental",
            (131072, 32768),
        ),
        ("responses_api_agents/saas_bench_agent/configs/saas_v11_grpo.yaml", "grpo", "legacy", (65536, 16384)),
        (
            "responses_api_agents/saas_bench_agent/configs/saas_v11_grpo_experimental.yaml",
            "grpo",
            "experimental",
            (131072, 32768),
        ),
    ],
)
def test_actual_preset_resolution(monkeypatch, tmp_path, path, purpose, profile, budgets):
    for name in [
        "SAAS_BENCH_V11_RUNTIME",
        "SAAS_BENCH_RUN_ROOT",
        "SAAS_BENCH_CACHE_ROOT",
        "SAAS_BENCH_WORKER_PYTHON",
        "SAAS_BENCH_APP_IMAGES",
        "SAAS_BENCH_ENROOT_HELPERS",
        "SAAS_BENCH_V11_DATASET",
        "SAAS_GRPO_CAPTURE_ROOT",
        "SAAS_GRPO_RUBRIC_MANIFEST",
        "SAAS_GRPO_JUDGE_CONFIG",
        "SAAS_GRPO_DATASET",
        "SAAS_OPENSANDBOX_SECRET_FILE",
    ]:
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("SAAS_BENCH_POLICY_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("SAAS_GRPO_TASKS_DIR", "pilot_tasks")
    if "opensandbox" in path:
        monkeypatch.delenv("SAAS_BENCH_APP_IMAGES")
        monkeypatch.delenv("SAAS_BENCH_ENROOT_HELPERS")
    resolved = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {"config_paths": [path], "error_on_agent_without_environment_server": True}
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    agent = resolved.saas_bench_agent.responses_api_agents.saas_bench_agent
    config = SaasV11Config.model_validate(
        {**OmegaConf.to_container(agent, resolve=True), "host": "127.0.0.1", "port": 1234, "name": "saas_bench_agent"}
    )
    assert config.purpose == purpose and config.token_profile == profile
    assert (config.context_tokens, config.output_tokens) == budgets
    assert resolved.policy_model.responses_api_models.vllm_model.sampling_overrides is None
    assert (
        resolved.saas_bench_environment_server.environment_servers.legacy_agent.agent_server.name == "saas_bench_agent"
    )
    assert agent.datasets[0].type == ("train" if purpose == "grpo" else "benchmark")
    if "opensandbox" in path:
        assert config.environment_backend == "opensandbox"
        assert config.app_images_dir == config.enroot_helper_dir == ""
    if purpose == "grpo":
        assert config.tasks_dir == "pilot_tasks"
