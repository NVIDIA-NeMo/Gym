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
"""Resolve all four presets through Gym's actual config parser."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServerConfig
from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from resources_servers.saas_bench.app import SaasResourcesConfig
from responses_api_agents.saas_bench_agent.v11_runner import SaasV11Config
from responses_api_models.vllm_model.app import VLLMModelConfig


@pytest.mark.parametrize(
    "path,purpose,profile,budgets",
    [
        ("benchmarks/saas_bench_v11/config.yaml", "evaluation", "teammate", (65536, 4096)),
        ("benchmarks/saas_bench_v11/legacy.yaml", "evaluation", "legacy", (65536, 16384)),
        ("benchmarks/saas_bench_v11/experimental.yaml", "evaluation", "experimental", (131072, 32768)),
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
    ]:
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("SAAS_BENCH_POLICY_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("SAAS_GRPO_TASKS_DIR", "pilot_tasks")
    resolved = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [str(Path(__file__).resolve().parents[3] / path)],
                    "error_on_agent_without_environment_server": True,
                }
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
    assert resolved.saas_v11_policy_model.responses_api_models.vllm_model.sampling_overrides is None
    assert resolved.policy_model.responses_api_models.vllm_model.entrypoint == "app.py"
    for instance, kind, implementation, model in [
        (
            "saas_bench_environment_server",
            "environment_servers",
            "single_agent_turn_legacy",
            SingleAgentTurnLegacyEnvironmentServerConfig,
        ),
        ("saas_bench_resources", "resources_servers", "saas_bench", SaasResourcesConfig),
        ("saas_v11_policy_model", "responses_api_models", "vllm_model", VLLMModelConfig),
    ]:
        block = resolved[instance][kind][implementation]
        model.model_validate(
            {**OmegaConf.to_container(block, resolve=True), "host": "127.0.0.1", "port": 1234, "name": instance}
        )
    assert (
        resolved.saas_bench_environment_server.environment_servers.single_agent_turn_legacy.agent_server.name
        == "saas_bench_agent"
    )
    assert agent.datasets[0].type == ("train" if purpose == "grpo" else "benchmark")
    if purpose == "grpo":
        assert config.tasks_dir == "pilot_tasks"
