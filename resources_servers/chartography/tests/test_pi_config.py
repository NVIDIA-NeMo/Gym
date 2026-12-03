# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Pi setting resolves beside the OpenCode setting. This does not install or run Pi."""

from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.config.config_types import ConfigMissingValuesError


ROOT = Path(__file__).parents[3]
JUDGE = "resources_servers/chartography/configs/judge_model_openai.yaml"
OPENCODE = ("resources_servers/chartography/configs/chartography_opencode.yaml", JUDGE)
PI = ("resources_servers/chartography/configs/chartography_pi.yaml", JUDGE)
RUNTIME = {"chartography_pi_agent": {"responses_api_agents": {"pi_agent": {"sandbox_runtime_dir": "/opt/pi-runtime"}}}}


def _resolve(*recipes: str, **overrides: object) -> tuple[GlobalConfigDictParser, DictConfig]:
    parser = GlobalConfigDictParser()
    config = parser.parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [
                        str(ROOT / "responses_api_models/vllm_model/configs/vllm_model.yaml"),
                        *(str(ROOT / recipe) for recipe in recipes),
                    ],
                    "default_host": "192.0.2.10",
                    "policy_base_url": "http://192.0.2.10:8000/v1",
                    "policy_api_key": "EMPTY",
                    "policy_model_name": "validation-only",
                    "error_on_agent_without_environment_server": True,
                    **overrides,
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    return parser, config


def test_the_pi_setting_needs_the_sandbox_image_s_pi_runtime() -> None:
    with pytest.raises(ConfigMissingValuesError, match="chartography_pi_agent.*sandbox_runtime_dir"):
        _resolve(*PI)


def test_pi_runs_under_the_limits_of_the_opencode_setting() -> None:
    _, config = _resolve(*PI, **RUNTIME)
    pi = config.chartography_pi_agent.responses_api_agents.pi_agent
    opencode = config.chartography_opencode_agent.responses_api_agents.opencode_agent
    for field in ("concurrency", "timeout", "context_window", "max_output_tokens", "image_input"):
        assert pi[field] == opencode[field], field
    assert pi.auto_compaction is False

    # Each seed starts a sandbox, so the Environment Server admits only as many episodes as Pi runs.
    pairing = config.chartography_pi_environment_server.environment_servers.single_agent_turn_legacy
    assert pairing.agent_server.name == "chartography_pi_agent"
    assert pairing.resources_server.name == "chartography_opencode"
    assert pairing.max_concurrent_episodes == pi.concurrency


def test_the_pi_setting_leaves_the_opencode_setting_and_the_policy_model_unchanged() -> None:
    parser, config = _resolve(*PI, **RUNTIME)
    _, opencode_only = _resolve(*OPENCODE)
    for name in opencode_only.keys() - {"config_paths"}:
        assert config[name] == opencode_only[name], name

    # The lent sandbox may reach every port of the policy model's host, so only the policy model listens there.
    hosts = {
        instance.name: instance.get_inner_run_server_config_dict()["host"]
        for instance in parser.filter_for_server_instance_configs(config)
    }
    assert {name for name, host in hosts.items() if host != "127.0.0.1"} == {"policy_model"}
