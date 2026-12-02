# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Published math harness recipes keep the harness and its symbolic grader in different sandboxes."""

import pytest
from omegaconf import DictConfig, OmegaConf

from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig


def resolve(path: str, monkeypatch: pytest.MonkeyPatch) -> DictConfig:
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "test-only")
    monkeypatch.setenv("OPENSANDBOX_ENFORCES_NETWORK_POLICY", "true")
    return GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                {
                    "config_paths": [path],
                    "policy_model_name": "math-model",
                    "error_on_agent_without_environment_server": True,
                },
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )


@pytest.mark.parametrize(
    "harness", ["claude_code", "cline", "codex", "hermes", "kilocode", "openclaw", "opencode", "pi", "prime_agent"]
)
def test_math_environment_lends_native_harness_its_model_only_workspace(
    harness: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MATH_HARNESS_SANDBOX_IMAGE", f"image/{harness}")
    environment = f"{harness}_math"
    config = resolve(f"environments/{environment}/config.yaml", monkeypatch)
    env = config[f"{environment}_environment_server"].environment_servers
    assert list(env) == ["single_agent_turn_legacy"]
    placement = env.single_agent_turn_legacy
    assert placement.resources_server.name == "math_with_judge"
    assert placement.sandbox_provider == "sandbox"
    assert placement.sandbox_config.image == f"image/{harness}"
    assert placement.sandbox_config.workdir == "/workspace"
    assert placement.sandbox_config.network == "model_only"
    assert placement.sandbox_config.model_server == "policy_model"
    assert config.sandbox.opensandbox.networking.enforces_network_policy is True
    assert config.absolute_ip_server_types == ["responses_api_models"]
    assert config.head_server.host == "127.0.0.1"

    agents = config[placement.agent_server.name].responses_api_agents
    agent_type = harness if harness == "prime_agent" else f"{harness}_agent"
    assert list(agents) == [agent_type]
    agent = agents[agent_type]
    assert agent.entrypoint == "app.py"
    assert agent.resources_server.name == placement.resources_server.name
    assert agent.model_server.name == placement.sandbox_config.model_server
    assert any(dataset.jsonl_fpath == f"environments/{environment}/data/example.jsonl" for dataset in agent.datasets)
    assert config.math_with_judge.resources_servers.math_with_judge.should_use_judge is False


@pytest.mark.parametrize("harness", ["pi", "opencode"])
def test_apex_keeps_the_agent_owned_science_image_and_allocates_an_offline_grader(
    harness: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(f"{harness.upper()}_SANDBOX_IMAGE", f"science/{harness}")
    config = resolve(f"benchmarks/apex_shortlist/{harness}.yaml", monkeypatch)
    placement = config.apex_shortlist_math_with_judge_environment_server.environment_servers.single_agent_turn_legacy
    assert placement.require_agent_owned_sandbox is True
    assert placement.verifier_sandbox.provider == "sandbox"
    assert placement.verifier_sandbox.resources.memory_mib > 4096
    assert "sandbox_config" not in placement
    agent = config[placement.agent_server.name].responses_api_agents[f"{harness}_agent"]
    assert agent.sandbox_provider == "sandbox"
    assert agent.network_access == "model_only"
    assert agent.sandbox_config.image == f"science/{harness}"
    assert agent.sandbox_config.workdir == "/workspace"
    assert agent.resources_server.name == placement.resources_server.name
    assert agent.datasets[0].num_repeats == 16
