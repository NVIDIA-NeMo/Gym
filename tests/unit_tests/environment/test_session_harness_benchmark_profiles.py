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
"""The session harnesses' `configs/profiles/benchmark.yaml`, composed onto HLE as the adapter READMEs describe.

Each adapter's own suite seeds its composed agent through HLE's Environment Server (`check_hle_seed`).
"""

import pytest
from omegaconf import OmegaConf

from nemo_gym.config.config_types import ConfigMissingValuesError
from nemo_gym.config.global_config import get_first_server_config_dict
from nemo_gym.environment.agent_registry import discover_agents
from tests.session_harness_profiles import (
    ENVIRONMENT_OWNED_HARNESSES,
    HARNESSES,
    HLE_ENVIRONMENT,
    IMAGE,
    MODEL_ONLY_PROFILES,
    REPO_ROOT,
    REQUIRED_SETTING_VALUES,
    REQUIRED_SETTINGS,
    compose_profile_on_hle,
)


@pytest.mark.parametrize("agent", HARNESSES)
def test_profile_is_not_a_standalone_agent_variant(agent: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    # OpenCode also ships an explicit legacy episode entry point; profiles remain excluded.
    expected = ["opencode_agent", "opencode_legacy_agent"] if agent == "opencode_agent" else [agent]
    assert list(discover_agents()[agent].variants) == expected


@pytest.mark.parametrize("agent", HARNESSES)
def test_profile_composes_onto_hle_with_its_limits_and_a_loopback_head_server(
    agent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = compose_profile_on_hle(agent, monkeypatch, cli_args=("+default_host=192.0.2.30",))
    composed = f"hle_equivalence_llm_judge_{agent}"
    assert OmegaConf.missing_keys(config) == set()
    assert list(config[composed].responses_api_agents) == [agent]
    settings = get_first_server_config_dict(config, composed)
    assert settings.resources_server.name == "hle_equivalence_llm_judge_resources_server"
    environment = get_first_server_config_dict(config, HLE_ENVIRONMENT)
    owner = environment if agent in ENVIRONMENT_OWNED_HARNESSES else settings
    assert owner.sandbox_provider == "sandbox"
    assert owner.sandbox_config.image == IMAGE
    assert owner.sandbox_config.ready_timeout_s == 1200
    if agent in ENVIRONMENT_OWNED_HARNESSES:
        assert not settings.get("sandbox_provider")
        policy = "model_only" if agent in MODEL_ONLY_PROFILES else "inherit"
        assert owner.sandbox_config.network == policy
        if policy == "model_only":
            assert owner.sandbox_config.model_server == "policy_model"
        assert owner.sandbox_config.ttl_s > 21600 + 180
    else:
        assert settings.get("network_access", "inherit") == (
            "model_only" if agent in MODEL_ONLY_PROFILES else "inherit"
        )
        assert settings.sandbox_config.get("ttl_s") == (
            None if agent in {"hermes_agent", "terminus_2_agent"} else 14400
        )
    for key in REQUIRED_SETTINGS[agent]:
        assert settings[key] == REQUIRED_SETTING_VALUES[key]
    if agent == "claude_code_agent":
        assert settings.claude_code_version == "2.1.108"
        assert settings.model_server.name == "policy_model"
    environment = get_first_server_config_dict(config, HLE_ENVIRONMENT)
    assert environment.agent_server.name == composed
    # HLE's judge serves no tools, so its Environment Server sets no transports and grants none.
    assert list(environment.get("resources_tool_transports", [])) == []
    # Sandboxes reach the model server at the caller's address; the head server and the agent stay on loopback.
    assert config.head_server.host == "127.0.0.1"
    assert settings.host == "127.0.0.1"
    # The agent runs the harness on the Gym host for unseeded requests, so only the model server takes the address.
    assert get_first_server_config_dict(config, "policy_model").host == "192.0.2.30"


@pytest.mark.parametrize("agent", HARNESSES)
def test_profile_without_an_image_fails_at_resolve(agent: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigMissingValuesError, match=rf"hle_equivalence_llm_judge_{agent}\..*sandbox_config\.image"):
        compose_profile_on_hle(agent, monkeypatch, image=False)


@pytest.mark.parametrize(
    ("agent", "key"), [(agent, key) for agent in sorted(REQUIRED_SETTINGS) for key in REQUIRED_SETTINGS[agent]]
)
def test_restricted_profile_without_its_required_setting_fails_at_resolve(
    agent: str, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A model_only sandbox cannot download the harness, so its runtime or binary is required before any episode.
    supplied = [
        f"++hle_equivalence_llm_judge_{agent}.responses_api_agents.{agent}.{other}={REQUIRED_SETTING_VALUES[other]}"
        for other in REQUIRED_SETTINGS[agent]
        if other != key
    ]
    with pytest.raises(ConfigMissingValuesError, match=rf"hle_equivalence_llm_judge_{agent}\..*{key}"):
        compose_profile_on_hle(agent, monkeypatch, required=False, cli_args=tuple(supplied))


@pytest.mark.parametrize(
    "extra",
    [
        {"network": "inherit"},
        {"network": "model_only", "model_server": "policy_model", "allowed_hosts": ["other.example"]},
    ],
)
def test_restricted_agent_profile_keeps_its_network_boundary_on_preconfigured_environments(extra):
    from nemo_gym.config.config_types import ConfigError
    from nemo_gym.config.global_config import GlobalConfigDictParser

    cfg = OmegaConf.create(
        {
            "harness": {
                "responses_api_agents": {
                    "codex_agent": {
                        "entrypoint": "app.py",
                        "sandbox_provider": "provider",
                        "network_access": "model_only",
                        "model_server": {"type": "responses_api_models", "name": "policy_model"},
                    }
                }
            },
            "episode": {
                "environment_servers": {
                    "single_agent_turn": {
                        "agent_server": {"type": "responses_api_agents", "name": "harness"},
                        "sandbox_provider": "provider",
                        "sandbox_config": extra,
                    }
                }
            },
        }
    )
    with pytest.raises(ConfigError, match="enforce the harness profile's egress"):
        GlobalConfigDictParser().place_workspace_servers(cfg)


@pytest.mark.parametrize(
    "harness,network,transports,expected_tools,minimum_ttl",
    [
        ("pool_agent", "inherit", [], [], 2400),
        ("langchain_deepagents_agent", "inherit", [], [], 14100),
        ("openhands_agent", "model_and_tools", ["mcp"], ["grader"], 3600),
        ("openclaw_agent", "model_and_tools", ["direct_http"], [], 181),
        ("hermes_agent", "model_and_tools", ["mcp"], ["grader"], 23100),
        ("browsecomp_agent", "inherit", [], [], 5100),
        ("copilot_agent", "model_and_tools", ["mcp"], [], 2100),
        ("cline_agent", "model_only", [], [], 2100),
    ],
)
def test_workspace_profile_applies_only_the_harnesses_consumed_hosts_and_its_runtime_budget(
    harness, network, transports, expected_tools, minimum_ttl
):
    from nemo_gym.config.global_config import GlobalConfigDictParser

    agent = {
        "entrypoint": "app.py",
        "sandbox_provider": "provider",
        "network_access": network,
        "model_server": {"type": "responses_api_models", "name": "model"},
        "sandbox_config": {"image": "offline-image", "workdir": "/project", "metadata": {"team": "gym"}},
    }
    if harness == "langchain_deepagents_agent":
        agent["tool_profile"] = "builtin"
    if harness == "copilot_agent":
        agent["copilot_binary"] = "/opt/copilot"
    cfg = OmegaConf.create(
        {
            "runner": {"responses_api_agents": {harness: agent}},
            "episode": {
                "environment_servers": {
                    "single_agent_turn": {
                        "agent_server": {"type": "responses_api_agents", "name": "runner"},
                        "resources_server": {"type": "resources_servers", "name": "grader"},
                        "resources_tool_transports": transports,
                        "default_episode_timeout_seconds": 1,
                    }
                }
            },
        }
    )
    GlobalConfigDictParser().place_workspace_servers(cfg)
    owner = get_first_server_config_dict(cfg, "episode")
    runner = get_first_server_config_dict(cfg, "runner")
    assert owner.sandbox_provider == "provider" and "sandbox_provider" not in runner
    assert (owner.sandbox_config.image, owner.sandbox_config.workdir) == ("offline-image", "/project")
    assert owner.sandbox_config.metadata == {"team": "gym"}
    assert owner.sandbox_config.ttl_s >= minimum_ttl
    assert owner.sandbox_config.get("tool_servers", []) == expected_tools
    assert owner.sandbox_config.network == (
        network if network != "model_and_tools" or expected_tools else "model_only"
    )
    if network != "inherit":
        assert owner.sandbox_config.model_server == "model"
    assert bool(runner.get("upload_pinned_runtime")) == (harness == "cline_agent")


@pytest.mark.parametrize("package", ["chartography", "visual_coding_opencode"])
def test_visual_task_profile_moves_egress_and_image_to_the_environment(package):
    from nemo_gym.config.global_config import GlobalConfigDictParser
    from nemo_gym.server_runtime.attempt_sandbox import AttemptSandboxConfig

    model = {"type": "responses_api_models", "name": "policy"}
    cfg = OmegaConf.create(
        {
            "visual": {
                "resources_servers": {
                    package: {
                        "entrypoint": "app.py",
                        "sandbox_provider": "provider",
                        "sandbox_network_access": "model_only",
                        "sandbox_model_server": model,
                        "sandbox_config": {"image": "pixels", "metadata": {"team": "eval"}},
                    }
                }
            },
            "episode": {
                "environment_servers": {
                    "single_agent_turn": {
                        "resources_server": {"type": "resources_servers", "name": "visual"},
                    }
                }
            },
        }
    )
    GlobalConfigDictParser().place_workspace_servers(cfg)
    resource = get_first_server_config_dict(cfg, "visual")
    owner = get_first_server_config_dict(cfg, "episode")
    assert resource.workspace_enabled and "sandbox_provider" not in resource
    assert owner.sandbox_provider == "provider"
    spec = AttemptSandboxConfig.model_validate(OmegaConf.to_container(owner.sandbox_config))
    assert (spec.image, spec.workdir, spec.network, spec.model_server) == (
        "pixels",
        "/workspace",
        "model_only",
        "policy",
    )
    assert spec.metadata == {"team": "eval"}
    with pytest.raises(ValueError, match="requires sandbox_config.image"):
        AttemptSandboxConfig.model_validate(spec.model_dump() | {"image": None})
