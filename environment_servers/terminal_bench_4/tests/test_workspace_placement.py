# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Published Terminal-Bench recipes run their original harness with the environment-owned trial state."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from environment_servers.terminal_bench_4.agent_session import TerminalBench4EnvironmentConfig as AgentSessionConfig
from environment_servers.terminal_bench_4.app import TerminalBench4EnvironmentConfig as LegacyConfig
from nemo_gym.config import GlobalConfigDictParser
from resources_servers.terminal_bench_4.app import TerminalBench4Config


@pytest.mark.parametrize(
    ("recipe", "owner_name", "resource_name", "entrypoint", "owner_config"),
    [
        (
            "terminal_bench_4/miniswe_legacy_agent",
            "terminal_bench_4_miniswe_environment_server",
            "terminal_bench_4",
            "app.py",
            LegacyConfig,
        ),
        (
            "terminal_bench_science/miniswe_legacy_agent",
            "terminal_bench_science_miniswe_environment_server",
            "terminal_bench_science",
            "app.py",
            LegacyConfig,
        ),
        (
            "terminal_bench_science/codex",
            "terminal_bench_science_codex",
            "terminal_bench_science_codex_resources_server",
            "agent_session.py",
            AgentSessionConfig,
        ),
    ],
)
def test_a_published_profile_preserves_its_driver_and_its_workspace_settings(
    recipe, owner_name, resource_name, entrypoint, owner_config
):
    parser = GlobalConfigDictParser()
    path = Path(__file__).parents[3] / "benchmarks" / (recipe + ".yaml")
    _, configs = parser.load_extra_config_paths([str(path)])
    config = OmegaConf.merge(*configs, {"policy_model_name": "test-model", "tbsci_split_sandbox_endpoints": False})
    parser._recursively_swap_keys(config)
    original = OmegaConf.to_container(config[resource_name].resources_servers.terminal_bench_4, resolve=True)
    parser._place_session_harness_sandboxes(config)
    parser._place_terminal_bench_workspaces(config)
    provider = config[owner_name].environment_servers.terminal_bench_4
    owner = owner_config.model_validate(
        OmegaConf.to_container(provider, resolve=True) | {"name": owner_name, "host": "localhost", "port": 8002}
    )
    facade = config[resource_name].resources_servers.terminal_bench_4
    resource = TerminalBench4Config.model_validate(
        OmegaConf.to_container(facade, resolve=True) | {"name": resource_name, "host": "localhost", "port": 8001}
    )
    assert resource.workspace_environment.name == owner_name
    assert owner.entrypoint == entrypoint and owner.agent_server is not None
    assert owner.sandbox_config is None
    assert owner.task_sessions.environment.sandbox_provider == original["environment"]["sandbox_provider"]
    assert (
        owner.task_sessions.environment.sandbox_split_endpoints == original["environment"]["sandbox_split_endpoints"]
    )
    assert "environment" not in facade
    assert (
        owner.task_sessions.artifacts_dir
        == Path(__file__).parents[3] / "resources_servers/terminal_bench_4" / original["artifacts_dir"]
    )
