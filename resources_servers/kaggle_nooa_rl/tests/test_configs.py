# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

from omegaconf import OmegaConf


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "kaggle_nooa_rl.yaml"


def test_config_runs_episodes_through_single_agent_turn() -> None:
    config = OmegaConf.load(CONFIG)
    assert config.kaggle_nooa_rl.resources_servers.kaggle_nooa_rl.anchors_file == "anchors.json"
    environment = config.kaggle_nooa_rl_environment_server.environment_servers
    assert list(environment) == ["single_agent_turn"]
    assert environment.single_agent_turn.resources_server.name == "kaggle_nooa_rl"
    assert environment.single_agent_turn.agent_server.name == "kaggle_nooa_rl_agent"
    # single_agent_turn takes episode requests: the dataset's flat rows become task rows routed to it.
    assert config.environment_server_routes.kaggle_nooa_rl == "kaggle_nooa_rl_environment_server"
    assert config.kaggle_nooa_rl_agent.responses_api_agents.nooa_agent.datasets[0].taskset == "kaggle_nooa_rl"
    assert config.kaggle_nooa_rl_agent.responses_api_agents.nooa_agent.nooa.execution_mode == "sandboxed"
