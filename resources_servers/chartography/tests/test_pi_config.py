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
"""The Pi setting resolves beside the OpenCode setting. This does not install or run Pi."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import DictConfig, OmegaConf

from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.config.config_types import ConfigMissingValuesError
from nemo_gym.config.global_config import resolve_dataset_agent
from nemo_gym.data import TrainDataProcessor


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
    # The one difference: the example rows are declared on the resources server instead of on the OpenCode agent.
    agent, resources = "chartography_opencode_agent", "chartography_opencode"
    examples = opencode_only[agent].responses_api_agents.opencode_agent.pop("datasets")
    assert config[agent].responses_api_agents.opencode_agent.pop("datasets") == []
    assert config[resources].resources_servers.chartography.pop("datasets") == examples
    for name in opencode_only.keys() - {"config_paths"}:
        assert config[name] == opencode_only[name], name

    # The lent sandbox may reach every port of the policy model's host, so only the policy model listens there.
    hosts = {
        instance.name: instance.get_inner_run_server_config_dict()["host"]
        for instance in parser.filter_for_server_instance_configs(config)
    }
    assert {name for name, host in hosts.items() if host != "127.0.0.1"} == {"policy_model"}


@pytest.mark.parametrize("harness", ["opencode", "pi"])
def test_collated_example_rows_run_under_either_agent(harness: str, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(ROOT)
    parser, config = _resolve(*PI, **RUNTIME)
    declaring = [instance for instance in parser.filter_for_server_instance_configs(config) if instance.datasets]
    [collated] = TrainDataProcessor()._collate_samples_single_type("example", declaring, output_dir=tmp_path)
    rows = [json.loads(line) for line in collated.read_text().splitlines()]
    # One copy of each task, stamped with the resources server both pairings bind; without --agent it runs OpenCode.
    assert len(rows) == 5 and {row["task_source"] for row in rows} == {"chartography_opencode"}
    assert resolve_dataset_agent(config, "chartography_opencode") == "chartography_opencode_agent"

    name = f"chartography_{harness}_environment_server"
    pairing = OmegaConf.to_container(config[name].environment_servers.single_agent_turn_legacy, resolve=True)
    adapter = SingleAgentTurnLegacyEnvironmentServer(
        config=SingleAgentTurnLegacyEnvironmentServerConfig(
            name=name,
            host="localhost",
            port=1,
            entrypoint="app.py",
            resources_server=pairing["resources_server"],
            agent_server=pairing["agent_server"],
            tool_servers=[],
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    # --agent stamps the selected agent on each row; the row adapter turns it into an episode request or rejects it.
    for index, row in enumerate(rows):
        selected = row | {"agent_ref": {"name": f"chartography_{harness}_agent"}}
        request = adapter._episode_request_from_row(selected | {"_ng_task_index": index, "_ng_rollout_index": 0})
        assert request.task.task_id.taskset == "chartography_opencode"
