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
"""Regression coverage for collector routing through the environment adapter."""

from pathlib import Path

from omegaconf import OmegaConf
from pytest import MonkeyPatch

from nemo_gym.config import (
    GlobalConfigDictParser,
    GlobalConfigDictParserConfig,
    environment_server_for_agent,
    environment_servers_by_agent,
)


def test_benchmark_agent_has_environment_server(monkeypatch: MonkeyPatch) -> None:
    gym_root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(gym_root)
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [
                        "benchmarks/long_transduction/config.yaml",
                        "responses_api_models/vllm_model/configs/vllm_model.yaml",
                    ],
                    "policy_base_url": "http://127.0.0.1:8000/v1",
                    "policy_api_key": "test",
                    "policy_model_name": "test",
                }
            ),
        )
    )
    environment = environment_server_for_agent("long_transduction_agent", environment_servers_by_agent(config))
    assert environment == "long_transduction_benchmark_environment_server"
    assert (
        config[environment].environment_servers.single_agent_turn_legacy.agent_server.name == "long_transduction_agent"
    )
