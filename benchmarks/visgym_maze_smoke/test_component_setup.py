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
"""Exercise current Gym startup against the actual component manifests."""

import shlex
from pathlib import Path

import pytest

from nemo_gym.server_runtime.supervisor import setup_env_command


ROOT = Path(__file__).resolve().parents[2]


def test_server_ci_validates_manifest_verifier(monkeypatch):
    from nemo_gym.cli.env import TestConfig, _validate_data_single

    monkeypatch.chdir(ROOT)
    _validate_data_single(TestConfig(entrypoint="resources_servers/visgym", should_validate_data=True))


@pytest.mark.parametrize("component", ["resources_servers/visgym", "responses_api_agents/visgym_agent"])
def test_fresh_component_uses_locked_installer(tmp_path, component):
    config = {
        "uv_venv_dir": str(tmp_path),
        "skip_venv_if_present": False,
        "python_version": "3.13.14",
        "head_server_deps": [],
        "head_server_constraints": [],
        "component_extras": {},
    }
    command = setup_env_command(ROOT / component, config, component)
    args = shlex.split(command)
    installer = shlex.split(args[args.index("--command") + 1].split(" > >(")[0])
    assert installer[1].endswith("/_locked_env.py")
    assert installer[installer.index("--project") + 1] == str(ROOT / component)
    assert not (ROOT / component / "requirements.txt").exists()


def test_benchmark_has_one_dispatch_relay(monkeypatch):
    from omegaconf import OmegaConf

    from nemo_gym.config import (
        GlobalConfigDictParser,
        GlobalConfigDictParserConfig,
        environment_server_for_agent,
        environment_servers_by_agent,
    )

    monkeypatch.chdir(ROOT)
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [
                        "benchmarks/visgym_maze_smoke/config.yaml",
                        "responses_api_models/vllm_model/configs/vllm_model.yaml",
                    ],
                    "policy_base_url": "http://127.0.0.1:8000/v1",
                    "policy_api_key": "EMPTY",
                    "policy_model_name": "super35-step120",
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
            skip_exporters=True,
        )
    )
    routes = environment_servers_by_agent(config)
    assert environment_server_for_agent("visgym_maze_smoke_agent", routes) == "visgym_agent_environment_server"
    assert routes["visgym_maze_smoke_agent"] == ["visgym_agent_environment_server"]
