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

from pathlib import Path

from nemo_gym.core import MaterializedTask
from nemo_gym.server_runtime import SingleAgentTurnTaskInput


ROOT = Path(__file__).resolve().parents[3]


def test_counter_materialized_tasks_have_explicit_identity_and_verifier_state() -> None:
    path = ROOT / "resources_servers/example_session_state_mgmt/data/example_nooa_tasks.jsonl"
    for line in path.read_text().splitlines():
        row = MaterializedTask[SingleAgentTurnTaskInput].model_validate_json(line)
        assert row.task_id.taskset == "nooa-counter"
        assert row.task_input.task_data["expected_count"] > row.task_input.task_data["initial_count"]
        assert len(row.task_input.responses_create_params.tools) == 2


def test_counter_session_recipe_uses_shared_environment() -> None:
    from omegaconf import OmegaConf

    from environment_servers.single_agent_turn.app import SingleAgentTurnEnvironmentServerConfig
    from nemo_gym.config import GlobalConfigDictParser

    parser = GlobalConfigDictParser()
    _, configs = parser.load_extra_config_paths(
        [str(ROOT / "resources_servers/example_session_state_mgmt/configs/example_session_state_mgmt_nooa.yaml")]
    )
    config = OmegaConf.merge(*configs)
    parser._recursively_swap_keys(config)
    environment = SingleAgentTurnEnvironmentServerConfig(
        name="example_session_state_mgmt_environment_server",
        host="localhost",
        port=8000,
        **OmegaConf.to_container(
            config.example_session_state_mgmt_environment_server.environment_servers.single_agent_turn, resolve=True
        ),
    )
    assert environment.agent_server.name == "example_session_state_mgmt_nooa_agent"
    assert environment.resources_server.name == "example_session_state_mgmt_nooa_resources"
    assert environment.resources_tool_transports == ["direct_http"]
    assert environment.default_episode_timeout_seconds == 600
    assert config.environment_server_routes["nooa-counter"] == environment.name
    assert {
        name for name, block in config.items() if isinstance(block, type(config)) and "environment_servers" in block
    } == {environment.name}
    agent = config[environment.agent_server.name].responses_api_agents.nooa_agent
    assert agent.resources_server.name == environment.resources_server.name
    resources = config[environment.resources_server.name].resources_servers.example_session_state_mgmt
    assert resources.datasets[0].type == "example"


def test_stateful_smoke_forwards_all_model_declarations(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys

    from omegaconf import OmegaConf

    from nemo_gym.config import GlobalConfigDictParser
    from responses_api_agents.nooa_agent.config import NOOAAgentConfig

    values = {
        "context_window": "32768",
        "max_output_tokens": "4096",
        "temperature": "0.7",
        "top_p": "0.9",
        "reasoning_effort": "none",
        "media_inputs": "[image]",
    }
    launcher = ROOT / "responses_api_agents/nooa_agent/smoke/run_stateful_e2e.sh"
    script = launcher.read_text()
    command = script[script.index('"$PYTHON_BIN" -c') : script.index('  > "$RESULTS_DIR/gym.log"')]
    command = command.rstrip().removesuffix("\\")
    capture = tmp_path / "capture.py"
    capture.write_text(f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[3:]))\n")
    capture.chmod(0o700)
    env = {
        **os.environ,
        **{f"POLICY_{key.upper()}": value for key, value in values.items()},
        "PYTHON_BIN": str(capture),
        "GYM_BIN": "gym",
        "ROOT_DIR": str(ROOT),
        "POLICY_MODEL_TYPE": "vllm_model",
        "POLICY_BASE_URL": "http://model.invalid/v1",
        "POLICY_API_KEY": "fixture",
        "POLICY_MODEL_NAME": "fixture",
        "HEAD_PORT": "11000",
        "VENV_ROOT": str(tmp_path / "venvs"),
        "RESULTS_DIR": str(tmp_path),
    }
    args = json.loads(subprocess.check_output(["bash", "-c", command], env=env, text=True))
    overrides = [arg.removeprefix("++") for arg in args if arg.startswith("++example_session_state_mgmt_nooa_agent.")]
    assert len(overrides) == 6
    parser = GlobalConfigDictParser()
    _, configs = parser.load_extra_config_paths(
        [str(ROOT / "resources_servers/example_session_state_mgmt/configs/example_session_state_mgmt_nooa.yaml")]
    )
    config = OmegaConf.merge(*configs)
    parser._recursively_swap_keys(config)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
    node = config.example_session_state_mgmt_nooa_agent.responses_api_agents.nooa_agent
    resolved = OmegaConf.to_container(node, resolve=True, throw_on_missing=True)
    agent = NOOAAgentConfig(name="counter", host="localhost", port=8000, **resolved)
    assert agent.context_window == 32768
    assert agent.max_output_tokens == 4096
    assert agent.temperature == 0.7
    assert agent.top_p == 0.9
    assert agent.reasoning_effort == "none"
    assert agent.media_inputs == ("image",)
    # Missing any declaration fails before setup, without guessing model capabilities.
    for key in values:
        missing = dict(env)
        del missing[f"POLICY_{key.upper()}"]
        check = subprocess.run(["bash", str(launcher)], env=missing, capture_output=True, text=True)
        assert check.returncode != 0
        assert f"POLICY_{key.upper()}" in check.stderr
