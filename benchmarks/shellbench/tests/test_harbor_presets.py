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
"""The ShellBench presets: each runs the `shellbench` entry with its harness, and the merged harness config is one a
sandbox session accepts."""

import argparse
import json
import re
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import nemo_gym.cli.eval as cli_eval
from nemo_gym.config import GlobalConfigDictParser
from nemo_gym.data.tasks.harbor import load_task
from nemo_gym.data.tasks.harbor.prepare import PreparedTaskset, build_run, harbor_benchmark
from nemo_gym.environment import load_manifest
from tests.unit_tests.data.tasks.harbor.harbor_build_helpers import PULL_DOCKERFILE, write_task


BENCHMARK_DIR = Path(__file__).resolve().parents[1]
PRESETS = [("codex", "codex_agent"), ("claude_code", "claude_code_agent")]


def _merged_config(tmp_path: Path, preset: str, overrides: list[str]):
    """The run config for ``preset``, from its config files and command-line overrides merged as Gym merges them."""
    args = argparse.Namespace(target=None, agent=None, agent_type=None)
    agent, _, _ = cli_eval._benchmark_agent(args, [], harbor_benchmark(BENCHMARK_DIR / f"{preset}.yaml"))
    folder = tmp_path / "ds"
    tasks = [load_task(write_task(folder / "a", dockerfile=PULL_DOCKERFILE))]
    prepared = PreparedTaskset("ds", folder, tasks, tmp_path / "out" / "tasks.jsonl", tmp_path / "out")
    prepared.output_dir.mkdir(parents=True)
    _, tokens = build_run(prepared, agent, sandbox=None, overrides=list(overrides))
    paths = [
        json.loads(entry) if entry.startswith('"') else entry
        for token in tokens
        if token.startswith("+config_paths=[")
        for entry in token[len("+config_paths=[") : -1].split(",")
    ]
    _, configs = GlobalConfigDictParser().load_extra_config_paths(paths)
    dotlist = [token.lstrip("+") for token in tokens if not token.startswith("+config_paths=")]
    return OmegaConf.merge(*configs, OmegaConf.from_dotlist(dotlist))


@pytest.mark.parametrize(("preset", "harness"), PRESETS)
def test_preset_runs_the_entry_with_its_harness(preset: str, harness: str) -> None:
    benchmark = harbor_benchmark(BENCHMARK_DIR / f"{preset}.yaml")
    assert benchmark.target == "shellbench"
    assert (benchmark.agent.instance_name, benchmark.agent.impl_name) == (harness, harness)


def test_entry_manifest_runs_the_codex_preset() -> None:
    manifest = load_manifest(BENCHMARK_DIR / "manifest.yaml")
    assert manifest.name == "shellbench"
    assert (BENCHMARK_DIR / manifest.config_path).resolve() == BENCHMARK_DIR / "codex.yaml"
    assert manifest.harbor_target == "shellbench"
    assert manifest.agent_server == "codex_agent"


@pytest.mark.parametrize(("preset", "_harness"), PRESETS)
def test_preset_keeps_three_repeats_over_the_entrys_default(tmp_path: Path, preset: str, _harness: str) -> None:
    assert _merged_config(tmp_path / "default", preset, []).num_repeats == 3
    assert _merged_config(tmp_path / "override", preset, ["+num_repeats=1"]).num_repeats == 1


def test_claude_code_preset_runs_the_policy_model_in_the_sandbox(tmp_path: Path) -> None:
    """A sandbox session seed refuses a Claude Code version that is not exact, and the CLI must call the model under
    evaluation through the policy model server rather than the agent's default Anthropic model."""
    config = _merged_config(tmp_path, "claude_code", [])
    agent = config.claude_code_agent.responses_api_agents.claude_code_agent
    assert re.fullmatch(r"\d+\.\d+\.\d+", str(agent.claude_code_version))
    assert OmegaConf.to_container(agent.model_server) == {"type": "responses_api_models", "name": "policy_model"}
    assert OmegaConf.to_container(agent)["model"] == "${policy_model_name}"
    assert OmegaConf.to_container(agent)["anthropic_api_key"] == "${policy_api_key}"


@pytest.mark.parametrize(("preset", "_harness"), PRESETS)
def test_preset_grants_the_tasks_mcp_servers(tmp_path: Path, preset: str, _harness: str) -> None:
    """e9e3a3's agent drives its browser through the task's `computer` MCP server, which the Harbor environment server
    hands to the agent only when it grants task MCP servers; the default (`off`) refuses the task for any harness."""
    config = _merged_config(tmp_path, preset, [])
    assert config.harbor_environment_server.environment_servers.harbor.task_mcp_grants == "required"
