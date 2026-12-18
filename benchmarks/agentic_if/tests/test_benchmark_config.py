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

import yaml

from benchmarks.agentic_if import prepare
from nemo_gym.environment import BenchmarkConfig, load_manifest, resolve_manifest_config_path
from nemo_gym.environment.validation import _mirror_differences, _resolve_manifest_composition
from resources_servers.agentic_if import opencode_bundle


BENCHMARK_DIR = Path(__file__).parents[1]


def test_manifest_mirrors_the_resolved_config() -> None:
    path = BENCHMARK_DIR / "manifest.yaml"
    manifest = load_manifest(path)
    composition = _resolve_manifest_composition(
        resolve_manifest_config_path(path, manifest), dataset_owner=manifest.dataset_owner
    )

    assert _mirror_differences(manifest, composition) == {}


def test_the_benchmark_routes_to_opencode_through_single_agent_turn() -> None:
    benchmark = BenchmarkConfig.from_config_path(BENCHMARK_DIR / "config.yaml")

    assert benchmark.name == "agentic_if"
    assert benchmark.dataset.taskset == "agentic_if"
    assert benchmark.environment_server == "agentic_if_environment_server"
    assert benchmark.agent_name == "agentic_if_opencode_agent"


def test_the_agent_reads_the_runtime_files_the_resources_server_stages() -> None:
    config = yaml.safe_load((BENCHMARK_DIR / "config.yaml").read_text())
    staged = config["agentic_if_resources"]["resources_servers"]["agentic_if"]["opencode_runtime_files"]
    agent = config["agentic_if_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    paths = [agent["sandbox_ripgrep_path"], agent["sandbox_plugin_dependencies_path"]]

    # The resources server stages prepare.py's files by name into the bundle directory the agent reads them from.
    assert staged == [str(prepare.RUNTIME_PREFIX / name) for name in prepare.RUNTIME_FILES]
    assert {str(Path(path).parent) for path in paths} == {opencode_bundle.BUNDLE_ROOT}
    assert {
        Path(agent["sandbox_ripgrep_path"]).name: agent["sandbox_ripgrep_sha256"],
        Path(agent["sandbox_plugin_dependencies_path"]).name: agent["sandbox_plugin_dependencies_sha256"],
    } == prepare.RUNTIME_FILES
