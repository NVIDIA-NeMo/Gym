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

"""Keep Gym evaluation settings consistent across SGLang topology recipes."""

from pathlib import Path

import yaml


CONFIG_DIR = Path(__file__).resolve().parents[3] / "benchmarks/nemotron_3.5_super/sglang_configs"


def _benchmark_without_experiment_name(path: Path) -> dict[str, object]:
    config = yaml.safe_load(path.read_text())
    assert isinstance(config, dict), f"{path.name}: expected a YAML mapping"
    benchmark = config.get("benchmark")
    assert isinstance(benchmark, dict), f"{path.name}: missing benchmark mapping"
    assert benchmark.get("type") == "custom", f"{path.name}: expected a custom Gym benchmark"
    command = benchmark.get("command")
    assert isinstance(command, str) and command.strip(), f"{path.name}: missing benchmark command"
    env = benchmark.get("env")
    assert isinstance(env, dict), f"{path.name}: missing benchmark environment"
    experiment_name = env.pop("EXPERIMENT_NAME", None)
    assert isinstance(experiment_name, str) and experiment_name.strip(), f"{path.name}: missing EXPERIMENT_NAME"
    return benchmark


def test_gym_benchmark_sections_match() -> None:
    benchmarks = {}
    # Discover topology recipes automatically, excluding explicit serving-only recipes.
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        config = yaml.safe_load(path.read_text())
        if isinstance(config, dict) and config.get("benchmark") == {"type": "manual"}:
            continue
        benchmarks[path] = _benchmark_without_experiment_name(path)

    assert len(benchmarks) >= 2, "Expected at least two Gym recipes to check benchmark consistency"
    # Any existing recipe can be the reference; topology names may change or disappear.
    (reference_path, reference), *others = benchmarks.items()
    for path, benchmark in others:
        assert benchmark == reference, (
            f"{path.name}: benchmark differs from {reference_path.name}; only benchmark.env.EXPERIMENT_NAME may differ"
        )
