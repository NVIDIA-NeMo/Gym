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

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from benchmarks.terminal_bench_4 import prepare as preparation
from nemo_gym.data import TaskDataValidator, load_task_data_schema


SERVER_DIR = Path(__file__).resolve().parents[1]


def task_validator() -> TaskDataValidator:
    return TaskDataValidator("terminal_bench_4", load_task_data_schema(SERVER_DIR), "test.jsonl")


def test_prepared_names_match_pinned_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(preparation, "OUTPUT_PATH", tmp_path / "benchmark.jsonl")
    output = preparation.prepare()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    manifest = json.loads((preparation.BENCHMARK_DIR / "manifest.json").read_text())
    tasks = {"terminal-bench/" + task["name"]: task["ref"] for task in manifest["tasks"]}
    assert len(rows) == len(tasks) == 66
    assert {row["task_name"] for row in rows} == tasks.keys()
    validator = task_validator()
    for index, row in enumerate(rows):
        validator.validate_row(index, row)
        assert row["task_id"] == row["task_name"]
        assert row["task_ref"] == tasks[row["task_name"]]
        assert row["dataset_ref"] == manifest["ref"]
        assert "path" not in row
    assert validator.report.clean, validator.report.summary()


@pytest.mark.parametrize("missing", ["task_name", "task_ref", "dataset_ref"])
def test_schema_rejects_missing_task_identity(missing: str) -> None:
    row = {"task_name": "terminal-bench/ks-solver-cpp", "task_ref": "sha256:task", "dataset_ref": "sha256:dataset"}
    del row[missing]
    validator = task_validator()
    validator.validate_row(0, row)
    assert validator.report.error_rows == 1
    assert missing in validator.report.summary()


def test_example_rollouts_match_pinned_tasks() -> None:
    examples = [json.loads(line) for line in (SERVER_DIR / "data/example.jsonl").read_text().splitlines()]
    rollouts = [json.loads(line) for line in (SERVER_DIR / "data/example_rollouts.jsonl").read_text().splitlines()]
    manifest = json.loads((preparation.BENCHMARK_DIR / "manifest.json").read_text())
    tasks = {"terminal-bench/" + task["name"]: task for task in manifest["tasks"]}
    assert len(examples) == len(rollouts) == 5
    assert len({row["task_name"] for row in examples}) == 5
    assert {tasks[row["task_name"]]["category"] for row in examples} == {"cpu", "compose", "gpu"}
    validator = task_validator()
    for index, (example, rollout) in enumerate(zip(examples, rollouts, strict=True)):
        validator.validate_row(index, example)
        assert example["task_ref"] == tasks[example["task_name"]]["ref"]
        assert example["dataset_ref"] == manifest["ref"]
        for key in ("task_name", "task_ref", "dataset_ref"):
            assert rollout[key] == example[key]
        assert rollout["evaluation_completed"] is True
        assert rollout["infrastructure_error"] is None
        assert rollout["response"]["output"]
        assert rollout["harness_version"] == "2.4.6"
    assert validator.report.clean, validator.report.summary()


@pytest.mark.parametrize("category,count", [("cpu", 52), ("compose", 11), ("gpu", 3)])
def test_category_selections(tmp_path, monkeypatch, category, count):
    monkeypatch.setattr(preparation, "OUTPUT_PATH", tmp_path / "benchmark.jsonl")
    assert len(preparation.prepare(category=category).read_text().splitlines()) == count


def test_explicit_names_and_invalid_selections(tmp_path, monkeypatch):
    monkeypatch.setattr(preparation, "OUTPUT_PATH", tmp_path / "benchmark.jsonl")
    row = json.loads(preparation.prepare(task_names=["ks-solver-cpp"]).read_text())
    assert row["task_name"] == "terminal-bench/ks-solver-cpp"
    with pytest.raises(ValueError, match="Unknown TB4 task"):
        preparation.prepare(task_names=["missing"])
    with pytest.raises(ValueError, match="Unknown TB4 category"):
        preparation.prepare(category="missing")
    with pytest.raises(ValueError, match="empty"):
        preparation.prepare(task_names=[])


@pytest.mark.parametrize(
    "overrides,steps,timeout", [({}, 500, 30), ({"tb4_max_steps": 0, "tb4_step_timeout_sec": 45}, 0, 45)]
)
def test_benchmark_limits_resolve_defaults_and_client_overrides(overrides, steps, timeout):
    root = Path(preparation.__file__).resolve().parents[2]
    config = OmegaConf.merge(OmegaConf.load(root / "benchmarks/terminal_bench_4/miniswe_legacy_agent.yaml"), overrides)
    agent = config.terminal_bench_4_miniswe.responses_api_agents.miniswe_sandboxed_agent
    harness = agent.harness
    assert harness.step_limit == steps
    assert harness.step_timeout_sec == timeout
    assert agent.datasets[0].num_repeats == 1


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, "results/terminal_bench_4/agent"),
        ({"tb4_jobs_dir": "/run/resources"}, "/run/resources/agent"),
        ({"tb4_agent_artifacts_dir": "/run/agent"}, "/run/agent"),
        ({"tb4_jobs_dir": "/run/resources", "tb4_agent_artifacts_dir": "/run/agent"}, "/run/agent"),
    ],
)
def test_agent_artifacts_follow_run_directory_unless_overridden(overrides, expected):
    config = OmegaConf.merge(OmegaConf.load(preparation.BENCHMARK_DIR / "miniswe_legacy_agent.yaml"), overrides)
    assert config.terminal_bench_4_miniswe.responses_api_agents.miniswe_sandboxed_agent.artifacts_dir == expected


def test_harbor_profile_runs_the_entry_with_mini_swe():
    from nemo_gym.data.tasks.harbor.prepare import harbor_benchmark

    benchmark = harbor_benchmark(preparation.BENCHMARK_DIR / "miniswe.yaml")
    assert benchmark.target == "terminal_bench_4"
    assert (benchmark.agent.instance_name, benchmark.agent.impl_name) == ("mini_swe_agent",) * 2


def test_a_variant_of_the_harbor_profile_keeps_its_server_settings(tmp_path: Path):
    """The variant form `harbor_benchmark` asks for (repeat the target, include the preset) keeps the preset's
    episode bound instead of the server's 21600 s default."""
    from nemo_gym.data.tasks.harbor.prepare import harbor_benchmark

    preset = preparation.BENCHMARK_DIR / "miniswe.yaml"
    variant = tmp_path / "variant.yaml"
    variant.write_text(json.dumps({"harbor_target": "terminal_bench_4", "config_paths": [str(preset)]}))
    settings = harbor_benchmark(variant).agent.benchmark_settings
    assert settings == harbor_benchmark(preset).agent.benchmark_settings
    harbor = OmegaConf.create(settings).harbor_environment_server.environment_servers.harbor
    assert harbor.default_episode_timeout_seconds == 54000
