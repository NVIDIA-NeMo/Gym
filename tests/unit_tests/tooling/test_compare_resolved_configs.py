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
"""`scripts/compare_resolved_configs.py`: what it resolves, what it ignores, and what it reports as a difference."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "compare_resolved_configs.py"


@pytest.fixture(scope="module")
def compare():
    spec = importlib.util.spec_from_file_location("compare_resolved_configs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_paths_cover_the_folders_that_ship_configs(compare) -> None:
    paths = compare.config_paths(REPO_ROOT)
    for expected in (
        "benchmarks/gpqa/config.yaml",
        "resources_servers/mcqa/configs/mcqa.yaml",
        "responses_api_agents/claude_code_agent/configs/profiles/benchmark.yaml",
        "environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml",
    ):
        assert expected in paths
    assert paths == sorted(set(paths))


def test_a_config_resolves_to_the_same_record_twice(compare, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two resolutions of one config by one checkout give one record, with no path of the checkout in it."""
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(sys, "argv", ["gym"])
    first = compare.resolve(["benchmarks/gpqa/config.yaml", compare.MODEL_CONFIG], REPO_ROOT)
    second = compare.resolve(["benchmarks/gpqa/config.yaml", compare.MODEL_CONFIG], REPO_ROOT)

    assert first == second
    resolved = first["resolved"]
    assert resolved["gpqa_mcqa_simple_agent"]["responses_api_agents"]["simple_agent"]["max_steps"] == 1
    assert resolved["policy_model"]["responses_api_models"]["vllm_model"]["model"] == "${policy_model_name}"
    assert str(REPO_ROOT) not in json.dumps(resolved)


def test_a_config_that_does_not_resolve_is_recorded_with_its_error(compare, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(sys, "argv", ["gym"])
    record = compare.resolve(["responses_api_agents/claude_code_agent/configs/profiles/benchmark.yaml"], REPO_ROOT)

    assert record["error"] == "AgentCompositionError"
    assert "defines no other agent instance to rehost it on" in record["message"]


def test_normalize_leaves_out_the_checkout_path_and_keeps_ports(compare) -> None:
    node = {"port": 18866, "host": "127.0.0.1", "paths": ["/checkout/benchmarks/x.yaml"], "limit": 18866}
    assert compare.normalize(node, "/checkout") == {
        "port": 18866,
        "host": "127.0.0.1",
        "paths": ["<root>/benchmarks/x.yaml"],
        "limit": 18866,
    }


def test_a_port_a_config_writes_is_part_of_the_comparison(
    compare, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A resolution is offline, so its generated ports are one placeholder; a port that differs is authored."""

    def dump(name: str, port: int) -> Path:
        record = {"resolved": {"server": {"images": {"calendar": {"port": port}}}}}
        path = tmp_path / name
        path.write_text(json.dumps({"x.yaml": compare.normalize(record, "/checkout")}))
        return path

    same = compare.diff(dump("a.json", 8003), dump("b.json", 8003))
    changed = compare.diff(dump("a.json", 8003), dump("c.json", 9999))
    capsys.readouterr()
    assert (same, changed) == (0, 1)


def test_differences_name_each_kind_of_change(compare) -> None:
    resolved, other = {"resolved": {"a": 1}}, {"resolved": {"a": 2}}
    failed = {"error": "ConfigError", "message": "first line\nsecond line"}
    base = {"same": resolved, "changed": resolved, "now_fails": resolved, "now_resolves": failed, "gone": resolved}
    branch = {
        "same": resolved,
        "changed": other,
        "now_fails": failed,
        "now_resolves": resolved,
        "fails_differently": {"error": "ValueError", "message": "x"},
        "added": resolved,
    }
    base["fails_differently"] = failed

    assert compare.differences(base, branch) == {
        "added": "only in the branch dump",
        "changed": "resolves to a different config",
        "fails_differently": "fails differently: ConfigError before, ValueError now",
        "gone": "only in the base dump",
        "now_fails": "resolved before, now ConfigError: first line",
        "now_resolves": "failed before with ConfigError, now resolves",
    }


def test_diff_exits_non_zero_only_when_a_record_differs(
    compare, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    base, branch = tmp_path / "base.json", tmp_path / "branch.json"
    base.write_text(json.dumps({"a": {"resolved": {"x": 1}}, "b": {"error": "E", "message": "m"}}))
    branch.write_text(base.read_text())
    assert compare.diff(base, branch) == 0
    assert "2 of 2 resolutions identical (1 resolve in the base dump)" in capsys.readouterr().out

    branch.write_text(json.dumps({"a": {"resolved": {"x": 2}}, "b": {"error": "E", "message": "m"}}))
    assert compare.diff(base, branch) == 1
    assert "  - a: resolves to a different config" in capsys.readouterr().out


def test_diff_of_two_empty_dumps_is_not_reported_as_identical(
    compare, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A dump taken from the wrong folder holds nothing; comparing two of them proves nothing."""
    base, branch = tmp_path / "base.json", tmp_path / "branch.json"
    base.write_text("{}")
    branch.write_text("{}")
    assert compare.diff(base, branch) == 1
    assert "nothing was compared" in capsys.readouterr().out


def test_diff_counts_a_record_only_one_dump_holds(compare, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    base, branch = tmp_path / "base.json", tmp_path / "branch.json"
    base.write_text(json.dumps({"same": {"resolved": {}}}))
    branch.write_text(json.dumps({"same": {"resolved": {}}, "added": {"resolved": {}}}))
    assert compare.diff(base, branch) == 1
    assert capsys.readouterr().out.startswith("1 of 2 resolutions identical")
