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
import gzip
import json

import pytest

from benchmarks.prefix_pass_k import prepare_terminal_bench_4_1 as tb41
from benchmarks.prefix_pass_k.terminal_bench_rows import apply_point_edits, point_id


def _point(task, turn, **extra):
    return {
        "task_id": task,
        "turn": turn,
        "target_tests": ["old::a"],
        "no_break_tests": ["old::b"],
        "run": "r",
    } | extra


def test_test_edits_replace_a_points_tests_and_keep_the_others():
    points = [_point("a", 5), _point("a", 7)]
    edits = {"tests": {"a@t7": {"target_tests": ["a"], "no_break_tests": [], "why": "renamed"}}}
    first, second = apply_point_edits(points, edits, "v4.json")
    assert (first["target_tests"], first["no_break_tests"]) == (["old::a"], ["old::b"])
    assert (second["target_tests"], second["no_break_tests"]) == (["a"], [])
    with pytest.raises(SystemExit, match="v4.json"):
        apply_point_edits(points, {"tests": {"a@t9": {"target_tests": [], "no_break_tests": []}}}, "v4.json")


def test_the_shipped_v4_edits_are_well_formed():
    edits = json.loads(tb41.POINTS_V4_FPATH.read_text())[tb41.BENCHMARK]
    assert set(edits) <= {"drop", "move", "tests"}
    for point, why in edits["drop"].items():
        assert "@t" in point and why
    for point, entry in edits["tests"].items():
        assert point not in edits["drop"] and entry["why"]
        assert entry["target_tests"] and all(isinstance(name, str) for name in entry["no_break_tests"])


def _inputs(tmp_path):
    """Inputs for two tasks of the pinned manifest: a v3 point and a v3.1 task-level point, each at turn 2."""
    root = tmp_path / tb41.BENCHMARK
    manifest = json.loads(tb41.MANIFEST_FPATH.read_text())
    names = [task["name"] for task in manifest["tasks"][:2]]
    points = []
    for name in names:
        run = root / "runs" / name / "r"
        run.mkdir(parents=True)
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        for n in (1, 2):
            messages += [
                {
                    "object": "response",
                    "output": [
                        {"type": "function_call", "call_id": f"c{n}", "name": "bash", "arguments": "{}"},
                    ],
                    "extra": {"actions": [{"command": f"echo {n}", "tool_call_id": f"c{n}"}]},
                },
                {"type": "function_call_output", "call_id": f"c{n}", "output": f"out {n}"},
            ]
        with gzip.open(run / "agent.traj.json.gz", "wt") as handle:
            json.dump({"messages": messages}, handle)
        points.append(_point("tb4-" + name, 2, run=f"runs/{name}/r", target_tests=["t::x"], no_break_tests=[]))
    points[1]["task_level_reward"] = True
    (root / "points_d2.json").write_text(json.dumps({"points": points[:1]}))
    (root / tb41.ADDED_FNAME).write_text(json.dumps({"points": points[1:]}))
    limits = {
        "agent": {"cpu": 2, "memory_mib": 4096, "disk_gib": 10},
        "verifier": {"cpu": 1, "memory_mib": 4096, "disk_gib": 12},
    }
    (root / "resources.json").write_text(json.dumps({p["task_id"]: limits for p in points}))
    (root / "egress_allow.json").write_text(json.dumps({points[0]["task_id"]: ["pypi.org"]}))
    return tmp_path, manifest, names


def test_build_names_the_pinned_packages_and_carries_the_row_settings(tmp_path, monkeypatch):
    tb_root, manifest, names = _inputs(tmp_path)
    edits = tmp_path / "v4.json"
    edits.write_text(json.dumps({tb41.BENCHMARK: {"drop": {}, "tests": {}}}))
    monkeypatch.setattr(tb41, "POINTS_V4_FPATH", edits)
    out = tmp_path / "out" / "rows.jsonl"
    tb41.build(tb_root, out)
    first, second = [json.loads(line) for line in out.read_text().splitlines()]
    package = next(task for task in manifest["tasks"] if task["name"] == names[0])
    assert (first["task_name"], first["task_ref"], first["dataset_ref"]) == (
        f"terminal-bench/{names[0]}",
        package["ref"],
        manifest["ref"],
    )
    assert first["network_policy"] == {"defaultAction": "deny", "egress": [{"action": "allow", "target": "pypi.org"}]}
    assert second["network_policy"] == {"defaultAction": "deny", "egress": []}
    assert first["verifier_sandbox_resources"] == {"cpu": 1, "memory_mib": 4096, "disk_gib": 12}
    assert "task_level_reward" not in first and second["task_level_reward"] is True
    # The images come from the pinned package, never from the inputs.
    assert "docker_image" not in first and "verifier_docker_image" not in first
    spec = first["prefix_pass_k"]
    assert (spec["benchmark"], spec["point_set"], spec["point"], spec["n_prefix_turns"]) == (
        "terminal-bench-4.1",
        "v4",
        point_id({"task_id": "tb4-" + names[0], "turn": 2}),
        1,
    )
