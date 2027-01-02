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

from benchmarks.prefix_pass_k import prepare_terminal_bench_2_1 as tb21
from benchmarks.prefix_pass_k.terminal_bench_rows import executed_commands, point_id


def _point(task, turn):
    return {"task_id": task, "turn": turn, "target_tests": [f"{task}::t"], "no_break_tests": [], "run": "r"}


POINTS = [_point("a", 5), _point("b", 9), _point("c", 3)]


def test_v2_is_the_inputs_unchanged():
    assert tb21.select_points(POINTS, "terminal_bench_2_1", "v2") is POINTS


def test_v3_drops_and_moves_keeping_the_tests(tmp_path, monkeypatch):
    edits = {"terminal_bench_2_1": {"drop": {"a@t5": "why"}, "move": {"b@t9": {"turn": 7, "why": "why"}}}}
    (tmp_path / "v3.json").write_text(json.dumps(edits))
    monkeypatch.setattr(tb21, "POINTS_V3_FPATH", tmp_path / "v3.json")
    points = tb21.select_points(POINTS, "terminal_bench_2_1", "v3")
    assert [point_id(p) for p in points] == ["b@t7", "c@t3"]
    assert points[0]["target_tests"] == ["b::t"]


def test_an_edit_naming_a_missing_point_fails(tmp_path, monkeypatch):
    (tmp_path / "v3.json").write_text(json.dumps({"terminal_bench_2_1": {"drop": {"z@t1": "why"}}}))
    monkeypatch.setattr(tb21, "POINTS_V3_FPATH", tmp_path / "v3.json")
    with pytest.raises(SystemExit):
        tb21.select_points(POINTS, "terminal_bench_2_1", "v3")
    with pytest.raises(SystemExit):
        tb21.select_points(POINTS, "terminal_bench_2_1", "v4")


def test_the_shipped_v3_edits_are_well_formed():
    edits = json.loads(tb21.POINTS_V3_FPATH.read_text())
    sections = [key for key in edits if not key.startswith("_")]
    assert "terminal_bench_2_1" in sections
    for benchmark in sections:
        for point, why in edits[benchmark].get("drop", {}).items():
            assert "@t" in point and why
        for point, move in edits[benchmark].get("move", {}).items():
            assert "@t" in point and isinstance(move["turn"], int) and move["why"]


def _inputs(tmp_path):
    """Inputs for one task: a three-turn trajectory whose last turn submits, and a point at turn 2."""
    root = tmp_path / "terminal_bench_2_1"
    run = root / "runs" / "a" / "r"
    run.mkdir(parents=True)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for n, command in ((1, "echo 1"), (2, "echo 2"), (3, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")):
        call = f"c{n}"
        messages += [
            {
                "object": "response",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": f"step {n}"}]},
                    {
                        "type": "function_call",
                        "call_id": call,
                        "name": "bash",
                        "arguments": json.dumps({"command": command}),
                    },
                ],
                "extra": {"actions": [{"command": command, "tool_call_id": call}]},
            },
            {"type": "function_call_output", "call_id": call, "output": f"out {n}"},
        ]
    with gzip.open(run / "agent.traj.json.gz", "wt") as handle:
        json.dump({"messages": messages}, handle)
    point = {"task_id": "a", "run": "runs/a/r", "turn": 2, "target_tests": ["t::x"], "no_break_tests": ["t::y"]}
    (root / "points_d2.json").write_text(json.dumps({"points": [point]}))
    (root / "images.json").write_text(json.dumps({"a": "registry/a:1"}))
    task = root / "tasks" / "a"
    task.mkdir(parents=True)
    (task / "task.toml").write_text(
        '[task]\nname = "org/a"\n[environment]\ncpus = 2\nmemory_mb = 4096\nstorage_mb = 20480\n'
        "[verifier]\ntimeout_sec = 60\n"
    )
    return tmp_path


def test_build_writes_rows_and_their_prefix_files(tmp_path):
    out = tmp_path / "out" / "rows.jsonl"
    tb21.build(_inputs(tmp_path), out, "v2")
    (row,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert row["task_name"] == "org/a"
    assert row["sandbox_resources"] == {"cpu": 2, "memory_mib": 4096, "disk_gib": 20}
    # The declared 60 s is below the reference's floor.
    assert row["verifier_timeout_s"] == tb21.VERIFIER_TIMEOUT_FLOOR_S
    assert (row["docker_image"], row["target_tests"], row["no_break_tests"]) == ("registry/a:1", ["t::x"], ["t::y"])
    assert row["responses_create_params"]["input"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]
    spec = row["prefix_pass_k"]
    assert (spec["point"], spec["target_turn"], spec["n_turns"], spec["n_prefix_turns"]) == ("a@t2", 2, 3, 1)
    # The replayed steps live in the row's prefix file, not in the row.
    assert "prefix" not in spec and "target" not in spec
    prefix_path = row["agent_context"]["agent"]["artifacts"]["prefix_pass_k"]["path"]
    prefix = json.loads((out.parent / prefix_path).read_text())
    (step,) = prefix["prefix"]
    assert step["commands"] == [{"call_id": "c1", "command": "echo 1"}]
    assert [m["role"] for m in step["captured_messages"]] == ["assistant", "tool"]
    assert prefix["target"]["action"] == "echo 2"


def test_the_submission_is_not_an_executed_command(tmp_path):
    traj = json.loads(gzip.open(_inputs(tmp_path) / "terminal_bench_2_1/runs/a/r/agent.traj.json.gz").read())
    assert executed_commands(traj)[3] == []


def test_default_point_set_is_v3(tmp_path, monkeypatch):
    built = []
    monkeypatch.delenv("PREFIX_PASS_K_TB_POINTS", raising=False)
    monkeypatch.setenv("PREFIX_PASS_K_OUTPUT", str(tmp_path / "rows.jsonl"))
    monkeypatch.setattr(tb21, "build", lambda root, output, point_set: built.append(point_set))
    tb21.prepare()
    assert built == ["v3"]
