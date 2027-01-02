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
"""Prepare prefix pass@K rows for Terminal-Bench 2.1 (fence wire, D2 points).

A row is a POINT: one step of a GLM-5.3 trajectory, captured by Gym's
mini_swe_agent_sandboxed_agent in function-calling mode, at which a set of the
task's tests first passes and stays passing (the D2 set: 87 points over 65
tasks, one trajectory per task). A rollout replays steps 1..T-1 and the
candidate produces T onward; it passes when every test in the row's
`target_tests` and `no_break_tests` passes. A task can have several points, so
score per task (score_terminal_bench.py), not per row.

Reads the Terminal-Bench inputs, which live outside the repo (terminal-bench.md,
"Inputs"):

    PREFIX_PASS_K_TB_ROOT=/path/to/prefix-pass-k-tb-inputs python -m benchmarks.prefix_pass_k.prepare_terminal_bench_2_1

The point set is v3 by default: the inputs' points with the edits in
`data/terminal_bench_points_v3.json` applied (points the 8-repeat screen
flagged, dropped or moved). `PREFIX_PASS_K_TB_POINTS=v2` builds the inputs'
points unchanged, as the reference's v2 runs used them.

Each row's prefix goes to its own file beside the rows
(`data/prefix_pass_k_terminal_bench_2_1_benchmark_prefixes/`), named in the
row's `agent_context`, as for the other arms. The rows carry absolute
`task_folder` paths into the inputs, so build them where the resources server
runs.
"""

import json
import os
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from benchmarks.prefix_pass_k.prepare import DATA_DIR, write_rows
from benchmarks.prefix_pass_k.terminal_bench_rows import apply_point_edits, prefix_block


OUTPUT_FPATH = DATA_DIR / "prefix_pass_k_terminal_bench_2_1_benchmark.jsonl"
DEFAULT_TB_ROOT = Path.home() / "prefix-pass-k" / "prefix-pass-k-tb-inputs"
POINTS_V3_FPATH = DATA_DIR / "terminal_bench_points_v3.json"
BENCHMARK = "terminal_bench_2_1"

# The reference's verifier timeout: the task's [verifier] timeout_sec, at least
# 180 s and at most 12000 s.
VERIFIER_TIMEOUT_FLOOR_S = 180
VERIFIER_TIMEOUT_CAP_S = 12000


def select_points(points: List[Dict[str, Any]], benchmark: str, point_set: str) -> List[Dict[str, Any]]:
    """The points to build: "v2" is the inputs' set as is; "v3" applies the
    drops and moves in POINTS_V3_FPATH's `benchmark` section. A moved point keeps its target and
    no-break tests; only the turn the candidate takes over at changes."""
    if point_set == "v2":
        return points
    if point_set != "v3":
        raise SystemExit(f"unknown point set {point_set!r} (PREFIX_PASS_K_TB_POINTS: v3 or v2)")
    edits = json.loads(POINTS_V3_FPATH.read_text())[benchmark]
    return apply_point_edits(points, edits, POINTS_V3_FPATH.name)


def task_settings(task_dir: Path) -> Dict[str, Any]:
    """Per-task sandbox limits and verifier timeout, as task.toml declares them."""
    toml = tomllib.loads((task_dir / "task.toml").read_text())
    environment, verifier = toml.get("environment") or {}, toml.get("verifier") or {}
    declared = float(verifier.get("timeout_sec", 600))
    return {
        "task_name": toml["task"]["name"],
        "sandbox_resources": {
            "cpu": environment.get("cpus", 1),
            "memory_mib": environment.get("memory_mb", 2048),
            "disk_gib": max(1, int(environment.get("storage_mb", 10240)) // 1024),
        },
        "verifier_timeout_s": max(VERIFIER_TIMEOUT_FLOOR_S, min(declared, VERIFIER_TIMEOUT_CAP_S)),
    }


def build(tb_root: Path, output_fpath: Path, point_set: str = "v3") -> None:
    root = tb_root / BENCHMARK
    if not root.is_dir():
        raise SystemExit(f"Terminal-Bench inputs not found: {root} (set PREFIX_PASS_K_TB_ROOT; see terminal-bench.md)")
    spec = json.loads((root / "points_d2.json").read_text())
    images = json.loads((root / "images.json").read_text())
    rows = []
    for point in select_points(spec["points"], BENCHMARK, point_set):
        task_id = point["task_id"]
        model_input, block = prefix_block(
            point,
            root / point["run"] / "agent.traj.json.gz",
            benchmark="terminal-bench-2.1",
            point_set=point_set,
        )
        task_dir = (root / "tasks" / task_id).resolve()
        rows.append(
            {
                "responses_create_params": {"input": model_input},
                **task_settings(task_dir),
                "docker_image": images[task_id],
                "task_folder": str(task_dir),
                "target_tests": point["target_tests"],
                "no_break_tests": point["no_break_tests"],
                "prefix_pass_k": block,
            }
        )
    output_fpath.parent.mkdir(parents=True, exist_ok=True)
    write_rows(rows, Counter(), output_fpath)
    print(f"{len({r['prefix_pass_k']['task_id'] for r in rows})} tasks, point set {point_set}")


def prepare() -> Path:
    """Gym entry point (`gym eval prepare`): build the rows, return their path."""
    tb_root = Path(os.environ.get("PREFIX_PASS_K_TB_ROOT", DEFAULT_TB_ROOT)).expanduser()
    output = Path(os.environ.get("PREFIX_PASS_K_OUTPUT", OUTPUT_FPATH))
    build(tb_root, output, os.environ.get("PREFIX_PASS_K_TB_POINTS", "v3"))
    return output


if __name__ == "__main__":
    print(prepare())
