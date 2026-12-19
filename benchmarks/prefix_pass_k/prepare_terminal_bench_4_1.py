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
"""Prepare prefix pass@K rows for Terminal-Bench 4.1 (fence wire, D2 points).

EVALUATION ONLY. Terminal-Bench 4 tasks carry a canary GUID; the trajectories and
the rows built from them must never enter a training corpus.

Same construction as prepare_terminal_bench_2_1.py: a row is a POINT, one step
of a captured mini-SWE trajectory (function-calling mode) at which a set of the
task's tests first passes. The points are point set v4 (terminal-bench.md,
"Terminal-Bench 4.1"): the TB 4.0 point set v3.1 from the inputs' points_d2.json
and points_d2_v3.1_added.json, with the drops and test renames in
`data/terminal_bench_points_v4.json` applied, so that every point passes at T
and fails at T-1 on 4.1.

Each row names its task by the package Gym's Terminal-Bench 4.1 benchmark pins
(benchmarks/terminal_bench_4/manifest.json), whose images are pinned by digest,
and carries the sandbox settings the points were located with: the inputs'
egress policy (deny-all, with PyPI for the tasks whose trajectories
pip-install) and resource limits (the verifier's 1 CPU / 4 GB).

    PREFIX_PASS_K_TB_ROOT=/path/to/prefix-pass-k-tb-inputs python -m benchmarks.prefix_pass_k.prepare_terminal_bench_4_1

Each row's prefix goes to its own file beside the rows, named in the row's
`agent_context`.
"""

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from benchmarks.prefix_pass_k.prepare import DATA_DIR, write_rows
from benchmarks.prefix_pass_k.terminal_bench_rows import apply_point_edits, prefix_block


OUTPUT_FPATH = DATA_DIR / "prefix_pass_k_terminal_bench_4_1_benchmark.jsonl"
DEFAULT_TB_ROOT = Path.home() / "prefix-pass-k" / "prefix-pass-k-tb-inputs"
POINTS_V4_FPATH = DATA_DIR / "terminal_bench_points_v4.json"
MANIFEST_FPATH = Path(__file__).resolve().parents[1] / "terminal_bench_4" / "manifest.json"
# The inputs' directory and the section of the point-set file.
BENCHMARK = "terminal_bench_4"
ADDED_FNAME = "points_d2_v3.1_added.json"
# The inputs' task ids prefix the package name.
TASK_ID_PREFIX = "tb4-"


def network_policy(allow: List[str]) -> Dict[str, Any]:
    """Deny-all egress but for `allow`, as OpenSandbox's network_policy."""
    return {"defaultAction": "deny", "egress": [{"action": "allow", "target": host} for host in allow]}


def select_points(root: Path) -> List[Dict[str, Any]]:
    """Point set v4: the inputs' v3.1 points with the edits in POINTS_V4_FPATH applied."""
    added = root / ADDED_FNAME
    if not added.is_file():
        raise SystemExit(f"point set v4 needs {added}: inputs with the v3.1 additions")
    points = json.loads((root / "points_d2.json").read_text())["points"] + json.loads(added.read_text())["points"]
    edits = json.loads(POINTS_V4_FPATH.read_text())[BENCHMARK]
    return apply_point_edits(points, edits, POINTS_V4_FPATH.name)


def build(tb_root: Path, output_fpath: Path) -> None:
    root = tb_root / BENCHMARK
    if not root.is_dir():
        raise SystemExit(f"Terminal-Bench inputs not found: {root} (set PREFIX_PASS_K_TB_ROOT; see terminal-bench.md)")
    manifest = json.loads(MANIFEST_FPATH.read_text())
    org = manifest["dataset"].split("/")[0]
    packages = {TASK_ID_PREFIX + task["name"]: task for task in manifest["tasks"]}
    egress = json.loads((root / "egress_allow.json").read_text())
    resources = json.loads((root / "resources.json").read_text())
    rows = []
    for point in select_points(root):
        task_id = point["task_id"]
        package = packages.get(task_id)
        if package is None:
            raise SystemExit(f"{task_id} is not in {MANIFEST_FPATH}")
        model_input, block = prefix_block(
            point,
            root / point["run"] / "agent.traj.json.gz",
            benchmark="terminal-bench-4.1",
            point_set="v4",
        )
        rows.append(
            {
                "responses_create_params": {"input": model_input},
                "task_name": f"{org}/{package['name']}",
                "task_ref": package["ref"],
                "dataset_ref": manifest["ref"],
                "network_policy": network_policy(egress.get(task_id) or []),
                "sandbox_resources": resources[task_id]["agent"],
                "verifier_sandbox_resources": resources[task_id]["verifier"],
                "target_tests": point["target_tests"],
                "no_break_tests": point["no_break_tests"],
                **({"task_level_reward": True} if point.get("task_level_reward") else {}),
                "prefix_pass_k": block,
            }
        )
    output_fpath.parent.mkdir(parents=True, exist_ok=True)
    write_rows(rows, Counter(), output_fpath)
    print(f"{len({r['prefix_pass_k']['task_id'] for r in rows})} tasks, point set v4")


def prepare() -> Path:
    """Gym entry point (`gym eval prepare`): build the rows, return their path."""
    tb_root = Path(os.environ.get("PREFIX_PASS_K_TB_ROOT", DEFAULT_TB_ROOT)).expanduser()
    output = Path(os.environ.get("PREFIX_PASS_K_OUTPUT", OUTPUT_FPATH))
    build(tb_root, output)
    return output


if __name__ == "__main__":
    print(prepare())
