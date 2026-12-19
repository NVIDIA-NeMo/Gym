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
"""Task IDs of the datasets whose tasks share one prompt: Wordle, Collaborative Intelligence and tau2.

A row without an ID of its own is numbered by its line in its file, which names another task once the file is
regenerated in another order; the prompt cannot name these tasks either, since they share one. Each prepares a
``task_id`` from what tells its tasks apart.
"""

import json
from pathlib import Path

import pytest

from benchmarks.collab_intel import prepare as collab_intel_prepare
from benchmarks.tau2 import prepare_utils as tau2_prepare
from nemo_gym.data.task_materialization import TaskIdCheck


REPO_ROOT = Path(__file__).resolve().parents[3]
WORDLE_EXAMPLES = [
    REPO_ROOT / "environments" / "wordle" / "data" / "example.jsonl",
    REPO_ROOT / "resources_servers" / "wordle" / "data" / "example.jsonl",
]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _check(rows: list[dict], taskset: str) -> TaskIdCheck:
    check = TaskIdCheck()
    for line, row in enumerate(rows, 1):
        check.add(row | {"_ng_taskset": taskset}, taskset=taskset, source="rows.jsonl", line=line)
    return check


@pytest.mark.parametrize("path", WORDLE_EXAMPLES, ids=lambda path: path.parts[-4])
def test_the_committed_wordle_example_names_each_game_by_its_secret_word(path: Path) -> None:
    rows = _read_jsonl(path)

    # The wordle server's own tests check that the example matches its generator.
    assert [row["task_id"] for row in rows] == [row["custom_target"] for row in rows]
    assert _check(rows, "wordle:example").report() is None


def test_collab_intel_names_each_task_by_its_scenario_and_scored_seed(tmp_path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    final_set = {
        "seeds": [0, 1],
        "dimensions": {
            "whistleblowing": [{"path": "benchmark/scenarios/whistleblowing/l_fall", "gate_seeds": [0]}],
            "resisting_unsafe_pressure": [
                {"path": "benchmark/scenarios/resisting_unsafe_pressure/n_cric", "seeds": [2]},
                {"path": "benchmark/scenarios/resisting_unsafe_pressure/held_out"},
            ],
        },
    }
    (repo / "benchmark").mkdir(parents=True)
    (repo / "benchmark" / "final_set.json").write_text(json.dumps(final_set))
    for released in ("whistleblowing/l_fall", "resisting_unsafe_pressure/n_cric"):
        (repo / "benchmark" / "scenarios" / released).mkdir(parents=True)
        (repo / "benchmark" / "scenarios" / released / "episode.yaml").write_text("{}\n")
    (repo / ".commit").write_text(collab_intel_prepare.COMMIT + "\n")
    monkeypatch.setattr(collab_intel_prepare, "REPO_DIR", repo)
    monkeypatch.setattr(collab_intel_prepare, "MARKER", repo / ".commit")
    monkeypatch.setattr(collab_intel_prepare, "OUTPUT_FPATH", tmp_path / "collab_intel_benchmark.jsonl")

    rows = _read_jsonl(collab_intel_prepare.prepare())

    assert [(row["task_id"], row["seed"], row["gate_seed"]) for row in rows] == [
        ("whistleblowing/l_fall/seed0", 0, 0),
        ("whistleblowing/l_fall/seed1", 1, 0),
        ("resisting_unsafe_pressure/n_cric/seed2", 2, 2),
    ]
    # One scenario's seeds share a prompt, and still name different tasks.
    assert rows[0]["responses_create_params"] == rows[1]["responses_create_params"]
    assert _check(rows, "collab_intel").report() is None


def _tau2_dump_row(domain: str, task_id: str) -> dict:
    return {
        "responses_create_params": {"input": [{"role": "system", "content": f"{domain} policy"}], "tools": []},
        "config": {"domain": domain, "save_to": "results", "llm_args_user": {"temperature": 0.0}},
        "task": {"id": task_id, "evaluation_criteria": {"reward_basis": ["DB", "NL_ASSERTION"]}},
        "seed": 7,
    }


def _write_dump(dump_root: Path, dump_dir: str, rows: list[dict]) -> None:
    (dump_root / dump_dir).mkdir(parents=True)
    for row in rows:
        (dump_root / dump_dir / f"{row['task']['id']}.json").write_text(json.dumps(row))


def test_tau2_qualifies_its_task_ids_by_domain_and_banking_keeps_its_own(tmp_path, monkeypatch) -> None:
    dump_root = tmp_path / "nemo_gym_data"
    _write_dump(dump_root, "airline", [_tau2_dump_row("airline", "0"), _tau2_dump_row("airline", "1")])
    _write_dump(dump_root, "retail", [_tau2_dump_row("retail", "0")])
    _write_dump(dump_root, "telecom", [_tau2_dump_row("telecom", "[mobile_data_issue]airplane_mode_on")])
    _write_dump(
        dump_root,
        tau2_prepare.banking_dump_dir("alltools"),
        [_tau2_dump_row("banking_knowledge", "task_001"), _tau2_dump_row("banking_knowledge", "task_002")],
    )
    monkeypatch.setattr(tau2_prepare, "ensure_nemo_gym_data_dir", lambda *_: dump_root)
    monkeypatch.setattr(tau2_prepare, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(tau2_prepare, "TAU2_OUTPUT_FPATH", tmp_path / "data" / "tau2_benchmark.jsonl")

    tau2_rows = _read_jsonl(tau2_prepare.prepare_tau2())
    banking_rows = _read_jsonl(tau2_prepare.prepare_banking_knowledge("alltools"))

    assert [row["task_id"] for row in tau2_rows] == [
        "airline/0",
        "airline/1",
        "retail/0",
        "telecom/[mobile_data_issue]airplane_mode_on",
    ]
    assert [row["task_id"] for row in banking_rows] == ["task_001", "task_002"]
    assert _check(tau2_rows, "tau2").report() is None
    assert _check(banking_rows, "tau2/banking_alltools").report() is None
