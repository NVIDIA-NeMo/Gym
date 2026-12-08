# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def profiling(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = Path(__file__).resolve().parents[3] / "benchmarks/nemotron_3.5_super/reward_profiling.py"
    spec = importlib.util.spec_from_file_location("super_reward_profiling", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_filtering_uses_top_level_fields_and_preserves_source_order(profiling: ModuleType, tmp_path: Path) -> None:
    inputs = tmp_path / "inputs.jsonl"
    rollouts = tmp_path / "run.jsonl"
    output = tmp_path / "filtered"
    task_ids = [139, 9, 77, 148, 189, 200]
    _write_rows(inputs, [{"_ng_task_index": task, "prompt": f"Task {task}: café"} for task in task_ids])
    rewards = {9: [0, 0, 1, 1], 77: [0, 0, 0, 1], 139: [1, 1, 1, 0], 189: [0, 0, 1, 99], 200: [0, 0, 1, 99]}
    materialized = []
    results = []
    for task in task_ids:
        for repeat in range(4):
            identity = {"_ng_task_index": task, "_ng_rollout_index": repeat, "agent_ref": {"name": "agent"}}
            materialized.append(identity | {"prompt": "Repeated input"})
            result = identity | {
                "response": {"_ng_task_index": 999, "reward": 99, "mask_sample": True, "text": "λ" * 2048},
                "reward": rewards.get(task, [None] * 4)[repeat],
            }
            if task == 148 or task == 189 and repeat == 3:
                result["mask_sample"] = True
            if task == 200 and repeat == 3:
                result["evaluation_completed"] = False
            results.append(result)
    _write_rows(rollouts.with_name("run_materialized_inputs.jsonl"), materialized)
    _write_rows(rollouts, list(reversed(results)))

    summary = profiling.filter_inputs(inputs, rollouts, output, low_threshold=0.25, high_threshold=0.75)

    source_lines = inputs.read_bytes().splitlines(keepends=True)
    assert (output / "filtered_inputs.jsonl").read_bytes() == b"".join(source_lines[i] for i in (1, 4, 5))
    assert summary["kept_tasks"] == 3
    assert summary["rejected_low_tasks"] == summary["rejected_high_tasks"] == 1
    assert summary["no_measured_reward_tasks"] == 1
    assert summary["excluded_rollouts"] == 6
    assert summary["filtered_mean_reward"] == pytest.approx(0.4)
    profiles = [json.loads(line) for line in (output / "reward_profile.jsonl").read_text().splitlines()]
    assert [row["_ng_task_index"] for row in profiles] == task_ids
    assert all(row["expected_rollouts"] == row["observed_rollouts"] == 4 for row in profiles)
    assert all(row["agent"] == "agent" for row in profiles)
    assert {row["_ng_task_index"]: row["mean_reward"] for row in profiles}[148] is None


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"_ng_rollout_index": 0}, "duplicate rollout identity"),
        ({"_ng_task_index": 100}, "absent from the input dataset"),
        ({"_ng_task_index": True}, "must be a nonnegative integer"),
        ({"reward": "0.5"}, "reward must be a finite number"),
        ({"agent_ref": {"name": "other"}}, "multiple agents evaluated one task"),
        ({"_ng_rollout_index": 2}, "absent from the expected collection"),
    ],
)
def test_invalid_rollouts_still_fail_before_writing(
    profiling: ModuleType, tmp_path: Path, change: dict[str, object], error: str
) -> None:
    inputs, rollouts, output = tmp_path / "inputs.jsonl", tmp_path / "run.jsonl", tmp_path / "filtered"
    _write_rows(inputs, [{"_ng_task_index": 77}])
    base = {"_ng_task_index": 77, "reward": 0.5, "agent_ref": {"name": "agent"}}
    _write_rows(rollouts, [base | {"_ng_rollout_index": 0}, base | {"_ng_rollout_index": 1} | change])
    with pytest.raises(ValueError, match=error):
        profiling.filter_inputs(inputs, rollouts, output, num_repeats=2)
    assert not output.exists()


def test_missing_repeat_still_requires_partial_opt_in(profiling: ModuleType, tmp_path: Path) -> None:
    inputs, rollouts, output = tmp_path / "inputs.jsonl", tmp_path / "run.jsonl", tmp_path / "filtered"
    _write_rows(inputs, [{"_ng_task_index": 77}])
    _write_rows(rollouts, [{"_ng_task_index": 77, "_ng_rollout_index": 0, "reward": 0.5}])
    with pytest.raises(ValueError, match="Incomplete rollouts"):
        profiling.filter_inputs(inputs, rollouts, output, num_repeats=2)
    assert not output.exists()
    summary = profiling.filter_inputs(inputs, rollouts, output, num_repeats=2, allow_partial_rollouts=True)
    assert summary["kept_tasks"] == summary["tasks_with_missing_rollouts"] == 1


@pytest.mark.parametrize(
    ("raw", "error"),
    [(b'{"reward":0.5,"unused":{"truncated":', "invalid JSON"), (b"[]\n", "expected a JSON object")],
)
def test_projected_reader_rejects_malformed_records(
    profiling: ModuleType, tmp_path: Path, raw: bytes, error: str
) -> None:
    path = tmp_path / "run.jsonl"
    path.write_bytes(b"{}\n" + raw)
    with pytest.raises(ValueError, match=f"run.jsonl:2: {error}"):
        list(profiling._read_rollout_fields(path))
