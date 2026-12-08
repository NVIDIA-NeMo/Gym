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
    # Spawned parsing workers must be able to import the same module by name.
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("reward_profiling", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


@pytest.mark.parametrize("workers", [1, 3])
def test_filtering_uses_top_level_fields_and_preserves_source_order(
    profiling: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    monkeypatch.setattr(profiling, "_READ_CHUNK_BYTES", 2048)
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

    summary = profiling.filter_inputs(
        inputs, rollouts, output, low_threshold=0.25, high_threshold=0.75, workers=workers
    )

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
@pytest.mark.parametrize("workers", [1, 2])
def test_invalid_rollouts_still_fail_before_writing(
    profiling: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, object],
    error: str,
    workers: int,
) -> None:
    monkeypatch.setattr(profiling, "_READ_CHUNK_BYTES", 32)
    inputs, rollouts, output = tmp_path / "inputs.jsonl", tmp_path / "run.jsonl", tmp_path / "filtered"
    _write_rows(inputs, [{"_ng_task_index": 77}])
    base = {"_ng_task_index": 77, "reward": 0.5, "agent_ref": {"name": "agent"}}
    _write_rows(rollouts, [base | {"_ng_rollout_index": 0}, base | {"_ng_rollout_index": 1} | change])
    with pytest.raises(ValueError, match=error):
        profiling.filter_inputs(inputs, rollouts, output, num_repeats=2, workers=workers)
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
@pytest.mark.parametrize("workers", [1, 2])
def test_projected_reader_rejects_malformed_records(
    profiling: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: bytes, error: str, workers: int
) -> None:
    monkeypatch.setattr(profiling, "_READ_CHUNK_BYTES", 7)
    path = tmp_path / "run.jsonl"
    path.write_bytes(b"{}\n" + raw)
    with pytest.raises(ValueError, match=f"run.jsonl:2: {error}"):
        list(profiling._read_rollout_fields(path, workers=workers))


@pytest.mark.parametrize(("limit", "expected_zero_tasks"), [(None, 4), (0, 0), (2, 2), (20, 4)])
@pytest.mark.parametrize("workers", [1, 3])
def test_zero_reward_cap_preserves_nonzero_tasks_order_and_reports(
    profiling: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
    expected_zero_tasks: int,
    workers: int,
) -> None:
    monkeypatch.setattr(profiling, "_READ_CHUNK_BYTES", 128)
    inputs, rollouts = tmp_path / "inputs.jsonl", tmp_path / "run.jsonl"
    rewards = {40: 0, 10: 0, 80: 0.125, 20: 0, 70: 0.5, 90: 0, 60: 1, 30: 0}
    # A duplicate source row still represents only one task for the cap.
    _write_rows(inputs, [{"_ng_task_index": task} for task in [*rewards, 40]])
    results = [
        {"_ng_task_index": task, "_ng_rollout_index": repeat, "reward": reward, "mask_sample": task == 30}
        for task, reward in rewards.items()
        for repeat in range(2)
    ]
    _write_rows(rollouts, results)
    options = dict(num_repeats=2, low_threshold=-0.01, max_zero_reward_tasks=limit, zero_reward_seed=42)
    output = tmp_path / "filtered"
    summary = profiling.filter_inputs(inputs, rollouts, output, workers=workers, **options)
    profiles = [json.loads(line) for line in (output / "reward_profile.jsonl").read_text().splitlines()]
    selected = {row["_ng_task_index"] for row in profiles if row["decision"] == "kept"}
    assert selected - {40, 10, 20, 90} == {80, 70}
    assert len(selected & {40, 10, 20, 90}) == expected_zero_tasks
    assert summary["max_zero_reward_tasks"] == limit
    assert summary["zero_reward_seed"] == 42
    assert summary["eligible_zero_reward_tasks"] == 4
    assert summary["kept_zero_reward_tasks"] == expected_zero_tasks
    assert summary["rejected_zero_reward_limit_tasks"] == 4 - expected_zero_tasks
    assert summary["kept_tasks"] == expected_zero_tasks + 2
    assert summary["kept_rows"] == expected_zero_tasks + 2 + (40 in selected)
    assert summary["no_measured_reward_tasks"] == summary["rejected_high_tasks"] == 1
    assert summary["filtered_mean_reward"] == pytest.approx(0.625 / (expected_zero_tasks + 2))
    expected_lines = [
        line
        for line in inputs.read_bytes().splitlines(keepends=True)
        if json.loads(line)["_ng_task_index"] in selected
    ]
    assert (output / "filtered_inputs.jsonl").read_bytes() == b"".join(expected_lines)
    assert sum(row["decision"] == "rejected_zero_reward_limit" for row in profiles) == 4 - expected_zero_tasks
    assert json.loads((output / "summary.json").read_text()) == summary

    # Sampling is repeatable across worker counts and rollout completion order.
    _write_rows(rollouts, list(reversed(results)))
    reordered_output = tmp_path / "reordered"
    profiling.filter_inputs(inputs, rollouts, reordered_output, **options)
    assert (reordered_output / "filtered_inputs.jsonl").read_bytes() == (output / "filtered_inputs.jsonl").read_bytes()


@pytest.mark.parametrize("limit", [-1, 1.5, True])
def test_invalid_zero_reward_cap_fails_before_writing(profiling: ModuleType, tmp_path: Path, limit: object) -> None:
    output = tmp_path / "filtered"
    with pytest.raises(ValueError, match="max_zero_reward_tasks must be a nonnegative integer"):
        profiling.filter_inputs(tmp_path / "inputs.jsonl", tmp_path / "run.jsonl", output, max_zero_reward_tasks=limit)
    assert not output.exists()


def test_zero_reward_cap_respects_thresholds_and_unmeasured_tasks(profiling: ModuleType, tmp_path: Path) -> None:
    inputs, rollouts, output = tmp_path / "inputs.jsonl", tmp_path / "run.jsonl", tmp_path / "filtered"
    _write_rows(inputs, [{"_ng_task_index": task} for task in range(3)])
    _write_rows(
        rollouts,
        [
            {"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 0},
            {"_ng_task_index": 1, "_ng_rollout_index": 0, "reward": 0.5},
        ],
    )
    summary = profiling.filter_inputs(
        inputs, rollouts, output, num_repeats=1, allow_partial_rollouts=True, max_zero_reward_tasks=10
    )
    assert summary["kept_tasks"] == summary["rejected_low_tasks"] == summary["no_measured_reward_tasks"] == 1
    assert summary["eligible_zero_reward_tasks"] == summary["kept_zero_reward_tasks"] == 0
    assert summary["rejected_zero_reward_limit_tasks"] == 0
    assert json.loads((output / "filtered_inputs.jsonl").read_text()) == {"_ng_task_index": 1}


def test_cli_zero_reward_cap(profiling: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs, rollouts, output = tmp_path / "inputs.jsonl", tmp_path / "run.jsonl", tmp_path / "filtered"
    _write_rows(inputs, [{"_ng_task_index": 0}, {"_ng_task_index": 1}])
    _write_rows(rollouts, [{"_ng_task_index": task, "_ng_rollout_index": 0, "reward": 0} for task in range(2)])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reward_profiling.py",
            "--input-jsonl",
            str(inputs),
            "--rollouts-jsonl",
            str(rollouts),
            "--output-dir",
            str(output),
            "--num-repeats",
            "1",
            "--low-threshold",
            "-0.01",
            "--max-zero-reward-tasks",
            "1",
            "--zero-reward-seed",
            "7",
            "--workers",
            "2",
        ],
    )
    profiling.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["kept_tasks"] == summary["kept_zero_reward_tasks"] == summary["max_zero_reward_tasks"] == 1
    assert summary["zero_reward_seed"] == 7


def test_parallel_ranges_preserve_all_rows_and_order(
    profiling: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        {
            "_ng_task_index": i,
            "_ng_rollout_index": 0,
            "reward": i / 4,
            "agent_ref": {"name": "café"},
            "response": {"text": "🌊" * (i * 87) + "\nquoted"},
        }
        for i in range(5)
    ]
    lines = [json.dumps(row, ensure_ascii=False).encode() for row in rows]
    path = tmp_path / "run.jsonl"
    path.write_bytes(b"\r\n".join(lines))  # CRLF, multi-byte text, and no final newline.
    serial = list(profiling._read_rollout_fields(path))
    for chunk_size in (len(lines[0]) + 2, 127):
        monkeypatch.setattr(profiling, "_READ_CHUNK_BYTES", chunk_size)
        parallel = list(profiling._read_rollout_fields(path, workers=3))
        assert parallel == serial
        assert [number for number, _ in parallel] == list(range(1, 6))
        assert [row["_ng_task_index"] for _, row in parallel] == list(range(5))
        assert all("response" not in row for _, row in parallel)


def test_parallel_read_rejects_source_changes(
    profiling: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.jsonl"
    _write_rows(path, [{"_ng_task_index": i, "_ng_rollout_index": 0, "reward": 0.5} for i in range(5)])
    monkeypatch.setattr(profiling, "_READ_CHUNK_BYTES", 32)
    reader = profiling._read_rollout_fields(path, workers=2)
    next(reader)
    with path.open("ab") as stream:
        stream.write(b"{}\n")
    with pytest.raises(ValueError, match="file changed while reading"):
        list(reader)


@pytest.mark.parametrize("workers", [0, -1])
def test_invalid_worker_count(profiling: ModuleType, tmp_path: Path, workers: int) -> None:
    with pytest.raises(ValueError, match="workers must be positive"):
        profiling.filter_inputs(tmp_path / "inputs", tmp_path / "rollouts", tmp_path / "output", workers=workers)
