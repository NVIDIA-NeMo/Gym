# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def profiler(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = Path(__file__).resolve().parents[3] / "benchmarks/nemotron_3.5_super/reward_profiling.py"
    spec = importlib.util.spec_from_file_location("super_reward_profiling", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves the module's string annotations through sys.modules.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def write_lines(path: Path, lines: list[str]) -> Path:
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def write_rows(path: Path, rows: list[dict[str, object]]) -> Path:
    return write_lines(path, [json.dumps(row) for row in rows])


def rollout(task: int, repeat: int, reward: object = 1.0, agent: str = "agent", **fields: object) -> dict[str, object]:
    return {
        "_ng_task_index": task,
        "_ng_rollout_index": repeat,
        "reward": reward,
        "agent_ref": {"name": agent},
        **fields,
    }


def rollouts_for(rewards_by_task: dict[int, list[float]]) -> list[dict[str, object]]:
    return [
        rollout(task, repeat, reward)
        for task, rewards in rewards_by_task.items()
        for repeat, reward in enumerate(rewards)
    ]


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_keeps_tasks_strictly_between_thresholds_in_source_order(profiler: ModuleType, tmp_path: Path) -> None:
    # Irregular spacing shows kept rows are copied byte for byte, not re-serialized.
    source = [
        '{"_ng_task_index": 0,  "prompt": "at the low bound"}',
        '{"_ng_task_index": 1, "prompt": "kept first"}',
        '{"_ng_task_index": 2, "prompt": "at the high bound"}',
        '{"_ng_task_index": 3,   "prompt": "kept second"}',
    ]
    inputs = write_lines(tmp_path / "inputs.jsonl", source)
    rewards = {0: [1, 0, 0, 0], 1: [1, 1, 0, 0], 2: [1, 1, 1, 0], 3: [0, 1, 0, 1]}
    # Rollout results arrive in any order.
    rollouts = write_rows(tmp_path / "rollouts.jsonl", list(reversed(rollouts_for(rewards))))
    output = tmp_path / "out"

    summary = profiler.filter_inputs(inputs, rollouts, output, low_threshold=0.25, high_threshold=0.75, num_repeats=4)

    assert (output / "filtered_inputs.jsonl").read_text(encoding="utf-8") == f"{source[1]}\n{source[3]}\n"
    profiles = read_jsonl(output / "reward_profile.jsonl")
    assert [(p["_ng_task_index"], p["mean_reward"], p["decision"]) for p in profiles] == [
        (0, 0.25, "rejected_low"),
        (1, 0.5, "kept"),
        (2, 0.75, "rejected_high"),
        (3, 0.5, "kept"),
    ]
    assert profiles[1]["agent"] == "agent"
    assert profiles[1]["expected_rollouts"] == profiles[1]["measured_rollouts"] == 4
    assert summary["kept_tasks"] == 2
    assert summary["rejected_low_tasks"] == summary["rejected_high_tasks"] == 1
    assert json.loads((output / "summary.json").read_text(encoding="utf-8")) == summary


def test_identical_unstamped_rows_share_a_task_and_are_all_kept(profiler: ModuleType, tmp_path: Path) -> None:
    source = ['{"prompt": "a"}', '{"prompt": "b"}', '{"prompt": "a"}']
    inputs = write_lines(tmp_path / "inputs.jsonl", source)
    rollouts = write_rows(tmp_path / "rollouts.jsonl", rollouts_for({0: [1, 0], 1: [1, 1]}))

    summary = profiler.filter_inputs(inputs, rollouts, tmp_path / "out", num_repeats=2)

    assert (tmp_path / "out/filtered_inputs.jsonl").read_text(encoding="utf-8") == f"{source[0]}\n{source[2]}\n"
    assert (summary["input_rows"], summary["input_tasks"], summary["kept_rows"], summary["kept_tasks"]) == (3, 2, 2, 1)


def test_materialized_inputs_define_completeness(profiler: ModuleType, tmp_path: Path) -> None:
    inputs = write_rows(tmp_path / "inputs.jsonl", [{"_ng_task_index": 0}, {"_ng_task_index": 1}])
    materialized = [{"_ng_task_index": task, "_ng_rollout_index": repeat} for task in (0, 1) for repeat in (0, 1)]
    write_rows(tmp_path / "rollouts_materialized_inputs.jsonl", materialized)
    # Task 1 is missing its second repeat.
    rollouts = write_rows(tmp_path / "rollouts.jsonl", rollouts_for({0: [1, 0], 1: [1]}))

    with pytest.raises(ValueError, match=r"Incomplete rollouts for 1 tasks \(first: \[1\]\)"):
        profiler.filter_inputs(inputs, rollouts, tmp_path / "out")
    assert not (tmp_path / "out").exists()

    summary = profiler.filter_inputs(inputs, rollouts, tmp_path / "out", allow_partial_rollouts=True)

    profiles = read_jsonl(tmp_path / "out/reward_profile.jsonl")
    assert [(p["expected_rollouts"], p["missing_rollouts"], p["decision"]) for p in profiles] == [
        (2, 0, "kept"),
        (2, 1, "rejected_high"),
    ]
    assert summary["materialized_inputs_jsonl"] == str((tmp_path / "rollouts_materialized_inputs.jsonl").resolve())
    assert summary["tasks_with_missing_rollouts"] == 1


def test_num_repeats_must_match_materialized_inputs(profiler: ModuleType, tmp_path: Path) -> None:
    inputs = write_rows(tmp_path / "inputs.jsonl", [{"_ng_task_index": 0}])
    write_rows(tmp_path / "rollouts_materialized_inputs.jsonl", [{"_ng_task_index": 0, "_ng_rollout_index": 0}])
    rollouts = write_rows(tmp_path / "rollouts.jsonl", rollouts_for({0: [1]}))

    with pytest.raises(ValueError, match="--num-repeats disagrees with the materialized inputs"):
        profiler.filter_inputs(inputs, rollouts, tmp_path / "out", num_repeats=2)


def test_completeness_needs_materialized_inputs_or_num_repeats(profiler: ModuleType, tmp_path: Path) -> None:
    inputs = write_rows(tmp_path / "inputs.jsonl", [{"_ng_task_index": 0}])
    rollouts = write_rows(tmp_path / "rollouts.jsonl", rollouts_for({0: [1, 0]}))

    with pytest.raises(ValueError, match="supply --num-repeats"):
        profiler.filter_inputs(inputs, rollouts, tmp_path / "out")

    summary = profiler.filter_inputs(inputs, rollouts, tmp_path / "out", allow_partial_rollouts=True)

    assert summary["kept_tasks"] == 1
    assert summary["tasks_with_missing_rollouts"] is None
    assert read_jsonl(tmp_path / "out/reward_profile.jsonl")[0]["expected_rollouts"] is None


def test_masked_and_incomplete_evaluations_do_not_count(profiler: ModuleType, tmp_path: Path) -> None:
    inputs = write_rows(tmp_path / "inputs.jsonl", [{"_ng_task_index": 0}, {"_ng_task_index": 1}])
    rows = [
        rollout(0, 0, 1.0),
        rollout(0, 1, 0.0),
        # Without the exclusions, these would pull task 0's mean to 0.25 and reject it.
        rollout(0, 2, 0.0, mask_sample=True),
        rollout(0, 3, None, evaluation_completed=False),
        rollout(1, 0, None, mask_sample=True),
        rollout(1, 1, 0.0, evaluation_completed=False),
        rollout(1, 2, 1.0, mask_sample=True),
        rollout(1, 3, 1.0, evaluation_completed=False),
    ]
    rollouts = write_rows(tmp_path / "rollouts.jsonl", rows)

    summary = profiler.filter_inputs(inputs, rollouts, tmp_path / "out", low_threshold=0.3, num_repeats=4)

    profiles = read_jsonl(tmp_path / "out/reward_profile.jsonl")
    assert [(p["mean_reward"], p["measured_rollouts"], p["excluded_rollouts"], p["decision"]) for p in profiles] == [
        (0.5, 2, 2, "kept"),
        (None, 0, 4, "no_measured_rewards"),
    ]
    assert summary["no_measured_reward_tasks"] == 1
    assert summary["excluded_rollouts"] == 6


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([rollout(0, 0), rollout(0, 0)], "duplicate rollout identity"),
        ([rollout(0, 0), rollout(7, 0)], "task 7 is absent from the input dataset"),
        ([rollout(0, 0), rollout(0, 5)], "absent from the expected collection"),
        ([rollout(0, 0, "1.0")], "reward must be a finite number"),
        ([rollout(0, 0, None)], "reward must be a finite number"),
        ([rollout(0, 0, agent="a"), rollout(0, 1, agent="b")], "multiple agents evaluated one task"),
        ([{"_ng_task_index": 0, "reward": 1.0}], "_ng_rollout_index must be a nonnegative integer"),
    ],
)
def test_invalid_rollouts_fail_before_writing_outputs(
    profiler: ModuleType, tmp_path: Path, rows: list[dict[str, object]], message: str
) -> None:
    inputs = write_rows(tmp_path / "inputs.jsonl", [{"_ng_task_index": 0}])
    rollouts = write_rows(tmp_path / "rollouts.jsonl", rows)

    with pytest.raises(ValueError, match=message):
        profiler.filter_inputs(inputs, rollouts, tmp_path / "out", num_repeats=2, allow_partial_rollouts=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ([], "input dataset is empty"),
        (['{"_ng_task_index": 0, "_ng_rollout_index": 0}'], "not repeated materialized inputs"),
        (['{"_ng_task_index": 0, "prompt": "a"}', '{"_ng_task_index": 0, "prompt": "b"}'], "conflicting inputs"),
        (["not json"], "invalid JSON"),
    ],
)
def test_invalid_inputs_are_rejected(profiler: ModuleType, tmp_path: Path, source: list[str], message: str) -> None:
    inputs = write_lines(tmp_path / "inputs.jsonl", source)
    rollouts = write_rows(tmp_path / "rollouts.jsonl", [])

    with pytest.raises(ValueError, match=message):
        profiler.filter_inputs(inputs, rollouts, tmp_path / "out", num_repeats=1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"low_threshold": 0.5, "high_threshold": 0.5}, "low_threshold < high_threshold"),
        ({"high_threshold": float("inf")}, "thresholds must be finite"),
        ({"num_repeats": 0}, "num_repeats must be positive"),
    ],
)
def test_invalid_settings_are_rejected(
    profiler: ModuleType, tmp_path: Path, kwargs: dict[str, object], message: str
) -> None:
    inputs = write_rows(tmp_path / "inputs.jsonl", [{"_ng_task_index": 0}])
    rollouts = write_rows(tmp_path / "rollouts.jsonl", rollouts_for({0: [1]}))

    with pytest.raises(ValueError, match=message):
        profiler.filter_inputs(inputs, rollouts, tmp_path / "out", **kwargs)


def test_outputs_must_not_overwrite_inputs(profiler: ModuleType, tmp_path: Path) -> None:
    source = '{"_ng_task_index": 0}'
    inputs = write_lines(tmp_path / "filtered_inputs.jsonl", [source])
    rollouts = write_rows(tmp_path / "rollouts.jsonl", rollouts_for({0: [1, 0]}))

    with pytest.raises(ValueError, match="must not overwrite inputs"):
        profiler.filter_inputs(inputs, rollouts, tmp_path, num_repeats=2)
    assert inputs.read_text(encoding="utf-8") == source + "\n"


def test_cli_writes_outputs_and_reports_errors(
    profiler: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = write_rows(tmp_path / "inputs.jsonl", [{"_ng_task_index": 0}])
    rollouts = write_rows(tmp_path / "rollouts.jsonl", rollouts_for({0: [1, 0]}))
    args = ["reward_profiling.py", "--input-jsonl", str(inputs), "--rollouts-jsonl", str(rollouts)]

    monkeypatch.setattr(sys, "argv", [*args, "--output-dir", str(tmp_path / "out"), "--num-repeats", "2"])
    profiler.main()

    stdout = capsys.readouterr().out
    assert f"Filtered dataset: {tmp_path / 'out/filtered_inputs.jsonl'}" in stdout
    assert read_jsonl(tmp_path / "out/filtered_inputs.jsonl") == [{"_ng_task_index": 0}]

    monkeypatch.setattr(sys, "argv", [*args, "--output-dir", str(tmp_path / "out2")])
    with pytest.raises(SystemExit) as exit_info:
        profiler.main()
    assert exit_info.value.code == 2
    assert "supply --num-repeats" in capsys.readouterr().err
