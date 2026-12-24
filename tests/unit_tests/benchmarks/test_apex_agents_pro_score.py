# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import pytest

from benchmarks.apex_agents_pro import score


def test_critical_miss_zeros_only_that_rollout() -> None:
    verdicts = {"a": 1, "b": 1, "c": 0}
    assert score.rubric_score(verdicts, critical=["a"]) == pytest.approx(2 / 3)
    assert score.rubric_score(verdicts, critical=["a", "c"]) == 0
    assert score.rubric_score({"a": 1}, critical=[]) == 1
    assert score.rubric_score({"a": 0}, critical=[]) == 0


def test_twenty_of_twenty_three_criteria_met() -> None:
    verdicts = {str(i): int(i < 20) for i in range(23)}
    assert score.rubric_score(verdicts, critical=["0", "19"]) == pytest.approx(20 / 23)
    assert score.rubric_score(verdicts, critical=["0", "20"]) == 0


@pytest.mark.parametrize("criteria", [{}, {"a": 0.5}, {"a": -1}, {"a": 2}, {"a": "1"}, {"a": float("nan")}])
def test_rejects_invalid_binary_verdicts(criteria: dict) -> None:
    with pytest.raises(ValueError, match="binary"):
        score.rubric_score(criteria, critical=[])


def test_missing_critical_verdict_is_ungraded() -> None:
    with pytest.raises(ValueError, match="Missing critical"):
        score.rubric_score({"a": 1}, critical=["b"])


@pytest.fixture
def verifier(tmp_path: Path) -> tuple[Path, Path]:
    tests, logs = tmp_path / "tests", tmp_path / "logs/verifier"
    (tests / "rubric").mkdir(parents=True)
    (tests / "inputs").mkdir()
    logs.mkdir(parents=True)
    for name, severity in [("a", "Critical"), ("b", "Minor")]:
        (tests / "rubric" / f"{name}.toml").write_text(
            f'[[criterion]]\nname = "{name}"\ntype = "binary"\n'
            f'[criterion.annotations]\nstudio_severity_level = "{severity}"\n'
        )
    (tests / "rubric/c.py").touch()
    (tests / "inputs/criteria.json").write_text(json.dumps({"criteria": {"a": [], "b": [], "c": []}}))
    # The TOML severity disagrees with core in both directions. The Python check has no TOML.
    (tests / "inputs/banding.json").write_text(
        json.dumps({"core": ["b", "c"], "shares": {"a": 0.2, "b": 0.5, "c": 0.3}})
    )
    (logs / "reward.json").write_text(json.dumps({"reward": 0.75}))
    (logs / "auto_failed.json").write_text(json.dumps({"a": "missing file"}))
    components = [
        {"name": "b", "weight": 0.4, "detail": {"criteria": [{"name": "b", "value": 1.0}]}},
        {"name": "c", "weight": 0.6, "detail": {"criteria": [{"name": "judge_database_state", "value": 1.0}]}},
    ]
    (logs / "reward-details.json").write_text(json.dumps({"reward": {"kind": "group", "components": components}}))
    return tests, logs


def test_verifier_uses_core_and_shares_including_automatic_failures(verifier: tuple[Path, Path]) -> None:
    tests, logs = verifier
    score.write_reward(tests=tests, logs=logs)
    metrics = json.loads((logs / "reward.json").read_text())
    assert metrics == {
        "reward": 2 / 3,
        "rubric_score": 2 / 3,
        "weighted_rubric_score": 0.8,
        "upstream_reward": 0.75,
        "criteria_met": 2,
        "criteria_total": 3,
        "critical_missed": 0,
        "db_inconclusive": 0,
    }
    row = _row("task", 0, metrics["reward"]) | {"verifier_rewards": metrics}
    assert score.aggregate([row], tasks=1, repeats=1)["rubric_score"] == 2 / 3


def test_inconclusive_db_checks_count_as_unmasked_zeros(verifier: tuple[Path, Path]) -> None:
    tests, logs = verifier
    reports = logs / "db_state"
    reports.mkdir()
    path = logs / "reward-details.json"
    data = json.loads(path.read_text())
    for component in data["reward"]["components"]:
        component["detail"]["criteria"][0]["value"] = 0
        (reports / f"{component['name']}.json").write_text('{"score": 0, "inconclusive": true}')
    path.write_text(json.dumps(data))
    (reports / "conclusive.json").write_text('{"score": 0, "inconclusive": false}')
    (reports / "missing_flag.json").write_text('{"score": 0}')
    (reports / "numeric_flag.json").write_text('{"score": 0, "inconclusive": 1}')

    score.write_reward(tests=tests, logs=logs)
    metrics = json.loads((logs / "reward.json").read_text())
    assert metrics["db_inconclusive"] == 2
    assert metrics["critical_missed"] == 2
    assert metrics["reward"] == metrics["rubric_score"] == 0
    row = _row("task", 0, metrics["reward"]) | {"verifier_rewards": metrics}
    assert score.aggregate([row], tasks=1, repeats=1)["masked"] == 0


@pytest.mark.parametrize("missed", ["b", "c", "both"])
def test_core_miss_zeros_both_scores_including_python_checks(verifier: tuple[Path, Path], missed: str) -> None:
    tests, logs = verifier
    path = logs / "reward-details.json"
    if missed == "both":
        path.unlink()
        (logs / "auto_failed.json").write_text(json.dumps(dict.fromkeys("abc", "missing file")))
        (logs / "reward.json").write_text('{"reward": 0}')
    else:
        data = json.loads(path.read_text())
        for component in data["reward"]["components"]:
            if component["name"] == missed:
                component["detail"]["criteria"][0]["value"] = 0
        path.write_text(json.dumps(data))
    score.write_reward(tests=tests, logs=logs)
    result = json.loads((logs / "reward.json").read_text())
    assert result["reward"] == result["rubric_score"] == result["weighted_rubric_score"] == 0
    assert result["upstream_reward"] == (0 if missed == "both" else 0.75)
    assert result["criteria_met"] == (0 if missed == "both" else 1)
    assert result["critical_missed"] == (2 if missed == "both" else 1)


def test_auto_failed_core_criterion_zeros_both_scores(verifier: tuple[Path, Path]) -> None:
    tests, logs = verifier
    path = tests / "inputs/banding.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"core": ["a"]}))
    score.write_reward(tests=tests, logs=logs)
    result = json.loads((logs / "reward.json").read_text())
    assert result["criteria_met"] == 2
    assert result["critical_missed"] == 1
    assert result["reward"] == result["rubric_score"] == result["weighted_rubric_score"] == 0


@pytest.mark.parametrize(
    "invalid",
    [
        {"core": None},
        {"core": "b"},
        {"core": []},
        {"core": ["b", "b"]},
        {"core": ["b", "unknown"]},
        {"core": [["b"]]},
        {"shares": None},
        {"shares": {"b": 0.5, "c": 0.5}},
        {"shares": {"a": 0.2, "b": 0.8, "c": 0.2}},
        {"shares": {"a": -0.1, "b": 0.8, "c": 0.3}},
        {"shares": {"a": 0, "b": True, "c": 0}},
        {"shares": {"a": 0.2, "b": float("nan"), "c": 0.3}},
    ],
)
def test_invalid_banding_is_ungraded(verifier: tuple[Path, Path], invalid: dict[str, object]) -> None:
    tests, logs = verifier
    path = tests / "inputs/banding.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | invalid))
    with pytest.raises(ValueError, match="banding.json"):
        score.write_reward(tests=tests, logs=logs)
    assert not (logs / "reward.json").exists()


@pytest.mark.parametrize("contents", [None, "{", "[]", "{}"])
def test_missing_or_unreadable_banding_is_ungraded(verifier: tuple[Path, Path], contents: str | None) -> None:
    tests, logs = verifier
    path = tests / "inputs/banding.json"
    if contents is None:
        path.unlink()
    else:
        path.write_text(contents)
    with pytest.raises(FileNotFoundError if contents is None else ValueError):
        score.write_reward(tests=tests, logs=logs)
    assert not (logs / "reward.json").exists()
    assert json.loads((logs / "upstream-reward.json").read_text()) == {"reward": 0.75}


@pytest.mark.parametrize("fault", ["duplicate", "missing", "error", "unknown"])
def test_invalid_rewardkit_output_never_leaves_weighted_reward(verifier: tuple[Path, Path], fault: str) -> None:
    tests, logs = verifier
    path = logs / "reward-details.json"
    data = json.loads(path.read_text())
    components = data["reward"]["components"]
    if fault == "duplicate":
        components.append(components[0])
    elif fault == "missing":
        components.pop()
    elif fault == "unknown":
        components[0]["name"] = "stale"
    else:
        components[0]["detail"]["criteria"][0]["error"] = "judge unavailable"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="verdict"):
        score.write_reward(tests=tests, logs=logs)
    assert not (logs / "reward.json").exists()


def _row(name: str, index: int, value: float) -> dict:
    return {
        "_ng_task_id": {"taskset": "apex_agents_pro", "task_id": name},
        "_ng_rollout_index": index,
        "reward": value,
        "verifier_rewards": {"reward": value, "rubric_score": value, "upstream_reward": 0.75},
    }


def test_aggregate_weights_tasks_equally_excluding_only_masks() -> None:
    rows = [
        _row("a", 0, 0.0) | {"evaluation_completed": False},
        _row("a", 1, 0.5),
        _row("a", 2, 0.0) | {"mask_sample": True},
        _row("b", 0, 1.0),
    ]
    result = score.aggregate(rows)
    assert result["rubric_score"] == (0.25 + 1) / 2
    assert result["masked"] == 1
    assert result["rollouts"] == 3
    assert result["tasks"] == 2
    assert result["ci95"] == [0.25, 1]


def test_cluster_bootstrap_preserves_repeats_and_is_order_independent() -> None:
    rows = [_row(name, i, i % 2) for name in ("a", "b", "c") for i in range(4)]
    result = score.aggregate(rows, repeats=4)
    # Every task mean is 0.5. Resampling individual trials would create spurious variance.
    assert result["ci95"] == [0.5, 0.5]
    rows = [_row("a", 0, 0), _row("b", 0, 1)]
    result = score.aggregate(rows, resamples=5, seed=0)
    # Five seeded means are 1, 0, 0.5, 0.5, 0.5. Check linearly interpolated percentiles.
    assert result["ci95"] == pytest.approx([0.05, 0.95])
    assert score.aggregate(reversed(rows), resamples=5, seed=0) == result
    # These three means give asymmetric seeded percentiles that change if draws use insertion order.
    rows = [_row("a", 0, 0.0), _row("b", 0, 0.5), _row("c", 0, 1.0)]
    result = score.aggregate(rows, resamples=5, seed=0)
    assert score.aggregate(reversed(rows), resamples=5, seed=0) == result


def test_accepts_harbor_episode_ids_and_rejects_double_counting_attempts() -> None:
    example = Path(__file__).resolve().parents[3] / "environment_servers/harbor/data/example_rollouts.jsonl"
    row = json.loads(example.read_text().splitlines()[0])
    row["verifier_rewards"]["rubric_score"] = row["reward"]
    assert score.aggregate([row], tasks=1, repeats=1)["rubric_score"] == row["reward"]
    retried = row | {"episode_id": row["episode_id"] | {"attempt": 1}}
    with pytest.raises(ValueError, match="Duplicate"):
        score.aggregate([row, retried])


@pytest.mark.parametrize("score_value", [None, -0.1, 1.1, float("nan"), float("inf"), "0", False])
def test_rejects_invalid_metrics(score_value: object) -> None:
    with pytest.raises(ValueError, match="rubric_score"):
        score.aggregate([_row("a", 0, 1.0) | {"verifier_rewards": {"rubric_score": score_value}}])


def test_rejects_weighted_rewards_incomplete_or_duplicate_runs() -> None:
    row = _row("a", 0, 0.5)
    for overrides in ({"reward": 0.9}, {"verifier_rewards": {"reward": 0.5}}, {"verifier_rewards": None}):
        with pytest.raises(ValueError, match="rubric_score"):
            score.aggregate([row | overrides])
    with pytest.raises(ValueError, match="Duplicate"):
        score.aggregate([row, row])
    with pytest.raises(ValueError, match="4 repeats"):
        score.aggregate([row], repeats=4)
    with pytest.raises(ValueError, match="100 tasks"):
        score.aggregate([row], tasks=100)
    with pytest.raises(ValueError, match="masked"):
        score.aggregate([row | {"mask_sample": True}])


def test_cli_scores_raw_criteria(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    path = tmp_path / "rollouts.jsonl"
    row = {"task_id": "task-1", "criteria": {"a": 1, "b": 0}}
    rows = [row | {"_ng_rollout_index": i, "critical": [name]} for i, name in enumerate("ab")]
    path.write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(sys, "argv", ["score.py", str(path), "--tasks", "1", "--repeats", "2"])
    score.main()
    result = json.loads(capsys.readouterr().out)
    assert result["rubric_score"] == 0.25
    assert result["ci95"] == [0.25, 0.25]
