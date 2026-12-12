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

from math import pi, sqrt
from pathlib import Path

import numpy as np
import orjson
import pytest

from nemo_gym.eval.comparison.diff import build_metric_rows
from nemo_gym.eval.comparison.loading import LoadedRun
from nemo_gym.eval.comparison.runner import run_comparison
from nemo_gym.eval.comparison.schema import ComparisonConfig
from nemo_gym.eval.comparison.statistics.selection_bias import (
    expected_standard_normal_maximum,
    simulate_selection_bias,
)
from nemo_gym.utils.path_utils import aggregate_metrics_path_for


@pytest.mark.parametrize(
    ("count", "expected"), [(1, 0), (2, 1 / sqrt(pi)), (3, 0.846284), (5, 1.162964), (10, 1.538753), (20, 1.867475)]
)
def test_expected_standard_normal_maximum(count: int, expected: float) -> None:
    assert expected_standard_normal_maximum(count) == pytest.approx(expected, abs=1e-6)


def test_simulation_matches_unequal_precision_three_candidate_reference() -> None:
    # For three symmetric draws, the expected maximum equals one quarter of the sum
    # of the three expected pairwise absolute differences.
    expected = (sqrt(2) + 2 * sqrt(5)) / (2 * sqrt(2 * pi))
    bias = simulate_selection_bias([1, 2, 1], seed=7398)
    assert bias == pytest.approx(expected, abs=0.01)
    assert simulate_selection_bias([2, 1, 1], seed=7398) == bias


def test_omitting_seed_requests_fresh_entropy_each_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # Control the entropy source while keeping the real normal draws and estimator.
    real_rng = np.random.default_rng
    entropy = iter((17, 29))

    def controlled_rng(seed: int | None = None) -> np.random.Generator:
        return real_rng(next(entropy) if seed is None else seed)

    monkeypatch.setattr("nemo_gym.eval.comparison.statistics.selection_bias.np.random.default_rng", controlled_rng)
    unseeded = [simulate_selection_bias([1, 2], trials=5) for _ in range(2)]
    seeded = [simulate_selection_bias([1, 2], seed=seed, trials=5) for seed in (17, 29)]
    assert unseeded == seeded
    assert unseeded[0] != unseeded[1]


def test_eight_equal_precision_checkpoints_match_count_estimate() -> None:
    standard_error = 2.0
    predicted = standard_error * expected_standard_normal_maximum(8)
    assert predicted == pytest.approx(2.8472, abs=0.0001)
    assert simulate_selection_bias([standard_error] * 8, seed=7398) == pytest.approx(predicted, abs=0.015)


def test_zero_variance_screening_checkpoints() -> None:
    assert simulate_selection_bias([0, 0]) == 0
    # A noiseless checkpoint clips negative errors from the other checkpoint to zero.
    assert simulate_selection_bias([0, 2], seed=7398) == pytest.approx(2 / sqrt(2 * pi), abs=0.01)


def _run(*scores: float, stored_se: float | None = None) -> LoadedRun:
    mean = sum(scores) / len(scores) if scores else 0
    metrics = {"accuracy": mean, "mean_across_repeats/accuracy": mean, "whole_run_score": mean}
    if stored_se is not None:
        metrics["se_across_repeats/accuracy"] = stored_se
    return LoadedRun(
        agent_name="tested",
        agent_metrics=metrics,
        key_metrics={},
        group_level_metrics=[],
        repeat_level_metrics=[{"_ng_rollout_index": index, "accuracy": value} for index, value in enumerate(scores)],
    )


def test_count_uses_winner_standard_error_in_metric_units_on_welch_rows() -> None:
    # Candidate SE = 0.01, baseline SE = 0.05. Selection depends only on the candidate noise.
    baseline, winner = _run(0.65, 0.75), _run(0.69, 0.71)
    ordinary = next(row for row in build_metric_rows(baseline, [winner]) if row.metric == "accuracy").candidates[0]
    screening = build_metric_rows(baseline, [winner], candidate_count=5)
    by_name = {row.metric: row.candidates[0] for row in screening}
    score, whole_run = by_name["accuracy"], by_name["whole_run_score"]
    assert ordinary is not None and score is not None and whole_run is not None
    assert ordinary.expected_selection_bias is None
    assert score.expected_selection_bias == pytest.approx(0.01162964)
    assert (score.delta, score.delta_ci_low, score.delta_ci_high) == (
        ordinary.delta,
        ordinary.delta_ci_low,
        ordinary.delta_ci_high,
    )
    assert whole_run.expected_selection_bias is None


@pytest.mark.parametrize("screen", ["prespecified", "zero others", "count", "paths"])
def test_saved_json_distinguishes_unavailable_bias_from_zero(tmp_path: Path, screen: str) -> None:
    baseline, candidate, other = (tmp_path / f"{side}.jsonl" for side in ("baseline", "candidate", "other"))
    for path, run in [(baseline, _run(0.65, 0.75)), (candidate, _run(0, 0)), (other, _run(0, 0))]:
        entry = {
            "agent_ref": {"name": run.agent_name},
            "agent_metrics": run.agent_metrics,
            "group_level_metrics": run.group_level_metrics,
            "key_metrics": run.key_metrics,
            "repeat_level_metrics": run.repeat_level_metrics,
        }
        aggregate_metrics_path_for(path).write_bytes(orjson.dumps([entry]))
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=str(baseline),
        candidate_rollouts_jsonl_fpaths=[str(candidate)],
        report_format="json",
        num_other_candidates={"count": 4, "zero others": 0}.get(screen),
        other_candidate_runs=[str(other)] if screen == "paths" else None,
    )
    _, [output] = run_comparison(config, "gym eval compare")
    report = orjson.loads(output.read_bytes())
    values = {row["metric"]: row["candidates"][0] for row in report["comparisons"][0]["metrics"]}
    assert values["accuracy"]["delta_ci_low"] is not None
    assert "expected_selection_bias" not in values["whole_run_score"]
    if screen in ("count", "paths"):
        assert report["selection"]["k"] == (2 if screen == "paths" else 5)
        if screen == "paths":
            assert report["selection"]["simulation_trials"] == 100_000
            assert "simulation_seed" not in report["selection"]
        bias = values["accuracy"]["expected_selection_bias"]
        assert isinstance(bias, (int, float)) and not isinstance(bias, bool)
        assert bias == 0
    else:
        assert "selection" not in report
        assert all("expected_selection_bias" not in value for value in values.values())


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (_run(stored_se=0.02), sqrt(0.01**2 + 0.02**2) / sqrt(2 * pi)),
        (_run(0.68, 0.72), sqrt(0.01**2 + 0.02**2) / sqrt(2 * pi)),
        (_run(0.68, 0.72, stored_se=float("nan")), sqrt(0.01**2 + 0.02**2) / sqrt(2 * pi)),
        (_run(0.70, 0.70, stored_se=0), 0.01 / sqrt(2 * pi)),
        (_run(0.70, stored_se=0), None),
        (_run(stored_se=-0.02), None),
        (_run(), None),
    ],
)
def test_screened_sources_use_all_metric_ses_or_leave_bias_unavailable(
    other: LoadedRun, expected: float | None
) -> None:
    baseline, winner = _run(0.65, 0.75), _run(0.69, 0.71)
    rows = build_metric_rows(
        baseline, [winner], candidate_count=2, other_candidate_runs=[[other]], selection_simulation_seed=7398
    )
    value = next(row for row in rows if row.metric == "accuracy").candidates[0]
    assert value is not None and value.delta_ci_low is not None
    if expected is None:
        assert value.expected_selection_bias is None
    else:
        assert value.expected_selection_bias == pytest.approx(expected, abs=0.0001)


def test_grouped_checkpoint_standard_error_uses_all_repeat_observations() -> None:
    baseline, winner = _run(4, 8), _run(4, 6)
    groups = [[_run(1, 3), _run(5, 7, 9)], [_run(stored_se=2)]]
    rows = build_metric_rows(
        baseline, [winner], candidate_count=3, other_candidate_runs=groups, selection_simulation_seed=7398
    )
    score = next(row for row in rows if row.metric == "accuracy").candidates[0]
    # The grouped checkpoint has five repeats with sample variance 10. The three SEs are 1, sqrt(10 / 5), and 2.
    expected = (sqrt(3) + sqrt(5) + sqrt(6)) / (2 * sqrt(2 * pi))
    assert score is not None
    assert score.expected_selection_bias == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_incomplete_metric_in_one_group_omits_only_that_rows_bias(missing: float | None) -> None:
    baseline, winner, first_source, second_source = _run(4, 8), _run(4, 6), _run(1, 3), _run(5, 7, 9)
    for run in (baseline, winner, first_source, second_source):
        run.agent_metrics["second_metric"] = run.agent_metrics["accuracy"]
        run.agent_metrics["mean_across_repeats/second_metric"] = run.agent_metrics["accuracy"]
        for repeat in run.repeat_level_metrics:
            repeat["second_metric"] = repeat["accuracy"]
    if missing is None:
        del second_source.repeat_level_metrics[1]["second_metric"]
    else:
        second_source.repeat_level_metrics[1]["second_metric"] = missing

    rows = build_metric_rows(
        baseline,
        [winner],
        candidate_count=2,
        other_candidate_runs=[[first_source, second_source]],
        selection_simulation_seed=7398,
    )
    values = {row.metric: row.candidates[0] for row in rows}
    complete, incomplete = values["accuracy"], values["second_metric"]
    assert complete is not None and incomplete is not None
    assert complete.expected_selection_bias == pytest.approx(sqrt(3 / (2 * pi)), abs=0.01)
    assert incomplete.delta_ci_low == complete.delta_ci_low
    assert incomplete.expected_selection_bias is None


def test_group_source_without_repeat_rows_preserves_welch_but_has_no_bias() -> None:
    baseline, winner = _run(4, 8), _run(4, 6)
    ordinary = build_metric_rows(baseline, [winner])
    # A stored SE alone cannot supply the repeat observations needed to pool this source with the first.
    group = [_run(1, 3), _run(stored_se=2)]
    screening = build_metric_rows(baseline, [winner], candidate_count=2, other_candidate_runs=[group])
    original, screened = [
        next(row for row in rows if row.metric == "accuracy").candidates[0] for rows in (ordinary, screening)
    ]
    assert original is not None and screened is not None
    assert original.delta_ci_low is not None and original.delta_ci_high is not None
    assert (screened.delta_ci_low, screened.delta_ci_high) == (original.delta_ci_low, original.delta_ci_high)
    assert screened.expected_selection_bias is None


def test_group_with_scored_repeat_missing_quality_still_estimates_token_bias() -> None:
    baseline, winner, first_source, second_source = _run(4, 8), _run(4, 6), _run(1, 3), _run(5, 7)
    token_metric = "mean_completion_tokens"
    for run in (baseline, winner, first_source, second_source):
        run.agent_metrics[f"mean_across_repeats/{token_metric}"] = run.agent_metrics["accuracy"]
        for repeat in run.repeat_level_metrics:
            repeat[token_metric] = repeat["accuracy"]
    del second_source.repeat_level_metrics[0]["accuracy"]
    second_source.group_level_metrics.append(
        {"_ng_task_index": 0, "rollout_infos": [{"_ng_rollout_index": 0, "reward": 1}]}
    )
    rows = build_metric_rows(
        baseline,
        [winner],
        candidate_count=2,
        other_candidate_runs=[[first_source, second_source]],
        selection_simulation_seed=7398,
    )
    values = {row.metric: row.candidates[0] for row in rows}
    quality, tokens = values["accuracy"], values[token_metric]
    assert quality is not None and quality.delta_ci_low is not None and quality.expected_selection_bias is None
    # All four token observations contribute. The grouped candidate's mean variance is (20 / 3) / 4.
    assert tokens is not None
    assert tokens.expected_selection_bias == pytest.approx(sqrt((1 + 5 / 3) / (2 * pi)), abs=0.01)
