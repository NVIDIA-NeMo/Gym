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

import pytest

from nemo_gym.eval.comparison.diff import build_metric_rows
from nemo_gym.eval.comparison.loading import LoadedRun
from nemo_gym.eval.comparison.statistics.selection_bias import (
    expected_standard_normal_maximum,
    simulate_selection_bias,
)


@pytest.mark.parametrize(
    ("count", "expected"), [(1, 0), (2, 1 / sqrt(pi)), (3, 0.846284), (5, 1.162964), (10, 1.538753), (20, 1.867475)]
)
def test_expected_standard_normal_maximum(count: int, expected: float) -> None:
    assert expected_standard_normal_maximum(count) == pytest.approx(expected, abs=1e-6)


def test_simulation_matches_unequal_precision_three_candidate_reference() -> None:
    # For three symmetric draws, the expected maximum equals one quarter of the sum
    # of the three expected pairwise absolute differences.
    expected = (sqrt(2) + 2 * sqrt(5)) / (2 * sqrt(2 * pi))
    bias = simulate_selection_bias([1, 2, 1])
    assert bias == pytest.approx(expected, abs=0.01)
    assert simulate_selection_bias([2, 1, 1]) == bias


def test_eight_equal_precision_checkpoints_match_count_estimate() -> None:
    standard_error = 2.0
    predicted = standard_error * expected_standard_normal_maximum(8)
    assert predicted == pytest.approx(2.8472, abs=0.0001)
    assert simulate_selection_bias([standard_error] * 8) == pytest.approx(predicted, abs=0.015)


def test_zero_variance_screening_checkpoints() -> None:
    assert simulate_selection_bias([0, 0]) == 0
    # A noiseless checkpoint clips negative errors from the other checkpoint to zero.
    assert simulate_selection_bias([0, 2]) == pytest.approx(2 / sqrt(2 * pi), abs=0.01)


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
        repeat_level_metrics=[{"accuracy": value} for value in scores],
    )


def test_count_uses_winner_standard_error_in_metric_units_on_welch_rows() -> None:
    # Candidate SE = 0.01, baseline SE = 0.05. Selection depends only on the candidate noise.
    baseline, winner = _run(0.65, 0.75), _run(0.69, 0.71)
    ordinary = next(row for row in build_metric_rows(baseline, [winner]) if row.metric == "accuracy").candidates[0]
    screening = build_metric_rows(baseline, [winner], selected_from=5)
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
        (None, None),
    ],
)
def test_screened_sources_use_all_metric_ses_or_leave_bias_unavailable(
    other: LoadedRun | None, expected: float | None
) -> None:
    baseline, winner = _run(0.65, 0.75), _run(0.69, 0.71)
    rows = build_metric_rows(baseline, [winner], selected_from=2, screened_runs=[winner, other])
    value = next(row for row in rows if row.metric == "accuracy").candidates[0]
    assert value is not None and value.delta_ci_low is not None
    if expected is None:
        assert value.expected_selection_bias is None
    else:
        assert value.expected_selection_bias == pytest.approx(expected, abs=0.0001)
