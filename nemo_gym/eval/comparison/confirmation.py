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
"""Compare a recorded screening delta with a fresh measurement of the selected checkpoint."""

from math import isclose, isfinite
from pathlib import Path

from pydantic import ValidationError

from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.comparison.diff import _comparison_value
from nemo_gym.eval.comparison.schema import (
    AgentComparison,
    CheckpointConfirmation,
    ComparisonResult,
    MetricValue,
)


def _metric_measurement(
    comparison: AgentComparison, metric: str, *, stage: str
) -> tuple[float, float | None, MetricValue | None]:
    rows = [row for row in comparison.metrics if row.metric == metric]
    if len(rows) == 1 and len(rows[0].candidates) == 1:
        value = rows[0].candidates[0]
        if value is not None and value.delta is not None and isfinite(value.delta):
            bias = value.expected_selection_bias
            return value.delta, bias if bias is not None and isfinite(bias) else None, rows[0].baseline
    raise ConfigError(f"The {stage} comparison needs one finite candidate-minus-baseline delta for metric {metric!r}.")


def _baseline_sources(result: ComparisonResult, agent: str) -> set[tuple[Path, Path, tuple[str, ...]]]:
    """Identify baseline observations by both artifacts and their selected entries, regardless of pool order."""
    targets = result.resolved_baseline_paths or {}

    def resolve(path: Path) -> Path:
        return targets.get(path) or path.resolve()

    baseline = result.baseline
    if baseline.sources:
        return {
            (
                resolve(source.rollouts_jsonl_fpath),
                resolve(source.aggregate_metrics_fpath),
                tuple(source.selected_agents),
            )
            for source in baseline.sources
        }
    return {(resolve(baseline.rollouts_jsonl_fpath), resolve(baseline.aggregate_metrics_fpath), (agent,))}


def _matches_recorded_metric(recorded: MetricValue | None, current: MetricValue | None) -> bool:
    if recorded is None or current is None:
        return recorded is None
    # Only compare uncertainty estimates present in the screening report.
    return all(
        saved is None or (observed is not None and isclose(saved, observed, rel_tol=1e-12, abs_tol=1e-12))
        for saved, observed in (
            (_comparison_value(recorded), _comparison_value(current)),
            (recorded.se_across_repeats, current.se_across_repeats),
            (recorded.std_err_across_runs, current.std_err_across_runs),
        )
    )


def apply_confirmation(fresh: ComparisonResult, *, screening_report: Path, candidate_inputs: set[Path]) -> None:
    """Attach the confirmation and protect every input used to compute it."""
    path = _resolve_under_cwd_or_install(screening_report)
    try:
        report_target = path.resolve()
        screen = ComparisonResult.model_validate_json(report_target.read_bytes(), strict=True)
    except (OSError, ValidationError) as exc:
        raise ConfigError(f"Cannot read --screening-report '{path}' as a comparison JSON: {exc}") from exc
    selection = screen.selection
    if selection is None:
        raise ConfigError(f"--screening-report '{path}' must record a selected checkpoint and its selection metric.")

    # A winner-only report retains the winner's input index on the run; an expanded report indexes every pair.
    winner = selection.winner_index
    if not 0 <= winner < len(selection.candidates) or selection.candidates[winner].score is None:
        raise ConfigError(f"--screening-report '{path}' does not identify a scored winner.")
    if len(screen.comparisons) != len(screen.candidates):
        raise ConfigError(f"--screening-report '{path}' must contain one comparison per reported checkpoint.")
    winners = [
        pair
        for run, pair in zip(screen.candidates, screen.comparisons, strict=True)
        if run.index == winner and pair.candidate_index in (None, winner)
    ]
    if len(winners) != 1:
        raise ConfigError(
            f"--screening-report '{path}' must contain one comparison for selected checkpoint #{winner + 1}."
        )

    screening_inputs = screen.input_paths()
    fresh_inputs = fresh.input_paths()
    if overlap := screening_inputs & candidate_inputs:
        raise ConfigError(
            f"Confirmation reuses screening input '{min(overlap)}' for the selected checkpoint. Supply fresh repeats."
        )
    screened, confirmed = winners[0], fresh.comparisons[0]
    baseline_sources = _baseline_sources(fresh, confirmed.baseline_agent)
    reuses_baseline = any(
        rollout in screening_inputs or aggregate in screening_inputs for rollout, aggregate, _ in baseline_sources
    )
    if reuses_baseline and baseline_sources != _baseline_sources(screen, screened.baseline_agent):
        raise ConfigError(
            "Confirmation baseline overlaps screening inputs. Reuse the complete screening baseline with the same "
            "rollout files, aggregate-metrics files and selected agents, or supply fresh baseline runs."
        )
    screening_delta, expected_bias, recorded_baseline = _metric_measurement(
        screened, selection.metric, stage="screening"
    )
    confirmation_delta, _, current_baseline = _metric_measurement(confirmed, selection.metric, stage="confirmation")
    if reuses_baseline and (
        screened.baseline_task_count != confirmed.baseline_task_count
        or screened.baseline_repeat_count not in (None, confirmed.baseline_repeat_count)
        or not _matches_recorded_metric(recorded_baseline, current_baseline)
    ):
        raise ConfigError(
            f"The reused baseline's counts or measurement for {selection.metric!r} have changed since screening. "
            "Restore the screening baseline or supply fresh baseline runs."
        )
    drop = screening_delta - confirmation_delta
    if not isfinite(drop):
        raise ConfigError(f"The drop for metric {selection.metric!r} exceeds the finite numeric range.")
    fresh.confirmation = CheckpointConfirmation(
        screening_report=path,
        metric=selection.metric,
        screening_delta=screening_delta,
        confirmation_delta=confirmation_delta,
        drop=drop,
        expected_selection_bias=expected_bias,
    )
    fresh.resolved_input_paths = sorted(screening_inputs | fresh_inputs | {report_target})
