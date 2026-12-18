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

from math import isfinite
from pathlib import Path

from pydantic import ValidationError

from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.comparison.schema import AgentComparison, CheckpointConfirmation, ComparisonResult


def _metric_delta_and_bias(comparison: AgentComparison, metric: str, *, stage: str) -> tuple[float, float | None]:
    rows = [row for row in comparison.metrics if row.metric == metric]
    if len(rows) == 1 and len(rows[0].candidates) == 1:
        value = rows[0].candidates[0]
        if value is not None and value.delta is not None and isfinite(value.delta):
            bias = value.expected_selection_bias
            return value.delta, bias if bias is not None and isfinite(bias) else None
    raise ConfigError(f"The {stage} comparison needs one finite candidate-minus-baseline delta for metric {metric!r}.")


def apply_confirmation(fresh: ComparisonResult, *, screening_report: Path) -> None:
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
    overlap = screening_inputs & fresh_inputs
    if overlap:
        raise ConfigError(
            f"Confirmation reuses screening input '{min(overlap)}'. Supply fresh candidate and baseline runs."
        )
    screening_delta, expected_bias = _metric_delta_and_bias(winners[0], selection.metric, stage="screening")
    confirmation_delta, _ = _metric_delta_and_bias(fresh.comparisons[0], selection.metric, stage="confirmation")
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
