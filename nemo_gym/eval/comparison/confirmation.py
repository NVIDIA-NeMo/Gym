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
"""Join a saved checkpoint screen to a fresh comparison of its winner and baseline."""

from pathlib import Path

from pydantic import ValidationError

from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.comparison.loading import comparison_input_paths, find_reused_input
from nemo_gym.eval.comparison.schema import (
    AgentComparison,
    ComparisonResult,
    ConfirmationDeltas,
    ConfirmationSelection,
    MetricRow,
)


def _read_screening_report(path: Path) -> ComparisonResult:
    try:
        contents = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"Cannot read --screening-report '{path}': {exc}") from exc
    try:
        screen = ComparisonResult.model_validate_json(contents, strict=True)
    except ValidationError as exc:
        raise ConfigError(f"Invalid --screening-report '{path}': {exc}") from exc
    if isinstance(screen.selection, ConfirmationSelection):
        raise ConfigError(
            f"--screening-report '{path}' is a confirmation report. Supply the original screening report."
        )
    if len(screen.candidates) != 1:
        raise ConfigError(f"--screening-report '{path}' must contain exactly one selected candidate.")
    return screen


def _attach_deltas(fresh: AgentComparison, screen: AgentComparison, *, path: Path) -> None:
    screening_rows: dict[str, MetricRow] = {}
    for row in screen.metrics:
        if row.metric in screening_rows:
            raise ConfigError(f"--screening-report '{path}' contains duplicate rows for metric '{row.metric}'.")
        if len(row.candidates) != 1:
            raise ConfigError(f"--screening-report '{path}' must contain one candidate for metric '{row.metric}'.")
        screening_rows[row.metric] = row

    # Append missing rows in screening order. Their fresh measurements, including intervals, are unavailable.
    fresh_names = {row.metric for row in fresh.metrics}
    fresh.metrics.extend(
        MetricRow(metric=row.metric, is_key_metric=row.is_key_metric, present_in=[], candidates=[None])
        for row in screen.metrics
        if row.metric not in fresh_names
    )
    has_comparable_deltas = False
    for row in fresh.metrics:
        prior = screening_rows.get(row.metric)
        if prior is not None:
            row.is_key_metric |= prior.is_key_metric
        screened_candidate = prior.candidates[0] if prior is not None else None
        fresh_candidate = row.candidates[0]
        row.confirmation = ConfirmationDeltas(
            screening_delta=screened_candidate.delta if screened_candidate is not None else None,
            confirmation_delta=fresh_candidate.delta if fresh_candidate is not None else None,
        )
        if row.confirmation.drop is not None:
            has_comparable_deltas = True
    if not has_comparable_deltas:
        fresh.notes.append("No metric has a numeric delta in both stages. The observed drop is unavailable.")


def attach_screening_report(result: ComparisonResult, path: Path) -> None:
    """Attach the screen's recorded signed deltas to matching fresh agent pairs and metrics."""
    screen = _read_screening_report(path)
    overlap = find_reused_input(comparison_input_paths(screen), comparison_input_paths(result))
    if overlap is not None:
        recorded, fresh = overlap
        alias = f" through confirmation path '{fresh}'" if fresh != recorded else ""
        raise ConfigError(
            f"Confirmation reuses screening input '{recorded}'{alias}. Supply fresh winner and baseline runs."
        )

    by_agents: dict[tuple[str, str], AgentComparison] = {}
    for comparison in screen.comparisons:
        if len(comparison.candidate_agents) != 1:
            raise ConfigError(f"--screening-report '{path}' must contain one candidate per agent comparison.")
        pair = comparison.baseline_agent, comparison.candidate_agents[0]
        if pair in by_agents:
            raise ConfigError(f"--screening-report '{path}' contains duplicate comparisons for agent pair {pair}.")
        by_agents[pair] = comparison
    for comparison in result.comparisons:
        pair = comparison.baseline_agent, comparison.candidate_agents[0]
        if pair not in by_agents:
            raise ConfigError(
                f"--screening-report '{path}' has no comparison for baseline and candidate agents {pair}."
            )
        _attach_deltas(comparison, by_agents[pair], path=path)
    result.selection = ConfirmationSelection(screening_report=path, k=screen.selection.k if screen.selection else None)
