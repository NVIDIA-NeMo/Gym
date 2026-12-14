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
"""Select a checkpoint by one metric and estimate the error introduced by that choice."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, expm1, isfinite, log, sqrt
from statistics import mean
from typing import Literal

import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr

from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import ENVIRONMENT_SERVER_STAMP_KEY_NAME
from nemo_gym.eval.comparison.diff import selection_score_and_standard_error
from nemo_gym.eval.comparison.loading import (
    LoadedRun,
    SourceAgentSelection,
    build_loaded_run,
    validate_independent_sources,
)
from nemo_gym.eval.comparison.pooling import pool_loaded_runs
from nemo_gym.eval.comparison.schema import CheckpointSelection, ComparisonConfig, RunFile, SelectionCandidate


def _checkpoint_agent(file: RunFile, selector: str | None, *, flags: str) -> str:
    """Resolve a compare selector by agent name first, then by environment server name."""
    entries = file.entries_by_agent
    if selector is not None and selector in entries:
        return selector
    matches = [
        name
        for name, entry in entries.items()
        if selector is None or entry.get(ENVIRONMENT_SERVER_STAMP_KEY_NAME) == selector
    ]
    if len(matches) == 1:
        return matches[0]

    path = file.aggregate_metrics_fpath
    if selector is None:
        problem = f"'{path}' contains multiple aggregate entries"
    elif not matches:
        problem = f"No aggregate entry in '{path}' matches environment_server={selector!r}"
    else:
        problem = f"'{path}' matches multiple aggregate entries for environment_server={selector!r}"
    available = "; ".join(
        f"agent={name!r}, environment_server={entry.get(ENVIRONMENT_SERVER_STAMP_KEY_NAME)!r}"
        for name, entry in sorted(entries.items())
    )
    raise ConfigError(
        f"{problem}; use --agent or {flags} to select one entry by name. Available entries: {available}."
    )


def _source_agents(files: Sequence[RunFile], *, names: Sequence[str] | None, shared: str | None) -> tuple[str, ...]:
    """Apply per-file selectors to every file, or just those with multiple entries."""
    ambiguous = [index for index, file in enumerate(files) if len(file.entries_by_agent) > 1]
    explicit = {}
    if names is not None:
        if len(names) == len(files):
            explicit = dict(enumerate(names))
        elif len(names) == len(ambiguous):
            explicit = dict(zip(ambiguous, names, strict=True))
        else:
            raise ConfigError(
                f"--{files[0].role}-agents expects one selection for each of the {len(ambiguous)} ambiguous files "
                f"or one for each of the {len(files)} source files, in input order."
            )
    flags = "--candidate-agents"
    if files[0].role == "baseline":
        flags = "--baseline-agent or --baseline-agents" if len(files) > 1 else "--baseline-agent"
    agents = []
    for index, file in enumerate(files):
        selector = explicit.get(index)
        if selector is None and len(file.entries_by_agent) > 1:
            selector = shared
        agents.append(_checkpoint_agent(file, selector, flags=flags))
    return tuple(agents)


def expected_selection_bias(
    standard_errors: Sequence[float],
    *,
    direction: Literal["maximize", "minimize"],
    candidates_without_runs: int = 0,
    imputed_standard_error: float | None = None,
) -> float | None:
    """Integrate the expected signed error of the checkpoint selected by this metric.

    Under equal true scores, independent checkpoint errors are s_i Z_i, with estimated
    standard errors s_i held fixed and standard normal Z_i. Their maximum M has CDF
    F(x) = product_i Φ(x/s_i). Its expectation is the integral from zero to infinity of
    1 - F(x) - F(-x). By symmetry the expected minimum is its negative. Both use the
    selection metric's units. Return None if the result exceeds the finite float range.
    A zero SE is a constant zero error.

    Each additional checkpoint without runs contributes the same imputed SE to the product.
    """
    if len(standard_errors) + candidates_without_runs == 1:
        return 0.0
    # In log probabilities, a group of n equal SEs needs one CDF multiplied by n.
    counts = Counter(standard_errors)
    if candidates_without_runs:
        if imputed_standard_error is None:
            raise ValueError("An imputed standard error is required for checkpoints without runs.")
        counts[imputed_standard_error] += candidates_without_runs
    scale = max(counts)
    if scale == 0:
        return 0.0

    # Work in units of the largest SE. Both signed zeros represent a constant zero error:
    # at a positive threshold their standardized distance is +∞, giving CDF factors one and zero.
    scales = np.abs(np.asarray(list(counts), dtype=float)) / scale
    multiplicities = np.asarray(list(counts.values()), dtype=float)

    def tail_area(log_x: float) -> float:
        x = exp(log_x)
        z = x / scales
        above = -expm1(multiplicities @ log_ndtr(z))
        below = exp(multiplicities @ log_ndtr(-z))
        return x * (above - below)

    # Integrate in log(x) so narrow transitions from smaller SEs are sampled too. Below ε
    # the discarded area is at most ε; above the limit even K standard-normal tails sum to < ε area.
    epsilon = np.finfo(float).eps
    upper = sqrt(2 * log(sum(counts.values()) / epsilon))
    with np.errstate(divide="ignore", over="ignore"):
        area, _ = quad(tail_area, log(epsilon), log(upper), epsabs=1e-11, epsrel=1e-11)
    bias = scale * area
    if not isfinite(bias):
        return None
    return bias if direction == "maximize" else -bias


@dataclass(frozen=True)
class LoadedCheckpoint:
    """One checkpoint and the individual source runs used to compare and rank it."""

    run: LoadedRun
    files: list[RunFile]
    parts: list[LoadedRun]

    def selection_candidate(self, metric: str) -> SelectionCandidate:
        """Record the score, uncertainty and provenance for this selection metric."""
        aggregate_paths = [source.aggregate_metrics_fpath for source in self.files]
        score, standard_error = selection_score_and_standard_error(self.run, metric)
        exclusion_reason = None
        if score is None and self.run.pooled:
            missing_repeats = [
                str(path)
                for path, part in zip(aggregate_paths, self.parts, strict=True)
                if not part.repeat_level_metrics
            ]
            exclusion_reason = (
                f"The group has no pooled score for {metric!r}. Pooling requires repeat observations or "
                "additive counts. A whole-run score alone cannot be pooled."
            )
            if missing_repeats:
                exclusion_reason = f"No repeat observations in {', '.join(missing_repeats)}. {exclusion_reason}"
        return SelectionCandidate(
            run_paths=[source.rollouts_jsonl_fpath for source in self.files],
            aggregate_metrics_paths=aggregate_paths,
            agents=[part.agent_name for part in self.parts],
            score=score,
            standard_error=standard_error,
            exclusion_reason=exclusion_reason,
        )


def load_checkpoints(
    config: ComparisonConfig,
    *,
    groups: list[str | list[str]],
    baseline_files: list[RunFile],
    candidate_files: list[RunFile],
) -> tuple[tuple[str, ...], list[LoadedCheckpoint]]:
    """Resolve each source entry and pool runs belonging to the same checkpoint."""
    baseline_agents = _source_agents(
        baseline_files, names=config.baseline_agent_names, shared=config.baseline_agent_name or config.agent_name
    )
    agents = _source_agents(candidate_files, names=config.candidate_agent_names, shared=config.agent_name)
    checkpoints = []
    start = 0
    for group in groups:
        pooled = isinstance(group, list)
        end = start + (len(group) if pooled else 1)
        sources, labels = candidate_files[start:end], agents[start:end]
        parts = [build_loaded_run(source, label) for source, label in zip(sources, labels, strict=True)]
        run = (
            pool_loaded_runs(
                parts,
                source_labels=[str(source.aggregate_metrics_fpath) for source in sources],
                omit_unavailable=True,
            )
            if pooled
            else parts[0]
        )
        checkpoints.append(LoadedCheckpoint(run, sources, parts))
        start = end
    return baseline_agents, checkpoints


def _validate_checkpoint_sources(
    checkpoints: Sequence[LoadedCheckpoint], *, baseline_files: list[RunFile], baseline_agents: tuple[str, ...]
) -> None:
    validate_independent_sources(
        baseline_files=baseline_files,
        candidate_files=[source for checkpoint in checkpoints for source in checkpoint.files],
        selection=SourceAgentSelection(
            baseline_agents, tuple(part.agent_name for checkpoint in checkpoints for part in checkpoint.parts)
        ),
    )


def select_checkpoint(
    checkpoints: list[LoadedCheckpoint],
    *,
    config: ComparisonConfig,
    baseline_files: list[RunFile],
    baseline_agents: tuple[str, ...],
) -> tuple[CheckpointSelection | None, float | None]:
    """Rank supplied scores and estimate signed selection bias across all screened checkpoints."""
    metric, direction = config.selection_metric, config.selection_direction
    if metric is None or direction is None:
        raise ValueError("Selecting a checkpoint requires a selection metric and direction.")
    records = [checkpoint.selection_candidate(metric) for checkpoint in checkpoints]
    competed = [record for record in records if record.score is not None]
    if not competed:
        implicit_metric = config.maximize is None and config.minimize is None
        if implicit_metric and config.all_candidates:
            # Each remaining comparison needs independent observations only within its own pooled sides.
            for checkpoint in checkpoints:
                if checkpoint.run.pooled or config.baseline_rollouts_jsonl_fpaths is not None:
                    _validate_checkpoint_sources(
                        [checkpoint], baseline_files=baseline_files, baseline_agents=baseline_agents
                    )
            return None, None
        listed = "; ".join(
            ", ".join(map(str, record.run_paths))
            + (f" ({record.exclusion_reason})" if record.exclusion_reason else "")
            for record in records
        )
        message = f"No checkpoint has a finite score for {metric!r}. 0 competed. Excluded: {listed}."
        if implicit_metric:
            message += " Choose a metric with scores using --maximize METRIC or --minimize METRIC."
        raise ConfigError(message)

    try:
        _validate_checkpoint_sources(checkpoints, baseline_files=baseline_files, baseline_agents=baseline_agents)
    except ConfigError as exc:
        raise ConfigError(
            f"{exc} Checkpoint selection assumes independent checkpoint scores. "
            "Remove duplicate sources within a pooled run or shared by the baseline and a candidate. "
            "If the overlap is only between candidate checkpoints, run a separate comparison "
            "against the baseline for each checkpoint."
        ) from exc
    extreme = max if direction == "maximize" else min
    best = extreme(record.score for record in competed)
    tied = [index for index, record in enumerate(records) if record.score == best]
    winner = tied[0]
    selection = CheckpointSelection(
        metric=metric,
        direction=direction,
        candidates=records,
        winner_index=winner,
        tied_indices=tied if len(tied) > 1 else [],
        candidates_without_runs=config.candidates_without_runs,
    )
    if len(competed) + selection.candidates_without_runs == 1:
        return selection, 0.0
    if selection.missing_standard_error_indices:
        return selection, None

    # Only the missing checkpoints borrow an SE. Every observed competitor keeps its own.
    standard_errors = [record.standard_error for record in competed if record.standard_error is not None]
    if selection.candidates_without_runs:
        # mean() averages the one or two central values without overflowing on large finite SEs.
        standard_errors.sort()
        n = len(standard_errors)
        selection.imputed_standard_error = mean(standard_errors[(n - 1) // 2 : n // 2 + 1])
    bias = expected_selection_bias(
        standard_errors,
        direction=direction,
        candidates_without_runs=selection.candidates_without_runs,
        imputed_standard_error=selection.imputed_standard_error,
    )
    return selection, bias
