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
"""Load direct planning inputs and assemble completed numerical report records."""

import shlex
import sys
from dataclasses import replace
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

import yaml
from pydantic import ValidationError

from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.secret_utils import hide_secrets_in_overrides
from nemo_gym.eval.comparison.planning.schema import (
    RepeatPlanningCellResult,
    RepeatPlanningCLIConfig,
    RepeatPlanningManifest,
    RepeatPlanningResult,
    RepeatPlanningStage,
    RepeatPlanningTotals,
)
from nemo_gym.eval.comparison.statistics.repeat_planning import (
    PlanningCell,
    PlanningParameters,
    plan_repeats,
    simulate_plan,
)
from nemo_gym.eval.comparison.statistics.selection_bias import expected_selection_bias
from nemo_gym.package_info import __version__


def invoked_command() -> str:
    """Record the planning command and mask secret Hydra overrides."""
    return shlex.join(["gym", "eval", "plan-repeats", *hide_secrets_in_overrides(sys.argv[1:])])


def load_repeat_planning_manifest(path: Path) -> RepeatPlanningManifest:
    """Read a strict, versioned planning YAML without loading evaluation artifacts."""
    try:
        return RepeatPlanningManifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as error:
        raise ConfigError(f"Cannot load repeat planning manifest '{path}': {error}") from error


def _plan_stage(
    cells: list[PlanningCell], *, parameters: PlanningParameters, validation_trials: int, seed: int
) -> RepeatPlanningStage:
    allocation = plan_repeats(cells, parameters=parameters)
    simulation = (
        simulate_plan(cells, allocation, parameters=parameters, trials=validation_trials, seed=seed)
        if validation_trials
        else None
    )
    return RepeatPlanningStage(allocation=allocation, simulation=simulation)


def build_repeat_planning_result(config: RepeatPlanningCLIConfig, command: str) -> RepeatPlanningResult:
    """Plan one aggregate and validate its fixed counts against simulated Welch decisions."""
    plan_path = Path(config.repeat_plan_fpath).resolve()
    manifest = load_repeat_planning_manifest(plan_path)
    stage = None
    try:
        parameters = PlanningParameters(
            baseline_mode=manifest.baseline.mode,
            candidate_experiments=manifest.candidate_experiments,
            margin_points=manifest.margin_points,
            target_power=manifest.target_power,
            alpha=manifest.alpha,
            expected_delta_points=manifest.expected_delta_points,
            max_repeats=manifest.max_repeats,
        )
        planning_cells = [
            PlanningCell(
                model=cell.model,
                benchmark=cell.benchmark,
                baseline_variance=cell.baseline_std_points**2,
                candidate_variance=(
                    cell.baseline_std_points if cell.candidate_std_points is None else cell.candidate_std_points
                )
                ** 2,
                repeat_step=cell.repeat_step,
                repeat_cost=cell.repeat_cost,
                existing_baseline_repeats=cell.existing_baseline_repeats,
            )
            for cell in manifest.cells
        ]
        stage = "screening" if manifest.confirmation else None
        screening = _plan_stage(
            planning_cells, parameters=parameters, validation_trials=manifest.validation_trials, seed=manifest.seed
        )
        allocation = screening.allocation

        # All planned checkpoints share the same forecast SE. Pass its multiplicity to the existing integral.
        bias = None
        candidate_se = allocation.statistics.candidate_standard_error
        if candidate_se is not None:
            bias = expected_selection_bias(
                (),
                direction="maximize",
                candidates_without_runs=manifest.candidate_experiments,
                imputed_standard_error=candidate_se,
            )

        confirmation = None
        if manifest.confirmation:
            stage = "confirmation"
            # For one cell, screening already found the minimum candidate count for this baseline.
            # Suites can trade repeats across cells.
            confirmation_cap = allocation.candidate_counts[0] if len(planning_cells) == 1 else parameters.max_repeats
            confirmation = _plan_stage(
                [
                    replace(cell, existing_baseline_repeats=count)
                    for cell, count in zip(planning_cells, allocation.baseline_counts, strict=True)
                ],
                parameters=replace(
                    parameters, baseline_mode="existing", candidate_experiments=1, max_repeats=confirmation_cap
                ),
                validation_trials=manifest.validation_trials,
                seed=manifest.seed ^ 1,  # Use a distinct reproducible seed without increasing the required bit width.
            )
    except (ValueError, OverflowError) as error:
        context = f"{stage} stage: " if stage is not None else ""
        raise ConfigError(f"Cannot plan repeats for '{plan_path}': {context}{error}") from error

    cell_results = []
    for index, cell in enumerate(manifest.cells):
        baseline_count = allocation.baseline_counts[index]
        candidate_count = allocation.candidate_counts[index]
        new_baseline_count = allocation.additional_baseline_counts[index]
        cell_results.append(
            RepeatPlanningCellResult(
                model=cell.model,
                benchmark=cell.benchmark,
                weight=1 / len(planning_cells),
                baseline_std_points=cell.baseline_std_points,
                candidate_std_points=(
                    cell.baseline_std_points if cell.candidate_std_points is None else cell.candidate_std_points
                ),
                repeat_step=cell.repeat_step,
                repeat_cost=cell.repeat_cost,
                existing_baseline_repeats=cell.existing_baseline_repeats or 0,
                baseline_repeats=baseline_count,
                new_baseline_repeats=new_baseline_count,
                candidate_repeats_per_experiment=candidate_count,
                candidate_repeats_all_experiments=manifest.candidate_experiments * candidate_count,
                new_repeat_cost=cell.repeat_cost
                * (new_baseline_count + manifest.candidate_experiments * candidate_count),
            )
        )
    totals = RepeatPlanningTotals(
        existing_baseline_passes=sum(cell.existing_baseline_repeats for cell in cell_results),
        new_baseline_passes=sum(cell.new_baseline_repeats for cell in cell_results),
        candidate_passes_per_experiment=sum(cell.candidate_repeats_per_experiment for cell in cell_results),
        candidate_passes_all_experiments=sum(cell.candidate_repeats_all_experiments for cell in cell_results),
        total_additional_passes=allocation.total_additional_passes,
        total_cost=allocation.total_cost,
    )
    if confirmation is not None:
        totals.candidate_passes_all_experiments += sum(confirmation.allocation.candidate_counts)
        totals.total_additional_passes += confirmation.allocation.total_additional_passes
        totals.total_cost += confirmation.allocation.total_cost
        if not isfinite(totals.total_cost):
            raise ConfigError(
                f"Cannot plan repeats for '{plan_path}': combined screening and confirmation cost is nonfinite."
            )

    return RepeatPlanningResult(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        nemo_gym_version=__version__,
        command=command,
        plan_fpath=plan_path,
        settings=manifest,
        cells=cell_results,
        allocation=allocation,
        simulation=screening.simulation,
        totals=totals,
        expected_selection_bias_points=bias,
        confirmation=confirmation,
    )
