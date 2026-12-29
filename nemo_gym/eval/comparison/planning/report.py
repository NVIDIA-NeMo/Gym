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
"""Render completed repeat-planning results without statistical calculations."""

from pathlib import Path

import orjson

from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.comparison.planning.schema import RepeatPlanningResult
from nemo_gym.eval.comparison.schema import ReportFormat
from nemo_gym.eval.comparison.statistics.repeat_planning import RepeatAllocation, SimulationResult


def _number(value: float) -> str:
    return f"{value:#.4g}"


def _text(value: object) -> str:
    return str(value).replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def _screening_forecast(result: RepeatPlanningResult, *, markdown: bool) -> str:
    bias = result.expected_selection_bias_points
    fields = {
        "Planned checkpoints": str(result.settings.candidate_experiments),
        "Screening passes per checkpoint": str(result.totals.candidate_passes_per_experiment),
        "Expected true delta used for power": f"{_number(result.settings.expected_delta_points)} points",
        "Worst-case expected bias (upward magnitude)": f"{_number(bias)} points"
        if bias is not None
        else "unavailable",
    }
    assumption = (
        "The forecast assumes you select the highest normalized screening score. It uses equal true checkpoint scores "
        "to give the largest expected upward bias for the supplied SDs under independent normal errors."
    )
    if markdown:
        row = f"| {' | '.join(fields)} |\n| ---: | ---: | ---: | ---: |\n| {' | '.join(fields.values())} |"
        return f"{row}\n\n{assumption}"
    row = "; ".join(f"{label}: {value}" for label, value in fields.items())
    return f"{row}\n{assumption}"


def render_repeat_planning_summary(result: RepeatPlanningResult) -> str:
    """Render the fixed allocation and validation result for the terminal."""
    totals = result.totals
    confirmation = result.confirmation
    lines = [
        f"Repeat planning ({result.settings.aggregation_level}; "
        f"{result.settings.candidate_experiments} candidate experiments)",
    ]
    total_line = f"Total new passes: {totals.total_additional_passes}; cost: {_number(totals.total_cost)}"
    if confirmation is None:
        lines.append(
            f"Existing baseline passes: {totals.existing_baseline_passes}; "
            f"new baseline passes: {totals.new_baseline_passes}; "
            f"candidate passes per experiment: {totals.candidate_passes_per_experiment}"
        )
        total_line += f"; allocation method: {result.allocation.method}"
    else:
        screening = result.allocation
        lines.append(
            f"Screening: {screening.total_additional_passes} new passes; cost: {_number(screening.total_cost)}; "
            f"existing baseline: {totals.existing_baseline_passes}; "
            f"new baseline: {sum(screening.additional_baseline_counts)}; "
            f"{totals.candidate_passes_per_experiment} passes per candidate; allocation method: {screening.method}"
        )
    if result.settings.candidate_experiments > 1:
        lines.append(_screening_forecast(result, markdown=False))
    if confirmation:
        allocation = confirmation.allocation
        lines.append(
            f"Confirmation: {sum(allocation.baseline_counts)} reused screening baseline passes and "
            f"{sum(allocation.candidate_counts)} fresh selected-checkpoint passes; "
            f"cost: {_number(allocation.total_cost)}; allocation method: {allocation.method}"
        )
    lines.append(total_line)
    for stage, allocation, simulation in _planning_stages(result):
        prefix = f"{stage} — " if confirmation else ""
        lines.append(f"{prefix}Approximate planning power: {_number(allocation.statistics.power)}")
        if simulation is not None:
            lines.append(
                f"{prefix}Simulated Welch decision power: {_number(simulation.power.estimate)} "
                f"(Wilson 95% CI [{_number(simulation.power.ci_low)}, {_number(simulation.power.ci_high)}])"
            )
    if result.simulation is None:
        lines.append("Simulation validation: disabled (validation_trials=0).")
    return "\n".join(lines)


def _planning_stages(result: RepeatPlanningResult) -> list[tuple[str, RepeatAllocation, SimulationResult | None]]:
    stages = [("Screening", result.allocation, result.simulation)]
    if confirmation := result.confirmation:
        stages.append(("Confirmation", confirmation.allocation, confirmation.simulation))
    return stages


def render_repeat_planning_markdown(result: RepeatPlanningResult) -> str:
    """Render benchmark score inputs, weights, allocation, and validation statistics."""
    settings = result.settings
    confirmation = result.confirmation
    stages = _planning_stages(result)
    screening_prefix = "screening " if confirmation else ""
    confirmation_setting = " Confirmation enabled." if confirmation else ""
    lines = [
        "# gym eval plan-repeats",
        "",
        f"Generated: {_text(result.generated_at)} | Gym: {_text(result.nemo_gym_version)}",
        "",
        f"Plan: `{_text(result.plan_fpath)}`",
        "",
        "## Settings",
        "",
        f"- Aggregation level: {settings.aggregation_level}; cells: {len(result.cells)}; equal model/benchmark cell weights.",
        f"- Baseline mode: {settings.baseline.mode}; candidate experiments: {settings.candidate_experiments}."
        f"{confirmation_setting}",
        f"- Margin: {_number(settings.margin_points)} score points; expected candidate-minus-baseline delta: "
        f"{_number(settings.expected_delta_points)} score points.",
        f"- Target power: {_number(settings.target_power)}; alpha: {_number(settings.alpha)}.",
        f"- Maximum repeats per arm and cell: {settings.max_repeats}; {screening_prefix}allocation method: "
        f"{_text(result.allocation.method)}.",
        f"- Validation trials: {settings.validation_trials}; {screening_prefix}seed: {settings.seed}.",
        "",
        "SD inputs use normalized 0–100 scores with higher values indicating better performance.",
        "Success means the one-sided Welch lower bound exceeds the negative margin. "
        "Power describes one candidate comparison.",
        "Counts are fixed before collecting the planned runs. Validation does not adjust them.",
        "Repeat costs share one user-chosen unit and apply once per complete benchmark repeat.",
        "",
        "## Benchmark score inputs",
        "",
        "One complete-repeat score per model/benchmark; SDs are measured across those scores.",
        "",
        "| Model | Benchmark | Cell weight | Baseline SD | Candidate SD |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for cell in result.cells:
        lines.append(
            f"| {_text(cell.model)} | {_text(cell.benchmark)} | {_number(cell.weight)} "
            f"| {_number(cell.baseline_std_points)} | {_number(cell.candidate_std_points)} |"
        )
    if any(cell.candidate_std_points is None for cell in settings.cells):
        lines.extend(["", "Omitted candidate SDs default to the corresponding baseline SDs."])
    lines.extend(
        [
            "",
            "## Screening repeat allocation" if confirmation else "## Fixed repeat allocation",
            "",
            "| Model | Benchmark | Existing baseline | New baseline | Candidate per experiment |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for cell in result.cells:
        lines.append(
            f"| {_text(cell.model)} | {_text(cell.benchmark)} | {cell.existing_baseline_repeats} "
            f"| {cell.new_baseline_repeats} | {cell.candidate_repeats_per_experiment} |"
        )
    if settings.candidate_experiments > 1:
        lines.extend(
            [
                "",
                _screening_forecast(result, markdown=True),
                "If every checkpoint has the planned true delta, the selected checkpoint’s screening delta averages "
                "that delta plus the bias.",
            ]
        )
    if confirmation:
        allocation = confirmation.allocation
        lines.extend(
            [
                "",
                "## Confirmation repeat allocation",
                "",
                "Reuse all screening baseline passes and collect fresh passes for the selected checkpoint. "
                "This plan assumes you decide to confirm before seeing the screening gain. "
                "If confirmation depends on that gain, a low screening baseline can inflate the confirmation delta.",
                "",
                "| Model | Benchmark | Reused screening baseline | Fresh selected checkpoint |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        for cell, baseline, selected in zip(
            result.cells, allocation.baseline_counts, allocation.candidate_counts, strict=True
        ):
            lines.append(f"| {_text(cell.model)} | {_text(cell.benchmark)} | {baseline} | {selected} |")
        lines.extend(["", f"Confirmation allocation method: {_text(allocation.method)}."])
        if confirmation.simulation is not None:
            lines.append(f"Confirmation validation seed: {confirmation.simulation.seed}.")
    lines.extend(
        [
            "",
            "## Costs",
            "",
            "| Model | Benchmark | Repeat step | Cost per repeat | Screening cost |"
            if confirmation
            else "| Model | Benchmark | Repeat step | Cost per repeat | New cost |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for cell in result.cells:
        lines.append(
            f"| {_text(cell.model)} | {_text(cell.benchmark)} | {cell.repeat_step} "
            f"| {_number(cell.repeat_cost)} | {_number(cell.new_repeat_cost)} |"
        )
    totals = result.totals
    lines.append("")
    if confirmation:
        lines.extend(["| Stage | New passes | New cost |", "| --- | ---: | ---: |"])
        for stage, allocation, _ in stages:
            lines.append(f"| {stage} | {allocation.total_additional_passes} | {_number(allocation.total_cost)} |")
    else:
        lines.append(
            f"Existing baseline passes: **{totals.existing_baseline_passes}**. "
            f"New baseline passes: **{totals.new_baseline_passes}**. "
            f"Candidate passes: **{totals.candidate_passes_per_experiment} per experiment**, "
            f"**{totals.candidate_passes_all_experiments} across all experiments**."
        )
    stage_header = " Stage |" if confirmation else ""
    stage_separator = " --- |" if confirmation else ""
    lines.extend(
        [
            "",
            f"Total new passes: **{totals.total_additional_passes}**. Total new cost: **{_number(totals.total_cost)}**. "
            "Existing baseline measurements are excluded from new cost.",
            "",
            "## Planning statistics",
            "",
            f"|{stage_header} Approximate planning power | Variance | Standard error | Effective df | "
            "Critical value | Half-width |",
            f"|{stage_separator} ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stage, allocation, _ in stages:
        statistics = allocation.statistics
        prefix = f" {stage} |" if confirmation else ""
        lines.append(
            f"|{prefix} {_number(statistics.power)} | {_number(statistics.variance)} | "
            f"{_number(statistics.standard_error)} | {_number(statistics.degrees_of_freedom)} | "
            f"{_number(statistics.critical_value)} | {_number(statistics.half_width)} |"
        )
    lines.extend(
        [
            "",
            "Approximate planning power uses the supplied SDs. Simulated power below evaluates actual Welch decisions; "
            "it can differ from the planning approximation.",
            "",
            "Planning and simulation hold the supplied SD forecasts fixed. Actual repeat-to-repeat variability "
            "may differ; simulation intervals do not include uncertainty in these forecasts. If the SDs are "
            "uncertain, rerun planning with plausible alternative values to assess sensitivity of the repeat budget.",
            "",
            "## Simulation validation",
            "",
        ]
    )
    if result.simulation is None:
        lines.append("Simulation validation is disabled (validation_trials=0).")
    else:
        lines.extend(
            [
                f"|{stage_header} Measurement | Successes | Trials | Estimate | Wilson 95% CI |",
                f"|{stage_separator} --- | ---: | ---: | ---: | --- |",
            ]
        )
        for stage, _, simulation in stages:
            if simulation is None:
                continue
            prefix = f" {stage} |" if confirmation else ""
            for label, rate in (
                ("Welch decision power", simulation.power),
                ("Boundary false-positive rate", simulation.false_positive),
                ("One-sided lower-bound coverage", simulation.coverage),
            ):
                lines.append(
                    f"|{prefix} {label} | {rate.successes} | {rate.trials} | {_number(rate.estimate)} | "
                    f"[{_number(rate.ci_low)}, {_number(rate.ci_high)}] |"
                )
        lines.extend(
            [
                "",
                "Lower-bound coverage has nominal level 1 − alpha.",
                "The diagnostic redraws sample means and sample variances in both arms, including with existing "
                "baseline counts. It describes hypothetical normal experiments, not conditional power given "
                "already collected baseline observations.",
            ]
        )
    lines.extend(["", "## Invocation", "", "```bash", result.command, "```", ""])
    return "\n".join(lines)


def write_repeat_planning_reports(
    result: RepeatPlanningResult, output_dir: Path, report_format: ReportFormat
) -> list[Path]:
    """Write separate planning artifacts, preserving the input plan even through aliases."""
    paths = [
        output_dir / f"repeat_planning_report.{extension}"
        for extension in ("md", "json")
        if report_format in (extension, "both")
    ]
    for path in paths:
        if path.resolve() == result.plan_fpath.resolve() or (path.exists() and path.samefile(result.plan_fpath)):
            raise ConfigError(f"Planning report '{path}' would overwrite the input plan; choose --output-dir.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.suffix == ".md":
            path.write_text(render_repeat_planning_markdown(result), encoding="utf-8")
        else:
            path.write_bytes(orjson.dumps(result.model_dump(mode="json"), option=orjson.OPT_INDENT_2) + b"\n")
    return paths
