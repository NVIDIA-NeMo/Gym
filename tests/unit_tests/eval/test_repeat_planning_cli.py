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
"""Exercise direct planning inputs, actual CLI results, and inspectable reports."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from hydra.core.override_parser.overrides_parser import OverridesParser
from pydantic import ValidationError
from scipy.stats import binomtest

from nemo_gym.cli.main import build_parser, main
from nemo_gym.config.global_config import reset_global_config_dict
from nemo_gym.eval.comparison.planning.schema import RepeatPlanningManifest, RepeatPlanningResult
from nemo_gym.eval.comparison.statistics.unpaired_welch_fixed_suite import (
    BenchmarkSamples,
    MetricScale,
    aggregate_welch,
    normalize_and_average_metrics_per_repeat,
    summarize_sample,
)


def _manifest(**overrides: object) -> dict[str, object]:
    return {
        "schema_version": 1,
        "aggregation_level": "benchmark",
        "validation_trials": 0,
        "cells": [{"model": "model-a", "benchmark": "gpqa", "baseline_std_points": 2.0}],
        **overrides,
    }


def _write_plan(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _run_cli(plan: Path, output: Path, monkeypatch, *extra: str) -> RepeatPlanningResult:
    reset_global_config_dict()
    monkeypatch.setattr(
        "sys.argv",
        ["gym", "eval", "plan-repeats", "--plan", str(plan), "--output-dir", str(output), *extra],
    )
    main()
    return RepeatPlanningResult.model_validate_json((output / "repeat_planning_report.json").read_bytes())


def test_planning_flags_preserve_paths_in_hydra_translation() -> None:
    args, unknown = build_parser().parse_known_args(
        [
            "eval",
            "plan-repeats",
            "--plan",
            "results/[v2] plan.yaml",
            "--output-dir",
            "reports with spaces",
            "--report-format",
            "json",
        ]
    )
    assert unknown == []
    tokens = [token for flag in args._command.flags for token in flag.translate_to_hydra(args)]
    parsed = OverridesParser.create().parse_overrides(tokens)
    assert {override.key_or_group: override.value() for override in parsed} == {
        "repeat_plan_fpath": "results/[v2] plan.yaml",
        "output_dirpath": "reports with spaces",
        "report_format": "json",
    }


def test_manifest_defaults_preserve_one_fixed_aggregate() -> None:
    payload = _manifest()
    del payload["validation_trials"]
    manifest = RepeatPlanningManifest.model_validate(payload)
    assert manifest.baseline.mode == "optimize"
    assert manifest.candidate_experiments == 1
    assert (manifest.margin_points, manifest.target_power, manifest.alpha, manifest.expected_delta_points) == (
        1.0,
        0.8,
        0.05,
        0.0,
    )
    assert manifest.max_repeats == 20000
    assert manifest.seed == 20261109
    assert manifest.validation_trials == 10000
    assert manifest.cells[0].repeat_step == 1
    assert manifest.cells[0].repeat_cost == 1
    assert manifest.cells[0].candidate_std_points is None


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"schema_version": True}, "integer 1"),
        ({"schema_version": 2}, "Input should be 1"),
        ({"aggregation_level": "per_benchmark"}, "benchmark"),
        ({"cells": []}, "at least 1 item"),
        ({"candidate_experiments": True}, "valid integer"),
        ({"candidate_experiments": 0}, "greater than or equal to 1"),
        ({"candidate_experiments": 1, "confirmation": True}, "candidate_experiments"),
        ({"candidate_experiments": 2, "confirmation": "false"}, "valid boolean"),
        ({"validation_trials": -1}, "greater than or equal to 0"),
        ({"margin_points": 0}, "greater than 0"),
        ({"target_power": 1}, "less than 1"),
        ({"alpha": 0.5}, "less than 0.5"),
        ({"source": "run.json"}, "Extra inputs are not permitted"),
        ({"baseline": {"mode": "balanced"}}, "optimize"),
        ({"baseline": {"mode": "existing"}}, "requires existing_baseline_repeats"),
    ],
)
def test_manifest_rejects_invalid_or_unsupported_controls(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        RepeatPlanningManifest.model_validate(_manifest(**overrides))


@pytest.mark.parametrize(
    "cell_changes,message",
    [
        ({"model": " "}, "at least 1 character"),
        ({"baseline_std_points": -1}, "greater than or equal to 0"),
        ({"baseline_std_points": math.inf}, "finite number"),
        ({"candidate_std_points": True}, "valid number"),
        ({"repeat_step": 1.5}, "valid integer"),
        ({"repeat_cost": 0}, "greater than 0"),
        ({"existing_baseline_repeats": 10}, "only allowed"),
    ],
)
def test_manifest_rejects_invalid_cell_inputs(cell_changes: dict[str, object], message: str) -> None:
    payload = _manifest(cells=[{"model": "m", "benchmark": "b", "baseline_std_points": 2, **cell_changes}])
    with pytest.raises(ValidationError, match=message):
        RepeatPlanningManifest.model_validate(payload)


def test_manifest_requires_a_baseline_score_sd() -> None:
    with pytest.raises(ValidationError) as error:
        RepeatPlanningManifest.model_validate(_manifest(cells=[{"model": "a", "benchmark": "gpqa"}]))
    assert [(item["loc"], item["type"]) for item in error.value.errors()] == [
        (("cells", 0, "baseline_std_points"), "missing")
    ]


def test_manifest_enforces_cell_identity_and_aggregation_scope() -> None:
    first_cell = {"model": "a", "benchmark": "omni", "baseline_std_points": 1}
    with pytest.raises(ValidationError, match="unique"):
        RepeatPlanningManifest.model_validate(_manifest(aggregation_level="suite", cells=[first_cell, first_cell]))
    second_cell = {**first_cell, "model": "b"}
    with pytest.raises(ValidationError, match="exactly one"):
        RepeatPlanningManifest.model_validate(_manifest(cells=[first_cell, second_cell]))
    with pytest.raises(ValidationError, match="same model"):
        RepeatPlanningManifest.model_validate(_manifest(aggregation_level="model", cells=[first_cell, second_cell]))


def test_real_cli_plans_score_sds_and_preserves_full_precision(tmp_path: Path, monkeypatch, capsys) -> None:
    plan = _write_plan(
        tmp_path / "plan [v1].yaml",
        _manifest(
            candidate_experiments=3,
            cells=[
                {
                    "model": "model-a",
                    "benchmark": "omniscience",
                    "repeat_step": 4,
                    "repeat_cost": 2.5,
                    "baseline_std_points": math.sqrt(5),
                    "candidate_std_points": 3.0,
                }
            ],
        ),
    )
    original = plan.read_bytes()
    output = tmp_path / "reports"
    output.mkdir()
    (output / "compare_report.md").write_text("existing comparison")
    result = _run_cli(plan, output, monkeypatch, "++policy_api_key=sk-private-example")
    cell = result.cells[0]
    assert cell.weight == 1
    assert cell.baseline_std_points == pytest.approx(math.sqrt(5))
    assert cell.candidate_std_points == 3.0
    assert cell.baseline_repeats % 4 == cell.candidate_repeats_per_experiment % 4 == 0
    assert result.allocation.statistics.variance == pytest.approx(
        5 / cell.baseline_repeats + 9 / cell.candidate_repeats_per_experiment
    )
    assert result.allocation.statistics.power >= 0.8
    assert result.totals.total_additional_passes == cell.baseline_repeats + 3 * cell.candidate_repeats_per_experiment
    assert result.totals.total_cost == 2.5 * result.totals.total_additional_passes
    assert cell.new_repeat_cost == result.totals.total_cost
    assert result.simulation is None
    assert plan.read_bytes() == original
    assert (output / "compare_report.md").read_text() == "existing comparison"
    payload = json.loads((output / "repeat_planning_report.json").read_text())
    assert payload["cells"][0]["baseline_std_points"] != 2.236
    assert "metrics" not in payload["cells"][0]
    assert "metrics" not in payload["settings"]["cells"][0]
    markdown = (output / "repeat_planning_report.md").read_text()
    assert "## Benchmark score inputs" in markdown
    assert "| model-a | omniscience | 1.000 | 2.236 | 3.000 |" in markdown
    assert "Approximate planning power" in markdown
    assert "Simulation validation is disabled" in markdown
    assert "sk-private-example" not in markdown
    assert "sk-private-example" not in result.command
    assert "++policy_api_key=****" in result.command
    assert "Total new passes:" in capsys.readouterr().out


def test_real_cli_reuses_existing_baseline_and_counts_candidate_experiments(tmp_path: Path, monkeypatch) -> None:
    plan = _write_plan(
        tmp_path / "existing.yaml",
        _manifest(
            baseline={"mode": "existing"},
            candidate_experiments=4,
            cells=[
                {
                    "model": "a",
                    "benchmark": "b",
                    "baseline_std_points": 1.0,
                    "candidate_std_points": 2.0,
                    "existing_baseline_repeats": 100,
                    "repeat_cost": 7.0,
                }
            ],
        ),
    )
    result = _run_cli(plan, tmp_path / "reports", monkeypatch, "--report-format", "json")
    cell = result.cells[0]
    assert cell.baseline_repeats == cell.existing_baseline_repeats == 100
    assert cell.new_baseline_repeats == result.totals.new_baseline_passes == 0
    assert result.totals.existing_baseline_passes == 100
    assert result.totals.candidate_passes_per_experiment == cell.candidate_repeats_per_experiment
    assert result.totals.total_additional_passes == 4 * cell.candidate_repeats_per_experiment
    assert result.totals.total_cost == 7 * result.totals.total_additional_passes
    assert not (tmp_path / "reports" / "repeat_planning_report.md").exists()


@pytest.mark.parametrize("confirm", [False, True])
def test_selection_bias_and_confirmation_budget(tmp_path: Path, monkeypatch, capsys, confirm: bool) -> None:
    options = {"confirmation": True} if confirm else {}
    plan = _write_plan(
        tmp_path / "screen.yaml",
        _manifest(
            candidate_experiments=48,
            max_repeats=2**62,  # A loose limit must not force confirmation to allocate an array this large.
            cells=[{"model": "m", "benchmark": "b", "baseline_std_points": 1.0}],
            validation_trials=25,
            **options,
        ),
    )
    output = tmp_path / "reports"
    result = _run_cli(plan, output, monkeypatch)
    assert result.allocation.baseline_counts == (30,)
    assert result.allocation.candidate_counts == (9,)
    assert result.allocation.total_cost == 462
    # The independent normal maximum density is 48 * phi(x) * Phi(x)**47; the screening SE is 1/3.
    assert result.expected_selection_bias_points == pytest.approx(0.7443736269486, abs=1e-10)
    total = 471 if confirm else 462
    assert result.totals.total_additional_passes == result.totals.total_cost == total
    markdown = (output / "repeat_planning_report.md").read_text()
    terminal = capsys.readouterr().out.splitlines()
    markdown_lines = markdown.splitlines()
    screening_header = (
        "| Planned checkpoints | Screening passes per checkpoint | Expected true delta used for power | "
        "Worst-case expected bias (upward magnitude) |"
    )
    forecast_index = markdown_lines.index(screening_header)
    assert markdown_lines[forecast_index + 2] == "| 48 | 9 | 0.000 points | 0.7444 points |"
    forecast_line = (
        "Planned checkpoints: 48; Screening passes per checkpoint: 9; Expected true delta used for power: "
        "0.000 points; Worst-case expected bias (upward magnitude): 0.7444 points"
    )
    terminal_forecast_index = terminal.index(forecast_line)
    assumption = (
        "The forecast assumes you select the highest normalized screening score. It uses equal true checkpoint scores "
        "to give the largest expected upward bias for the supplied SDs under independent normal errors."
    )
    assert terminal[terminal_forecast_index + 1] == assumption
    assert assumption in markdown
    assert (
        "If every checkpoint has the planned true delta, the selected checkpoint’s screening delta averages "
        "that delta plus the bias."
    ) in markdown
    assert f"Total new passes: **{total}**. Total new cost: **{total}.0**." in markdown
    assert result.totals.candidate_passes_per_experiment == 9
    assert result.cells[0].new_repeat_cost == 462
    assert ("candidate experiments: 48. Confirmation enabled." in markdown) == confirm
    if confirm:
        assert markdown_lines.index("## Screening repeat allocation") < forecast_index
        assert forecast_index < markdown_lines.index("## Confirmation repeat allocation")
        fresh = result.confirmation
        assert fresh.allocation.baseline_counts == (30,)
        assert fresh.allocation.additional_baseline_counts == (0,)
        assert fresh.allocation.candidate_counts == (9,)
        assert fresh.allocation.total_additional_passes == fresh.allocation.total_cost == 9
        assert fresh.allocation.statistics.power >= result.settings.target_power
        assert fresh.simulation.trials == result.simulation.trials == 25
        assert fresh.simulation.seed != result.simulation.seed
        assert result.totals.existing_baseline_passes == 0
        assert result.totals.new_baseline_passes == 30
        assert result.totals.candidate_passes_all_experiments == 441
        screening_line = (
            "Screening: 462 new passes; cost: 462.0; existing baseline: 0; new baseline: 30; "
            f"9 passes per candidate; allocation method: {result.allocation.method}"
        )
        confirmation_line = (
            "Confirmation: 30 reused screening baseline passes and 9 fresh selected-checkpoint passes; "
            f"cost: 9.000; allocation method: {fresh.allocation.method}"
        )
        assert terminal.index(screening_line) < terminal_forecast_index < terminal.index(confirmation_line)
        assert "Total new passes: 471; cost: 471.0" in terminal
        assert "| Model | Benchmark | Reused screening baseline | Fresh selected checkpoint |" in markdown
        assert "| m | b | 0 | 30 | 9 |" in markdown and "| m | b | 30 | 9 |" in markdown
        assert "| Screening | 462 | 462.0 |" in markdown and "| Confirmation | 9 | 9.000 |" in markdown
        assert (
            "| Stage | Approximate planning power | Variance | Standard error | Effective df | Critical value | Half-width |"
            in markdown
        )
        assert "| Screening | 0.8017 | 0.1444 | 0.3801 | 13.19 | 1.769 | 0.6723 |" in markdown
        assert "| Confirmation | 0.8017 | 0.1444 | 0.3801 | 13.19 | 1.769 | 0.6723 |" in markdown
        assert f"Confirmation validation seed: {fresh.simulation.seed}." in markdown
        for stage, simulation in (("Screening", result.simulation), ("Confirmation", fresh.simulation)):
            power = simulation.power
            assert f"| {stage} | Welch decision power | {power.successes} | 25 | {power.estimate:#.4g} |" in markdown
    else:
        assert result.confirmation is None
        assert result.totals.new_baseline_passes == 30
        assert result.totals.candidate_passes_all_experiments == 432
        assert f"Total new passes: 462; cost: 462.0; allocation method: {result.allocation.method}" in terminal
        assert "## Confirmation repeat allocation" not in markdown


def test_suite_confirmation_reuses_each_baseline_and_charges_only_fresh_candidate_passes(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    plan = _write_plan(
        tmp_path / "suite.yaml",
        _manifest(
            aggregation_level="suite",
            baseline={"mode": "existing"},
            candidate_experiments=2,
            expected_delta_points=-0.25,
            confirmation=True,
            max_repeats=80,
            cells=[
                {
                    "model": "m",
                    "benchmark": "a",
                    "baseline_std_points": 1.5,
                    "candidate_std_points": 2.0,
                    "repeat_step": 2,
                    "repeat_cost": 3.0,
                    "existing_baseline_repeats": 101,
                },
                {
                    "model": "m",
                    "benchmark": "b",
                    "baseline_std_points": 2.0,
                    "candidate_std_points": 1.0,
                    "repeat_step": 3,
                    "repeat_cost": 0.5,
                    "existing_baseline_repeats": 103,
                },
            ],
        ),
    )
    output = tmp_path / "reports"
    result = _run_cli(plan, output, monkeypatch)
    screen = result.allocation
    assert screen.additional_baseline_counts == (0, 0)
    # E[max(Z1,Z2)] = 1/sqrt(pi). Only the candidate's weighted mean variance enters this expression.
    candidate_variance = (4 / screen.candidate_counts[0] + 1 / screen.candidate_counts[1]) / 4
    expected_bias = math.sqrt(candidate_variance / math.pi)
    assert result.expected_selection_bias_points == pytest.approx(expected_bias)
    markdown = (output / "repeat_planning_report.md").read_text()
    assert f"| 2 | {sum(screen.candidate_counts)} | -0.2500 points | {expected_bias:#.4g} points |" in markdown
    assert (
        "Expected true delta used for power: -0.2500 points; "
        f"Worst-case expected bias (upward magnitude): {expected_bias:#.4g} points"
    ) in capsys.readouterr().out
    fresh = result.confirmation.allocation
    assert result.confirmation.simulation is None
    assert fresh.baseline_counts == screen.baseline_counts == (101, 103)
    assert fresh.additional_baseline_counts == (0, 0)
    assert 2 <= fresh.candidate_counts[0] <= 80 and fresh.candidate_counts[0] % 2 == 0
    assert 3 <= fresh.candidate_counts[1] <= 80 and fresh.candidate_counts[1] % 3 == 0
    screening_cell_costs = [2 * 3 * screen.candidate_counts[0], 2 * 0.5 * screen.candidate_counts[1]]
    assert [cell.new_repeat_cost for cell in result.cells] == screening_cell_costs
    screening_cost = sum(screening_cell_costs)
    confirmation_cost = 3 * fresh.candidate_counts[0] + 0.5 * fresh.candidate_counts[1]
    assert screen.total_cost == screening_cost
    assert fresh.total_cost == confirmation_cost
    assert result.totals.total_cost == screening_cost + confirmation_cost
    assert result.totals.existing_baseline_passes == 204
    assert result.totals.new_baseline_passes == 0
    assert fresh.total_additional_passes == sum(fresh.candidate_counts)
    assert result.totals.total_additional_passes == 2 * sum(screen.candidate_counts) + sum(fresh.candidate_counts)
    assert fresh.statistics.power >= result.settings.target_power


def test_selection_bias_and_baseline_reuse_with_and_without_a_screening_gain_threshold(
    tmp_path: Path, monkeypatch
) -> None:
    plan = _write_plan(tmp_path / "plan.yaml", _manifest(candidate_experiments=5, confirmation=True))
    result = _run_cli(plan, tmp_path / "reports", monkeypatch)
    trials = 20_000
    rng = np.random.default_rng(7398)
    # Selection uses only the candidate scores. Every winner gets fresh repeats against the same screening baseline.
    screening, fresh = result.allocation, result.confirmation.allocation
    candidates = rng.normal(0, 2 / math.sqrt(screening.candidate_counts[0]), size=(trials, 5))
    winners = candidates.argmax(axis=1)
    baseline = rng.normal(0, 2 / math.sqrt(screening.baseline_counts[0]), size=trials)
    screening_deltas = candidates[np.arange(trials), winners] - baseline
    fresh_candidates = rng.normal(0, 2 / math.sqrt(fresh.candidate_counts[0]), size=(trials, 5))
    fresh_winner_scores = fresh_candidates[np.arange(trials), winners]
    confirmation_deltas = fresh_winner_scores - baseline
    # For normal deltas, the sample SD's Monte Carlo error is approximately SD / sqrt(2*(trials-1)).
    actual_sd = confirmation_deltas.std(ddof=1)
    assert actual_sd == pytest.approx(fresh.statistics.standard_error, rel=5 / math.sqrt(2 * (trials - 1)))

    # A low screening baseline makes the gain threshold easier to clear. An independent baseline avoids that selection.
    above_threshold = screening_deltas > 0.5
    independent_baseline = rng.normal(0, 2 / math.sqrt(fresh.baseline_counts[0]), size=trials)
    gated_reused = confirmation_deltas[above_threshold]
    gated_independent = (fresh_winner_scores - independent_baseline)[above_threshold]
    assert gated_reused.mean() > 5 * gated_reused.std(ddof=1) / math.sqrt(gated_reused.size)
    for deltas, expected_mean in (
        (screening_deltas, result.expected_selection_bias_points),
        (confirmation_deltas, 0.0),
        (gated_independent, 0.0),
    ):
        monte_carlo_se = deltas.std(ddof=1) / math.sqrt(deltas.size)
        assert deltas.mean() == pytest.approx(expected_mean, abs=5 * monte_carlo_se)


@pytest.mark.parametrize("confirm", [False, True])
def test_infeasible_screening_is_named_only_with_confirmation(
    tmp_path: Path, monkeypatch, capsys, confirm: bool
) -> None:
    plan = _write_plan(
        tmp_path / "constrained.yaml",
        _manifest(
            candidate_experiments=2,
            baseline={"mode": "existing"},
            confirmation=confirm,
            max_repeats=10,
            cells=[{"model": "m", "benchmark": "b", "baseline_std_points": 1, "existing_baseline_repeats": 2}],
        ),
    )
    output = tmp_path / "reports"
    with pytest.raises(SystemExit) as exc:
        _run_cli(plan, output, monkeypatch)
    assert exc.value.code == 1
    message = " ".join(capsys.readouterr().out.split()).lower()
    assert "max_repeats=10" in message
    assert ("screening stage" in message) == confirm
    assert "confirmation stage" not in message
    assert not output.exists()


def test_invalid_expected_delta_does_not_name_a_stage(tmp_path: Path, monkeypatch, capsys) -> None:
    plan = _write_plan(
        tmp_path / "shared.yaml",
        _manifest(candidate_experiments=2, confirmation=True, margin_points=1.0, expected_delta_points=-1.0),
    )
    with pytest.raises(SystemExit) as exc:
        _run_cli(plan, tmp_path / "reports", monkeypatch)
    assert exc.value.code == 1
    message = " ".join(capsys.readouterr().out.split()).lower()
    assert "negative non-inferiority margin" in message
    assert "screening stage" not in message and "confirmation stage" not in message


def test_cli_rejects_nonfinite_combined_cost_for_two_individually_affordable_stages(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    # Each stage cost fits in a float (39 and 11 passes); the combined 50 passes overflow.
    plan = _write_plan(
        tmp_path / "cost.yaml",
        _manifest(
            candidate_experiments=2,
            confirmation=True,
            cells=[{"model": "m", "benchmark": "b", "baseline_std_points": 1.0, "repeat_cost": 4e306}],
        ),
    )
    output = tmp_path / "reports"
    with pytest.raises(SystemExit) as exc:
        _run_cli(plan, output, monkeypatch)
    assert exc.value.code == 1
    assert "combined screening and confirmation cost" in " ".join(capsys.readouterr().out.split()).lower()
    assert not output.exists()


def test_cli_measured_score_sds_match_gym_on_orthogonal_metric_observations(tmp_path: Path, monkeypatch) -> None:
    plan = _write_plan(
        tmp_path / "orthogonal.yaml",
        _manifest(
            cells=[
                {
                    "model": "a",
                    "benchmark": "omniscience",
                    "baseline_std_points": math.sqrt(5),
                    "candidate_std_points": 2.5,
                }
            ]
        ),
    )
    result = _run_cli(plan, tmp_path / "reports", monkeypatch)
    cell = result.cells[0]

    def observations(count: int, first_std: float, second_std: float) -> list[list[float]]:
        # Centered vectors (a,-a,0,...) and (b,b,-2b,0,...) have zero dot
        # product. Their exact sample SDs are the supplied normalized SDs.
        first_amplitude = first_std / 100 * math.sqrt((count - 1) / 2)
        second_amplitude = second_std / 100 * math.sqrt((count - 1) / 6)
        rows = [[0.5, 0.5] for _ in range(count)]
        rows[0][0] += first_amplitude
        rows[1][0] -= first_amplitude
        rows[0][1] += second_amplitude
        rows[1][1] += second_amplitude
        rows[2][1] -= 2 * second_amplitude
        return rows

    scales = [MetricScale(0, 1), MetricScale(0, 1)]
    baseline = summarize_sample(
        normalize_and_average_metrics_per_repeat(observations(cell.baseline_repeats, 2, 4), scales)
    )
    candidate = summarize_sample(
        normalize_and_average_metrics_per_repeat(observations(cell.candidate_repeats_per_experiment, 3, 4), scales)
    )
    assert baseline.sample_variance == pytest.approx(5.0)
    assert candidate.sample_variance == pytest.approx(6.25)
    comparison_statistics = aggregate_welch([BenchmarkSamples(baseline, candidate)], confidence_level=0.9)
    assert comparison_statistics.variance == pytest.approx(5 / baseline.count + 6.25 / candidate.count)
    assert comparison_statistics.delta == pytest.approx(0, abs=1e-12)
    assert result.allocation.statistics.variance == pytest.approx(comparison_statistics.variance)
    assert result.allocation.statistics.standard_error == pytest.approx(comparison_statistics.standard_error)
    assert result.allocation.statistics.degrees_of_freedom == pytest.approx(comparison_statistics.degrees_of_freedom)
    assert result.allocation.statistics.half_width == pytest.approx(comparison_statistics.ci_high)


@pytest.mark.parametrize("level", ["model", "suite"])
def test_real_cli_keeps_equal_benchmark_weights_with_different_score_sds(
    tmp_path: Path, monkeypatch, level: str
) -> None:
    plan = _write_plan(
        tmp_path / "suite.yaml",
        _manifest(
            aggregation_level=level,
            cells=[
                {"model": "a", "benchmark": "gpqa", "baseline_std_points": 2.0},
                {
                    "model": "a",
                    "benchmark": "omniscience",
                    "repeat_cost": 3.0,
                    "baseline_std_points": math.sqrt(2),
                },
            ],
        ),
    )
    result = _run_cli(plan, tmp_path / "reports", monkeypatch)
    first_cell, second_cell = result.cells
    assert [cell.weight for cell in result.cells] == [0.5, 0.5]
    expected_variance = 0.25 * (
        4 / first_cell.baseline_repeats
        + 4 / first_cell.candidate_repeats_per_experiment
        + 2 / second_cell.baseline_repeats
        + 2 / second_cell.candidate_repeats_per_experiment
    )
    assert result.allocation.statistics.variance == pytest.approx(expected_variance)
    assert result.totals.total_cost == (
        first_cell.new_baseline_repeats
        + first_cell.candidate_repeats_per_experiment
        + 3 * (second_cell.new_baseline_repeats + second_cell.candidate_repeats_per_experiment)
    )
    assert result.settings.aggregation_level == level
    assert result.allocation.statistics.power >= result.settings.target_power


@pytest.mark.parametrize(
    "metrics",
    [
        [],
        [{"name": "accuracy", "baseline_std_points": 2.0}],
        [
            {"name": "accuracy", "baseline_std_points": 2.0},
            {"name": "non-hallucination", "baseline_std_points": 2.0},
        ],
    ],
)
def test_cli_rejects_metric_lists_with_an_actionable_input_error(
    tmp_path: Path, monkeypatch, capsys, metrics: list[dict[str, object]]
) -> None:
    plan = _write_plan(
        tmp_path / "metric-list.yaml",
        _manifest(
            cells=[
                {
                    "model": "a",
                    "benchmark": "omniscience",
                    "baseline_std_points": 2.0,
                    "metrics": metrics,
                }
            ]
        ),
    )
    output = tmp_path / "reports"
    with pytest.raises(SystemExit) as error:
        _run_cli(plan, output, monkeypatch)
    assert error.value.code == 1
    message = " ".join(capsys.readouterr().out.split())
    assert "cells.0.metrics" in message
    assert "Extra inputs are not permitted" in message
    assert not output.exists()


@pytest.mark.parametrize("second_sign, composite_variance", [(1, 4.0), (-1, 0.0)])
def test_cli_measured_score_sds_match_gym_for_related_metric_observations(
    tmp_path: Path, monkeypatch, second_sign: int, composite_variance: float
) -> None:
    scales = [MetricScale(0, 100), MetricScale(0, 100)]
    historical = [[48.0, 50.0 - 2 * second_sign], [50.0, 50.0], [52.0, 50.0 + 2 * second_sign]]
    composite = summarize_sample(normalize_and_average_metrics_per_repeat(historical, scales))
    assert composite.sample_variance == composite_variance
    plan = _write_plan(
        tmp_path / "composite.yaml",
        _manifest(
            aggregation_level="suite",
            cells=[
                {"model": "a", "benchmark": "gpqa", "baseline_std_points": 1.0},
                {
                    "model": "a",
                    "benchmark": "omniscience",
                    "baseline_std_points": math.sqrt(composite.sample_variance),
                },
            ],
        ),
    )
    result = _run_cli(plan, tmp_path / "reports", monkeypatch)
    control_cell, composite_cell = result.cells
    assert composite_cell.baseline_std_points**2 == composite_cell.candidate_std_points**2 == composite_variance
    assert [cell.weight for cell in result.cells] == [0.5, 0.5]

    def observations(count: int, standard_deviation: float, sign: int) -> list[list[float]]:
        distance = standard_deviation * math.sqrt((count - 1) / 2)
        rows = [[50.0, 50.0] for _ in range(count)]
        rows[0] = [50 - distance, 50 - sign * distance]
        rows[1] = [50 + distance, 50 + sign * distance]
        return rows

    samples = []
    for cell, standard_deviation, sign in ((control_cell, 1.0, 1), (composite_cell, 2.0, second_sign)):
        baseline = summarize_sample(
            normalize_and_average_metrics_per_repeat(
                observations(cell.baseline_repeats, standard_deviation, sign), scales
            )
        )
        candidate = summarize_sample(
            normalize_and_average_metrics_per_repeat(
                observations(cell.candidate_repeats_per_experiment, standard_deviation, sign), scales
            )
        )
        samples.append(BenchmarkSamples(baseline, candidate))
    comparison_statistics = aggregate_welch(samples, confidence_level=0.9)
    statistics = result.allocation.statistics
    assert statistics.variance == pytest.approx(comparison_statistics.variance)
    assert statistics.standard_error == pytest.approx(comparison_statistics.standard_error)
    assert statistics.degrees_of_freedom == pytest.approx(comparison_statistics.degrees_of_freedom)
    assert statistics.half_width == pytest.approx(comparison_statistics.ci_high)


def test_cli_rejects_an_entirely_constant_score(tmp_path: Path, monkeypatch, capsys) -> None:
    plan = _write_plan(
        tmp_path / "constant.yaml",
        _manifest(
            cells=[
                {
                    "model": "a",
                    "benchmark": "omniscience",
                    "baseline_std_points": 0.0,
                }
            ]
        ),
    )
    output = tmp_path / "reports"
    with pytest.raises(SystemExit) as error:
        _run_cli(plan, output, monkeypatch)
    assert error.value.code == 1
    assert "all one-pass variances are zero" in " ".join(capsys.readouterr().out.split())
    assert not output.exists()


@pytest.mark.parametrize("candidate_std", [None, 0.0, 3.0])
def test_cli_uses_the_explicit_candidate_sd_or_defaults_to_the_baseline(
    tmp_path: Path, monkeypatch, candidate_std: float | None
) -> None:
    cell_input = {"model": "a", "benchmark": "gpqa", "baseline_std_points": 2.0}
    if candidate_std is not None:
        cell_input["candidate_std_points"] = candidate_std
    plan = _write_plan(
        tmp_path / "score.yaml",
        _manifest(cells=[cell_input]),
    )
    result = _run_cli(plan, tmp_path / "reports", monkeypatch)
    cell = result.cells[0]
    assert cell.baseline_std_points == 2.0
    expected_candidate_std = 2.0 if candidate_std is None else candidate_std
    assert cell.candidate_std_points == expected_candidate_std
    assert result.allocation.statistics.variance == pytest.approx(
        4 / cell.baseline_repeats + expected_candidate_std**2 / cell.candidate_repeats_per_experiment
    )
    markdown = (tmp_path / "reports" / "repeat_planning_report.md").read_text()
    assert ("Omitted candidate SDs default" in markdown) == (candidate_std is None)


@pytest.mark.parametrize(
    "name,baseline,candidate,power",
    [
        ("benchmark", (15,), (12,), 0.8057546329230019),
        ("suite", (16, 32), (96, 160), 0.8015822293047277),
        ("multiple-metrics", (8, 10), (8, 10), 0.9186697623451402),
    ],
)
def test_checked_in_examples_reproduce_documented_allocations(
    tmp_path: Path, monkeypatch, capsys, name: str, baseline: tuple[int, ...], candidate: tuple[int, ...], power: float
) -> None:
    plan = Path(__file__).resolve().parents[3] / "examples" / "repeat-planning" / f"{name}.yaml"
    original = plan.read_bytes()
    result = _run_cli(plan, tmp_path / "reports", monkeypatch)
    assert result.allocation.baseline_counts == baseline
    assert result.allocation.candidate_counts == candidate
    assert result.allocation.statistics.power == pytest.approx(power, rel=1e-12, abs=1e-12)
    assert result.simulation is not None
    assert result.simulation.trials == 10000
    if name == "benchmark":
        payload = json.loads((tmp_path / "reports" / "repeat_planning_report.json").read_text())
        assert "confirmation" not in payload and "confirmation" not in payload["settings"]
        assert "expected_selection_bias_points" not in payload
        markdown = (tmp_path / "reports" / "repeat_planning_report.md").read_text()
        assert "Worst-case expected bias" not in markdown
        terminal = capsys.readouterr().out
        summary = terminal[terminal.index("Repeat planning (") :].partition("\nWrote: ")[0]
        assert summary.splitlines() == [
            "Repeat planning (benchmark; 1 candidate experiments)",
            "Existing baseline passes: 0; new baseline passes: 15; candidate passes per experiment: 12",
            "Total new passes: 27; cost: 27.00; allocation method: exhaustive minimum of the bounded integer "
            "analytic-power model",
            "Approximate planning power: 0.8058",
            "Simulated Welch decision power: 0.8066 (Wilson 95% CI [0.7987, 0.8142])",
        ]
        assert set(payload["allocation"]["statistics"]) == {
            "variance",
            "standard_error",
            "degrees_of_freedom",
            "critical_value",
            "half_width",
            "power",
        }
        rate = result.simulation.power
        assert rate.successes == 8066
        assert (round(rate.ci_low, 4), round(rate.ci_high, 4)) == (0.7987, 0.8142)
    assert plan.read_bytes() == original


@pytest.mark.parametrize("trials", [1, 100])
def test_real_cli_validates_fixed_allocation_with_reproducible_simulation(
    tmp_path: Path, monkeypatch, trials: int
) -> None:
    plan = _write_plan(tmp_path / "simulation.yaml", _manifest(validation_trials=trials, seed=87))
    first = _run_cli(plan, tmp_path / "first", monkeypatch)
    second = _run_cli(plan, tmp_path / "second", monkeypatch)
    assert first.allocation == second.allocation
    assert first.simulation == second.simulation
    simulation = first.simulation
    assert simulation is not None
    assert simulation.trials == trials
    assert simulation.seed == 87
    for rate in (simulation.power, simulation.false_positive, simulation.coverage):
        assert rate.trials == trials
        assert rate.estimate == rate.successes / rate.trials
        assert 0 <= rate.ci_low <= rate.estimate <= rate.ci_high <= 1
        assert rate.ci_high > rate.ci_low
        expected = binomtest(rate.successes, rate.trials).proportion_ci(method="wilson")
        assert (rate.ci_low, rate.ci_high) == pytest.approx((expected.low, expected.high))
    assert simulation.false_positive.successes + simulation.coverage.successes == trials
    markdown = (tmp_path / "first" / "repeat_planning_report.md").read_text()
    assert "| One-sided lower-bound coverage |" in markdown
    assert "Wilson 95% CI" in markdown
    assert "it can differ from the planning approximation" in markdown


@pytest.mark.parametrize("argument", [None, "+help=false"])
def test_real_cli_requires_a_plan(argument: str | None, monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.argv", ["gym", "eval", "plan-repeats", *([argument] if argument else [])])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert "requires --plan PATH" in " ".join(capsys.readouterr().out.split())


def test_configuration_help_does_not_require_a_plan(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.argv", ["gym", "eval", "plan-repeats", "+help=true"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code in (0, None)
    output = " ".join(capsys.readouterr().out.split())
    assert "RepeatPlanningCLIConfig" in output
    assert "requires --plan" not in output


@pytest.mark.parametrize("mode", ["invalid-yaml", "invalid-design"])
def test_real_cli_reports_actionable_errors_before_writing_outputs(
    tmp_path: Path, monkeypatch, capsys, mode: str
) -> None:
    plan = tmp_path / "bad.yaml"
    if mode == "invalid-yaml":
        plan.write_text("cells: [")
    else:
        _write_plan(plan, _manifest(expected_delta_points=-1.0))
    output = tmp_path / "reports"
    with pytest.raises(SystemExit) as error:
        _run_cli(plan, output, monkeypatch)
    assert error.value.code == 1
    message = " ".join(capsys.readouterr().out.split())
    assert str(plan) in "".join(message.split())
    assert "Cannot load repeat planning manifest" in message or "negative non-inferiority margin" in message
    assert not output.exists()


@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink"])
def test_report_writer_protects_input_plan_before_writing_either_report(
    tmp_path: Path, monkeypatch, capsys, alias: str
) -> None:
    output = tmp_path / "reports"
    output.mkdir()
    collision = output / "repeat_planning_report.json"
    plan = collision if alias == "direct" else tmp_path / "input.yaml"
    _write_plan(plan, _manifest())
    if alias == "symlink":
        collision.symlink_to(plan)
    elif alias == "hardlink":
        collision.hardlink_to(plan)
    original = plan.read_bytes()
    with pytest.raises(SystemExit) as error:
        _run_cli(plan, output, monkeypatch)
    assert error.value.code == 1
    assert "would overwrite the input plan" in " ".join(capsys.readouterr().out.split())
    assert plan.read_bytes() == collision.read_bytes() == original
    assert not (output / "repeat_planning_report.md").exists()
