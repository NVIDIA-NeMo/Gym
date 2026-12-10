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
"""Rendering a `ComparisonResult`: the markdown report, its JSON twin, and the terminal recap.

The renderers are pure functions of the result object, so what the statistics layer eventually
adds to the schema is the only thing that changes what they print.
"""

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, List, Literal, Optional, Tuple

import orjson

from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.comparison.diff import _comparison_value
from nemo_gym.eval.comparison.loading import comparison_input_paths, find_reused_input
from nemo_gym.eval.comparison.schema import (
    MAX_FLIPS_SHOWN,
    AgentComparison,
    CandidateMetricValue,
    ComparisonResult,
    ConfirmationSelection,
    FlipSummary,
    MetricRow,
    MetricValue,
    RunFile,
    ScreeningSelection,
)


if TYPE_CHECKING:
    from rich.table import Table


MARKDOWN_REPORT_NAME = "compare_report.md"
JSON_REPORT_NAME = "compare_report.json"

MISSING = "—"


def _confidence_percent(confidence_level: float) -> str:
    """Keep decimal precision in labels, including levels close to one."""
    return f"{Decimal(str(confidence_level)):%}"


def _ci_footnote(confidence_level: float) -> str:
    return (
        "Displayed baseline/candidate values and each delta use `mean_across_repeats/<metric>` when recorded, "
        "otherwise the metric value. "
        f"Delta CI = two-sided independent-sample {_confidence_percent(confidence_level)} Welch t-interval "
        "for candidate minus baseline, "
        "computed from the named metric's values in each run's `repeat_level_metrics`. "
        f"`{MISSING}` means a point value or interval was unavailable: "
        "delta intervals require at least 2 finite repeat-level values on each side. "
        "Baseline/candidate CI = 95% t-interval of the per-repeat mean across repeats, read verbatim from "
        "`ci_{low,high}_95_across_repeats/<metric>` in `*_aggregate_metrics.json` for a single run, "
        "or recomputed from all concatenated repeat observations for a pooled side."
    )


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return MISSING
    return f"{value:.4f}" if abs(value) < 10 else f"{value:.2f}"


def _fmt_point(value: Optional[MetricValue]) -> str:
    return _fmt(_comparison_value(value)) if value is not None else MISSING


def _fmt_signed(value: Optional[float]) -> str:
    if value is None:
        return MISSING
    return f"{value:+.4f}" if abs(value) < 10 else f"{value:+.2f}"


def _fmt_ci(value: Optional[MetricValue]) -> str:
    if value is None or value.ci_low is None or value.ci_high is None:
        return MISSING
    return f"[{_fmt(value.ci_low)}, {_fmt(value.ci_high)}]"


def _fmt_delta_cell(candidate) -> str:
    if candidate is None or candidate.delta is None:
        return MISSING
    if candidate.delta_pct is None:
        return f"{_fmt_signed(candidate.delta)} (n/a)"
    return f"{_fmt_signed(candidate.delta)} ({candidate.delta_pct:+.1f}%)"


def _fmt_delta_ci(candidate) -> str:
    if candidate is None or candidate.delta_ci_low is None or candidate.delta_ci_high is None:
        return MISSING
    return f"[{_fmt_signed(candidate.delta_ci_low)}, {_fmt_signed(candidate.delta_ci_high)}]"


def _fmt_expected_bias(candidate: CandidateMetricValue | None) -> str:
    return _fmt(candidate.expected_selection_bias) if candidate is not None else MISSING


def _fmt_rewards(rewards: Optional[Sequence[float]]) -> str:
    if not rewards:
        return MISSING
    return ", ".join(f"{reward:g}" for reward in rewards)


def _table(header: Sequence[str], alignments: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(alignments) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _candidate_labels(result: ComparisonResult) -> List[str]:
    if len(result.candidates) == 1:
        return ["Candidate"]
    return [f"Candidate {index + 1}" for index in range(len(result.candidates))]


def _run_summary_table(result: ComparisonResult, comparison: AgentComparison) -> List[str]:
    labels = _candidate_labels(result)

    def row(name: str, baseline_cell: str, candidate_cells: Sequence[str]) -> List[str]:
        return [name, baseline_cell, *candidate_cells]

    runs: Sequence[RunFile] = result.candidates
    rows = [
        row("Run", f"`{result.baseline.label}`", [f"`{run.label}`" for run in runs]),
        row(
            "Rollouts",
            "See pooled sources" if result.baseline.sources else f"`{result.baseline.rollouts_jsonl_fpath}`",
            ["See pooled sources" if run.sources else f"`{run.rollouts_jsonl_fpath}`" for run in runs],
        ),
        row(
            "Aggregate metrics",
            "See pooled sources" if result.baseline.sources else f"`{result.baseline.aggregate_metrics_fpath}`",
            ["See pooled sources" if run.sources else f"`{run.aggregate_metrics_fpath}`" for run in runs],
        ),
        row(
            "Agent",
            f"`{comparison.baseline_agent}`",
            [f"`{agent}`" for agent in comparison.candidate_agents],
        ),
        row("Tasks", str(comparison.baseline_task_count), [str(count) for count in comparison.candidate_task_counts]),
        row(
            "Repeats",
            str(comparison.baseline_repeat_count if comparison.baseline_repeat_count is not None else "unknown"),
            [str(count if count is not None else "unknown") for count in comparison.candidate_repeat_counts],
        ),
    ]
    header = ["", "Baseline", *labels]
    alignments = ["---"] * len(header)
    return _table(header, alignments, rows)


def _pooled_source_tables(result: ComparisonResult) -> List[str]:
    lines: List[str] = []
    for label, run in (("Baseline", result.baseline), *zip(_candidate_labels(result), result.candidates)):
        if not run.sources:
            continue
        lines += ["", f"### {label} pooled sources", ""]
        lines += _table(
            ["Source", "Rollouts", "Aggregate metrics", "Agent: recorded repeat rows / scored repeats (tasks)"],
            ["---:", "---", "---", "---"],
            [
                [
                    str(index + 1),
                    f"`{source.rollouts_jsonl_fpath}`",
                    f"`{source.aggregate_metrics_fpath}`",
                    ", ".join(
                        f"`{name}`: {source.repeat_counts_by_agent.get(name, 'unknown')} "
                        f"/ {source.scored_repeat_counts_by_agent.get(name, 'unknown')} "
                        f"({source.task_counts_by_agent.get(name, 0)})"
                        for name in source.selected_agents
                    ),
                ]
                for index, source in enumerate(run.sources)
            ],
        )
    return lines


DELTA_HEADER = "Δ (cand − base)"
_SCREENING_DELTA_HEADER = f"Screening {DELTA_HEADER}"
_BIAS_HEADER = "Est. bias"


def _delta_ci_header(confidence_level: float) -> str:
    return f"{_confidence_percent(confidence_level)} CI for {DELTA_HEADER}"


def _delta_columns(
    selection: ScreeningSelection | ConfirmationSelection | None, confidence_level: float
) -> list[tuple[str, Literal["left", "right"]]]:
    if isinstance(selection, ConfirmationSelection):
        return [
            ("Screening Δ", "right"),
            ("Confirmation Δ", "right"),
            ("Drop (screening − confirmation)", "right"),
            (f"{_confidence_percent(confidence_level)} CI for confirmation Δ", "left"),
        ]
    if isinstance(selection, ScreeningSelection):
        return [
            (_SCREENING_DELTA_HEADER, "right"),
            (_delta_ci_header(confidence_level), "left"),
            (_BIAS_HEADER, "right"),
        ]
    return [(DELTA_HEADER, "right"), (_delta_ci_header(confidence_level), "left")]


def _delta_cells(row: MetricRow, selection: ScreeningSelection | ConfirmationSelection | None) -> list[str]:
    interval = " / ".join(_fmt_delta_ci(candidate) for candidate in row.candidates)
    if isinstance(selection, ConfirmationSelection):
        values = row.confirmation
        if values is None:
            raise ValueError(f"Missing confirmation values for metric {row.metric!r}.")
        return [
            _fmt_signed(values.screening_delta),
            _fmt_signed(values.confirmation_delta),
            _fmt_signed(values.drop),
            interval,
        ]
    cells = [" / ".join(_fmt_delta_cell(candidate) for candidate in row.candidates), interval]
    if isinstance(selection, ScreeningSelection):
        cells.append(" / ".join(_fmt_expected_bias(candidate) for candidate in row.candidates))
    return cells


def _metric_table(
    rows: Sequence[MetricRow],
    candidate_labels: Sequence[str],
    *,
    confidence_level: float,
    selection: ScreeningSelection | ConfirmationSelection | None,
) -> list[str]:
    delta_columns = _delta_columns(selection, confidence_level)
    header = ["Metric", *(name for name, _ in delta_columns)]
    alignments = ["---", *("---:" if align == "right" else "---" for _, align in delta_columns)]
    header += ["Baseline", "Baseline 95% CI"]
    alignments += ["---:", "---"]
    for label in candidate_labels:
        header += [label, f"{label} 95% CI"]
        alignments += ["---:", "---"]

    table_rows = []
    for row in rows:
        cells = [
            f"`{row.metric}`",
            *_delta_cells(row, selection),
        ]
        cells += [_fmt_point(row.baseline), _fmt_ci(row.baseline)]
        for candidate in row.candidates:
            cells += [_fmt_point(candidate), _fmt_ci(candidate)]
        table_rows.append(cells)
    return _table(header, alignments, table_rows)


def _flip_section(summary: FlipSummary, label: str) -> List[str]:
    lines = [f"### Sample flips{label}", ""]
    if summary.mode == "unavailable":
        lines += [f"Not available: {summary.reason}", ""]
        return lines

    if summary.mode == "binary":
        lines += [
            f"Field: `{summary.field}` (task mean over its repeats). A task passes when its mean is above 0.5.",
            "",
            f"**{summary.common_task_count} common tasks · {summary.pass_to_fail_count} pass→fail · "
            f"{summary.fail_to_pass_count} fail→pass · net {summary.net:+d} · "
            f"{summary.unchanged_count} unchanged · {summary.tied_count} tied**",
            "",
        ]
    else:
        lines += [
            f"Rewards are not binary, so this lists the largest per-task changes in `{summary.field}` rather "
            "than pass/fail flips.",
            "",
            f"**{summary.common_task_count} common tasks · {len(summary.flips)} changed · "
            f"{summary.unchanged_count} unchanged**",
            "",
        ]

    shown = _select_shown_flips(summary)
    if shown:
        lines += _table(
            ["Task", "Direction", "Baseline", "Candidate", "Δ", "Baseline per-repeat", "Candidate per-repeat"],
            ["---:", "---", "---:", "---:", "---:", "---", "---"],
            [
                [
                    str(flip.task_index),
                    flip.direction.replace("_to_", "→"),
                    _fmt(flip.baseline_score),
                    _fmt(flip.candidate_score),
                    _fmt_signed(flip.delta),
                    _fmt_rewards(flip.baseline_rewards),
                    _fmt_rewards(flip.candidate_rewards),
                ]
                for flip in shown
            ],
        )
        remaining = len(summary.flips) - len(shown)
        if remaining > 0:
            lines += ["", f"… and {remaining} more (full list in `compare_report.json`)."]
        lines.append("")

    lines += [
        "Tasks are joined on `_ng_task_index`. `*_aggregate_metrics.json` carries no task identity, so flips "
        "are reported by index only — this assumes both runs used the same dataset, split, `--limit` and "
        "ordering.",
        "",
    ]
    return lines


def _select_shown_flips(summary: FlipSummary) -> List:
    """At most `MAX_FLIPS_SHOWN` per direction, keeping the ordering `build_flip_summary` chose."""
    shown = []
    per_direction: dict = {}
    for flip in summary.flips:
        count = per_direction.get(flip.direction, 0)
        if count >= MAX_FLIPS_SHOWN:
            continue
        per_direction[flip.direction] = count + 1
        shown.append(flip)
    return shown


def render_markdown(result: ComparisonResult) -> str:
    candidate_labels = _candidate_labels(result)
    lines: List[str] = ["# gym eval compare", ""]
    lines += _pooled_source_tables(result)
    if result.baseline.sources or any(run.sources for run in result.candidates):
        lines.append("")

    for comparison in result.comparisons:
        if len(result.comparisons) > 1:
            lines += [f"## Agent: `{comparison.baseline_agent}`", ""]
        lines += _run_summary_table(result, comparison)
        lines += [
            "",
            f"Generated {result.generated_at} by nemo-gym {result.nemo_gym_version}.",
            "",
            f"Command: `{result.command}`",
            "",
        ]

        key_rows = [row for row in comparison.metrics if row.is_key_metric]
        other_rows = [row for row in comparison.metrics if not row.is_key_metric]

        lines += ["### Key metrics", ""]
        if key_rows:
            lines += _metric_table(
                key_rows, candidate_labels, confidence_level=result.confidence_level, selection=result.selection
            )
        else:
            lines += [
                "No key metrics could be pooled for this agent; see Notes."
                if result.baseline.sources or any(run.sources for run in result.candidates)
                else "No key metrics were recorded for this agent."
            ]
        if result.selection is not None:
            lines += ["", result.selection.interpretation]
        lines += ["", _ci_footnote(result.confidence_level), ""]

        if other_rows:
            lines += [
                "<details>",
                f"<summary>All other metrics ({len(other_rows)} rows)</summary>",
                "",
                *_metric_table(
                    other_rows, candidate_labels, confidence_level=result.confidence_level, selection=result.selection
                ),
                "",
                "</details>",
                "",
            ]

        for index, summary in enumerate(comparison.flips):
            label = f" — {candidate_labels[index]}" if len(comparison.flips) > 1 else ""
            lines += _flip_section(summary, label)

        one_sided = [
            row
            for row in comparison.metrics
            if len(row.present_in) < 1 + len(result.candidates) and (row.present_in or row.confirmation is None)
        ]
        if one_sided:
            lines += [
                "### Metrics present in only one run",
                "",
                "A metric may be unavailable in one run; different `--num-repeats` can also change "
                "pass@k metric names.",
                "",
                *(
                    f"- `{row.metric}` — {', '.join(row.present_in) or 'no numeric value on either side'}"
                    for row in one_sided
                ),
                "",
            ]

        if comparison.notes:
            lines += ["### Notes", "", *(f"- {note}" for note in comparison.notes), ""]

    if result.warnings:
        lines += ["## Warnings", "", *(f"- {warning}" for warning in result.warnings), ""]

    lines += [
        "---",
        f"Generated by `gym eval compare` (nemo-gym {result.nemo_gym_version}). "
        f"Machine-readable output: `{JSON_REPORT_NAME}` (schema_version {result.schema_version}).",
        "",
    ]
    return "\n".join(lines)


def write_reports(result: ComparisonResult, output_dir: Path, report_format: str) -> List[Path]:
    """Write the requested artifacts into `output_dir`, returning the paths written."""
    if output_dir.exists() and not output_dir.is_dir():
        raise ConfigError(f"--output-dir '{output_dir}' exists and is not a directory.")
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ConfigError(f"Cannot write to --output-dir '{output_dir}': {e}") from e

    inputs = comparison_input_paths(result)
    screen = result.selection.screening_report if isinstance(result.selection, ConfirmationSelection) else None
    if screen is not None and screen.name == JSON_REPORT_NAME:
        # Keep a saved screen's Markdown and JSON together, even for a Markdown-only confirmation.
        markdown = screen.with_name(MARKDOWN_REPORT_NAME)
        inputs[markdown.resolve()] = markdown
    destinations = []
    if report_format in ("md", "both"):
        destinations.append(output_dir / MARKDOWN_REPORT_NAME)
    if report_format in ("json", "both"):
        destinations.append(output_dir / JSON_REPORT_NAME)
    for destination in destinations:
        resolved = destination.resolve()
        if resolved in inputs or (
            screen is not None and find_reused_input(inputs, {resolved: destination}) is not None
        ):
            raise ConfigError(f"Report destination '{destination}' would overwrite a comparison input artifact.")

    written: List[Path] = []
    try:
        if report_format in ("md", "both"):
            markdown_fpath = output_dir / MARKDOWN_REPORT_NAME
            # Explicit encoding: the report uses an em dash for absent values, which a non-UTF-8
            # locale would otherwise fail to write.
            markdown_fpath.write_text(render_markdown(result), encoding="utf-8")
            written.append(markdown_fpath)
        if report_format in ("json", "both"):
            json_fpath = output_dir / JSON_REPORT_NAME
            json_fpath.write_bytes(orjson.dumps(result.model_dump(mode="json"), option=orjson.OPT_INDENT_2))
            written.append(json_fpath)
    except OSError as e:
        raise ConfigError(f"Cannot write the report into '{output_dir}': {e}") from e
    return written


def render_key_metrics_tables(result: ComparisonResult) -> List["Table"]:
    """One Rich table of key metrics per compared agent, for the terminal recap."""
    from rich.markup import escape
    from rich.table import Table

    tables: List["Table"] = []
    for comparison in result.comparisons:
        table = Table(title=f"Key metrics — {comparison.baseline_agent}")
        table.add_column("Metric")
        for header, align in _delta_columns(result.selection, result.confidence_level):
            table.add_column(header, justify=align)
        table.add_column("Baseline", justify="right")
        table.add_column("Baseline 95% CI")
        table.add_column("Candidate", justify="right")
        table.add_column("Candidate 95% CI")
        for row in comparison.metrics:
            if not row.is_key_metric:
                continue
            candidate = row.candidates[0] if row.candidates else None
            # escape() so the `[avg-of-k]` in pass@k metric names isn't parsed as Rich markup.
            table.add_row(
                escape(row.metric),
                *_delta_cells(row, result.selection),
                _fmt_point(row.baseline),
                _fmt_ci(row.baseline),
                _fmt_point(candidate),
                _fmt_ci(candidate),
            )
        tables.append(table)
    return tables


def summary_lines(result: ComparisonResult, written: Sequence[Path]) -> Tuple[str, ...]:
    """The short stdout recap printed after the files are written."""
    lines = [
        *(f"Baseline:  {source.aggregate_metrics_fpath}" for source in (result.baseline.sources or [result.baseline])),
        *(
            f"Candidate: {source.aggregate_metrics_fpath}"
            for run in result.candidates
            for source in (run.sources or [run])
        ),
        f"Agents compared: {', '.join(sorted({c.baseline_agent for c in result.comparisons}))}",
    ]
    if result.selection is not None:
        lines.append(result.selection.interpretation)
    for comparison in result.comparisons:
        for summary in comparison.flips:
            if summary.mode == "binary":
                lines.append(
                    f"Sample flips: {summary.fail_to_pass_count} fail→pass, "
                    f"{summary.pass_to_fail_count} pass→fail over {summary.common_task_count} common tasks"
                )
            elif summary.mode == "continuous":
                lines.append(
                    f"Per-task changes: {len(summary.flips)} of {summary.common_task_count} common tasks moved"
                )
            else:
                lines.append(f"Sample flips unavailable: {summary.reason}")
    lines += [f"Wrote: {path}" for path in written]
    return tuple(lines)
