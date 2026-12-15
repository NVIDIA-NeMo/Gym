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

import re
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import orjson

from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.comparison.diff import _comparison_value
from nemo_gym.eval.comparison.run_models import comparison_provenance_path
from nemo_gym.eval.comparison.schema import (
    MAX_FLIPS_SHOWN,
    AgentComparison,
    CheckpointConfirmation,
    ComparisonResult,
    FlipSummary,
    MetricRow,
    MetricValue,
    RunFile,
)


if TYPE_CHECKING:
    from rich.table import Table


MARKDOWN_REPORT_NAME = "compare_report.md"
JSON_REPORT_NAME = "compare_report.json"

MISSING = "—"
_SELECTION_BIAS_HEADER = "Worst-case expected bias"
_CONFIRMATION_COLUMNS = (
    "Selection metric",
    "Screening delta",
    "Confirmation delta",
    "Drop (screening − confirmation)",
    _SELECTION_BIAS_HEADER,
)
_CONFIRMATION_NOTE = (
    "The drop comes from one confirmation run. It can differ in size and sign from the expected screening bias."
)
_SELECTION_BIAS_EXPLANATION = (
    "Expected bias is the selected checkpoint’s measured score minus its true score, averaged across repeated screens. "
    "“Worst-case” means the size of that average error is greatest when all checkpoints have the same true score "
    "and noise alone determines which one wins. The estimate assumes independent normal errors and holds each "
    "checkpoint’s estimated standard error fixed."
)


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


def _fmt_selection_bias(value: float | None) -> str:
    return MISSING if value is None else f"{value:+.4g}"


def _confirmation_values(confirmation: CheckpointConfirmation) -> tuple[str, str, str, str]:
    return (
        _fmt_signed(confirmation.screening_delta),
        _fmt_signed(confirmation.confirmation_delta),
        _fmt_signed(confirmation.drop),
        _fmt_selection_bias(confirmation.expected_selection_bias),
    )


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


def _fmt_rewards(rewards: Optional[Sequence[float]]) -> str:
    if not rewards:
        return MISSING
    return ", ".join(f"{reward:g}" for reward in rewards)


def _markdown_text(text: str) -> str:
    """``text`` as literal Markdown text in a table cell or a list item: Markdown's punctuation, the cell separator and
    line breaks escaped, so text from a dataset, such as a task ID, cannot become a link, an image or markup."""
    escaped = re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~])", r"\\\1", text)
    return escaped.replace("\r", " ").replace("\n", " ")


def _table(header: Sequence[str], alignments: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(alignments) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _candidate_labels(candidates: Sequence[RunFile]) -> list[str]:
    if len(candidates) == 1:
        return ["Candidate"]
    return [f"Candidate {index + 1}" for index in range(len(candidates))]


def _pair_title(result: ComparisonResult, candidate_index: int | None) -> str:
    selection = result.selection
    # Compact reports contain just one run, even when it won from a later input position.
    index = candidate_index or 0
    run = result.candidates[index]
    if candidate_index is None and selection is not None:
        index = selection.winner_index
    title = f"Candidate {index + 1} ({run.label}) vs baseline"
    if selection is not None:
        if index == selection.winner_index:
            return f"{title} (selected)"
        if selection.candidates[index].score is None:
            return f"{title} (excluded from selection)"
    return title


def _no_shared_metrics_note(comparison: AgentComparison) -> str | None:
    if comparison.candidate_index is not None and not any(
        row.baseline is not None and any(row.candidates) for row in comparison.metrics
    ):
        return "This candidate and the baseline have no metrics in common, so no metric delta is available."
    return None


def _selection_lines(result: ComparisonResult, *, markdown: bool = False) -> list[str]:
    """Describe the ranking and the signed estimate on the metric that chose the winner."""
    selection = result.selection
    if selection is None:
        return [result.selection_unavailable_reason] if result.selection_unavailable_reason else []

    def checkpoint(index: int) -> str:
        paths = ", ".join(map(str, selection.candidates[index].run_paths))
        label = "candidate" if len(result.candidates) > 1 else "checkpoint"
        return f"{label} {index + 1} ({paths})"

    comparison = next(c for c in result.comparisons if c.candidate_index in (None, selection.winner_index))
    value = next(row for row in comparison.metrics if row.metric == selection.metric).candidates[0]
    direction = "highest" if selection.direction == "maximize" else "lowest"
    winner = "Winner among supplied checkpoints" if selection.candidates_without_runs else "Winner"
    winner_checkpoint = checkpoint(selection.winner_index)
    (candidate_agent,) = comparison.candidate_agents
    if candidate_agent != comparison.baseline_agent:
        winner_checkpoint += f" (candidate agent {candidate_agent!r}, baseline agent {comparison.baseline_agent!r})"
    lines = [
        f"{winner} for {direction} {selection.metric}: {winner_checkpoint}.",
        f"Checkpoints with scores: {selection.competed} of {len(selection.candidates)}.",
    ]
    scores = ", ".join(
        f"#{index}: {candidate.score:.4g}"
        for index, candidate in enumerate(selection.candidates, start=1)
        if candidate.score is not None
    )
    lines.append(f"Scores in checkpoint input order: {scores}. Ranking uses unrounded scores.")
    delta = _fmt_signed(value.delta)
    bias = _fmt_selection_bias(value.expected_selection_bias)
    if markdown:
        table = _table(
            ["Selection metric", "Screening delta (candidate − baseline)", _SELECTION_BIAS_HEADER],
            ["---", "---:", "---:"],
            [[f"`{selection.metric}`", delta, bias]],
        )
        lines.append("\n".join(table))
    else:
        lines.append(
            f"{selection.metric} · Screening delta (candidate − baseline): {delta}. {_SELECTION_BIAS_HEADER}: {bias}."
        )
    total = selection.competed + selection.candidates_without_runs
    if total == 1:
        lines.append("Only one checkpoint competed, so selection bias is zero.")
    if selection.candidates_without_runs:
        lines.append(
            f"Screen size for the bias estimate: {selection.competed} with scores + "
            f"{selection.candidates_without_runs} without runs = {total} checkpoints."
        )
        if selection.imputed_standard_error is not None:
            lines.append(
                f"Each checkpoint without runs uses an imputed standard error of "
                f"{selection.imputed_standard_error:.4g} (the median among the supplied competitors)."
            )
    if value.delta is None:
        lines.append(f"The baseline has no score for {selection.metric}. The screening delta is unavailable.")
    if selection.tied_indices:
        tied = ", ".join(checkpoint(index) for index in selection.tied_indices)
        lines.append(f"Tied for best: {tied}. The first in input order wins.")
    if selection.excluded_indices:
        for index in selection.excluded_indices:
            reason = selection.candidates[index].exclusion_reason or f"No finite {selection.metric} score."
            lines.append(f"Excluded {checkpoint(index)}: {reason}")
    if value.expected_selection_bias is None:
        if selection.missing_standard_error_indices:
            missing = ", ".join(checkpoint(index) for index in selection.missing_standard_error_indices)
            lines.append(f"Bias unavailable. Missing standard error for {selection.metric}: {missing}.")
        else:
            lines.append("Bias unavailable. The estimate exceeds the floating-point range in this metric's units.")
    if total > 1 and value.expected_selection_bias is not None:
        lines.append("#### Worst-case expected bias" if markdown else "Worst-case expected bias")
        lines.append(
            f"{bias} is the estimated average error in the selected score when all checkpoints have the same true "
            "score. Imagine repeating the screen many times. Each time, subtract the selected checkpoint’s true "
            "score from its measured score."
        )
        if value.expected_selection_bias == 0:
            lines.append("With these estimated standard errors, the model predicts no average selection error.")
        else:
            lines.append(
                "When the true scores are equal, chance alone decides which checkpoint looks best. With independent "
                "normal errors and the estimated standard errors held fixed, this gives the largest average bias "
                "in magnitude. True score differences can reduce it."
            )
            lines.append(
                "The screening delta records the measured difference from the baseline. Subtracting the estimated "
                "bias would use the average error across those screens in place of the unknown error in this one."
            )
    if total > 1:
        lines.append(
            "Any Welch interval treats the winner as fixed. Use fresh repeats of the winner to estimate its gain. "
            "Reuse the shared baseline if you planned to confirm regardless of the screening gain. "
            "If that gain determined whether to confirm, collect fresh baseline repeats too."
        )
    return lines


def _run_summary_table(baseline: RunFile, runs: Sequence[RunFile], comparison: AgentComparison) -> list[str]:
    def row(name: str, baseline_cell: str, candidate_cells: Sequence[str]) -> List[str]:
        return [name, baseline_cell, *candidate_cells]

    rows = [
        row("Run", f"`{baseline.label}`", [f"`{run.label}`" for run in runs]),
        row(
            "Rollouts",
            "See pooled sources" if baseline.sources else f"`{baseline.rollouts_jsonl_fpath}`",
            ["See pooled sources" if run.sources else f"`{run.rollouts_jsonl_fpath}`" for run in runs],
        ),
        row(
            "Aggregate metrics",
            "See pooled sources" if baseline.sources else f"`{baseline.aggregate_metrics_fpath}`",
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
    header = ["", "Baseline", *_candidate_labels(runs)]
    alignments = ["---"] * len(header)
    return _table(header, alignments, rows)


def _pooled_source_tables(result: ComparisonResult) -> List[str]:
    lines: List[str] = []
    for label, run in (("Baseline", result.baseline), *zip(_candidate_labels(result.candidates), result.candidates)):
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


def _delta_ci_header(confidence_level: float) -> str:
    return f"{_confidence_percent(confidence_level)} CI for {DELTA_HEADER}"


def _metric_table(rows: Sequence[MetricRow], candidate_labels: Sequence[str], *, confidence_level: float) -> List[str]:
    header = ["Metric", DELTA_HEADER, _delta_ci_header(confidence_level)]
    alignments = ["---", "---:", "---"]
    header += ["Baseline", "Baseline 95% CI"]
    alignments += ["---:", "---"]
    for label in candidate_labels:
        header += [label, f"{label} 95% CI"]
        alignments += ["---:", "---"]

    table_rows = []
    for row in rows:
        cells = [
            f"`{row.metric}`",
            " / ".join(_fmt_delta_cell(candidate) for candidate in row.candidates),
            " / ".join(_fmt_delta_ci(candidate) for candidate in row.candidates),
        ]
        cells += [_fmt_point(row.baseline), _fmt_ci(row.baseline)]
        for candidate in row.candidates:
            cells += [_fmt_point(candidate), _fmt_ci(candidate)]
        table_rows.append(cells)
    return _table(header, alignments, table_rows)


def _flip_section(summary: FlipSummary, label: str) -> List[str]:
    lines = [f"### Sample flips{label}", ""]
    if summary.mode == "unavailable":
        lines += [f"Not available: {_markdown_text(summary.reason or '')}", ""]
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
    by_task_id = summary.matched_by == "task_id"
    if shown:
        lines += _table(
            ["Task", *(["Task ID"] if by_task_id else []), "Direction", "Baseline", "Candidate", "Δ"]
            + ["Baseline per-repeat", "Candidate per-repeat"],
            ["---:", *(["---"] if by_task_id else []), "---", "---:", "---:", "---:", "---", "---"],
            [
                [
                    str(flip.task_index),
                    *(
                        [
                            _markdown_text(f"{flip.task_id.task_id} ({flip.task_id.taskset})")
                            if flip.task_id
                            else MISSING
                        ]
                        if by_task_id
                        else []
                    ),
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

    if by_task_id:
        caveat = (
            "Tasks are matched by task ID (`_ng_task_id`, shown with its taskset), so the runs may order them "
            "differently; a task renamed between the runs is matched by its content digest (`_ng_digest`). **Task** "
            "is the baseline's `_ng_task_index`."
        )
    else:
        reason = summary.index_matching_reason or "a run records no task IDs"
        caveat = (
            f"Tasks are matched by `_ng_task_index`, because {reason}; this assumes both runs used the same dataset, "
            "split, `--limit` and ordering."
        )
    lines += [caveat, ""]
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
    lines: List[str] = ["# gym eval compare", ""]
    provenance = [
        f"Generated {result.generated_at} by nemo-gym {result.nemo_gym_version}.",
        "",
        f"Command: `{result.command}`",
        "",
    ]
    if any(comparison.candidate_index is not None for comparison in result.comparisons):
        lines += provenance
    if selection_lines := _selection_lines(result, markdown=True):
        lines += ["### Checkpoint selection", "", "\n\n".join(selection_lines), ""]
    if confirmation := result.confirmation:
        row = [f"`{confirmation.metric}`", *_confirmation_values(confirmation)]
        lines += [
            "## Checkpoint confirmation",
            "",
            *_table(_CONFIRMATION_COLUMNS, ["---", "---:", "---:", "---:", "---:"], [row]),
            "",
            f"**{_CONFIRMATION_NOTE}**",
            "",
            _SELECTION_BIAS_EXPLANATION,
            "",
        ]
    lines += _pooled_source_tables(result)
    if result.baseline.sources or any(run.sources for run in result.candidates):
        lines.append("")
    if len(result.candidates) == 1:
        lines += [f"## {_pair_title(result, None)}", ""]

    for comparison in result.comparisons:
        candidates = result.candidates
        presence_labels = {}
        if comparison.candidate_index is not None:
            index = comparison.candidate_index
            candidates = [result.candidates[index]]
            presence_labels = {"baseline": "Baseline", f"candidate[{index}]": f"Candidate {index + 1}"}
            lines += [f"## {_pair_title(result, index)}", ""]
        elif len(result.comparisons) > 1:
            lines += [f"## Agent: `{comparison.baseline_agent}`", ""]
        candidate_labels = _candidate_labels(candidates)
        lines += _run_summary_table(result.baseline, candidates, comparison)
        lines.append("")
        if comparison.candidate_index is None:
            lines += provenance

        key_rows = [row for row in comparison.metrics if row.is_key_metric]
        other_rows = [row for row in comparison.metrics if not row.is_key_metric]

        lines += ["### Key metrics", ""]
        if note := _no_shared_metrics_note(comparison):
            lines += [note, ""]
        if key_rows:
            lines += _metric_table(key_rows, candidate_labels, confidence_level=result.confidence_level)
        else:
            lines += [
                "No key metrics could be pooled for this agent; see Notes."
                if result.baseline.sources or any(run.sources for run in candidates)
                else "No key metrics were recorded for this agent."
            ]
        lines += ["", _ci_footnote(result.confidence_level), ""]

        if other_rows:
            lines += [
                "<details>",
                f"<summary>All other metrics ({len(other_rows)} rows)</summary>",
                "",
                *_metric_table(other_rows, candidate_labels, confidence_level=result.confidence_level),
                "",
                "</details>",
                "",
            ]

        for index, summary in enumerate(comparison.flips):
            label = f" — {candidate_labels[index]}" if len(comparison.flips) > 1 else ""
            lines += _flip_section(summary, label)

        one_sided = [row for row in comparison.metrics if len(row.present_in) < 1 + len(candidates)]
        if one_sided:
            lines += [
                "### Metrics present in only one run",
                "",
                "A metric may be unavailable in one run; different `--num-repeats` can also change "
                "pass@k metric names.",
                "",
            ]
            for row in one_sided:
                sources = ", ".join(presence_labels.get(side, side) for side in row.present_in)
                lines.append(f"- `{row.metric}` — {sources or 'no numeric value on either side'}")
            lines.append("")

        if comparison.notes:
            lines += ["### Notes", "", *(f"- {note}" for note in comparison.notes), ""]

    # Warnings and notes can quote task IDs from the datasets: they render as literal text.
    if result.warnings:
        lines += ["## Warnings", "", *(f"- {_markdown_text(warning)}" for warning in result.warnings), ""]
    if result.notes:
        lines += ["## Notes", "", *(f"- {_markdown_text(note)}" for note in result.notes), ""]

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

    # The inputs include each source's provenance file, which the model check reads.
    inputs = result.input_paths() | {
        path.resolve()
        for run in (result.baseline, *result.candidates)
        for source in (run.sources or [run])
        if (path := comparison_provenance_path(source.rollouts_jsonl_fpath)) is not None
    }
    destinations = []
    if report_format in ("md", "both"):
        destinations.append(output_dir / MARKDOWN_REPORT_NAME)
    if report_format in ("json", "both"):
        destinations.append(output_dir / JSON_REPORT_NAME)
    for destination in destinations:
        if destination.resolve() in inputs:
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


def render_key_metrics_tables(result: ComparisonResult) -> list["Table"]:
    """Render the confirmation summary, when supplied, and each comparison's key metrics."""
    from rich.markup import escape
    from rich.table import Table

    tables: list["Table"] = []
    if confirmation := result.confirmation:
        table = Table(
            _CONFIRMATION_COLUMNS[0],
            title="Checkpoint confirmation",
            caption=f"[bold]{_CONFIRMATION_NOTE}[/bold]\n\n{_SELECTION_BIAS_EXPLANATION}",
            caption_style="none",
            caption_justify="left",
        )
        for column in _CONFIRMATION_COLUMNS[1:]:
            table.add_column(column, justify="right")
        table.add_row(escape(confirmation.metric), *_confirmation_values(confirmation))
        tables.append(table)
    for comparison in result.comparisons:
        title = f"Key metrics — {comparison.baseline_agent}"
        if result.selection is not None or comparison.candidate_index is not None:
            title = f"{escape(_pair_title(result, comparison.candidate_index))} — Key metrics"
        table = Table(title=title)
        table.caption = _no_shared_metrics_note(comparison)
        table.add_column("Metric")
        table.add_column(DELTA_HEADER, justify="right")
        table.add_column(_delta_ci_header(result.confidence_level))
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
                _fmt_delta_cell(candidate),
                _fmt_delta_ci(candidate),
                _fmt_point(row.baseline),
                _fmt_ci(row.baseline),
                _fmt_point(candidate),
                _fmt_ci(candidate),
            )
        tables.append(table)
    return tables


def summary_lines(result: ComparisonResult, written: Sequence[Path]) -> Tuple[str, ...]:
    """The short stdout recap printed after the files are written."""
    agent_label = "Agents compared"
    if (result.selection is not None or result.selection_unavailable_reason) and any(
        c.candidate_agents != [c.baseline_agent] for c in result.comparisons
    ):
        agent_label = "Baseline agent"
    lines = [
        *(f"Baseline:  {source.aggregate_metrics_fpath}" for source in (result.baseline.sources or [result.baseline])),
        *(
            f"{label}: {source.aggregate_metrics_fpath}"
            for label, run in zip(_candidate_labels(result.candidates), result.candidates)
            for source in (run.sources or [run])
        ),
        f"{agent_label}: {', '.join(sorted({c.baseline_agent for c in result.comparisons}))}",
        *_selection_lines(result),
    ]
    for comparison in result.comparisons:
        if comparison.candidate_index is not None and comparison.flips:
            lines.append(_pair_title(result, comparison.candidate_index))
        for summary in comparison.flips:
            # Tasks matched by position may pair different tasks, so the summary says when they were.
            by_index = (
                f" (matched by task index: {summary.index_matching_reason})" if summary.index_matching_reason else ""
            )
            if summary.mode == "binary":
                lines.append(
                    f"Sample flips: {summary.fail_to_pass_count} fail→pass, "
                    f"{summary.pass_to_fail_count} pass→fail over {summary.common_task_count} common tasks{by_index}"
                )
            elif summary.mode == "continuous":
                lines.append(
                    f"Per-task changes: {len(summary.flips)} of {summary.common_task_count} common tasks moved"
                    f"{by_index}"
                )
            else:
                lines.append(f"Sample flips unavailable: {summary.reason}")
    lines += [f"Wrote: {path}" for path in written]
    return tuple(lines)
