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
"""End-to-end execution of `gym eval compare`."""

import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym._moved_paths import moved_names_getattr
from nemo_gym.config.secret_utils import hide_secrets_in_overrides
from nemo_gym.eval.comparison.confirmation import apply_confirmation
from nemo_gym.eval.comparison.diff import compare_runs
from nemo_gym.eval.comparison.loading import (
    LoadedRun,
    build_loaded_run,
    combine_run_files,
    load_agg_metrics_file,
    resolve_source_agent_selections,
    validate_independent_sources,
)
from nemo_gym.eval.comparison.pooling import pool_loaded_runs
from nemo_gym.eval.comparison.report import write_reports
from nemo_gym.eval.comparison.schema import ComparisonConfig, ComparisonResult, RunFile
from nemo_gym.eval.comparison.selection import load_checkpoints, select_checkpoint
from nemo_gym.eval.comparison.task_digests import TaskPairCheck, check_task_pairs, task_pair_messages
from nemo_gym.package_info import __version__


def invoked_command() -> str:
    """The `gym eval compare` invocation, for provenance in the report."""
    return shlex.join(["gym", "eval", "compare", *hide_secrets_in_overrides(sys.argv[1:])])


def _candidate_paths(config: ComparisonConfig) -> list[str]:
    groups = config.pooled_candidate_rollouts_jsonl_fpaths or config.candidate_rollouts_jsonl_fpaths
    return [path for group in groups for path in ([group] if isinstance(group, str) else group)]


def _load_runs(files: list[RunFile], agents: tuple[str, ...], *, pooled: bool) -> list[LoadedRun]:
    runs = [build_loaded_run(source, agent) for source, agent in zip(files, agents, strict=True)]
    if pooled:
        return [pool_loaded_runs(runs, source_labels=[str(source.aggregate_metrics_fpath) for source in files])]
    return runs


def _summarize_runs(files: list[RunFile], agents: list[tuple[str, ...]], *, pooled: bool) -> list[RunFile]:
    if pooled:
        return [combine_run_files(files, agent_names_by_source=list(zip(*agents, strict=True)))]
    return files


def build_comparison_result(config: ComparisonConfig, command: str) -> ComparisonResult:
    """Load both sides, pick the agent(s), and assemble the full comparison."""
    baseline_pooled = config.baseline_rollouts_jsonl_fpaths is not None
    candidate_pooled = config.pooled_candidate_rollouts_jsonl_fpaths is not None
    baseline_paths = config.baseline_rollouts_jsonl_fpaths or [config.baseline_rollouts_jsonl_fpath]
    baseline_overrides = config.baseline_aggregate_metrics_fpaths or [config.baseline_aggregate_metrics_fpath]
    record_inputs = config.candidate_groups is not None or config.screening_report is not None
    baseline_targets: dict[Path, Path] = {}
    candidate_targets: dict[Path, Path] = {}
    baseline_files = [
        load_agg_metrics_file(
            fpath,
            role="baseline",
            index=index,
            resolved_inputs=baseline_targets if record_inputs else None,
            aggregate_metrics_fpath_override=baseline_overrides[index] if index < len(baseline_overrides) else None,
        )
        for index, fpath in enumerate(baseline_paths)
    ]
    candidate_paths = _candidate_paths(config)
    candidate_files = [
        load_agg_metrics_file(
            fpath,
            role="candidate",
            index=index,
            resolved_inputs=candidate_targets if record_inputs else None,
            aggregate_metrics_fpath_override=(
                config.candidate_aggregate_metrics_fpaths[index] if config.candidate_aggregate_metrics_fpaths else None
            ),
        )
        for index, fpath in enumerate(candidate_paths)
    ]
    comparisons = []
    # A task the comparison pairs that is not one task on both sides compares different tasks; say so, never refuse.
    # Each side's tasks are those its selected agents' aggregate entries record, paired as its flips pair them: one
    # check for each candidate summary.
    checks: list[TaskPairCheck] = []
    selection = None
    selection_unavailable_reason = None
    if config.candidate_groups is not None:
        baseline_agents, checkpoints = load_checkpoints(
            config, groups=config.candidate_groups, baseline_files=baseline_files, candidate_files=candidate_files
        )
        selection, bias = select_checkpoint(
            checkpoints, config=config, baseline_files=baseline_files, baseline_agents=baseline_agents
        )
        if selection is None:
            selection_unavailable_reason = (
                f"No supplied checkpoint has a finite score for the default metric {config.selection_metric!r}. "
                "No winner or selection bias could be determined."
            )
            if config.candidates_without_runs:
                selection_unavailable_reason += (
                    f" Additional checkpoints without runs: {config.candidates_without_runs}."
                )
        (baseline_run,) = _load_runs(baseline_files, baseline_agents, pooled=baseline_pooled)
        expanded = config.all_candidates and len(checkpoints) > 1
        candidate_summaries = []
        for index, checkpoint in enumerate(checkpoints):
            if selection is not None and not expanded and index != selection.winner_index:
                continue
            comparison = compare_runs(
                baseline_run,
                [checkpoint.run],
                confidence_level=config.confidence_level,
                allow_no_common_metrics=True,
                candidate_index_offset=index if expanded else 0,
            )
            if selection is not None and index == selection.winner_index:
                row = next(row for row in comparison.metrics if row.metric == selection.metric)
                row.candidates[0].expected_selection_bias = bias
            (summary,) = _summarize_runs(
                checkpoint.files, [tuple(part.agent_name for part in checkpoint.parts)], pooled=checkpoint.run.pooled
            )
            if expanded:
                comparison.candidate_index = index
            comparisons.append(comparison)
            candidate_summaries.append(summary.model_copy(update={"index": index}))
            checks.append(check_task_pairs(baseline_run.task_records, checkpoint.run.task_records))
        baseline_agent_selections = [baseline_agents]
        warnings, skipped = [], {}
    else:
        confirming = config.screening_report is not None
        selections, warnings, skipped = resolve_source_agent_selections(
            baseline_files=baseline_files,
            candidate_files=candidate_files,
            agent_name=config.agent_name,
            baseline_agent_name=config.baseline_agent_name,
            baseline_agent_names=config.baseline_agent_names,
            candidate_agent_names=config.candidate_agent_names,
            single_pair=confirming,
        )
        checks = [TaskPairCheck() for _ in range(1 if candidate_pooled else len(candidate_files))]
        for agents in selections:
            if baseline_pooled or candidate_pooled or confirming:
                validate_independent_sources(
                    baseline_files=baseline_files, candidate_files=candidate_files, selection=agents
                )
            (baseline_run,) = _load_runs(baseline_files, agents.baseline_agents, pooled=baseline_pooled)
            candidate_runs = _load_runs(candidate_files, agents.candidate_agents, pooled=candidate_pooled)
            comparisons.append(
                compare_runs(
                    baseline_run,
                    candidate_runs,
                    confidence_level=config.confidence_level,
                    allow_no_common_metrics=confirming,
                )
            )
            for side, candidate_run in enumerate(candidate_runs):
                checks[side] |= check_task_pairs(baseline_run.task_records, candidate_run.task_records)
        candidate_summaries = _summarize_runs(
            candidate_files, [agents.candidate_agents for agents in selections], pooled=candidate_pooled
        )
        baseline_agent_selections = [agents.baseline_agents for agents in selections]

    (baseline_summary,) = _summarize_runs(baseline_files, baseline_agent_selections, pooled=baseline_pooled)
    notes: list[str] = []
    for check, summary in zip(checks, candidate_summaries, strict=True):
        task_warnings, note = task_pair_messages(
            check, baseline_label=baseline_summary.label, candidate_label=summary.label
        )
        warnings.extend(task_warnings)
        if note is not None:
            notes.append(note)
    result = ComparisonResult(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        nemo_gym_version=__version__,
        command=command,
        confidence_level=config.confidence_level,
        baseline=baseline_summary,
        candidates=candidate_summaries,
        comparisons=comparisons,
        skipped_agents=skipped,
        # Run-level warnings and notes only. Per-comparison observations stay on their `AgentComparison.notes`
        # so the report renders each one once, under the agent it applies to.
        warnings=warnings,
        notes=notes,
        selection=selection,
        selection_unavailable_reason=selection_unavailable_reason,
        resolved_baseline_paths=baseline_targets if record_inputs else None,
        resolved_input_paths=sorted({*baseline_targets.values(), *candidate_targets.values()})
        if record_inputs
        else None,
    )
    if config.screening_report is not None:
        apply_confirmation(
            result, screening_report=config.screening_report, candidate_inputs=set(candidate_targets.values())
        )
    return result


def resolve_output_dir(config: ComparisonConfig) -> Path:
    """`--output-dir`, defaulting to the last candidate source's directory.

    The default resolves the candidate path the same way loading does, so the report lands next to
    the metrics file that was actually read rather than at a same-named path under the cwd.
    """
    if config.output_dirpath:
        p = Path(config.output_dirpath)
        return p if p.is_absolute() else Path.cwd() / p
    # if we use the same location as the candidate rollouts, it should be save to write there and we can use _resolve_under_cwd_or_install function
    return _resolve_under_cwd_or_install(_candidate_paths(config)[-1]).parent


def run_comparison(config: ComparisonConfig, command: str) -> Tuple[ComparisonResult, List[Path]]:
    """Build the comparison and write its report artifacts."""
    result = build_comparison_result(config, command)
    return result, write_reports(result, resolve_output_dir(config), config.report_format)


__getattr__ = moved_names_getattr(__name__)
