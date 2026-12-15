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
"""Diffing two loaded runs: metric rows, difference confidence intervals, and per-task sample flips."""

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scipy import stats

from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import (
    REWARD_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    ROLLOUT_INFOS_KEY_NAME,
    TASK_INDEX_KEY_NAME,
)
from nemo_gym.eval.comparison.loading import LoadedRun
from nemo_gym.eval.comparison.schema import (
    MAX_FLIPS_SHOWN,
    AgentComparison,
    CandidateMetricValue,
    FlipSummary,
    FlipTaskId,
    MetricRow,
    MetricValue,
    TaskFlip,
)
from nemo_gym.eval.comparison.task_digests import pair_tasks
from nemo_gym.metrics.metrics_config import COMPLETION_TOKEN_METRIC_NAMES, PassMajorityStat, Stat, is_primary_metric


# The per-task field flips are computed from. Every verify response carries `reward` at minimum.
FLIP_FIELD = REWARD_KEY_NAME
TASK_MEAN_KEY = f"{Stat.MEAN.prefix}{FLIP_FIELD}"
TASK_MIN_KEY = f"{Stat.MIN.prefix}{FLIP_FIELD}"
TASK_MAX_KEY = f"{Stat.MAX.prefix}{FLIP_FIELD}"
# A task "passes" when the majority of its repeats scored a pass.
PASS_THRESHOLD = 0.5


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric(value: Any) -> Optional[float]:
    return float(value) if _is_number(value) else None


def _ordered_metric_names(baseline: Dict[str, Any], candidates: Sequence[Dict[str, Any]]) -> List[str]:
    """Baseline order first (it is the reference), then anything only the candidates reported."""
    names = [name for name in baseline if _is_number(baseline[name])]
    seen = set(names)
    for metrics in candidates:
        for name in metrics:
            if name not in seen and _is_number(metrics[name]):
                names.append(name)
                seen.add(name)
    return names


def _metric_value(metrics: Dict[str, Any], name: str) -> Optional[MetricValue]:
    value = _numeric(metrics.get(name))
    if value is None:
        return None
    return MetricValue(
        value=value,
        ci_low=_numeric(metrics.get(f"{Stat.CI_LOW_95.across_repeats_prefix}{name}")),
        ci_high=_numeric(metrics.get(f"{Stat.CI_HIGH_95.across_repeats_prefix}{name}")),
        se_across_repeats=_numeric(metrics.get(f"{Stat.SE.across_repeats_prefix}{name}")),
        mean_across_repeats=_numeric(metrics.get(f"{Stat.MEAN.across_repeats_prefix}{name}")),
        std_err_across_runs=_numeric(metrics.get(f"{name}{PassMajorityStat.STD_ERR_ACROSS_RUNS.suffix}")),
    )


def _comparison_value(metric: MetricValue) -> float:
    return metric.mean_across_repeats if metric.mean_across_repeats is not None else metric.value


def _repeat_metric_values(run: LoadedRun, name: str) -> List[float]:
    """Finite numeric values for one metric, with one observation per repeat."""
    values = [_numeric(entry.get(name)) for entry in run.repeat_level_metrics if isinstance(entry, dict)]
    return [value for value in values if value is not None and math.isfinite(value)]


def _warn_if_repeat_samples_differ(run: LoadedRun, label: str) -> None:
    """Warn when repeat estimates cover incomplete or unequal task samples."""
    sample_counts = {
        entry["sample_count"] for entry in run.repeat_level_metrics if entry.get("sample_count") is not None
    }
    if any(entry.get("missing_count", 0) > 0 for entry in run.repeat_level_metrics) or len(sample_counts) > 1:
        warnings.warn(
            f"{label} agent {run.agent_name!r} has incomplete or unequal task coverage across repeats; "
            "delta confidence intervals may mix task-difficulty differences with repeat variance.",
            stacklevel=2,
        )


def _welch_delta_confidence_interval(
    baseline: LoadedRun, candidate: LoadedRun, name: str, *, confidence_level: float
) -> Tuple[Optional[float], Optional[float]]:
    """Two-sided Welch interval for candidate minus baseline at the requested confidence level."""
    mean_across_repeats_name = f"{Stat.MEAN.across_repeats_prefix}{name}"
    if any(_numeric(run.agent_metrics.get(mean_across_repeats_name)) is None for run in (baseline, candidate)):
        return None, None

    baseline_values = _repeat_metric_values(baseline, name)
    candidate_values = _repeat_metric_values(candidate, name)
    if len(baseline_values) < 2 or len(candidate_values) < 2:
        return None, None

    test_result = stats.ttest_ind(candidate_values, baseline_values, equal_var=False)
    interval = test_result.confidence_interval(confidence_level=confidence_level)

    return float(interval.low), float(interval.high)


def _candidate_metric_value(
    metrics: Dict[str, Any],
    name: str,
    baseline_value: Optional[float],
    delta_ci: Tuple[Optional[float], Optional[float]],
) -> Optional[CandidateMetricValue]:
    base = _metric_value(metrics, name)
    if base is None:
        return None
    value = _comparison_value(base)
    delta = None if baseline_value is None else value - baseline_value
    delta_pct = None if delta is None or not baseline_value else delta / abs(baseline_value) * 100.0
    delta_ci_low, delta_ci_high = delta_ci
    return CandidateMetricValue(
        **base.model_dump(),
        delta=delta,
        delta_pct=delta_pct,
        delta_ci_low=delta_ci_low,
        delta_ci_high=delta_ci_high,
    )


def _comparison_metrics(run: LoadedRun) -> dict[str, Any]:
    """Collect metrics exactly as displayed, including key aliases and repeat-level token accounting."""
    metrics = {**run.key_metrics, **run.agent_metrics}
    for name in COMPLETION_TOKEN_METRIC_NAMES:
        repeat_mean = _numeric(metrics.get(f"{Stat.MEAN.across_repeats_prefix}{name}"))
        if repeat_mean is not None:
            metrics[name] = repeat_mean
    return metrics


def selection_score_and_standard_error(run: LoadedRun, name: str) -> tuple[float | None, float | None]:
    """Read the displayed score and the standard error of its mean across independent repeats."""
    metric = _metric_value(_comparison_metrics(run), name)
    if metric is None or not is_primary_metric(name):
        return None, None
    score = _comparison_value(metric)
    if not math.isfinite(score):
        return None, None
    # This companion belongs to the whole-run score and is emitted only for two or more scored repeats.
    across_runs = metric.std_err_across_runs
    if metric.mean_across_repeats is None and across_runs is not None and 0 <= across_runs < math.inf:
        return score, across_runs
    stored = metric.se_across_repeats
    if stored is not None and math.isfinite(stored) and stored > 0:
        return score, stored

    values = _repeat_metric_values(run, name)
    if len(values) >= 2:
        se = float(stats.sem(values))
        return score, se if math.isfinite(se) else None
    # A stored zero also represents a lone observation. Gym writes a per-metric interval only for n >= 2.
    if stored == 0 and metric.ci_low is not None and metric.ci_low == metric.ci_high and math.isfinite(metric.ci_low):
        return score, 0.0
    return score, None


def build_metric_rows(
    baseline: LoadedRun,
    candidates: Sequence[LoadedRun],
    *,
    confidence_level: float = 0.95,
    candidate_index_offset: int = 0,
) -> list[MetricRow]:
    """One row per metric reported by any side, key metrics flagged.

    `key_metrics` can rename or synthesize names that never appear in `agent_metrics` (e.g. an ASR
    server's `corpus_wer@k=N` -> `wer`), so rows are built from the union of both, taking the value
    from `key_metrics` only when `agent_metrics` doesn't already carry that name.
    Candidate labels start at their input index, including when a pair is reported separately.
    """
    _warn_if_repeat_samples_differ(baseline, "Baseline")
    for index, candidate in enumerate(candidates, start=candidate_index_offset):
        _warn_if_repeat_samples_differ(candidate, f"Candidate[{index}]")

    baseline_metrics = _comparison_metrics(baseline)
    candidate_metrics = [_comparison_metrics(run) for run in candidates]
    headline_metric_names = (
        set(baseline.key_metrics)
        | {name for run in candidates for name in run.key_metrics}
        | set(COMPLETION_TOKEN_METRIC_NAMES)
    )

    rows: List[MetricRow] = []
    for name in _ordered_metric_names(baseline_metrics, candidate_metrics):
        if not is_primary_metric(name):
            continue
        baseline_value = _metric_value(baseline_metrics, name)
        baseline_point = _comparison_value(baseline_value) if baseline_value else None
        candidate_values = [
            _candidate_metric_value(
                metrics,
                name,
                baseline_point,
                _welch_delta_confidence_interval(baseline, candidate, name, confidence_level=confidence_level)
                if baseline_value
                else (None, None),
            )
            for candidate, metrics in zip(candidates, candidate_metrics)
        ]
        present_in = ["baseline"] if baseline_value else []
        present_in += [
            f"candidate[{index}]"
            for index, value in enumerate(candidate_values, start=candidate_index_offset)
            if value is not None
        ]
        rows.append(
            MetricRow(
                metric=name,
                is_key_metric=name in headline_metric_names,
                present_in=present_in,
                baseline=baseline_value,
                candidates=candidate_values,
            )
        )
    return rows


def _groups_by_task(run: LoadedRun) -> Dict[int, Dict[str, Any]]:
    return {group[TASK_INDEX_KEY_NAME]: group for group in run.group_level_metrics if TASK_INDEX_KEY_NAME in group}


def _per_repeat_rewards(group: Dict[str, Any]) -> Optional[List[float]]:
    rollout_infos = group.get(ROLLOUT_INFOS_KEY_NAME)
    if not isinstance(rollout_infos, list) or not rollout_infos:
        return None
    ordered = sorted(rollout_infos, key=lambda info: info.get(ROLLOUT_INDEX_KEY_NAME, 0))
    rewards = [_numeric(info.get(FLIP_FIELD)) for info in ordered]
    return None if any(reward is None for reward in rewards) else rewards


def _looks_binary(
    pairs: Sequence[Tuple[int, int]],
    baseline_groups: Dict[int, Dict[str, Any]],
    candidate_groups: Dict[int, Dict[str, Any]],
) -> bool:
    """Whether every observed reward on both sides is exactly 0 or 1.

    Uses each task's recorded min/max where available so a task whose repeats disagree (mean 0.5)
    is still recognised as binary. Falls back to mean only when a task has neither min nor max
    recorded.
    """
    for baseline_index, candidate_index in pairs:
        for groups, task_index in ((baseline_groups, baseline_index), (candidate_groups, candidate_index)):
            group = groups[task_index]
            observed = [value for value in (group.get(TASK_MIN_KEY), group.get(TASK_MAX_KEY)) if value is not None]
            if not observed:
                observed = [group.get(TASK_MEAN_KEY)]
            for value in observed:
                number = _numeric(value)
                if number is None or number not in (0.0, 1.0):
                    return False
    return True


def _cap_reward_lists(flips: List[TaskFlip]) -> List[TaskFlip]:
    """Null out per-repeat reward lists on flips beyond the per-direction cap the markdown shows, so
    `compare_report.json` doesn't scale O(tasks x repeats) when most/all tasks move (continuous
    mode).
    """
    counts: Dict[str, int] = {}
    capped: List[TaskFlip] = []
    for item in flips:
        count = counts.get(item.direction, 0)
        counts[item.direction] = count + 1
        if count >= MAX_FLIPS_SHOWN:
            item = item.model_copy(update={"baseline_rewards": None, "candidate_rewards": None})
        capped.append(item)
    return capped


def _flip_direction(baseline_score: float, candidate_score: float) -> Optional[str]:
    baseline_passed = baseline_score > PASS_THRESHOLD
    candidate_passed = candidate_score > PASS_THRESHOLD
    if baseline_score == PASS_THRESHOLD or candidate_score == PASS_THRESHOLD:
        return None
    if baseline_passed and not candidate_passed:
        return "pass_to_fail"
    if candidate_passed and not baseline_passed:
        return "fail_to_pass"
    return None


def _scored_tasks_without_task_id(run: LoadedRun, groups: Dict[int, Dict[str, Any]]) -> int:
    """How many of the run's scored tasks record no task ID."""
    return sum(
        1
        for task_index, group in groups.items()
        if _numeric(group.get(TASK_MEAN_KEY)) is not None and task_index not in run.task_records
    )


def build_flip_summary(baseline: LoadedRun, candidate: LoadedRun, *, candidate_index: int = 0) -> FlipSummary:
    """Per-task movement between the two runs.

    Tasks are matched by task ID when both runs' aggregate metrics record one for every scored task (`pair_tasks`),
    so the runs may order them differently. When a run records none, as one aggregated before aggregates recorded
    them, tasks are matched by `_ng_task_index`, which assumes both runs used the same dataset, split, limit and
    ordering; `index_matching_reason` says which runs record none, so the reports can say so. Tasks that cannot be
    matched either way, as when a run records one task ID at two task indexes or no task ID for some of its scored
    tasks, make the flips unavailable, whatever the other run records.
    """
    if baseline.flip_unavailable_reason or candidate.flip_unavailable_reason:
        return FlipSummary(
            candidate_index=candidate_index,
            mode="unavailable",
            reason="; ".join(
                f"{label}: {run.flip_unavailable_reason}"
                for label, run in (("baseline", baseline), ("candidate", candidate))
                if run.flip_unavailable_reason
            ),
        )
    baseline_groups = _groups_by_task(baseline)
    candidate_groups = _groups_by_task(candidate)
    pairing = pair_tasks(baseline.task_records, candidate.task_records)
    reason = None
    if pairing.problem:
        reason = f"tasks cannot be matched by task ID: {pairing.problem}."
    else:
        # A run that records task IDs must record one for every scored task, even against a run that records none.
        unrecorded = [
            f"the {label} records no task ID for {count} of its scored tasks"
            for label, run, groups in (
                ("baseline", baseline, baseline_groups),
                ("candidate", candidate, candidate_groups),
            )
            if run.task_records and (count := _scored_tasks_without_task_id(run, groups))
        ]
        if unrecorded:
            reason = f"tasks cannot be matched by task ID: {'; '.join(unrecorded)}."
    if reason is not None:
        return FlipSummary(candidate_index=candidate_index, mode="unavailable", reason=reason)
    if pairing.by_task_id:
        pairs = [
            (baseline_index, candidate_task_index)
            for baseline_index, candidate_task_index in pairing.pairs.items()
            if baseline_index in baseline_groups and candidate_task_index in candidate_groups
        ]
    else:
        pairs = [(task_index, task_index) for task_index in sorted(baseline_groups.keys() & candidate_groups.keys())]
    matched_by = "task_id" if pairing.by_task_id else "task_index"
    index_matching_reason = None
    if not pairing.by_task_id:
        recorded = [label for label, run in (("baseline", baseline), ("candidate", candidate)) if run.task_records]
        index_matching_reason = (
            f"only the {recorded[0]} records task IDs" if recorded else "neither run records task IDs"
        )
    counts = {
        "field": FLIP_FIELD,
        "matched_by": matched_by,
        "index_matching_reason": index_matching_reason,
        "common_task_count": len(pairs),
        "baseline_only_task_count": len(baseline_groups.keys() - {pair[0] for pair in pairs}),
        "candidate_only_task_count": len(candidate_groups.keys() - {pair[1] for pair in pairs}),
    }

    if not baseline_groups or not candidate_groups:
        return FlipSummary(
            candidate_index=candidate_index,
            mode="unavailable",
            reason="one or both runs recorded no per-task metrics.",
            **counts,
        )
    if not pairs:
        return FlipSummary(
            candidate_index=candidate_index,
            mode="unavailable",
            reason=(
                f"no shared task IDs (baseline has {len(baseline_groups)} tasks, "
                f"candidate has {len(candidate_groups)})."
                if pairing.by_task_id
                else f"no overlapping task indices (baseline has {len(baseline_groups)}, "
                f"candidate has {len(candidate_groups)})."
            ),
            **counts,
        )

    scored: List[Tuple[int, int, float, float]] = []
    for baseline_index, candidate_task_index in pairs:
        baseline_score = _numeric(baseline_groups[baseline_index].get(TASK_MEAN_KEY))
        candidate_score = _numeric(candidate_groups[candidate_task_index].get(TASK_MEAN_KEY))
        if baseline_score is not None and candidate_score is not None:
            scored.append((baseline_index, candidate_task_index, baseline_score, candidate_score))

    if not scored:
        return FlipSummary(
            candidate_index=candidate_index,
            mode="unavailable",
            reason=f"no `{TASK_MEAN_KEY}` recorded for the overlapping tasks.",
            **counts,
        )

    def flip(
        baseline_index: int, candidate_task_index: int, baseline_score: float, candidate_score: float, direction: str
    ) -> TaskFlip:
        task_id = None
        if pairing.by_task_id:
            # One task ID per task index, which pairing by task ID checked.
            [(taskset, task_id_value, _), *_] = baseline.task_records[baseline_index]
            task_id = FlipTaskId(taskset=taskset, task_id=task_id_value)
        return TaskFlip(
            task_index=baseline_index,
            baseline_score=baseline_score,
            candidate_score=candidate_score,
            delta=candidate_score - baseline_score,
            direction=direction,  # type: ignore[arg-type]
            baseline_rewards=_per_repeat_rewards(baseline_groups[baseline_index]),
            candidate_rewards=_per_repeat_rewards(candidate_groups[candidate_task_index]),
            task_id=task_id,
        )

    if not _looks_binary([(b, c) for b, c, _, _ in scored], baseline_groups, candidate_groups):
        movers = [
            flip(baseline_index, candidate_task_index, baseline_score, candidate_score, "changed")
            for baseline_index, candidate_task_index, baseline_score, candidate_score in scored
            if candidate_score != baseline_score
        ]
        movers.sort(key=lambda item: (-abs(item.delta), item.task_index))
        movers = _cap_reward_lists(movers)
        return FlipSummary(
            candidate_index=candidate_index,
            mode="continuous",
            unchanged_count=len(scored) - len(movers),
            flips=movers,
            **counts,
        )

    flips: List[TaskFlip] = []
    tied = unchanged = 0
    for baseline_index, candidate_task_index, baseline_score, candidate_score in scored:
        direction = _flip_direction(baseline_score, candidate_score)
        if direction is None:
            if PASS_THRESHOLD in (baseline_score, candidate_score):
                tied += 1
            else:
                unchanged += 1
            continue
        flips.append(flip(baseline_index, candidate_task_index, baseline_score, candidate_score, direction))

    # Regressions first, then by how far the task moved.
    flips.sort(key=lambda item: (item.direction != "pass_to_fail", -abs(item.delta), item.task_index))
    flips = _cap_reward_lists(flips)
    pass_to_fail = sum(1 for item in flips if item.direction == "pass_to_fail")
    fail_to_pass = len(flips) - pass_to_fail
    return FlipSummary(
        candidate_index=candidate_index,
        mode="binary",
        pass_to_fail_count=pass_to_fail,
        fail_to_pass_count=fail_to_pass,
        tied_count=tied,
        unchanged_count=unchanged,
        net=fail_to_pass - pass_to_fail,
        flips=flips,
        **counts,
    )


def compare_runs(
    baseline: LoadedRun,
    candidates: Sequence[LoadedRun],
    confidence_level: float = 0.95,
    *,
    allow_no_common_metrics: bool = False,
    candidate_index_offset: int = 0,
) -> AgentComparison:
    """Build one agent's comparison block: metric rows, flips, and anything worth flagging."""
    rows = build_metric_rows(
        baseline, candidates, confidence_level=confidence_level, candidate_index_offset=candidate_index_offset
    )
    if not allow_no_common_metrics and not any(row.baseline is not None and any(row.candidates) for row in rows):
        baseline_only = sorted(row.metric for row in rows if row.baseline is not None)[:5]
        candidate_only = sorted(row.metric for row in rows if row.baseline is None)[:5]
        raise ConfigError(
            "Baseline and candidate share no metric keys, so there is nothing to compare.\n"
            f"  baseline-only (first 5): {', '.join(baseline_only) or 'none'}\n"
            f"  candidate-only (first 5): {', '.join(candidate_only) or 'none'}\n"
            "Runs collected with different --num-repeats produce different pass@k metric names."
        )

    notes: List[str] = [f"Baseline: {note}" if baseline.pooled else note for note in baseline.notes]
    for index, run in enumerate(candidates, start=candidate_index_offset):
        label = "Candidate" if len(candidates) == 1 else f"Candidate {index + 1}"
        notes.extend(f"{label}: {note}" if run.pooled else note for note in run.notes)
    repeat_counts = [run.num_repeats for run in candidates]
    if (
        not baseline.pooled
        and not any(run.pooled for run in candidates)
        and baseline.num_repeats is not None
        and any(count is not None and count != baseline.num_repeats for count in repeat_counts)
    ):
        notes.append(
            f"Repeat counts differ (baseline {baseline.num_repeats}, "
            f"candidate {', '.join(str(count) for count in repeat_counts)}). Metric names that embed k "
            "(e.g. pass@1[avg-of-k]) will not line up across the runs."
        )
    if not baseline.has_repeat_cis and not any(run.has_repeat_cis for run in candidates):
        notes.append(
            "Neither run recorded per-run cross-repeat confidence intervals, so every baseline/candidate "
            "CI cell is empty. They are written for repeat-aggregated metrics when a run has 2 or more repeats."
        )
    one_sided = [row.metric for row in rows if len(row.present_in) < 1 + len(candidates)]
    if one_sided:
        notes.append(f"{len(one_sided)} metric(s) were reported by only one of the runs.")

    return AgentComparison(
        baseline_agent=baseline.agent_name,
        candidate_agents=[run.agent_name for run in candidates],
        baseline_task_count=baseline.num_tasks,
        candidate_task_counts=[run.num_tasks for run in candidates],
        baseline_repeat_count=baseline.num_repeats,
        candidate_repeat_counts=list(repeat_counts),
        metrics=rows,
        flips=[
            build_flip_summary(baseline, run, candidate_index=index)
            for index, run in enumerate(candidates, start=candidate_index_offset)
        ],
        notes=notes,
    )
