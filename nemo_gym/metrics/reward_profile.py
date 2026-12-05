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
from __future__ import annotations

import logging
import math
import re
import statistics
import warnings
from collections import Counter, defaultdict
from copy import deepcopy
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import orjson
from pydantic import Field


# numpy, pandas and scipy are imported where profiling uses them, so that importing this module, as every agent
# server does for AggregateMetricsMixin, does not load them.
if TYPE_CHECKING:
    from pandas import DataFrame, Series
    from pandas.core.groupby.generic import DataFrameGroupBy
    from wandb import Histogram

from nemo_gym.config.config_types import AggregateMetrics, BaseNeMoGymCLIConfig
from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    ROLLOUT_ID_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    rollout_run_key,
    rollout_run_labels,
)
from nemo_gym.metrics.metrics_config import (
    ACROSS_REPEATS_MARKER,
    COMPLETION_TOKEN_METRIC_NAMES,
    PassMajorityStat,
    Stat,
)
from nemo_gym.metrics.metrics_config import (
    is_primary_metric as is_repeat_aggregatable_metric,
)


class RewardProfileConfig(BaseNeMoGymCLIConfig):
    materialized_inputs_jsonl_fpath: str = Field(
        description="The file path of the materialized inputs as output by `gym eval run`."
    )
    rollouts_jsonl_fpath: str = Field(description="The file path of the rollouts as output by `gym eval run`.")
    allow_partial_rollouts: bool = Field(
        default=False,
        description="Allow reward profiling from partial rollout outputs by dropping input rows with no completed rollouts.",
    )
    bayes_at_n: bool = Field(
        default=False,
        description="Add Bayes@N posterior moments for a complete fixed-repeat evaluation with binary rewards.",
    )


def _rollout_key(row: Dict[str, Any]) -> Tuple[int, int]:
    return row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]


class RewardProfiler:
    def compute_bayes_at_n_metrics(
        self,
        rows: List[Dict[str, Any]],
        results: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, float]]:
        """Return binary Bayes@N mean and posterior standard deviation per run.

        ``rows`` must be the full materialized-input manifest from one evaluation,
        and ``results`` must contain one measured binary reward for every scheduled
        rollout. Each task within a run must have the same positive number of trials.
        Repeated inputs must agree apart from their rollout index, ``_ng_rollout_id``
        and per-rollout RNG seed.

        Use independent generations with a fixed model, agent, environment and binary
        verifier. File contents alone cannot establish these experimental conditions.
        A repeated verification of one generation is not an independent trial.

        Each question has a Beta(successes + 1, failures + 1) posterior. The returned
        ``bayes@N/reward`` is the equal-question mean, and ``std/bayes@N/reward``
        is sqrt(sum of question variances) / number of questions, both on [0, 1].
        N in the keys is the observed trial count. No historical observations are used.

        See https://arxiv.org/abs/2510.04265, Algorithm 1, for the categorical method.
        Raises ValueError for incomplete, masked, nonbinary or inconsistent inputs.
        """
        if not rows:
            raise ValueError("Bayes@N requires a nonempty materialized-input manifest.")
        for name, records in (("materialized input", rows), ("result", results)):
            for record in records:
                for key in (TASK_INDEX_KEY_NAME, ROLLOUT_INDEX_KEY_NAME):
                    value = record.get(key)
                    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                        raise ValueError(f"Bayes@N requires a nonnegative integer {key} in every {name} row.")

        aligned = self.align_rows_and_results(rows, results)
        labels = rollout_run_labels(rows)
        outcomes: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
        inputs_by_task: Dict[Tuple[str, int], Dict[str, Any]] = {}
        seeds_by_task: Dict[Tuple[str, int], set[int]] = defaultdict(set)
        for row, result in aligned:
            run = rollout_run_key(row)
            if not isinstance(run, str) or not run:
                raise ValueError("Bayes@N requires an agent or environment-server identity for every input row.")
            task_key = (run, row[TASK_INDEX_KEY_NAME])
            if result.get("mask_sample") or result.get("_ng_failure_class") or result.get("_ng_no_persist"):
                raise ValueError(f"Bayes@N requires measured, unmasked rollouts; invalid result for {task_key}.")
            reward = result.get("reward")
            if not isinstance(reward, Real) or reward not in (0, 1):
                raise ValueError(f"Bayes@N requires finite binary rewards (0 or 1); invalid reward for {task_key}.")

            task_input = deepcopy(row)
            task_input.pop(ROLLOUT_INDEX_KEY_NAME)
            task_input.pop(ROLLOUT_ID_KEY_NAME, None)
            params = task_input.get("responses_create_params") or {}
            metadata = params.get("metadata") or {}
            if "extra_body" in metadata:
                try:
                    extra_body = orjson.loads(metadata["extra_body"])
                except (orjson.JSONDecodeError, TypeError) as error:
                    raise ValueError(f"Bayes@N requires JSON metadata.extra_body for {task_key}.") from error
                if not isinstance(extra_body, dict):
                    raise ValueError(f"Bayes@N requires object metadata.extra_body for {task_key}.")
                if "seed" in extra_body:
                    seed = extra_body.pop("seed")
                    if isinstance(seed, bool) or not isinstance(seed, int) or seed in seeds_by_task[task_key]:
                        raise ValueError(f"Bayes@N requires distinct integer RNG seeds within {task_key}.")
                    seeds_by_task[task_key].add(seed)
                metadata["extra_body"] = extra_body
            if task_key in inputs_by_task and inputs_by_task[task_key] != task_input:
                raise ValueError(
                    f"Bayes@N requires identical repeated task inputs apart from RNG seed for {task_key}."
                )
            inputs_by_task[task_key] = task_input
            outcomes[run][row[TASK_INDEX_KEY_NAME]].append(float(reward))

        metrics_by_run = {}
        for run, task_outcomes in outcomes.items():
            trial_counts = {len(values) for values in task_outcomes.values()}
            if len(trial_counts) != 1:
                raise ValueError(f"Bayes@N requires the same positive trial count for every task in run {run!r}.")
            n = trial_counts.pop()
            successes = [sum(values) for values in task_outcomes.values()]
            m = len(successes)
            mean = math.fsum((s + 1) / (n + 2) for s in successes) / m
            variance_sum = math.fsum((s + 1) * (n - s + 1) / ((n + 2) ** 2 * (n + 3)) for s in successes)
            metrics_by_run[labels[run]] = {
                f"bayes@{n}/reward": mean,
                f"{Stat.STD.prefix}bayes@{n}/reward": math.sqrt(variance_sum) / m,
            }
        return metrics_by_run

    def _index_by_rollout_key(self, rows: List[Dict[str, Any]], name: str) -> Dict[Tuple[int, int], Dict[str, Any]]:
        indexed: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for row in rows:
            key = _rollout_key(row)
            if key in indexed:
                raise ValueError(f"Duplicate {name} row for rollout key {key}")
            indexed[key] = row
        return indexed

    def align_rows_and_results(
        self,
        rows: List[Dict[str, Any]],
        results: List[Dict[str, Any]],
        allow_partial_rollouts: bool = False,
    ) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        rows_by_key = self._index_by_rollout_key(rows, "materialized input")
        results_by_key = self._index_by_rollout_key(results, "result")

        missing_results = sorted(rows_by_key.keys() - results_by_key.keys())
        missing_rows = sorted(results_by_key.keys() - rows_by_key.keys())

        if missing_rows:
            raise ValueError(
                "Rollout results contain rows with no matching materialized input rows. "
                f"Found {len(missing_rows)} extra rollout rows. Extra rollout keys: {missing_rows[:10]}"
            )

        if missing_results and not allow_partial_rollouts:
            raise ValueError(
                "Materialized input rows and rollout results do not have matching rollout keys. "
                f"Missing rollout results for {len(missing_results)} materialized input rows. "
                f"Missing rollout keys: {missing_results[:10]}.\n\n"
                "Use ++allow_partial_rollouts=True to profile completed rollouts from a partial collection."
            )

        matched_keys = rows_by_key.keys() & results_by_key.keys()
        return [(rows_by_key[key], results_by_key[key]) for key in sorted(matched_keys)]

    def profile_completion_summary(
        self,
        rows: List[Dict[str, Any]],
        results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        rows_by_key = self._index_by_rollout_key(rows, "materialized input")
        results_by_key = self._index_by_rollout_key(results, "result")
        matched_keys = rows_by_key.keys() & results_by_key.keys()

        # Fan-out dispatches the same task to several agents, and those copies share a task index.
        # Count completion per (task, agent) so one agent's missing rollouts don't hide behind
        # another's completed ones. Without fan-out each task has one agent and this reduces to
        # the plain per-task count.
        def _group_of(key: Tuple[int, int]) -> Tuple[int, Optional[str]]:
            return key[0], rollout_run_key(rows_by_key[key])

        expected_by_task = Counter(_group_of(key) for key in rows_by_key)
        completed_by_task = Counter(_group_of(key) for key in matched_keys)

        complete_input_rows = 0
        partial_input_rows = 0
        missing_input_rows = 0
        for task_idx, expected_count in expected_by_task.items():
            completed_count = completed_by_task[task_idx]
            if completed_count == expected_count:
                complete_input_rows += 1
            elif completed_count > 0:
                partial_input_rows += 1
            else:
                missing_input_rows += 1

        expected_rollout_rows = len(rows_by_key)
        completed_rollout_rows = len(matched_keys)
        completion_pct = (
            100.0 if expected_rollout_rows == 0 else 100.0 * completed_rollout_rows / expected_rollout_rows
        )

        return {
            "expected_rollout_rows": expected_rollout_rows,
            "completed_rollout_rows": completed_rollout_rows,
            "missing_rollout_rows": expected_rollout_rows - completed_rollout_rows,
            "extra_rollout_rows": len(results_by_key.keys() - rows_by_key.keys()),
            "reward_profile_completion_pct": completion_pct,
            "total_input_rows": len(expected_by_task),
            "complete_input_rows": complete_input_rows,
            "partial_input_rows": partial_input_rows,
            "missing_input_rows": missing_input_rows,
        }

    def rollout_info_from_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        task_idx, rollout_idx = _rollout_key(result)
        rollout_info: Dict[str, Any] = {
            "rollout_id": f"{task_idx}:{rollout_idx}",
            TASK_INDEX_KEY_NAME: task_idx,
            ROLLOUT_INDEX_KEY_NAME: rollout_idx,
        }

        if "reward" in result:
            rollout_info["reward"] = result.get("reward")

        usage = (result.get("response") or {}).get("usage") or {}
        for k, v in usage.items():
            if isinstance(v, bool):
                rollout_info[k] = int(v)
            elif isinstance(v, (int, float)):
                rollout_info[k] = v

        for k, v in result.items():
            if k.startswith("_") or k in {"reward", "response"}:
                continue
            if isinstance(v, bool):
                rollout_info[k] = int(v)
            elif isinstance(v, (int, float)):
                rollout_info[k] = v

        return rollout_info

    def histogram(self, data: Series) -> Optional["Histogram"]:
        import numpy as np

        # W&B doesn't accept empty histograms
        data = data.dropna()
        if data.empty:
            return

        # wandb is an optional extra (`nemo-gym[wandb]`). This stat is always dropped by
        # prepare_for_serialization before it reaches any JSON output or exporter (it exists
        # only for a wandb-native run that reads group_level_metrics/agent_metrics directly),
        # so skipping it when wandb isn't installed changes nothing observable.
        try:
            from wandb import Histogram
        except ImportError:
            # warnings.warn's default filter shows this once per (module, lineno), so it
            # doesn't spam once per column per describe_dataframe call.
            warnings.warn(
                "wandb is not installed, so the histogram/* stats are being skipped. "
                "Install with: pip install nemo-gym[wandb]",
                stacklevel=2,
            )
            return None

        minimum, maximum = float(data.min()), float(data.max())
        if not math.isfinite(minimum) or not math.isfinite(maximum) or not math.isfinite(maximum - minimum):
            logging.getLogger(__name__).warning(
                "Skipping histogram for column %r: degenerate float64 range (n=%d, min=%r, max=%r)",
                data.name,
                len(data),
                minimum,
                maximum,
            )
            return None

        try:
            return Histogram(data)
        except ValueError as error:
            if "Too many bins for data range" not in str(error):
                raise
            return Histogram(np_histogram=np.histogram(data, bins=1))

    def describe_dataframe(self, df: DataFrame) -> DataFrame:
        from pandas import DataFrame

        stat_index = [
            Stat.MEAN,
            Stat.MAX,
            Stat.MIN,
            Stat.MEDIAN,
            Stat.STD,
            Stat.HISTOGRAM,
        ]
        d: List[Series] = [
            df.mean(),
            df.max(),
            df.min(),
            df.median(),
            df.std(),
            df.apply(self.histogram, axis=0),
        ]  # type: ignore

        # Std is nore interpretable using 0 rather than NaN for no std
        if d[4].isna().all():
            not_na_columns = df.columns[df.notna().all()]
            d[4][not_na_columns] = d[4][not_na_columns].fillna(0)

        # We use future_stack=True due to:
        # FutureWarning: The previous implementation of stack is deprecated and will be removed in a future version of pandas. See the What's New notes for pandas 2.1.0 for details. Specify future_stack=True to adopt the new implementation and silence this warning.
        # Critically here, we need to return a valid result for all rows even if one row is null
        # dropna must be unspecified with future_stack=True as the new implementation does not introduce rows of NA values. This argument will be removed in a future version of pandas.
        return DataFrame(d, index=stat_index).stack(future_stack=True)

    def calculate_metrics_single_df(self, grouped_df: DataFrameGroupBy) -> List[Dict[str, Any]]:
        from pandas import notna

        grouped_metrics_df: DataFrame = grouped_df.apply(self.describe_dataframe, include_groups=False)
        grouped_metrics_df.columns = grouped_metrics_df.columns.map("/".join)
        grouped_metrics_df: DataFrame = grouped_metrics_df.reset_index()
        grouped_metrics = grouped_metrics_df.to_dict("records")

        # Filter for None in the result
        return [
            {k: v for k, v in group_metrics.items() if v is not None and notna(v)} for group_metrics in grouped_metrics
        ]

    def _confidence_interval(
        self, mean: float, sem: float, n: int, confidence: float = 0.95
    ) -> Optional[Tuple[float, float]]:
        """Return (ci_low, ci_high) t-interval at the given confidence level, or None when n <= 1."""
        from scipy import stats

        if n <= 1:
            return None
        if sem == 0:
            warnings.warn(
                f"Standard error is 0 (all {n} values are identical) -- confidence interval "
                "collapses to a single point rather than being computed.",
                stacklevel=2,
            )
            return mean, mean
        ci_low, ci_high = stats.t.interval(confidence, df=n - 1, loc=mean, scale=sem)
        return float(ci_low), float(ci_high)

    def _compute_repeat_level_metrics(self, df: DataFrame) -> List[Dict[str, Any]]:
        """Per-agent, per-rollout-index summary stats across all tasks.

        Only produced for agents that have more than one rollout index — agents with a
        single rollout contribute nothing to a repeat-level comparison and are skipped.
        If no agent qualifies, returns an empty list.
        """
        numeric_cols = df.select_dtypes(include="number").columns.difference(
            [TASK_INDEX_KEY_NAME, ROLLOUT_INDEX_KEY_NAME]
        )

        rollout_counts_by_agent = df.groupby("agent_name")[ROLLOUT_INDEX_KEY_NAME].nunique()
        multi_rollout_agents = set(rollout_counts_by_agent[rollout_counts_by_agent > 1].index)
        if not multi_rollout_agents:
            return []

        df = df[df["agent_name"].isin(multi_rollout_agents)]
        total_tasks_by_agent = df.groupby("agent_name")[TASK_INDEX_KEY_NAME].nunique()

        repeat_metrics = []
        for (agent_name, rollout_idx), group in df.groupby(["agent_name", ROLLOUT_INDEX_KEY_NAME]):
            present_tasks = int(group[TASK_INDEX_KEY_NAME].nunique())
            total_tasks = int(total_tasks_by_agent[agent_name])
            entry: Dict[str, Any] = {
                AGENT_REF_KEY_NAME: {"name": agent_name},
                ROLLOUT_INDEX_KEY_NAME: int(rollout_idx),
                "sample_count": present_tasks,
                "missing_count": total_tasks - present_tasks,
            }
            for col in numeric_cols:
                col_data = group[col].dropna()
                n = len(col_data)
                if n == 0:
                    continue
                mean = float(col_data.mean())
                std = float(col_data.std(ddof=1)) if n > 1 else 0.0
                sem = std / n**0.5
                entry.update(
                    {
                        f"{Stat.MEAN.prefix}{col}": mean,
                        f"{Stat.MEDIAN.prefix}{col}": float(col_data.median()),
                        f"{Stat.STD.prefix}{col}": std,
                        f"{Stat.SEM.prefix}{col}": sem,
                        f"{Stat.MIN.prefix}{col}": float(col_data.min()),
                        f"{Stat.MAX.prefix}{col}": float(col_data.max()),
                        f"{Stat.P25.prefix}{col}": float(col_data.quantile(0.25)),
                        f"{Stat.P75.prefix}{col}": float(col_data.quantile(0.75)),
                    }
                )
                if ci := self._confidence_interval(mean, sem, n):
                    entry[f"{Stat.CI_LOW_95.prefix}{col}"], entry[f"{Stat.CI_HIGH_95.prefix}{col}"] = ci
            repeat_metrics.append(entry)

        incomplete_repeats = [entry for entry in repeat_metrics if entry["missing_count"] > 0]
        if incomplete_repeats:
            warnings.warn(
                f"{len(incomplete_repeats)} repeat(s) are missing rollouts for some tasks "
                f"(e.g. agent={incomplete_repeats[0][AGENT_REF_KEY_NAME]['name']!r}, "
                f"{ROLLOUT_INDEX_KEY_NAME}={incomplete_repeats[0][ROLLOUT_INDEX_KEY_NAME]}, "
                f"missing_count={incomplete_repeats[0]['missing_count']}). "
                "repeat_level_metrics statistics were computed from unequal sample sizes across "
                "repeats and may not be directly comparable, and agent_level_metrics may be biased "
                "toward whichever tasks happened to complete. Consider obtaining the missing rollouts "
                "before drawing conclusions from these metrics.",
                stacklevel=2,
            )

        return repeat_metrics

    def _aggregate_repeat_level_metrics(
        self,
        repeat_level_metrics: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Aggregate per-repeat estimates (e.g. mean/reward) across repeats, per agent.

        Treats each repeat's stat as one observation and reports the statistics across
        repeats. Existing summaries and uncertainty estimates are retained in the input
        rows but excluded here to avoid calculating statistics over statistics.
        """
        from pandas import DataFrame

        if not repeat_level_metrics:
            return []

        df = DataFrame.from_records(repeat_level_metrics)
        df["agent_name"] = df[AGENT_REF_KEY_NAME].apply(lambda ref: ref["name"])
        numeric_cols = [
            col for col in df.select_dtypes(include="number").columns if is_repeat_aggregatable_metric(col)
        ]

        aggregated_metrics = []
        for agent_name, group in df.groupby("agent_name"):
            entry: Dict[str, Any] = {AGENT_REF_KEY_NAME: {"name": agent_name}}
            for col in numeric_cols:
                col_data = group[col].dropna()
                n = len(col_data)
                if n == 0:
                    continue
                mean = float(col_data.mean())
                std = float(col_data.std(ddof=1)) if n > 1 else 0.0
                se = std / n**0.5
                entry[f"{Stat.MEAN.across_repeats_prefix}{col}"] = mean
                entry[f"{Stat.MEDIAN.across_repeats_prefix}{col}"] = float(col_data.median())
                entry[f"{Stat.STD.across_repeats_prefix}{col}"] = std
                entry[f"{Stat.MIN.across_repeats_prefix}{col}"] = float(col_data.min())
                entry[f"{Stat.MAX.across_repeats_prefix}{col}"] = float(col_data.max())
                entry[f"{Stat.SE.across_repeats_prefix}{col}"] = se
                if ci := self._confidence_interval(mean, se, n):
                    (
                        entry[f"{Stat.CI_LOW_95.across_repeats_prefix}{col}"],
                        entry[f"{Stat.CI_HIGH_95.across_repeats_prefix}{col}"],
                    ) = ci
            aggregated_metrics.append(entry)
        return aggregated_metrics

    def _append_repeat_level_aggregates_to_agent_level_metrics(
        self, agent_level_metrics: List[Dict[str, Any]], repeat_level_metrics: List[Dict[str, Any]]
    ) -> None:
        repeat_level_aggregates_by_agent = {
            entry[AGENT_REF_KEY_NAME]["name"]: entry
            for entry in self._aggregate_repeat_level_metrics(repeat_level_metrics)
        }
        for agent_metrics in agent_level_metrics:
            aggregate = repeat_level_aggregates_by_agent.get(agent_metrics[AGENT_REF_KEY_NAME]["name"])
            if aggregate is not None:
                agent_metrics.update({k: v for k, v in aggregate.items() if k != AGENT_REF_KEY_NAME})

    def profile_from_data(
        self,
        rows: List[Dict[str, Any]],
        results: List[Dict[str, Any]],
        allow_partial_rollouts: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        from pandas import DataFrame

        aligned_rows_and_results = self.align_rows_and_results(
            rows, results, allow_partial_rollouts=allow_partial_rollouts
        )

        # Under fan-out the same task index appears once per agent. Profile those copies as
        # separate groups — one per (task, agent) — so each harness keeps its own reward/length
        # stats. Runs where every task has a single agent keep the plain per-task grouping and
        # byte-identical output.
        # Tolerate rows without an agent_ref exactly as before: only matched rows ever required
        # one, so the detection must not introduce a new failure on unmatched (partial) rows.
        # Group by what ran each rollout, named the way aggregate metrics name it. Each label names
        # exactly one Environment Server, so two servers that front one agent stay separate.
        labels = rollout_run_labels(rows)

        def _agent_name(row: Dict[str, Any]) -> Optional[str]:
            return labels.get(rollout_run_key(row))

        per_agent = len({(row[TASK_INDEX_KEY_NAME], _agent_name(row)) for row in rows}) > len(
            {row[TASK_INDEX_KEY_NAME] for row in rows}
        )

        def _group_key(row: Dict[str, Any]) -> Any:
            if per_agent:
                return row[TASK_INDEX_KEY_NAME], _agent_name(row)
            return row[TASK_INDEX_KEY_NAME]

        filtered_results: List[Dict] = []
        task_idx_to_row: Dict[Any, Dict] = dict()
        task_idx_to_rollout_infos: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
        expected_rollouts_by_task = Counter(_group_key(row) for row in rows)
        for row, result in aligned_rows_and_results:
            task_idx, rollout_idx = _rollout_key(row)
            task_idx_to_rollout_infos[_group_key(row)].append(self.rollout_info_from_result(result))

            # Add additional helpful information
            result = result | ((result.get("response") or {}).get("usage") or {})

            # agent_name is a temporary column used for aggregations below
            numeric_result = {
                "agent_name": _agent_name(row),
                TASK_INDEX_KEY_NAME: task_idx,
                ROLLOUT_INDEX_KEY_NAME: rollout_idx,
            }
            for k, v in result.items():
                if k.startswith("_"):
                    continue
                if isinstance(v, bool):
                    numeric_result[k] = int(v)
                elif isinstance(v, (int, float)):
                    numeric_result[k] = v

            filtered_results.append(numeric_result)
            task_idx_to_row.setdefault(_group_key(row), row)

        if not filtered_results:
            return [], [], []

        df = DataFrame.from_records(filtered_results)

        if per_agent:
            group_level_df = df.drop(columns=[ROLLOUT_INDEX_KEY_NAME]).groupby([TASK_INDEX_KEY_NAME, "agent_name"])
        else:
            group_level_df = df.drop(columns=[ROLLOUT_INDEX_KEY_NAME, "agent_name"]).groupby(TASK_INDEX_KEY_NAME)
        group_level_metrics = self.calculate_metrics_single_df(group_level_df)
        for group_metrics in group_level_metrics:
            if per_agent:
                group_metrics[AGENT_REF_KEY_NAME] = {"name": group_metrics.pop("agent_name")}
                group_key = (group_metrics[TASK_INDEX_KEY_NAME], group_metrics[AGENT_REF_KEY_NAME]["name"])
            else:
                group_key = group_metrics[TASK_INDEX_KEY_NAME]
            row = task_idx_to_row[group_key]

            row = row.copy()
            row.pop(TASK_INDEX_KEY_NAME)
            row.pop(ROLLOUT_INDEX_KEY_NAME)

            group_metrics["sample"] = row
            num_rollouts = len(task_idx_to_rollout_infos[group_key])
            expected_num_rollouts = expected_rollouts_by_task[group_key]
            group_metrics["num_rollouts"] = num_rollouts
            group_metrics["expected_num_rollouts"] = expected_num_rollouts
            group_metrics["missing_num_rollouts"] = expected_num_rollouts - num_rollouts
            group_metrics["reward_profile_completion_pct"] = (
                100.0 if expected_num_rollouts == 0 else 100.0 * num_rollouts / expected_num_rollouts
            )
            group_metrics["rollout_infos"] = sorted(
                task_idx_to_rollout_infos[group_key],
                key=lambda r: r[ROLLOUT_INDEX_KEY_NAME],
            )

        # A task none of whose rollouts was saved still gets its row, so the per-task report names it rather than
        # dropping it. It carries only counts: the agent and repeat statistics below come from the saved rollouts.
        profiled = set(task_idx_to_rollout_infos)
        for group_key, expected_num_rollouts in expected_rollouts_by_task.items():
            if group_key in profiled:
                continue
            task_idx, agent_name = group_key if per_agent else (group_key, None)
            missing_group: Dict[str, Any] = {TASK_INDEX_KEY_NAME: task_idx}
            if per_agent:
                missing_group[AGENT_REF_KEY_NAME] = {"name": agent_name}
            missing_group |= {
                "num_rollouts": 0,
                "expected_num_rollouts": expected_num_rollouts,
                "missing_num_rollouts": expected_num_rollouts,
                "reward_profile_completion_pct": 0.0,
            }
            group_level_metrics.append(missing_group)
        group_level_metrics.sort(
            key=lambda group: (group[TASK_INDEX_KEY_NAME], (group.get(AGENT_REF_KEY_NAME) or {}).get("name") or "")
        )

        agent_level_df = df.drop(columns=[ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME]).groupby("agent_name")
        agent_level_metrics = self.calculate_metrics_single_df(agent_level_df)
        for agent_metrics in agent_level_metrics:
            agent_metrics[AGENT_REF_KEY_NAME] = {"name": agent_metrics.pop("agent_name")}

        repeat_level_metrics = self._compute_repeat_level_metrics(df)
        self._append_repeat_level_aggregates_to_agent_level_metrics(agent_level_metrics, repeat_level_metrics)

        return group_level_metrics, agent_level_metrics, repeat_level_metrics

    def prepare_for_serialization(self, metrics: List[Dict]) -> List[Dict]:
        """
        Non-destructively cleans metrics output by RewardProfiler for downstream serialization.
        """
        results = []
        for row in metrics:
            row = row.copy()
            for key in list(row):
                if key.startswith(Stat.HISTOGRAM):
                    row.pop(key)

            results.append(row)

        return results

    def write_to_disk(
        self,
        group_level_metrics: List[Dict[str, Any]],
        agent_level_metrics: List[Dict[str, Any]],
        repeat_level_metrics: List[Dict[str, Any]],
        base_output_fpath: Path,
    ) -> Tuple[Path, Path, Path]:
        reward_profiling_fpath = base_output_fpath.with_stem(base_output_fpath.stem + "_reward_profiling").with_suffix(
            ".jsonl"
        )
        with reward_profiling_fpath.open("wb") as f:
            for row in self.prepare_for_serialization(group_level_metrics):
                f.write(orjson.dumps(row) + b"\n")

        agent_level_metrics_fpath = base_output_fpath.with_stem(base_output_fpath.stem + "_agent_metrics").with_suffix(
            ".json"
        )
        agent_level_metrics_fpath.write_bytes(orjson.dumps(self.prepare_for_serialization(agent_level_metrics)))

        repeat_level_metrics_fpath = base_output_fpath.with_stem(
            base_output_fpath.stem + "_repeat_level_metrics"
        ).with_suffix(".json")
        repeat_level_metrics_fpath.write_bytes(orjson.dumps(self.prepare_for_serialization(repeat_level_metrics)))

        return reward_profiling_fpath, agent_level_metrics_fpath, repeat_level_metrics_fpath


def compute_pass_majority_metrics(
    tasks: List[List[Dict[str, Any]]],
    score_fn: Optional[Any] = None,
    answer_key: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[List[Dict[str, float]]], List[str], int]:
    """Compute pass@k, majority@k, no_answer, and variance statistics from grouped task results.

    Shared utility for any resource server's compute_metrics() override.

    Args:
        tasks: tasks[i] is a list of rollout dicts for task i.
        score_fn: Callable(result_dict) -> Dict[str, float|bool] returning named scores.
            Defaults to ``lambda r: {"accuracy": r["reward"]}``.
        answer_key: Field name for extracted answer (enables majority@k and no_answer).
            If None, majority@k and no_answer are skipped.

    Returns:
        Metrics, all_score_dicts, score_names, max_k
        Flat dict of metrics keyed as ``{agg_mode}/{score_name}``:
        - ``pass@{k}/{name}``: combinatorial pass@k (binary) or max-of-k (continuous)
        - ``pass@1[avg-of-{k}]/{name}``: mean score across first k rollouts, averaged across tasks
        - ``majority@{k}/{name}``: majority-vote accuracy (only if answer_key is set)
        - ``pass@{k}/no_answer``, ``majority@{k}/no_answer``: fraction with no extracted answer
        - ``pass@1[avg-of-{k}]/{name}/std_dev_across_runs``, ``…/std_err_across_runs``: variance stats

        All accuracy values are percentages (0-100).
    """

    if not tasks:
        return {}, [], [], 0

    if score_fn is None:
        score_fn = lambda r: {"accuracy": r["reward"]}  # noqa: E731

    max_k = max(len(rollouts) for rollouts in tasks)
    metrics: Dict[str, Any] = {}

    # Extract per-task score dicts and answers.
    # When answer_key is set, inject "no_answer" as a binary score so it gets
    # the same pass@k / majority@k / variance treatment as every other score.
    all_score_dicts: List[List[Dict[str, float]]] = []
    all_answers: List[List[Optional[str]]] = []
    for rollouts in tasks:
        task_scores = []
        task_answers = []
        for r in rollouts:
            raw = score_fn(r)
            scores = {k: (int(v) if isinstance(v, bool) else v) for k, v in raw.items()}
            if answer_key is not None:
                answer = r.get(answer_key)
                task_answers.append(answer)
                scores["no_answer"] = 1 if answer is None else 0
            task_scores.append(scores)
        all_score_dicts.append(task_scores)
        if answer_key is not None:
            all_answers.append(task_answers)

    # Collect score names
    score_names = sorted({name for task_scores in all_score_dicts for s in task_scores for name in s})

    for k in range(1, max_k + 1):
        for name in score_names:
            # --- pass@k ---
            pass_values = []
            for task_scores in all_score_dicts:
                vals = [s.get(name) for s in task_scores if name in s]
                if not vals or k > len(vals):
                    continue
                is_binary = all(v in (0, 1, 0.0, 1.0) for v in vals)
                if is_binary:
                    n_total = len(vals)
                    n_incorrect = sum(1 for v in vals if not v)
                    if n_incorrect < k:
                        pass_values.append(1.0)
                    else:
                        pass_values.append(1.0 - math.comb(n_incorrect, k) / math.comb(n_total, k))
                else:
                    pass_values.append(max(vals[:k]))

            if pass_values:
                metrics[f"pass@{k}/{name}"] = 100.0 * sum(pass_values) / len(pass_values)

            # --- pass@1[avg-of-k] ---
            avg_values = []
            for task_scores in all_score_dicts:
                vals = [s.get(name) for s in task_scores[:k] if name in s]
                if vals:
                    avg_values.append(sum(vals) / len(vals))

            if avg_values:
                metrics[f"pass@1[avg-of-{k}]/{name}"] = 100.0 * sum(avg_values) / len(avg_values)

            # --- majority@k ---
            if answer_key is not None:
                majority_values = []
                for task_scores, task_answers in zip(all_score_dicts, all_answers):
                    valid = [
                        (a, s.get(name))
                        for a, s in zip(task_answers[:k], task_scores[:k])
                        if a is not None and name in s
                    ]
                    if not valid:
                        # No answer to vote on: the task is wrong for every score,
                        # but it is exactly what majority@k/no_answer counts.
                        majority_values.append(1 if name == "no_answer" else 0)
                        continue
                    counter = Counter(valid)
                    max_count = counter.most_common(1)[0][1]
                    tied = [(a, s) for (a, s), c in counter.items() if c == max_count]
                    majority_values.append(sum(s for _, s in tied) / len(tied))

                if majority_values:
                    metrics[f"majority@{k}/{name}"] = 100.0 * sum(majority_values) / len(majority_values)

    # --- per_sample_aggregate and variance statistics ---
    # per_sample_aggregate[score_name][i] = pass@1 using only rollout i across all tasks
    per_sample_agg: Dict[str, List[float]] = {name: [] for name in score_names}

    for run_idx in range(max_k):
        for name in score_names:
            run_scores = [
                task_scores[run_idx].get(name)
                for task_scores in all_score_dicts
                if run_idx < len(task_scores) and name in task_scores[run_idx]
            ]
            if run_scores:
                per_sample_agg[name].append(100.0 * sum(run_scores) / len(run_scores))

    # Remove empty entries
    per_sample_agg = {k: v for k, v in per_sample_agg.items() if v}
    metrics["per_sample_aggregate"] = per_sample_agg

    # Variance statistics for pass@1[avg-of-k]
    if max_k > 1:
        for k in range(2, max_k + 1):
            for name in score_names:
                run_averages = per_sample_agg.get(name, [])[:k]
                if len(run_averages) >= 2:
                    mean_val = sum(run_averages) / len(run_averages)
                    variance = sum((x - mean_val) ** 2 for x in run_averages) / (len(run_averages) - 1)
                    std_dev = math.sqrt(variance)
                    std_err = std_dev / math.sqrt(len(run_averages))
                    metrics[f"pass@1[avg-of-{k}]/{name}{PassMajorityStat.STD_DEV_ACROSS_RUNS.suffix}"] = std_dev
                    metrics[f"pass@1[avg-of-{k}]/{name}{PassMajorityStat.STD_ERR_ACROSS_RUNS.suffix}"] = std_err

    return metrics, all_score_dicts, score_names, max_k


def add_avg_sample_std_dev(
    metrics: Dict[str, Any],
    all_score_dicts: List[List[Dict[str, float]]],
    score_names: list,
    max_k: int,
) -> None:
    """Add avg_sample_std_dev statistics to an existing metrics dict.

    Computes the average of per-task standard deviations across k rollouts — a measure of
    within-task variance that complements the across-run variance (std_dev_across_runs).

    Modifies ``metrics`` in place.
    """
    if max_k <= 1:
        return

    for k in range(2, max_k + 1):
        for name in score_names:
            sample_std_devs = []
            for task_scores in all_score_dicts:
                vals = [s.get(name) for s in task_scores[:k] if name in s]
                if len(vals) >= 2:
                    task_mean = sum(vals) / len(vals)
                    task_var = sum((v - task_mean) ** 2 for v in vals) / (len(vals) - 1)
                    sample_std_devs.append(math.sqrt(task_var))
            if sample_std_devs:
                metrics[f"pass@1[avg-of-{k}]/{name}{PassMajorityStat.AVG_SAMPLE_STD_DEV.suffix}"] = sum(
                    sample_std_devs
                ) / len(sample_std_devs)


def compute_subset_metrics(
    tasks: List[List[Dict[str, Any]]],
    subset_key: str,
    score_fn: Optional[Any] = None,
    answer_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Group tasks by a field and compute pass@k metrics per subset.

    Returns flat dict with subset-prefixed keys, e.g. ``"easy/pass@1/accuracy"``.
    Skips the ``per_sample_aggregate`` key from each subset's metrics.

    Args:
        tasks: tasks[i] is a list of rollout dicts for task i.
        subset_key: Field name in rollout dicts to group by (e.g. ``"difficulty"``).
        score_fn: Passed through to ``compute_pass_majority_metrics``.
        answer_key: Passed through to ``compute_pass_majority_metrics``.
    """
    subsets: Dict[str, List[List[Dict[str, Any]]]] = {}
    for task_rollouts in tasks:
        # The first rollout that has it: a row counted as zero for a rollout that never ran can
        # come first in its task and lack the fields its verifier would have computed.
        value = next((rollout[subset_key] for rollout in task_rollouts if rollout.get(subset_key)), None)
        if value:
            subsets.setdefault(value, []).append(task_rollouts)

    metrics: Dict[str, Any] = {}
    for subset_name, subset_tasks in subsets.items():
        subset_metrics, _, _, _ = compute_pass_majority_metrics(subset_tasks, score_fn=score_fn, answer_key=answer_key)
        for key, value in subset_metrics.items():
            if key == "per_sample_aggregate":
                continue
            metrics[f"{subset_name}/{key}"] = value

    return metrics


def highest_k_metrics(
    agent_metrics: Dict[str, Any],
    pattern: str,
    score_names: Optional[List[str]] = None,
    exclude_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Select the highest-k entries matching a metric pattern.

    Finds all keys matching ``pattern`` (with ``{k}`` as the k placeholder), determines the
    highest k value, and returns all entries at that k.

    Args:
        agent_metrics: Full agent metrics dict.
        pattern: Pattern with ``{k}`` placeholder, e.g. ``"pass@{k}"`` or ``"pass@1[avg-of-{k}]"``.
        score_names: If provided, only return entries whose score name (after the last ``/``)
            is in this list. Stat suffixes (std_dev, std_err, avg_sample) are always excluded.
        exclude_names: Score names to exclude (e.g. ``["no_answer"]``). Applied after score_names.

    Returns:
        Dict of matching metrics at the highest k, e.g. ``{"pass@32/accuracy": 95.0}``.

    Example::

        # Get highest-k pass@k for accuracy only
        highest_k_metrics(am, "pass@{k}", score_names=["accuracy"])
        # → {"pass@32/accuracy": 95.0}

        # Get highest-k pass@1[avg-of-k] for all scores except no_answer, without stats
        highest_k_metrics(am, "pass@1[avg-of-{k}]", exclude_names=["no_answer"])
        # → {"pass@1[avg-of-32]/accuracy": 94.5, "pass@1[avg-of-32]/symbolic_accuracy": 93.2}
    """
    stat_suffixes = {
        PassMajorityStat.STD_DEV_ACROSS_RUNS,
        PassMajorityStat.STD_ERR_ACROSS_RUNS,
        PassMajorityStat.AVG_SAMPLE_STD_DEV,
    }

    # Build regex from pattern: "pass@{k}" → r"^pass@(\d+)/(.+)$"
    escaped = re.escape(pattern).replace(r"\{k\}", r"(\d+)")
    regex = re.compile(f"^{escaped}/(.+)$")

    # Find all matching keys and their k values
    matches = []
    for key in agent_metrics:
        m = regex.match(key)
        if not m:
            continue
        k_val = int(m.group(1))
        score_name = m.group(2)

        # Skip stat suffixes
        if any(score_name.endswith(s) for s in stat_suffixes):
            continue

        if score_names is not None and score_name not in score_names:
            continue
        if exclude_names is not None and score_name in exclude_names:
            continue

        matches.append((k_val, key))

    if not matches:
        return {}

    max_k = max(k for k, _ in matches)
    return {key: agent_metrics[key] for k, key in matches if k == max_k}


class AggregateMetricsMixin:
    """Mixin providing full-run, per-repeat, and key-metric aggregation hooks.

    Inherited by both SimpleResourcesServer and SimpleResponsesAPIAgent so that
    benchmark-specific metric logic can live on either server type.
    """

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Override to compute custom metrics from all verify responses.

        Receives verify responses grouped by task: tasks[i] is a list of rollout
        dicts for task i. Each dict has at minimum reward, plus any custom fields
        from the verify response (e.g. symbolic_correct, judgement-gen-base). This
        hook is called once for the full dataset.

        Use for metrics that need the full dataset at once:
        - Confidence intervals (ArenaMetrics)
        - Cross-task statistics (std_dev_across_runs)
        - pass@k with proper combinatorial computation

        The returned dict is merged into agent_metrics.
        Default: empty dict (no additional metrics).
        """
        return {}

    def compute_repeat_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Override to compute custom metrics independently for one repeat.

        Returned names replace matching generic repeat metrics. A metric is summarized
        only when it is finite for every scored repeat and its full-run value, if any, is finite.
        """
        return {}

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Override to select headline metrics for this benchmark.

        Default: all mean/* entries from agent_metrics.
        """
        return {k: v for k, v in agent_metrics.items() if k.startswith(Stat.MEAN.prefix)}


# The field name on `BaseVerifyResponse`. Kept as a literal so this module does not have
# to import the server module it is imported by.
MASK_SAMPLE_FIELD = "mask_sample"


def _partition_on_mask(
    verify_responses: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split into the samples whose reward is a valid measurement, and the rest."""
    scored, masked = [], []
    for vr in verify_responses:
        (masked if vr.get(MASK_SAMPLE_FIELD) else scored).append(vr)
    return scored, masked


def _rollout_key(row: Dict[str, Any]) -> Tuple[Any, Any]:
    return row.get(TASK_INDEX_KEY_NAME, 0), row.get(ROLLOUT_INDEX_KEY_NAME, 0)


def select_measured(
    rows: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Narrow a rollout set to what quality metrics may be computed from.

    Both the aggregation path and ``gym eval profile`` go through here, so the same saved
    rollouts produce the same quality numbers whichever view you look at.

    Three things happen. Masked samples leave the quality set, because their reward is not
    a measurement of the evaluated system. The flag itself is stripped from what remains:
    it is a flag, not a measurement, and the profiler would otherwise coerce it to an int
    and publish `mean/mask_sample` alongside real metrics. And the input rows of exactly
    those masked results are dropped with them, so the two stay aligned -- a masked rollout
    is absent from the quality set but was never missing from the collection, and must not
    be reported as an incomplete run or require ``allow_partial_rollouts`` to profile.

    Only the masked pairs are removed, never "keep what was scored": a row whose result is
    genuinely missing has to survive into the quality set so alignment still reports the
    collection as partial. This function narrows what is measured; it does not decide
    whether the collection was complete, and callers that enforce completeness must
    validate the original rows and results before calling it.

    Masked rows are returned rather than discarded: completion and coverage accounting
    still has to see them.
    """
    scored, masked = _partition_on_mask(results)
    coverage = _coverage_metrics(results, scored, masked)
    measured_results = [{k: v for k, v in vr.items() if k != MASK_SAMPLE_FIELD} for vr in scored]

    if not masked:
        return rows, measured_results, masked, coverage

    masked_keys = {_rollout_key(vr) for vr in masked}
    measured_rows = [row for row in rows if _rollout_key(row) not in masked_keys]
    return measured_rows, measured_results, masked, coverage


def coverage_by_agent(
    rows: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Coverage for each agent, computed from that agent's own records.

    A run-wide coverage block copied onto every agent tells each of them how much *the run*
    masked, which reads as that agent's own loss. An agent that masked nothing would carry
    another agent's count.

    Agents are keyed by name; an agent whose every result was masked still gets an entry,
    so a caller can keep reporting it after the quality metrics drop it.
    """
    agent_of_key = {
        _rollout_key(row): (row.get("agent_ref") or {}).get("name")
        for row in rows
        if (row.get("agent_ref") or {}).get("name") is not None
    }

    per_agent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for vr in results:
        name = agent_of_key.get(_rollout_key(vr))
        if name is not None:
            per_agent[name].append(vr)

    coverage: Dict[str, Dict[str, Any]] = {}
    for name, records in per_agent.items():
        scored, masked = _partition_on_mask(records)
        agent_coverage = _coverage_metrics(records, scored, masked)
        if agent_coverage:
            coverage[name] = agent_coverage
    return coverage


def _coverage_metrics(
    all_responses: List[Dict[str, Any]],
    scored: List[Dict[str, Any]],
    masked: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """How much of the run the quality metrics above were actually computed from.

    Empty when nothing was masked, so a run that reports no masking publishes exactly the
    keys it published before.
    """
    if not masked:
        return {}
    tasks_total = {vr.get(TASK_INDEX_KEY_NAME, 0) for vr in all_responses}
    tasks_measured = {vr.get(TASK_INDEX_KEY_NAME, 0) for vr in scored}
    return {
        # Deliberately not `coverage/scored`: collection already exports that for how many
        # rollouts reached the score at all (#2883). These say how many of those the score
        # was actually computed from, which is smaller as soon as an environment masks.
        "coverage/measured_rollouts": len(scored),
        "coverage/masked_rollouts": len(masked),
        "coverage/measured_tasks": len(tasks_measured),
        "coverage/fully_masked_tasks": len(tasks_total - tasks_measured),
    }


def _group_by_task(verify_responses: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group verify responses by task index, returning a list of per-task rollout lists."""
    groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for vr in verify_responses:
        groups[vr.get(TASK_INDEX_KEY_NAME, 0)].append(vr)
    return [groups[k] for k in sorted(groups)]


def _stat(values: List[float], stat: str) -> float:
    from pandas import Series

    if stat == Stat.MEAN:
        return statistics.fmean(values)
    if stat == Stat.MEDIAN:
        return statistics.median(values)
    if stat == "total":
        return sum(values)
    if stat == Stat.STD:
        return statistics.pstdev(values)
    if stat == Stat.MIN:
        return min(values)
    if stat == Stat.MAX:
        return max(values)
    if stat.startswith("p"):
        # Series.quantile() default (linear interpolation) matches numpy.percentile's default
        # and, unlike statistics.quantiles, handles a single-value series with no special-casing.
        return float(Series(values).quantile(int(stat[1:]) / 100))
    raise ValueError(f"Unknown stat {stat!r}")


# Per-rollout ng_perf token fields, each summarized with the same mean/median/total stats
# (simpler than RFC R3's literal per-field list, which asymmetrically omits median/total for
# some fields). Result keys are f"{stat}_{field}" except total_latency_ms, which uses
# total_latency_{stat}_ms -- see the dedicated block in compute_perf_summary.
_PERF_SUMMARY_TOKEN_FIELDS: Tuple[str, ...] = (
    "prompt_tokens",
    "cached_prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
)
_PERF_SUMMARY_TOKEN_STATS: Tuple[str, ...] = (Stat.MEAN, Stat.MEDIAN, "total")
_PERF_SUMMARY_NUM_TURNS_STATS: Tuple[str, ...] = (
    Stat.MEAN,
    Stat.MEDIAN,
    Stat.STD,
    Stat.MIN,
    "p90",
    Stat.MAX,
)
_PERF_SUMMARY_LATENCY_STATS: Tuple[str, ...] = ("p50", "p90", "p99", Stat.MEAN)


def compute_perf_summary(ng_perf_records: List[Dict[str, Any]], total_rollouts: int) -> Optional[Dict[str, Any]]:
    """Aggregate per-rollout ``ng_perf`` dicts into the ``perf_summary`` block (RFC R3).

    ``total_rollouts`` is the full rollout count for this batch, including rollouts that never
    produced ``ng_perf`` at all -- the denominator for ``overall_observability_coverage`` and
    ``token_observability_coverage``.

    Returns ``None`` when there are no rollouts at all, or when none of them carried ``ng_perf``
    (observability off for the whole run, or on but nothing was collected) -- perf_summary is
    absent rather than present with a 0.0 coverage either way; a coverage value, when present, is
    always > 0. Every other stat is included only when at least one rollout reported the
    underlying field (a provider that never reports cache usage yields no
    ``mean_cached_prompt_tokens``, for example).
    """
    if total_rollouts <= 0 or not ng_perf_records:
        return None

    def _values(key: str) -> List[float]:
        return [record[key] for record in ng_perf_records if isinstance(record.get(key), (int, float))]

    summary: Dict[str, Any] = {
        "overall_observability_coverage": len(ng_perf_records) / total_rollouts,
        "token_observability_coverage": sum(
            1
            for record in ng_perf_records
            if isinstance(record.get("token_observability_coverage"), (int, float))
            and record["token_observability_coverage"] > 0
        )
        / total_rollouts,
    }

    for field in _PERF_SUMMARY_TOKEN_FIELDS:
        values = _values(field)
        if not values:
            continue
        for stat in _PERF_SUMMARY_TOKEN_STATS:
            summary[f"{stat}_{field}"] = _stat(values, stat)

    num_turns_values = _values("num_turns")
    if num_turns_values:
        for stat in _PERF_SUMMARY_NUM_TURNS_STATS:
            summary[f"{stat}_num_turns"] = _stat(num_turns_values, stat)

    # Per-rollout ratio, then distribution of that ratio across rollouts.
    tokens_per_turn = [
        record["completion_tokens"] / record["num_turns"]
        for record in ng_perf_records
        if isinstance(record.get("completion_tokens"), (int, float))
        and isinstance(record.get("num_turns"), (int, float))
        and record["num_turns"] > 0
    ]
    if tokens_per_turn:
        summary["mean_tokens_per_turn"] = _stat(tokens_per_turn, Stat.MEAN)
        summary["median_tokens_per_turn"] = _stat(tokens_per_turn, Stat.MEDIAN)

    latency_values = _values("total_latency_ms")
    if latency_values:
        for stat in _PERF_SUMMARY_LATENCY_STATS:
            summary[f"total_latency_{stat}_ms"] = _stat(latency_values, stat)

    return summary


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _add_custom_repeat_metrics(
    profiler: RewardProfiler,
    verify_responses: List[Dict[str, Any]],
    repeat_level_metrics: List[Dict[str, Any]],
    agent_metrics: Dict[str, Any],
    custom_metrics: Dict[str, Any],
    compute_repeat_metrics_fn: Any,
) -> None:
    """Recompute benchmark metrics per repeat, replacing generic collisions and their aggregates."""
    if not repeat_level_metrics or compute_repeat_metrics_fn is None:
        return

    responses_by_repeat: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for response in verify_responses:
        responses_by_repeat[response.get(ROLLOUT_INDEX_KEY_NAME, 0)].append(response)

    repeat_custom_metrics = [
        compute_repeat_metrics_fn(_group_by_task(responses_by_repeat[row[ROLLOUT_INDEX_KEY_NAME]]))
        for row in repeat_level_metrics
    ]
    metric_names = {name for metrics in repeat_custom_metrics for name in metrics}
    if not metric_names:
        return
    for name in metric_names:
        values = [metrics.get(name) for metrics in repeat_custom_metrics]
        for row in repeat_level_metrics:
            row.pop(name, None)
        if (name not in custom_metrics or _is_finite_number(custom_metrics[name])) and all(
            _is_finite_number(value) for value in values
        ):
            for row, value in zip(repeat_level_metrics, values):
                row[name] = float(value)

    for name in list(agent_metrics):
        if ACROSS_REPEATS_MARKER in name and name.split(ACROSS_REPEATS_MARKER, 1)[1] in metric_names:
            agent_metrics.pop(name)

    for aggregate in profiler._aggregate_repeat_level_metrics(repeat_level_metrics):
        agent_metrics.update({name: value for name, value in aggregate.items() if name != AGENT_REF_KEY_NAME})


def _add_completion_token_metrics(
    profiler: RewardProfiler,
    verify_responses: List[Dict[str, Any]],
    repeat_level_metrics: List[Dict[str, Any]],
    agent_metrics: Dict[str, Any],
) -> None:
    """Summarize ng_perf token usage by repeat for the existing CI aggregation."""
    perf_by_repeat: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for response in verify_responses:
        if isinstance(response.get("ng_perf"), dict):
            perf_by_repeat[response.get(ROLLOUT_INDEX_KEY_NAME, 0)].append(response["ng_perf"])

    if not perf_by_repeat:
        return

    if any(ROLLOUT_INDEX_KEY_NAME not in row for row in repeat_level_metrics):
        # Custom resources server rows cannot be matched to a repeat; keep them as published.
        return
    repeat_rows = {row[ROLLOUT_INDEX_KEY_NAME]: row for row in repeat_level_metrics}
    token_repeat_rows = []
    for repeat_idx, records in perf_by_repeat.items():
        summary = compute_perf_summary(records, total_rollouts=len(records))
        values = {name: summary[name] for name in COMPLETION_TOKEN_METRIC_NAMES if summary and name in summary}
        if not values:
            continue
        row = repeat_rows.get(repeat_idx)
        if row is None:
            row = {
                ROLLOUT_INDEX_KEY_NAME: repeat_idx,
            }
            repeat_level_metrics.append(row)
        row.update(values)
        token_repeat_rows.append({AGENT_REF_KEY_NAME: {"name": "agent"}, **values})

    if not token_repeat_rows:
        return
    repeat_level_metrics.sort(key=lambda row: row[ROLLOUT_INDEX_KEY_NAME])
    for aggregate in profiler._aggregate_repeat_level_metrics(token_repeat_rows):
        agent_metrics.update({name: value for name, value in aggregate.items() if name != AGENT_REF_KEY_NAME})


def _summarize_perf(verify_responses: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Summarize ``ng_perf`` over every supplied row; rows without one count toward coverage only."""
    return compute_perf_summary(
        [row["ng_perf"] for row in verify_responses if isinstance(row.get("ng_perf"), dict)],
        total_rollouts=len(verify_responses),
    )


def add_perf_metrics(
    metrics: AggregateMetrics,
    verify_responses: List[Dict[str, Any]],
) -> AggregateMetrics:
    """Return benchmark metrics enriched with performance statistics from ``ng_perf``.

    Account for every supplied rollout, including masked samples, without running
    benchmark scoring or requiring unique task/repeat identities. Merge token statistics
    into the corresponding repeat rows and compute their across-repeat confidence intervals.
    Missing observations do not imply zero usage. Neither input is modified.

    This function owns the performance statistics: when any row carries ``ng_perf`` it replaces
    ``perf_summary`` rather than merging into one already in ``metrics`` (a summary the resources server
    published itself is kept only when nothing was observed). If existing repeat rows lack
    ``_ng_rollout_index``, preserve them and skip the per-repeat token merge.
    """
    result = metrics.model_copy(deep=True)
    result.perf_summary = _summarize_perf(verify_responses) or result.perf_summary
    _add_completion_token_metrics(
        RewardProfiler(), verify_responses, result.repeat_level_metrics, result.agent_metrics
    )
    return result


def compute_aggregate_metrics(
    verify_responses: List[Dict[str, Any]],
    compute_metrics_fn=None,
    get_key_metrics_fn=None,
    compute_repeat_metrics_fn=None,
) -> AggregateMetrics:
    """Shared aggregation logic for /aggregate_metrics.

    RewardProfiler runs with defaults to produce baseline stats (mean/max/min/median/std)
    for both group-level (per-task) and agent-level metrics.

    Optionally accepts custom functions for benchmark-specific customization:
      - compute_metrics_fn: receives all verify responses grouped by task. Its returned
        dict is merged into agent_metrics.
      - get_key_metrics_fn: select headline metrics from agent_metrics
      - compute_repeat_metrics_fn: receives one repeat grouped by task. Its returned
        metrics are summarized across repeats.
    """
    if not verify_responses:
        return AggregateMetrics()

    # A masked sample is a completed rollout whose reward is not a valid measurement of
    # the evaluated system. Averaging it in would publish a quality score the run never
    # measured, so quality metrics are computed from the scored subset only. The masked
    # rows stay in `verify_responses` and are reported as coverage below.
    scored, masked = _partition_on_mask(verify_responses)
    coverage = _coverage_metrics(verify_responses, scored, masked)

    if not scored:
        # Every rollout was masked. Publishing means over an empty set would invent a
        # zero; preserve the coverage-only shape for direct resources server or agent callers.
        return AggregateMetrics(
            agent_metrics=dict(coverage),
            key_metrics=dict(coverage),
            perf_summary=_summarize_perf(verify_responses),
        )

    rp = RewardProfiler()

    synthetic_rows = [
        {
            TASK_INDEX_KEY_NAME: vr.get(TASK_INDEX_KEY_NAME, 0),
            ROLLOUT_INDEX_KEY_NAME: vr.get(ROLLOUT_INDEX_KEY_NAME, 0),
            "agent_ref": {"name": "agent"},
        }
        for vr in verify_responses
    ]
    filled = [vr if "response" in vr else {**vr, "response": {}} for vr in verify_responses]
    rows, results, _, _ = select_measured(synthetic_rows, filled)

    group_level_metrics, agent_level_metrics, repeat_level_metrics = rp.profile_from_data(rows, results)

    # Flatten agent_level_metrics (one entry since we use a single agent name)
    agent_metrics: Dict[str, Any] = {}
    for entry in agent_level_metrics:
        for k, v in entry.items():
            if k != "agent_ref":
                agent_metrics[k] = v

    serialized_group = rp.prepare_for_serialization(group_level_metrics)

    # Keep task index explicit in aggregate metrics for downstream per-task joins.
    sorted_task_indices = sorted({vr.get(TASK_INDEX_KEY_NAME, 0) for vr in scored})
    for group, task_idx in zip(serialized_group, sorted_task_indices):
        group[TASK_INDEX_KEY_NAME] = task_idx

    serialized_agent = rp.prepare_for_serialization([agent_metrics])[0] if agent_metrics else {}
    serialized_agent.update(coverage)

    # Custom metrics computed from all raw verify responses grouped by task
    custom: Dict[str, Any] = {}
    if compute_metrics_fn:
        tasks = _group_by_task(scored)
        custom = compute_metrics_fn(tasks)

        # Merge per_task_metrics into group_level_metrics (keyed by task_index)
        per_task_metrics = custom.pop("per_task_metrics", None)
        if per_task_metrics:
            per_task_by_idx = {m[TASK_INDEX_KEY_NAME]: m for m in per_task_metrics}
            for group in serialized_group:
                task_idx = group.get(TASK_INDEX_KEY_NAME)
                if task_idx is not None and task_idx in per_task_by_idx:
                    ptm = per_task_by_idx[task_idx]
                    for k, v in ptm.items():
                        if k != TASK_INDEX_KEY_NAME:
                            group[k] = v

        serialized_agent.update(custom)

    serialized_agent["num_repeats"] = len({vr.get(ROLLOUT_INDEX_KEY_NAME, 0) for vr in verify_responses})

    # Select headline metrics from the full-run estimates.
    if get_key_metrics_fn:
        key_metrics = get_key_metrics_fn(serialized_agent)
    else:
        key_metrics = {k: v for k, v in serialized_agent.items() if k.startswith(Stat.MEAN.prefix)}
    # Stays out of the headline set unless something was actually masked, so a run that
    # masks nothing publishes exactly the keys it published before.
    key_metrics.update(coverage)

    if (
        compute_repeat_metrics_fn
        and getattr(compute_repeat_metrics_fn, "__func__", None) is not AggregateMetricsMixin.compute_repeat_metrics
    ):
        _add_custom_repeat_metrics(
            rp,
            scored,
            repeat_level_metrics,
            serialized_agent,
            custom,
            compute_repeat_metrics_fn,
        )

    serialized_repeat_level_metrics = [
        {k: v for k, v in entry.items() if k != AGENT_REF_KEY_NAME} for entry in repeat_level_metrics
    ]

    return add_perf_metrics(
        AggregateMetrics(
            group_level_metrics=serialized_group,
            agent_metrics=serialized_agent,
            key_metrics=key_metrics,
            repeat_level_metrics=serialized_repeat_level_metrics,
        ),
        verify_responses,
    )


# Backward-compatibility shim (CLI refactor): this CLI entry point moved to `nemo_gym.cli.eval`.
# Re-exported lazily to avoid a circular import; accessing it emits a DeprecationWarning.
from nemo_gym.utils.compat import moved_attr_getter  # noqa: E402


__getattr__ = moved_attr_getter(
    __name__,
    {
        "reward_profile": "nemo_gym.cli.eval",
    },
)
