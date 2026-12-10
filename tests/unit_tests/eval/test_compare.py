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

import os
import warnings
from math import pi, sqrt
from pathlib import Path
from statistics import mean, variance
from typing import Any, Dict, List, Optional

import numpy as np
import orjson
import pytest
from scipy.stats import t

import nemo_gym.rollouts.rollout_collection as collection
from nemo_gym.config.config_types import ConfigError, ConfigPathNotFoundError
from nemo_gym.eval.comparison.diff import (
    build_flip_summary,
    build_metric_rows,
    compare_runs,
)
from nemo_gym.eval.comparison.loading import (
    build_loaded_run,
    load_agg_metrics_file,
    resolve_agent_selections,
)
from nemo_gym.eval.comparison.report import render_key_metrics_tables, render_markdown, summary_lines, write_reports
from nemo_gym.eval.comparison.runner import build_comparison_result, resolve_output_dir
from nemo_gym.eval.comparison.schema import ComparisonConfig
from nemo_gym.utils.path_utils import aggregate_metrics_path_for


AGENT = "bird_sql_simple_agent"


def _group(
    task_index: int,
    rewards: List[float],
    *,
    extra: Optional[Dict[str, Any]] = None,
    with_rollout_infos: bool = True,
) -> Dict[str, Any]:
    """One `group_level_metrics` entry, shaped like what aggregation really writes."""
    group: Dict[str, Any] = {
        "_ng_task_index": task_index,
        "mean/reward": sum(rewards) / len(rewards),
        "min/reward": min(rewards),
        "max/reward": max(rewards),
        "num_rollouts": len(rewards),
        "expected_num_rollouts": len(rewards),
        "missing_num_rollouts": 0,
    }
    if with_rollout_infos:
        group["rollout_infos"] = [
            {
                "rollout_id": f"{task_index}:{rollout_index}",
                "_ng_task_index": task_index,
                "_ng_rollout_index": rollout_index,
                "reward": reward,
            }
            for rollout_index, reward in enumerate(rewards)
        ]
    group.update(extra or {})
    return group


def _entry(
    *,
    agent: str = AGENT,
    agent_metrics: Optional[Dict[str, Any]] = None,
    key_metrics: Optional[Dict[str, Any]] = None,
    groups: Optional[List[Dict[str, Any]]] = None,
    repeat_level_metrics: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "agent_ref": {"name": agent},
        "agent_metrics": agent_metrics if agent_metrics is not None else {"mean/reward": 0.5},
        "key_metrics": key_metrics if key_metrics is not None else {"mean/reward": 0.5},
        "group_level_metrics": groups if groups is not None else [],
        "repeat_level_metrics": repeat_level_metrics if repeat_level_metrics is not None else [],
    }


def _write_run(tmp_path: Path, name: str, entries: List[Dict[str, Any]], *, write_rollouts: bool = True) -> Path:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    rollouts = run_dir / "rollouts.jsonl"
    if write_rollouts:
        rollouts.write_text("")
    aggregate_metrics_path_for(rollouts).write_bytes(orjson.dumps(entries))
    return rollouts


def _load(tmp_path: Path, name: str, entries: List[Dict[str, Any]], *, role="baseline", agent: str = AGENT):
    rollouts = _write_run(tmp_path, name, entries)
    run_file = load_agg_metrics_file(str(rollouts), role=role)
    return build_loaded_run(run_file, agent)


class TestAggregateMetricsPath:
    def test_derives_sibling_from_rollouts_path(self):
        assert aggregate_metrics_path_for(Path("results/rollouts.jsonl")) == Path(
            "results/rollouts_aggregate_metrics.json"
        )

    def test_dotted_stem_matches_the_writer(self):
        # with_stem/with_suffix (not with_name) is what rollout collection uses, so a dotted stem
        # resolves to the same file the writer produced.
        assert aggregate_metrics_path_for(Path("out/rollouts.v2.jsonl")) == Path(
            "out/rollouts.v2_aggregate_metrics.json"
        )


class TestLoadRunFile:
    def test_a_subset_run_is_labelled_as_one(self, tmp_path):
        # A run that selected its tasks by id keeps its record beside the rollouts; its label says it is a subset.
        rollouts = _write_run(tmp_path, "sub", [_entry()])
        (rollouts.parent / "rollouts_task_selection.json").write_text(
            '{"source": "subset_v1.txt", "tasks": 2, "rows": 8, "task_ids_sha256": "'
            + "ab" * 32
            + '", "task_ids": ["a"]}'
        )
        run_file = load_agg_metrics_file(str(rollouts), role="candidate")

        assert run_file.label == "sub [subset abababababab]"
        assert run_file.task_selection == {
            "source": "subset_v1.txt",
            "tasks": 2,
            "rows": 8,
            "task_ids_sha256": "ab" * 32,
        }
        assert "task_ids" not in run_file.model_dump(mode="json")["task_selection"]

    def test_a_run_of_every_task_has_no_subset_label(self, tmp_path):
        run_file = load_agg_metrics_file(str(_write_run(tmp_path, "full", [_entry()])), role="baseline")

        assert run_file.label == "full"
        assert run_file.task_selection is None

    def test_reads_entries_keyed_by_agent(self, tmp_path):
        rollouts = _write_run(tmp_path, "base", [_entry()])
        run_file = load_agg_metrics_file(str(rollouts), role="baseline")
        assert run_file.agent_names == [AGENT]
        assert run_file.aggregate_metrics_fpath == aggregate_metrics_path_for(rollouts)

    def test_missing_rollouts_and_metrics_names_the_run(self, tmp_path):
        with pytest.raises(ConfigPathNotFoundError, match="Aggregate metrics not found"):
            load_agg_metrics_file(str(tmp_path / "nope" / "rollouts.jsonl"), role="baseline")

    def test_missing_metrics_with_present_rollouts_explains_disable_aggregation(self, tmp_path):
        run_dir = tmp_path / "partial"
        run_dir.mkdir()
        (run_dir / "rollouts.jsonl").write_text("")
        with pytest.raises(ConfigPathNotFoundError, match="disable-aggregation"):
            load_agg_metrics_file(str(run_dir / "rollouts.jsonl"), role="baseline")

    def test_override_is_used_instead_of_the_sibling(self, tmp_path):
        rollouts = _write_run(tmp_path, "base", [_entry()])
        override = tmp_path / "elsewhere.json"
        override.write_bytes(orjson.dumps([_entry(agent="other")]))
        run_file = load_agg_metrics_file(
            str(rollouts),
            role="baseline",
            aggregate_metrics_fpath_override=str(override),
        )
        assert run_file.agent_names == ["other"]

    @pytest.mark.parametrize(
        "payload, message",
        [
            ({"agent_ref": {"name": AGENT}}, "expected a JSON list"),
            ([], "no agent entries"),
            ([[1, 2]], "is not an object"),
            ([{"agent_metrics": {}}], "has no `agent_ref.name`"),
            ([_entry(), _entry()], "two entries for agent"),
        ],
    )
    def test_malformed_files_are_rejected(self, tmp_path, payload, message):
        run_dir = tmp_path / "bad"
        run_dir.mkdir()
        rollouts = run_dir / "rollouts.jsonl"
        rollouts.write_text("")
        aggregate_metrics_path_for(rollouts).write_bytes(orjson.dumps(payload))
        with pytest.raises(ConfigError, match=message):
            load_agg_metrics_file(str(rollouts), role="baseline")

    def test_a_directory_in_place_of_the_metrics_file_is_rejected_cleanly(self, tmp_path):
        """`exists()` is true for a directory, so the read itself has to fail cleanly."""
        rollouts = _write_run(tmp_path, "base", [_entry()])
        with pytest.raises(ConfigError, match="Cannot read aggregate metrics"):
            load_agg_metrics_file(
                str(rollouts),
                role="baseline",
                aggregate_metrics_fpath_override=str(tmp_path / "base"),
            )

    def test_an_unreadable_metrics_file_is_rejected_cleanly(self, tmp_path):
        rollouts = _write_run(tmp_path, "base", [_entry()])
        metrics = aggregate_metrics_path_for(rollouts)
        metrics.chmod(0o000)
        try:
            if os.access(metrics, os.R_OK):
                pytest.skip("cannot make a file unreadable as this user (running as root?)")
            with pytest.raises(ConfigError, match="Cannot read aggregate metrics"):
                load_agg_metrics_file(str(rollouts), role="baseline")
        finally:
            metrics.chmod(0o644)

    def test_invalid_json_is_rejected(self, tmp_path):
        run_dir = tmp_path / "bad"
        run_dir.mkdir()
        rollouts = run_dir / "rollouts.jsonl"
        rollouts.write_text("")
        aggregate_metrics_path_for(rollouts).write_text("{not json")
        with pytest.raises(ConfigError, match="is not valid JSON"):
            load_agg_metrics_file(str(rollouts), role="baseline")


class TestLegacyRepeatMetrics:
    @staticmethod
    def _legacy_entry() -> Dict[str, Any]:
        entry = _entry(
            agent_metrics={"mean/reward": 2 / 3},
            key_metrics={"mean/reward": 2 / 3},
            groups=[
                _group(0, [1.0, 0.0]),
                _group(1, [1.0], extra={"expected_num_rollouts": 2, "missing_num_rollouts": 1}),
            ],
        )
        del entry["repeat_level_metrics"]
        return entry

    def test_missing_repeat_metrics_are_calculated_without_writing_a_cache(self, tmp_path):
        rollouts = _write_run(tmp_path, "legacy", [self._legacy_entry()])
        existing_files = set(rollouts.parent.iterdir())
        with pytest.warns(UserWarning, match="Repeat-level metrics are missing.*calculating"):
            run_file = load_agg_metrics_file(str(rollouts), role="baseline")
        run = build_loaded_run(run_file, AGENT)

        assert [repeat["mean/reward"] for repeat in run.repeat_level_metrics] == [1.0, 0.0]
        assert run.agent_metrics["mean_across_repeats/mean/reward"] == pytest.approx(0.5)
        assert run.agent_metrics["se_across_repeats/mean/reward"] == pytest.approx(0.5)
        assert run.agent_metrics["num_repeats"] == 2
        assert run.num_repeats == 2
        assert run.has_repeat_cis

        assert set(rollouts.parent.iterdir()) == existing_files

    def test_present_repeat_metrics_are_not_recomputed(self, tmp_path):
        entry = self._legacy_entry()
        entry["repeat_level_metrics"] = []
        rollouts = _write_run(tmp_path, "modern", [entry])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            run = build_loaded_run(load_agg_metrics_file(str(rollouts), role="baseline"), AGENT)

        assert run.repeat_level_metrics == []

    def test_legacy_metrics_are_recomputed_after_source_changes(self, tmp_path):
        rollouts = _write_run(tmp_path, "legacy", [self._legacy_entry()])
        with pytest.warns(UserWarning, match="calculating"):
            first = build_loaded_run(load_agg_metrics_file(str(rollouts), role="baseline"), AGENT)

        changed = self._legacy_entry()
        changed["group_level_metrics"][0]["rollout_infos"][0]["reward"] = 0.0
        aggregate_metrics_path_for(rollouts).write_bytes(orjson.dumps([changed]))
        with pytest.warns(UserWarning, match="calculating"):
            second = build_loaded_run(load_agg_metrics_file(str(rollouts), role="baseline"), AGENT)

        assert first.repeat_level_metrics[0]["mean/reward"] == pytest.approx(1.0)
        assert second.repeat_level_metrics[0]["mean/reward"] == pytest.approx(0.5)

    def test_legacy_files_flow_through_comparison_to_a_welch_interval(self, tmp_path):
        baseline_entry = _entry(
            agent_metrics={"mean/reward": 0.3},
            key_metrics={"mean/reward": 0.3},
            groups=[_group(0, [0.0, 0.4]), _group(1, [0.2, 0.6])],
        )
        candidate_entry = _entry(
            agent_metrics={"mean/reward": 0.6},
            key_metrics={"mean/reward": 0.6},
            groups=[_group(0, [0.3, 0.7]), _group(1, [0.5, 0.9])],
        )
        del baseline_entry["repeat_level_metrics"]
        del candidate_entry["repeat_level_metrics"]
        baseline = _write_run(tmp_path / "legacy-e2e", "baseline", [baseline_entry])
        candidate = _write_run(tmp_path / "legacy-e2e", "candidate", [candidate_entry])

        result = build_comparison_result(
            ComparisonConfig(
                baseline_rollouts_jsonl_fpath=str(baseline),
                candidate_rollouts_jsonl_fpaths=[str(candidate)],
            ),
            "gym eval compare ...",
        )

        row = next(row for row in result.comparisons[0].metrics if row.metric == "mean/reward")
        assert row.candidates[0].delta == pytest.approx(0.3)
        assert row.candidates[0].delta_ci_low <= row.candidates[0].delta <= row.candidates[0].delta_ci_high

    def test_read_only_aggregate_override_is_not_written_to(self, tmp_path):
        rollout_identity = tmp_path / "identity" / "rollouts.jsonl"
        override = tmp_path / "elsewhere" / "legacy_metrics.json"
        override.parent.mkdir()
        override.write_bytes(orjson.dumps([self._legacy_entry()]))
        existing_files = set(override.parent.iterdir())
        override.parent.chmod(0o555)

        try:
            with pytest.warns(UserWarning, match="calculating"):
                run_file = load_agg_metrics_file(
                    str(rollout_identity),
                    role="baseline",
                    aggregate_metrics_fpath_override=str(override),
                )
        finally:
            override.parent.chmod(0o755)

        assert build_loaded_run(run_file, AGENT).repeat_level_metrics
        assert set(override.parent.iterdir()) == existing_files


class TestNumRepeatsDerivation:
    def test_prefers_expected_num_rollouts(self, tmp_path):
        run = _load(tmp_path, "base", [_entry(groups=[_group(0, [1.0, 0.0, 1.0])])])
        assert run.num_repeats == 3

    def test_falls_back_to_repeat_level_metrics(self, tmp_path):
        groups = [{"_ng_task_index": 0, "mean/reward": 1.0}]
        repeat_level_metrics = [{"_ng_rollout_index": i, "mean/reward": i / 4} for i in range(4)]
        entry = _entry(groups=groups, repeat_level_metrics=repeat_level_metrics)
        run = _load(tmp_path, "base", [entry])
        assert run.num_repeats == 4
        assert run.repeat_level_metrics == repeat_level_metrics

    def test_missing_repeat_level_metrics_loads_as_an_empty_list(self, tmp_path):
        entry = _entry()
        del entry["repeat_level_metrics"]
        run = _load(tmp_path, "base", [entry])
        assert run.repeat_level_metrics == []

    def test_repeat_level_fallback_works_per_agent_in_a_multi_agent_file(self, tmp_path):
        """Aggregation nests each agent's repeat_level_metrics under its own entry, stripped of
        `agent_ref`, so the fallback is per-agent regardless of how many agents the file holds."""
        groups = [{"_ng_task_index": 0, "mean/reward": 1.0}]
        entries = [
            _entry(agent="a", groups=groups, repeat_level_metrics=[{"_ng_rollout_index": i} for i in range(2)]),
            _entry(agent="b", groups=groups, repeat_level_metrics=[{"_ng_rollout_index": i} for i in range(7)]),
        ]
        assert _load(tmp_path, "multi", entries, agent="a").num_repeats == 2
        assert _load(tmp_path, "multi", entries, agent="b").num_repeats == 7

    def test_a_partially_recovered_run_reports_its_full_repeat_count(self, tmp_path):
        """Some tasks come up short when a run is partially recovered; the run still had 3 repeats.

        Taking the mode instead would report 1 here, and would depend on task ordering when the
        per-task counts tie.
        """
        groups = [_group(0, [1.0, 0.0, 1.0]), _group(1, [1.0]), _group(2, [0.0, 1.0])]
        run = _load(tmp_path, "base", [_entry(groups=groups)])
        assert run.num_repeats == 3

    def test_unknown_when_nothing_records_it(self, tmp_path):
        run = _load(tmp_path, "base", [_entry(groups=[{"_ng_task_index": 0, "mean/reward": 1.0}])])
        assert run.num_repeats is None

    def test_repeat_cis_flag_tracks_the_ci_keys(self, tmp_path):
        without = _load(tmp_path, "a", [_entry(agent_metrics={"mean/reward": 0.5})])
        with_ci = _load(
            tmp_path,
            "b",
            [_entry(agent_metrics={"mean/reward": 0.5, "ci_low_95_across_repeats/mean/reward": 0.4})],
        )
        assert not without.has_repeat_cis
        assert with_ci.has_repeat_cis


class TestAgentSelection:
    def _files(self, tmp_path, baseline_agents, candidate_agents):
        baseline = load_agg_metrics_file(
            str(_write_run(tmp_path, "base", [_entry(agent=a) for a in baseline_agents])),
            role="baseline",
        )
        candidate = load_agg_metrics_file(
            str(_write_run(tmp_path, "cand", [_entry(agent=a) for a in candidate_agents])),
            role="candidate",
        )
        return baseline, candidate

    def test_full_join_compares_every_shared_agent(self, tmp_path):
        baseline, candidate = self._files(tmp_path, ["a", "b"], ["a", "b"])
        selections, warnings, skipped = resolve_agent_selections(baseline, [candidate])
        assert [s.baseline_agent for s in selections] == ["a", "b"]
        assert warnings == [] and skipped == {}

    def test_full_join_warns_about_agents_only_one_side_has(self, tmp_path):
        baseline, candidate = self._files(tmp_path, ["a", "b"], ["a"])
        selections, warnings, skipped = resolve_agent_selections(baseline, [candidate])
        assert [s.baseline_agent for s in selections] == ["a"]
        assert skipped == {"baseline": ["b"]}
        assert "b" in warnings[0]

    def test_disjoint_agent_names_is_fatal(self, tmp_path):
        baseline, candidate = self._files(tmp_path, ["a"], ["b"])
        with pytest.raises(ConfigError, match="No agent name is present in every run"):
            resolve_agent_selections(baseline, [candidate])

    def test_agent_flag_selects_one_agent_on_both_sides(self, tmp_path):
        baseline, candidate = self._files(tmp_path, ["a", "b"], ["a", "b"])
        selections, _, _ = resolve_agent_selections(baseline, [candidate], agent_name="b")
        assert selections == [selections[0]]
        assert selections[0].baseline_agent == "b" and selections[0].candidate_agents == ("b",)

    def test_unknown_agent_name_is_fatal_with_a_suggestion(self, tmp_path):
        baseline, candidate = self._files(tmp_path, ["alpha"], ["alpha"])
        with pytest.raises(ConfigError, match="Did you mean `alpha`"):
            resolve_agent_selections(baseline, [candidate], agent_name="alpah")

    def test_per_side_agents_may_differ(self, tmp_path):
        baseline, candidate = self._files(tmp_path, ["old_name"], ["new_name"])
        selections, _, _ = resolve_agent_selections(
            baseline, [candidate], baseline_agent_name="old_name", candidate_agent_names=["new_name"]
        )
        assert selections[0].baseline_agent == "old_name"
        assert selections[0].candidate_agents == ("new_name",)

    def test_per_side_selection_falls_back_to_a_sole_agent(self, tmp_path):
        baseline, candidate = self._files(tmp_path, ["only"], ["new_name"])
        selections, _, _ = resolve_agent_selections(baseline, [candidate], candidate_agent_names=["new_name"])
        assert selections[0].baseline_agent == "only"

    def test_per_side_selection_needs_a_flag_when_a_side_is_ambiguous(self, tmp_path):
        baseline, candidate = self._files(tmp_path, ["a", "b"], ["new_name"])
        with pytest.raises(ConfigError, match="contain 2 agents: a, b"):
            resolve_agent_selections(baseline, [candidate], candidate_agent_names=["new_name"])


class TestMetricRows:
    def test_only_primary_metrics_get_a_row(self, tmp_path):
        metrics = {
            name: 0.5
            for name in (
                "mean/reward",
                "pass@1[avg-of-3]/accuracy",
                "simple/pass@3/accuracy",
                "response_tokens/mean",
                "std/reward",
                "median/reward",
                "ci_low_95/reward",
                "mean_across_repeats/mean/reward",
                "ci_high_95_across_repeats/mean/reward",
                "num_repeats",
                "pass@1[avg-of-3]/accuracy/std_err_across_runs",
                "pass@1[avg-of-3]/accuracy/avg_sample_std_dev",
                "score/ci_low_95",
                "score/ci_high_95",
                "arena_elo/ci_lower",
                "arena_elo/ci_upper",
                "win_rate_ci_lower",
                "win_rate_ci_upper",
                "win_rate_ci95_lower",
                "win_rate_ci95_upper",
                "response_tokens/median",
                "response_tokens/p5",
                "response_tokens/p25",
                "response_tokens/p75",
                "response_tokens/p95",
                "tok/ci_low_95",
                "x_ci_upper",
                "sample_count",
                "missing_count",
                "token_usage_version",
                "mean/_ng_attempt_index",
            )
        }
        metrics["num_repeats"] = 2
        metrics["token_usage_version"] = "1"
        baseline = _load(tmp_path, "base", [_entry(agent_metrics=metrics, key_metrics={})])

        assert [row.metric for row in build_metric_rows(baseline, [])] == [
            "mean/reward",
            "pass@1[avg-of-3]/accuracy",
            "simple/pass@3/accuracy",
            "response_tokens/mean",
        ]

    def test_reads_values_ci_and_delta(self, tmp_path):
        baseline = _load(
            tmp_path,
            "base",
            [
                _entry(
                    agent_metrics={
                        "mean/reward": 0.80,
                        "ci_low_95_across_repeats/mean/reward": 0.70,
                        "ci_high_95_across_repeats/mean/reward": 0.90,
                        "se_across_repeats/mean/reward": 0.05,
                        "mean_across_repeats/mean/reward": 0.80,
                    },
                    key_metrics={"mean/reward": 0.80},
                    repeat_level_metrics=[{"mean/reward": 0.70}, {"mean/reward": 0.90}],
                )
            ],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [
                _entry(
                    agent_metrics={
                        "mean/reward": 0.60,
                        "mean_across_repeats/mean/reward": 0.60,
                    },
                    key_metrics={"mean/reward": 0.60},
                    repeat_level_metrics=[{"mean/reward": 0.50}, {"mean/reward": 0.70}],
                )
            ],
            role="candidate",
        )
        (row,) = build_metric_rows(baseline, [candidate])
        assert row.metric == "mean/reward" and row.is_key_metric
        assert row.baseline.value == pytest.approx(0.80)
        assert row.baseline.mean_across_repeats == pytest.approx(0.80)
        assert (row.baseline.ci_low, row.baseline.ci_high) == (0.70, 0.90)
        assert row.baseline.se_across_repeats == pytest.approx(0.05)
        assert row.candidates[0].delta == pytest.approx(-0.20)
        assert row.candidates[0].delta_pct == pytest.approx(-25.0)
        # With two repeats per side and sample variance 0.02, df=2 and
        # the 95% margin is t_0.975,2 * sqrt(0.02) ~= 0.6085.
        assert row.candidates[0].delta_ci_low == pytest.approx(-0.2 - 0.6085, abs=1e-4)
        assert row.candidates[0].delta_ci_high == pytest.approx(-0.2 + 0.6085, abs=1e-4)
        # The repeat-level key is present, so loading does not supplement this file.
        assert row.candidates[0].ci_low is None
        assert row.candidates[0].ci_high is None

    @pytest.mark.parametrize(
        "repeat_level_metrics",
        [
            [{"sample_count": 2, "missing_count": 0}, {"sample_count": 2, "missing_count": 1}],
            [{"sample_count": 2, "missing_count": 0}, {"sample_count": 1, "missing_count": 0}],
        ],
    )
    def test_warns_once_for_incomplete_or_unequal_repeat_samples(self, tmp_path, repeat_level_metrics):
        baseline = _load(tmp_path, "base", [_entry(repeat_level_metrics=repeat_level_metrics)])

        with pytest.warns(UserWarning, match="incomplete or unequal task coverage") as caught:
            build_metric_rows(baseline, [])

        assert len(caught) == 1

    def test_does_not_warn_for_equal_complete_repeat_samples(self, tmp_path):
        repeats = [{"sample_count": 2, "missing_count": 0}] * 2
        baseline = _load(tmp_path, "base", [_entry(repeat_level_metrics=repeats)])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            build_metric_rows(baseline, [])

    def test_compare_ignores_token_only_repeat_for_quality_coverage_warning(self, tmp_path):
        repeats = [
            {"sample_count": 2, "missing_count": 0},
            {"_ng_rollout_index": 1, "mean_completion_tokens": 30.0, "mean_tokens_per_turn": 10.0},
        ]
        baseline = _load(tmp_path, "base", [_entry(repeat_level_metrics=repeats)])
        candidate = _load(tmp_path, "candidate", [_entry()], role="candidate")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compare_runs(baseline, [candidate])

    @pytest.mark.parametrize("confidence_level", [0.90, 0.95, 0.99])
    def test_welch_delta_ci_supports_unequal_variance_and_repeat_counts(self, tmp_path, confidence_level):
        baseline_values = [0.0, 0.1, 0.2]
        candidate_values = [0.1, 0.5, 0.9, 1.3]
        baseline = _load(
            tmp_path,
            "base",
            [
                _entry(
                    agent_metrics={"mean/reward": 0.1, "mean_across_repeats/mean/reward": 0.1},
                    repeat_level_metrics=[{"mean/reward": value} for value in baseline_values],
                )
            ],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [
                _entry(
                    agent_metrics={"mean/reward": 0.7, "mean_across_repeats/mean/reward": 0.7},
                    repeat_level_metrics=[{"mean/reward": value} for value in candidate_values],
                )
            ],
            role="candidate",
        )

        (row,) = build_metric_rows(baseline, [candidate], confidence_level=confidence_level)
        baseline_variance = variance(baseline_values) / len(baseline_values)
        candidate_variance = variance(candidate_values) / len(candidate_values)
        delta_variance = baseline_variance + candidate_variance
        degrees_of_freedom = delta_variance**2 / (
            baseline_variance**2 / (len(baseline_values) - 1) + candidate_variance**2 / (len(candidate_values) - 1)
        )
        margin = t.ppf((1 + confidence_level) / 2, degrees_of_freedom) * sqrt(delta_variance)
        assert row.candidates[0].delta == pytest.approx(0.6)
        assert row.candidates[0].delta_ci_low == pytest.approx(0.6 - margin)
        assert row.candidates[0].delta_ci_high == pytest.approx(0.6 + margin)

    def test_benchmark_defined_repeat_metric_gets_a_delta_interval(self, tmp_path):
        baseline = _load(
            tmp_path,
            "base",
            [
                _entry(
                    agent_metrics={"subtask_accuracy": 0.5, "mean_across_repeats/subtask_accuracy": 0.5},
                    key_metrics={"subtask_accuracy": 0.5},
                    repeat_level_metrics=[{"subtask_accuracy": 0.4}, {"subtask_accuracy": 0.6}],
                )
            ],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [
                _entry(
                    agent_metrics={"subtask_accuracy": 0.7, "mean_across_repeats/subtask_accuracy": 0.7},
                    key_metrics={"subtask_accuracy": 0.7},
                    repeat_level_metrics=[{"subtask_accuracy": 0.6}, {"subtask_accuracy": 0.8}],
                )
            ],
            role="candidate",
        )

        (row,) = build_metric_rows(baseline, [candidate])
        assert row.metric == "subtask_accuracy"
        assert row.candidates[0].delta == pytest.approx(0.2)
        assert row.candidates[0].delta_ci_low <= row.candidates[0].delta <= row.candidates[0].delta_ci_high

    def test_mean_delta_uses_across_repeat_point_estimates(self, tmp_path):
        baseline = _load(
            tmp_path,
            "base",
            [
                _entry(
                    agent_metrics={
                        "mean/reward": 0.4,
                        "mean_across_repeats/mean/reward": 0.5,
                        "ci_low_95_across_repeats/mean/reward": -0.1,
                        "ci_high_95_across_repeats/mean/reward": 1.1,
                    },
                    repeat_level_metrics=[{"mean/reward": 0.0}, {"mean/reward": 1.0}],
                )
            ],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [
                _entry(
                    agent_metrics={
                        "mean/reward": 0.6,
                        "mean_across_repeats/mean/reward": 1.0,
                        "ci_low_95_across_repeats/mean/reward": -0.2,
                        "ci_high_95_across_repeats/mean/reward": 2.2,
                    },
                    repeat_level_metrics=[{"mean/reward": 0.0}, {"mean/reward": 2.0}],
                )
            ],
            role="candidate",
        )

        (row,) = build_metric_rows(baseline, [candidate])
        assert row.baseline.value == pytest.approx(0.4)
        assert row.baseline.mean_across_repeats == pytest.approx(0.5)
        assert row.candidates[0].value == pytest.approx(0.6)
        assert row.candidates[0].mean_across_repeats == pytest.approx(1.0)
        assert row.candidates[0].delta == pytest.approx(0.5)
        assert row.candidates[0].delta_pct == pytest.approx(100.0)
        assert (row.candidates[0].delta_ci_low + row.candidates[0].delta_ci_high) / 2 == pytest.approx(0.5)

    def test_present_repeat_values_do_not_fill_missing_across_repeat_values(self, tmp_path):
        baseline = _load(
            tmp_path,
            "base",
            [
                _entry(
                    agent_metrics={
                        "mean/reward": 0.4,
                        "mean_across_repeats/mean/reward": 0.5,
                        "ci_low_95_across_repeats/mean/reward": -0.1,
                        "ci_high_95_across_repeats/mean/reward": 1.1,
                    },
                    repeat_level_metrics=[{"mean/reward": 0.0}, {"mean/reward": 1.0}],
                )
            ],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [
                _entry(
                    agent_metrics={"mean/reward": 0.6},
                    repeat_level_metrics=[{"mean/reward": 0.1}, {"mean/reward": 1.1}],
                )
            ],
            role="candidate",
        )

        (row,) = build_metric_rows(baseline, [candidate])
        assert row.baseline.value == pytest.approx(0.4)
        assert row.baseline.mean_across_repeats == pytest.approx(0.5)
        assert row.baseline.ci_low == pytest.approx(-0.1)
        assert row.candidates[0].value == pytest.approx(0.6)
        assert row.candidates[0].mean_across_repeats is None
        assert row.candidates[0].delta == pytest.approx(0.1)
        assert row.candidates[0].delta_ci_low is None
        assert row.candidates[0].delta_ci_high is None

    def test_zero_across_repeat_mean_is_selected_without_truthiness_fallback(self, tmp_path):
        baseline = _load(
            tmp_path,
            "base",
            [
                _entry(
                    agent_metrics={"mean/reward": 0.1, "mean_across_repeats/mean/reward": 0.0},
                    repeat_level_metrics=[{"mean/reward": -0.1}, {"mean/reward": 0.1}],
                )
            ],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [
                _entry(
                    agent_metrics={"mean/reward": 0.2, "mean_across_repeats/mean/reward": 0.5},
                    repeat_level_metrics=[{"mean/reward": 0.4}, {"mean/reward": 0.6}],
                )
            ],
            role="candidate",
        )

        (row,) = build_metric_rows(baseline, [candidate])
        assert row.baseline.value == pytest.approx(0.1)
        assert row.baseline.mean_across_repeats == 0.0
        assert row.candidates[0].delta == pytest.approx(0.5)
        assert row.candidates[0].delta_pct is None
        assert (row.candidates[0].delta_ci_low + row.candidates[0].delta_ci_high) / 2 == pytest.approx(0.5)

    def test_delta_ci_is_unavailable_without_two_repeats_per_side(self, tmp_path):
        baseline = _load(
            tmp_path,
            "base",
            [
                _entry(
                    agent_metrics={"mean/reward": 0.5, "mean_across_repeats/mean/reward": 0.5},
                    repeat_level_metrics=[{"mean/reward": 0.4}, {"mean/reward": 0.6}],
                )
            ],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [
                _entry(
                    agent_metrics={"mean/reward": 0.5, "mean_across_repeats/mean/reward": 0.5},
                    repeat_level_metrics=[{"mean/reward": 0.5}],
                )
            ],
            role="candidate",
        )
        (row,) = build_metric_rows(baseline, [candidate])
        assert row.candidates[0].delta_ci_low is None
        assert row.candidates[0].delta_ci_high is None

    def test_constant_repeat_values_produce_a_collapsed_delta_ci(self, tmp_path):
        baseline = _load(
            tmp_path,
            "base",
            [
                _entry(
                    agent_metrics={"mean/reward": 0.5, "mean_across_repeats/mean/reward": 0.5},
                    repeat_level_metrics=[{"mean/reward": 0.5}] * 2,
                )
            ],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [
                _entry(
                    agent_metrics={"mean/reward": 0.6, "mean_across_repeats/mean/reward": 0.6},
                    repeat_level_metrics=[{"mean/reward": 0.6}] * 2,
                )
            ],
            role="candidate",
        )
        with pytest.warns(RuntimeWarning, match="Precision loss"):
            (row,) = build_metric_rows(baseline, [candidate])
        assert row.candidates[0].delta_ci_low == pytest.approx(0.1)
        assert row.candidates[0].delta_ci_high == pytest.approx(0.1)

    def test_zero_baseline_leaves_relative_change_undefined(self, tmp_path):
        baseline = _load(tmp_path, "base", [_entry(agent_metrics={"mean/reward": 0.0})])
        candidate = _load(tmp_path, "cand", [_entry(agent_metrics={"mean/reward": 0.5})], role="candidate")
        (row,) = build_metric_rows(baseline, [candidate])
        assert row.candidates[0].delta == pytest.approx(0.5)
        assert row.candidates[0].delta_pct is None

    def test_one_sided_and_non_numeric_metrics(self, tmp_path):
        baseline = _load(
            tmp_path,
            "base",
            [_entry(agent_metrics={"mean/reward": 0.5, "pass@1/accuracy": 40.0, "per_sample_aggregate": {"a": [1]}})],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [_entry(agent_metrics={"mean/reward": 0.5, "pass@2/accuracy": 55.0})],
            role="candidate",
        )
        rows = {row.metric: row for row in build_metric_rows(baseline, [candidate])}
        assert "per_sample_aggregate" not in rows
        assert rows["pass@1/accuracy"].present_in == ["baseline"]
        assert rows["pass@1/accuracy"].candidates == [None]
        assert rows["pass@2/accuracy"].present_in == ["candidate[0]"]
        assert rows["mean/reward"].present_in == ["baseline", "candidate[0]"]

    def test_key_metrics_only_name_still_gets_a_row(self, tmp_path):
        """key_metrics can rename or synthesize a name that never appears in agent_metrics (e.g. an
        ASR server renaming corpus_wer@k=N -> wer). That name must still earn a row, flagged as a
        key metric, not silently vanish."""
        baseline = _load(
            tmp_path,
            "base",
            [_entry(agent_metrics={"corpus_wer@k=4": 12.5}, key_metrics={"wer": 12.5})],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [_entry(agent_metrics={"corpus_wer@k=4": 10.0}, key_metrics={"wer": 10.0})],
            role="candidate",
        )
        rows = {row.metric: row for row in build_metric_rows(baseline, [candidate])}
        assert "wer" in rows
        assert rows["wer"].is_key_metric
        assert rows["wer"].baseline.value == pytest.approx(12.5)
        assert rows["wer"].candidates[0].value == pytest.approx(10.0)
        assert rows["wer"].candidates[0].delta == pytest.approx(-2.5)

    def test_key_metrics_name_shared_with_agent_metrics_prefers_the_agent_metrics_value(self, tmp_path):
        """On a name collision, the agent_metrics value wins (it's the one CI/std-err lookups key
        off of); key_metrics only fills in names agent_metrics doesn't already have."""
        baseline = _load(
            tmp_path,
            "base",
            [_entry(agent_metrics={"mean/reward": 0.5}, key_metrics={"mean/reward": 0.999})],
        )
        (row,) = build_metric_rows(baseline, [])
        assert row.baseline.value == pytest.approx(0.5)


class TestFlips:
    def test_binary_mode_counts_flips_in_both_directions(self, tmp_path):
        baseline = _load(
            tmp_path,
            "base",
            [_entry(groups=[_group(0, [1.0, 1.0]), _group(1, [0.0, 0.0]), _group(2, [1.0, 1.0])])],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [_entry(groups=[_group(0, [0.0, 0.0]), _group(1, [1.0, 1.0]), _group(2, [1.0, 1.0])])],
            role="candidate",
        )
        summary = build_flip_summary(baseline, candidate)
        assert summary.mode == "binary"
        assert summary.field == "reward"
        assert (summary.pass_to_fail_count, summary.fail_to_pass_count) == (1, 1)
        assert summary.unchanged_count == 1 and summary.net == 0
        # Regressions are listed first.
        assert [flip.direction for flip in summary.flips] == ["pass_to_fail", "fail_to_pass"]
        assert summary.flips[0].baseline_rewards == [1.0, 1.0]
        assert summary.flips[0].candidate_rewards == [0.0, 0.0]

    def test_an_evenly_split_task_is_tied_not_flipped(self, tmp_path):
        baseline = _load(tmp_path, "base", [_entry(groups=[_group(0, [1.0, 0.0])])])
        candidate = _load(tmp_path, "cand", [_entry(groups=[_group(0, [1.0, 1.0])])], role="candidate")
        summary = build_flip_summary(baseline, candidate)
        assert summary.tied_count == 1
        assert summary.flips == []

    def test_continuous_rewards_report_largest_movers(self, tmp_path):
        baseline = _load(tmp_path, "base", [_entry(groups=[_group(0, [0.25]), _group(1, [0.80])])])
        candidate = _load(
            tmp_path,
            "cand",
            [_entry(groups=[_group(0, [0.30]), _group(1, [0.10])])],
            role="candidate",
        )
        summary = build_flip_summary(baseline, candidate)
        assert summary.mode == "continuous"
        assert summary.pass_to_fail_count is None
        assert [flip.task_index for flip in summary.flips] == [1, 0]
        assert all(flip.direction == "changed" for flip in summary.flips)

    def test_no_overlapping_tasks_is_reported_not_raised(self, tmp_path):
        baseline = _load(tmp_path, "base", [_entry(groups=[_group(0, [1.0])])])
        candidate = _load(tmp_path, "cand", [_entry(groups=[_group(7, [1.0])])], role="candidate")
        summary = build_flip_summary(baseline, candidate)
        assert summary.mode == "unavailable"
        assert "no overlapping task indices" in summary.reason

    def test_missing_per_task_metrics_is_reported(self, tmp_path):
        baseline = _load(tmp_path, "base", [_entry(groups=[])])
        candidate = _load(tmp_path, "cand", [_entry(groups=[_group(0, [1.0])])], role="candidate")
        assert build_flip_summary(baseline, candidate).mode == "unavailable"

    def test_missing_reward_field_is_reported(self, tmp_path):
        groups = [{"_ng_task_index": 0, "mean/score": 1.0}]
        baseline = _load(tmp_path, "base", [_entry(groups=groups)])
        candidate = _load(tmp_path, "cand", [_entry(groups=groups)], role="candidate")
        summary = build_flip_summary(baseline, candidate)
        assert summary.mode == "unavailable"
        assert "mean/reward" in summary.reason

    def test_continuous_mode_only_keeps_reward_lists_for_shown_flips(self, tmp_path):
        from nemo_gym.eval.comparison.schema import MAX_FLIPS_SHOWN

        num_tasks = MAX_FLIPS_SHOWN + 1
        baseline = _load(
            tmp_path,
            "base",
            [_entry(groups=[_group(i, [0.5]) for i in range(num_tasks)])],
        )
        candidate = _load(
            tmp_path,
            "cand",
            # Distinct deltas so the sort order (largest |delta| first) is deterministic.
            [_entry(groups=[_group(i, [0.5 + 0.01 * (num_tasks - i)]) for i in range(num_tasks)])],
            role="candidate",
        )
        summary = build_flip_summary(baseline, candidate)
        assert summary.mode == "continuous"
        assert len(summary.flips) == num_tasks
        with_rewards = [flip for flip in summary.flips if flip.baseline_rewards is not None]
        without_rewards = [flip for flip in summary.flips if flip.baseline_rewards is None]
        assert len(with_rewards) == MAX_FLIPS_SHOWN
        assert len(without_rewards) == 1
        # The dropped flip is the smallest mover, not an arbitrary one.
        assert without_rewards[0] is summary.flips[-1]

    def test_rollout_infos_absent_leaves_per_repeat_rewards_empty(self, tmp_path):
        baseline = _load(tmp_path, "base", [_entry(groups=[_group(0, [1.0], with_rollout_infos=False)])])
        candidate = _load(
            tmp_path,
            "cand",
            [_entry(groups=[_group(0, [0.0], with_rollout_infos=False)])],
            role="candidate",
        )
        summary = build_flip_summary(baseline, candidate)
        assert summary.flips[0].baseline_rewards is None


class TestCompareRuns:
    def test_no_shared_metrics_is_fatal(self, tmp_path):
        # key_metrics must be disjoint too (not just agent_metrics): build_metric_rows folds
        # key_metrics into the compared metrics, so leaving them at _entry()'s shared default would
        # give the two runs an overlapping "mean/reward" key and this wouldn't be fatal anymore.
        baseline = _load(
            tmp_path,
            "base",
            [_entry(agent_metrics={"pass@1[avg-of-3]/accuracy": 40.0}, key_metrics={})],
        )
        candidate = _load(
            tmp_path,
            "cand",
            [_entry(agent_metrics={"pass@1[avg-of-5]/accuracy": 44.0}, key_metrics={})],
            role="candidate",
        )
        with pytest.raises(ConfigError, match="share no metric keys"):
            compare_runs(baseline, [candidate])

    def test_notes_flag_repeat_mismatch_and_absent_intervals(self, tmp_path):
        baseline = _load(tmp_path, "base", [_entry(groups=[_group(0, [1.0, 1.0, 1.0])])])
        candidate = _load(tmp_path, "cand", [_entry(groups=[_group(0, [1.0, 0.0])])], role="candidate")
        comparison = compare_runs(baseline, [candidate])
        assert comparison.baseline_repeat_count == 3 and comparison.candidate_repeat_counts == [2]
        assert any("Repeat counts differ" in note for note in comparison.notes)
        assert any("confidence intervals" in note for note in comparison.notes)


class TestRunLabel:
    def test_label_is_the_run_directory(self, tmp_path):
        run_file = load_agg_metrics_file(str(_write_run(tmp_path, "run_a", [_entry()])), role="baseline")
        assert run_file.label == "run_a"

    def test_label_falls_back_to_the_stem_when_there_is_no_directory(self):
        from nemo_gym.eval.comparison.schema import RunFile

        run_file = RunFile(
            role="baseline",
            rollouts_jsonl_fpath=Path("rollouts.jsonl"),
            aggregate_metrics_fpath=Path("rollouts_aggregate_metrics.json"),
        )
        assert run_file.label == "rollouts"


class TestComparisonConfig:
    def _config(self, **overrides) -> Dict[str, Any]:
        return {
            "baseline_rollouts_jsonl_fpath": "a/rollouts.jsonl",
            "candidate_rollouts_jsonl_fpaths": ["b/rollouts.jsonl"],
            **overrides,
        }

    def test_single_candidate_validates(self):
        config = ComparisonConfig.model_validate(self._config())
        assert config.report_format == "both"
        assert config.output_dirpath is None
        assert config.confidence_level == 0.95

    @pytest.mark.parametrize("count", [-1, 2.5, True])
    def test_num_other_candidates_requires_a_nonnegative_integer(self, count):
        with pytest.raises(ValueError, match="num_other_candidates"):
            ComparisonConfig.model_validate(self._config(num_other_candidates=count))

    @pytest.mark.parametrize("runs", [[], [[]], ["  "], [["a.jsonl", ""]], [[["a.jsonl"]]]])
    def test_other_candidates_require_nonempty_run_paths_and_groups(self, runs):
        with pytest.raises(ValueError, match="other_candidate_runs"):
            ComparisonConfig.model_validate(self._config(other_candidate_runs=runs))

    def test_screening_inputs_are_mutually_exclusive(self):
        with pytest.raises(ValueError, match="only one"):
            ComparisonConfig.model_validate(self._config(num_other_candidates=0, other_candidate_runs=["c.jsonl"]))

    @pytest.mark.parametrize(
        ("setting", "value"),
        [
            ("selection_simulation_seed", -1),
            ("selection_simulation_seed", 2**64),
            ("selection_simulation_seed", True),
            ("selection_simulation_seed", 0.5),
            ("selection_simulation_trials", 0),
            ("selection_simulation_trials", -1),
            ("selection_simulation_trials", True),
            ("selection_simulation_trials", 1.5),
        ],
    )
    def test_invalid_simulation_settings_are_rejected(self, setting: str, value: int | float) -> None:
        with pytest.raises(ValueError, match=setting):
            ComparisonConfig.model_validate(self._config(other_candidate_runs=["c.jsonl"], **{setting: value}))

    @pytest.mark.parametrize("setting", ["selection_simulation_seed", "selection_simulation_trials"])
    @pytest.mark.parametrize("count", [None, 2])
    def test_simulation_settings_require_candidate_run_paths(self, setting: str, count: int | None) -> None:
        with pytest.raises(ValueError, match="other.candidate.runs"):
            ComparisonConfig.model_validate(self._config(num_other_candidates=count, **{setting: 1}))

    @pytest.mark.parametrize(
        "confidence_level", [-0.1, 0.0, 1.0, 1.1, float("nan"), float("inf"), -float("inf"), True, False]
    )
    def test_invalid_confidence_levels_are_rejected(self, confidence_level):
        with pytest.raises(ValueError, match="confidence_level"):
            ComparisonConfig.model_validate(self._config(confidence_level=confidence_level))

    def test_multiple_candidates_are_rejected_for_now(self):
        payload = self._config(candidate_rollouts_jsonl_fpaths=["b/r.jsonl", "c/r.jsonl"])
        with pytest.raises(ValueError, match="is not supported yet"):
            ComparisonConfig.model_validate(payload)

    def test_candidate_agent_list_must_match_candidate_count(self):
        payload = self._config(candidate_agent_names=["one", "two"])
        with pytest.raises(ValueError, match="candidate_agent_names has 2 entries"):
            ComparisonConfig.model_validate(payload)

    def test_metrics_override_list_must_match_candidate_count(self):
        payload = self._config(candidate_aggregate_metrics_fpaths=["x.json", "y.json"])
        with pytest.raises(ValueError, match="candidate_aggregate_metrics_fpaths has 2 entries"):
            ComparisonConfig.model_validate(payload)

    @pytest.mark.parametrize(
        "payload_kwargs, field_name",
        [
            ({"candidate_agent_names": ["one", "two"]}, "candidate_agent_names"),
            ({"candidate_aggregate_metrics_fpaths": ["x.json", "y.json"]}, "candidate_aggregate_metrics_fpaths"),
        ],
    )
    def test_every_per_candidate_list_reports_the_same_way(self, payload_kwargs, field_name):
        """Both per-candidate lists name their own field and say what to do, in one shared wording."""
        with pytest.raises(ValueError, match=f"{field_name} has 2 entries but 1 candidate"):
            ComparisonConfig.model_validate(self._config(**payload_kwargs))
        with pytest.raises(ValueError, match="Give one entry per candidate, in the same order"):
            ComparisonConfig.model_validate(self._config(**payload_kwargs))


class TestCliFlagTranslation:
    """`gym compare`'s flags must survive the argparse -> Hydra override -> pydantic round trip."""

    def _overrides(self, argv: List[str]) -> List[str]:
        from nemo_gym.cli.main import build_parser

        args, unknown = build_parser().parse_known_args(argv)
        assert unknown == [], f"flags left unparsed: {unknown}"
        return [token for flag in args._command.flags for token in flag.translate_to_hydra(args)]

    def _config(self, argv: List[str]) -> ComparisonConfig:
        from hydra.core.override_parser.overrides_parser import OverridesParser

        parsed = OverridesParser.create().parse_overrides(self._overrides(argv))
        return ComparisonConfig.model_validate({o.key_or_group: o.value() for o in parsed})

    def test_paths_round_trip_through_hydra(self, tmp_path):
        config = self._config(
            ["eval", "compare", "--baseline", "runs/a/rollouts.jsonl", "--candidates", "runs/b/rollouts.jsonl"]
        )
        assert config.baseline_rollouts_jsonl_fpath == "runs/a/rollouts.jsonl"
        assert config.candidate_rollouts_jsonl_fpaths == ["runs/b/rollouts.jsonl"]
        assert config.confidence_level == 0.95

    @pytest.mark.parametrize("confidence_level", [0.90, 0.99])
    def test_confidence_level_round_trips_through_hydra(self, confidence_level):
        config = self._config(
            [
                "eval",
                "compare",
                "--baseline",
                "a.jsonl",
                "--candidates",
                "b.jsonl",
                "--confidence-level",
                str(confidence_level),
            ]
        )
        assert config.confidence_level == confidence_level

    def test_help_displays_the_confidence_option_and_default(self, capsys):
        from nemo_gym.cli.main import build_parser

        with pytest.raises(SystemExit) as exit_info:
            build_parser().parse_args(["eval", "compare", "--help"])
        assert exit_info.value.code == 0
        output = capsys.readouterr().out
        assert "--confidence-level" in output
        assert "(default: 0.95)." in output
        assert "95%" in output

    @pytest.mark.parametrize(
        "path",
        [
            "runs/with space/rollouts.jsonl",
            "runs/v=2/rollouts.jsonl",
            "runs/[v2]/rollouts.jsonl",
        ],
    )
    def test_awkward_paths_survive_verbatim(self, path):
        config = self._config(["eval", "compare", "--baseline", path, "--candidates", path, "--output-dir", path])
        assert config.baseline_rollouts_jsonl_fpath == path
        assert config.candidate_rollouts_jsonl_fpaths == [path]
        assert config.output_dirpath == path

    def test_comma_separated_candidates_split_into_a_list(self):
        overrides = self._overrides(["eval", "compare", "--baseline", "a.jsonl", "--candidates", "b.jsonl, c.jsonl"])
        assert '+candidate_rollouts_jsonl_fpaths=["b.jsonl","c.jsonl"]' in overrides

    def test_comma_separated_other_runs_remain_separate_candidates(self):
        config = self._config(
            [
                "eval",
                "compare",
                "--baseline",
                "b.jsonl",
                "--candidates",
                "w.jsonl",
                "--other-candidate-runs",
                "[v2]/one run.jsonl,other[v2].jsonl",
            ]
        )
        assert config.other_candidate_runs == ["[v2]/one run.jsonl", "other[v2].jsonl"]

    def test_empty_flat_other_run_is_rejected(self):
        with pytest.raises(ValueError, match="other_candidate_runs"):
            self._config(
                [
                    "eval",
                    "compare",
                    "--baseline",
                    "b.jsonl",
                    "--candidates",
                    "w.jsonl",
                    "--other-candidate-runs",
                    "one.jsonl,,three.jsonl",
                ]
            )

    def test_report_format_and_agent_flags_translate(self):
        overrides = self._overrides(
            [
                "eval",
                "compare",
                "--baseline",
                "a.jsonl",
                "--candidates",
                "b.jsonl",
                "--report-format",
                "md",
                "--agent",
                "my_agent",
                "--candidate-agents",
                "other_agent",
            ]
        )
        assert "+report_format=md" in overrides
        assert "+agent_name=my_agent" in overrides
        assert '+candidate_agent_names=["other_agent"]' in overrides

    def test_agg_metrics_override_flags_translate(self):
        config = self._config(
            [
                "eval",
                "compare",
                "--baseline",
                "a.jsonl",
                "--candidates",
                "b.jsonl",
                "--baseline-agg-metrics",
                "elsewhere/base.json",
                "--candidates-agg-metrics",
                "elsewhere/cand.json",
            ]
        )
        assert config.baseline_aggregate_metrics_fpath == "elsewhere/base.json"
        assert config.candidate_aggregate_metrics_fpaths == ["elsewhere/cand.json"]

    def test_unset_flags_contribute_no_overrides(self):
        overrides = self._overrides(["eval", "compare", "--baseline", "a.jsonl", "--candidates", "b.jsonl"])
        assert not [
            token
            for token in overrides
            if "output_dirpath" in token or "agent" in token or "aggregate_metrics" in token
        ]


def _screening_score_entry(agent_name: str, scores: tuple[float, float]) -> dict:
    return _entry(
        agent=agent_name,
        agent_metrics={"score": mean(scores), "mean_across_repeats/score": mean(scores)},
        key_metrics={"score": mean(scores)},
        repeat_level_metrics=[{"_ng_rollout_index": i, "score": value} for i, value in enumerate(scores)],
    )


@pytest.mark.parametrize(
    ("mode", "seed"), [("count", None), ("sole renamed agent", 0), ("explicit agent match", 2**64 - 1)]
)
def test_screening_cli_reads_each_candidates_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, seed: int | None
) -> None:
    from nemo_gym.cli.main import main

    baseline = _write_run(tmp_path, "baseline", [_screening_score_entry(AGENT, (20, 24))], write_rollouts=False)
    winner = _write_run(tmp_path, "winner", [_screening_score_entry(AGENT, (24, 26))], write_rollouts=False)  # SE = 1
    if mode == "explicit agent match":
        # The first agent has SE 20. The --agent match has SE 2.
        entries = [_screening_score_entry("unselected", (0, 40)), _screening_score_entry(AGENT, (20, 24))]
    else:
        entries = [_screening_score_entry("other_agent", (20, 24))]
    other = _write_run(tmp_path, "second checkpoint", entries, write_rollouts=False)
    use_paths = mode != "count"
    selection = ["--other-candidate-runs", str(other)] if use_paths else ["--num-other-candidates", "1"]
    if use_paths:
        selection += ["--selection-simulation-seed", str(seed), "--selection-simulation-trials", "3"]
    output = tmp_path / "report"
    monkeypatch.setattr(
        "sys.argv",
        [
            "gym",
            "eval",
            "compare",
            "--baseline",
            str(baseline),
            "--candidates",
            str(winner),
            "--agent",
            AGENT,
            *selection,
            "--output-dir",
            str(output),
        ],
    )
    main()
    report = orjson.loads((output / "compare_report.json").read_bytes())
    selection = report["selection"]
    assert "fresh" in selection.pop("interpretation")
    if use_paths:
        assert type(selection["simulation_seed"]) is int
    assert selection == {
        "stage": "screening",
        "k": 2,
        "method": "other_candidate_runs" if use_paths else "count",
        "other_candidate_runs": [[str(other)]] if use_paths else [],
        **({"run_count": 2, "simulation_seed": seed, "simulation_trials": 3} if use_paths else {}),
    }
    row = next(row for row in report["comparisons"][0]["metrics"] if row["metric"] == "score")
    candidate = row["candidates"][0]
    assert candidate["delta"] == 3
    if use_paths:
        winner_draws, other_draws = np.random.default_rng(seed).standard_normal((2, 3))
        expected = np.maximum(winner_draws, 2 * other_draws).mean()
    else:
        expected = 1 / sqrt(pi)
    assert candidate["expected_selection_bias"] == pytest.approx(expected)
    assert "Est. bias" in (output / "compare_report.md").read_text()


def test_unseeded_screen_shares_draws_across_rows_and_refreshes_them_between_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(name: str, scores: tuple[float, float]) -> str:
        entry = _screening_score_entry(AGENT, scores)
        entry["agent_metrics"].update({"score_copy": mean(scores), "mean_across_repeats/score_copy": mean(scores)})
        for repeat in entry["repeat_level_metrics"]:
            repeat["score_copy"] = repeat["score"]
        return str(_write_run(tmp_path, name, [entry], write_rollouts=False))

    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=run("baseline", (20, 24)),
        candidate_rollouts_jsonl_fpaths=[run("winner", (24, 26))],
        other_candidate_runs=[run("other", (20, 24))],
        selection_simulation_trials=5,
    )
    entropy = iter((17, 29))
    monkeypatch.setattr("nemo_gym.eval.comparison.runner.secrets.randbits", lambda _: next(entropy))
    estimates = []
    for _ in range(2):
        report = build_comparison_result(config, "gym eval compare")
        biases = {row.metric: row.candidates[0].expected_selection_bias for row in report.comparisons[0].metrics}
        assert biases["score"] is not None
        assert biases["score"] == biases["score_copy"]
        estimates.append(biases["score"])
    assert estimates[0] != estimates[1]


@pytest.mark.parametrize(
    "available_agents",
    [("first_winner_agent", "second_winner_agent"), ("unrelated_a", "unrelated_b")],
    ids=["ambiguous-match", "no-match"],
)
def test_unresolved_screening_agent_names_file_and_available_agents(
    tmp_path: Path, available_agents: tuple[str, str]
) -> None:
    winner_agents = ["first_winner_agent", "second_winner_agent"]
    baseline = _write_run(tmp_path, "baseline", [_screening_score_entry(AGENT, (1, 2))])
    winner_sources = [
        str(_write_run(tmp_path, name, [_screening_score_entry(name, (2, 4))])) for name in winner_agents
    ]
    other = _write_run(tmp_path, "other", [_screening_score_entry(name, (0, 1)) for name in available_agents])
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=str(baseline),
        pooled_candidate_rollouts_jsonl_fpaths=winner_sources,
        candidate_agent_names=winner_agents,
        other_candidate_runs=[str(other)],
    )
    with pytest.raises(ConfigError, match="--other-candidate-runs") as exc:
        build_comparison_result(config, "gym eval compare")
    message = str(exc.value)
    assert str(aggregate_metrics_path_for(other)) in message
    assert all(agent in message.partition("Available agents:")[2] for agent in available_agents)


def test_missing_other_candidate_aggregate_explains_how_to_generate_it(tmp_path: Path) -> None:
    baseline = _write_run(tmp_path, "baseline", [_entry()])
    winner = _write_run(tmp_path, "winner", [_entry()])
    original = tmp_path / "original.jsonl"
    original.touch()
    other = tmp_path / "other.jsonl"
    other.symlink_to(original)
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=str(baseline),
        candidate_rollouts_jsonl_fpaths=[str(winner)],
        other_candidate_runs=[str(other)],
    )
    with pytest.raises(ConfigPathNotFoundError, match="--other-candidate-runs") as exc:
        build_comparison_result(config, "gym eval compare")
    message = str(exc.value)
    assert str(other) in message
    assert str(aggregate_metrics_path_for(original)) in message
    assert "gym eval aggregate" in message
    assert "--candidates-agg-metrics" not in message


def test_screening_cli_groups_eight_runs_into_seven_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nemo_gym.cli.main import main

    def run(name: str, scores: tuple[float, float], *, with_latency: bool = True) -> str:
        rows = [{"_ng_rollout_index": i, "score": score} for i, score in enumerate(scores)]
        metrics = {"score": mean(scores), "mean_across_repeats/score": mean(scores)}
        if with_latency:
            for row, latency in zip(rows, (10, 12), strict=True):
                row["latency"] = latency
            metrics.update({"latency": 11.0, "mean_across_repeats/latency": 11.0})
        return str(
            _write_run(tmp_path, name, [_entry(agent_metrics=metrics, key_metrics={}, repeat_level_metrics=rows)])
        )

    baseline = run("baseline", (0.25, 0.75))
    winner = run("winner", (0.0, 0.0))
    # This candidate alone varies across its combined repeats; each isolated run appears constant.
    pool = [run("A, first", (-1.0, -1.0)), run("A second", (0.0, 0.0), with_latency=False)]
    others = [run(f"other-{i}", (-0.25, -0.25)) for i in range(5)]
    output = tmp_path / "report"
    monkeypatch.setattr(
        "sys.argv",
        [
            "gym",
            "eval",
            "compare",
            "--baseline",
            baseline,
            "--candidates",
            winner,
            "--other-candidate-runs",
            orjson.dumps([others[0], pool, *others[1:]]).decode(),
            "--selection-simulation-seed",
            "7398",
            "--output-dir",
            str(output),
        ],
    )
    main()
    report = orjson.loads((output / "compare_report.json").read_bytes())
    assert report["selection"]["k"] == 7
    assert report["selection"]["run_count"] == 8
    assert report["selection"]["other_candidate_runs"] == [[others[0]], pool, *[[path] for path in others[1:]]]
    metrics = {row["metric"]: row["candidates"][0] for row in report["comparisons"][0]["metrics"]}
    # E[max(0, sZ)] = s / sqrt(2π); s = SD(-1,-1,0,0) / sqrt(4) for the pooled checkpoint.
    assert metrics["score"]["expected_selection_bias"] == pytest.approx(1 / sqrt(24 * pi), abs=0.001)
    assert metrics["latency"]["delta_ci_low"] is not None
    assert metrics["latency"].get("expected_selection_bias") is None


@pytest.mark.parametrize("reused", ["baseline", "winner", "other", "other aggregate", "duplicate path"])
def test_screening_rejects_run_and_aggregate_aliases(tmp_path: Path, reused: str) -> None:
    baseline, winner, other = [_write_run(tmp_path, name, [_entry()]) for name in ("b", "w", "o")]
    alias = tmp_path / "alias.jsonl"
    if reused == "duplicate path":
        alias = other
    else:
        original = {"baseline": baseline, "winner": winner, "other": other, "other aggregate": other}[reused]
        if reused != "other aggregate":
            alias.symlink_to(original)
        aggregate_metrics_path_for(alias).symlink_to(aggregate_metrics_path_for(original))
    with pytest.raises(ConfigError, match="--other-candidate-runs"):
        build_comparison_result(
            ComparisonConfig(
                baseline_rollouts_jsonl_fpath=str(baseline),
                candidate_rollouts_jsonl_fpaths=[str(winner)],
                other_candidate_runs=[str(other), [str(alias)]],
            ),
            "gym eval compare",
        )


def test_pooled_winner_screening_uses_the_pool_as_one_checkpoint(tmp_path: Path) -> None:
    def run(name: str, scores: tuple[float, float]) -> str:
        entry = _entry(
            agent_metrics={"mean/reward": mean(scores), "mean_across_repeats/mean/reward": mean(scores)},
            groups=[_group(0, list(scores))],
            repeat_level_metrics=[{"_ng_rollout_index": i, "mean/reward": s} for i, s in enumerate(scores)],
        )
        return str(_write_run(tmp_path, name, [entry]))

    baseline = run("baseline", (0.25, 0.75))
    sources = [run("first", (0.5, 0.6)), run("second", (0.7, 0.8))]
    inputs = {"baseline_rollouts_jsonl_fpath": baseline, "pooled_candidate_rollouts_jsonl_fpaths": sources}
    result = build_comparison_result(ComparisonConfig(**inputs, num_other_candidates=1), "gym eval compare")
    row = next(row for row in result.comparisons[0].metrics if row.metric == "mean/reward")
    pooled_se = sqrt(variance([0.5, 0.6, 0.7, 0.8]) / 4)
    assert row.candidates[0].expected_selection_bias == pytest.approx(pooled_se / sqrt(pi))
    other = run("other", (0.25, 0.75))
    result = build_comparison_result(
        ComparisonConfig(**inputs, other_candidate_runs=[other], selection_simulation_seed=7398), "gym eval compare"
    )
    assert result.selection.k == 2
    assert result.selection.run_count == 3
    row = next(row for row in result.comparisons[0].metrics if row.metric == "mean/reward")
    assert row.candidates[0].expected_selection_bias == pytest.approx(
        sqrt((pooled_se**2 + 0.25**2) / (2 * pi)), abs=0.001
    )
    prespecified = build_comparison_result(ComparisonConfig(**inputs, num_other_candidates=0), "gym eval compare")
    assert prespecified.selection is None


class TestEndToEnd:
    def _result(self, tmp_path, **config_overrides):
        baseline_rollouts = _write_run(
            tmp_path,
            "run_a",
            [
                _entry(
                    agent_metrics={
                        "mean/reward": 0.75,
                        "mean_across_repeats/mean/reward": 0.75,
                        "ci_low_95_across_repeats/mean/reward": 0.70,
                        "ci_high_95_across_repeats/mean/reward": 0.80,
                        "pass@1[avg-of-2]/accuracy": 75.0,
                    },
                    key_metrics={"pass@1[avg-of-2]/accuracy": 75.0},
                    groups=[_group(0, [1.0, 1.0]), _group(1, [0.0, 0.0])],
                    repeat_level_metrics=[{"mean/reward": 0.70}, {"mean/reward": 0.80}],
                )
            ],
        )
        candidate_rollouts = _write_run(
            tmp_path,
            "run_b",
            [
                _entry(
                    agent_metrics={
                        "mean/reward": 0.25,
                        "mean_across_repeats/mean/reward": 0.25,
                        "pass@1[avg-of-2]/accuracy": 25.0,
                    },
                    key_metrics={"pass@1[avg-of-2]/accuracy": 25.0},
                    groups=[_group(0, [0.0, 0.0]), _group(1, [0.0, 0.0])],
                    repeat_level_metrics=[{"mean/reward": 0.20}, {"mean/reward": 0.30}],
                )
            ],
        )
        config = ComparisonConfig.model_validate(
            {
                "baseline_rollouts_jsonl_fpath": str(baseline_rollouts),
                "candidate_rollouts_jsonl_fpaths": [str(candidate_rollouts)],
                **config_overrides,
            }
        )
        return config, build_comparison_result(config, "gym compare ...")

    def test_result_carries_both_sides_and_the_flip(self, tmp_path):
        _, result = self._result(tmp_path)
        assert result.schema_version == "1"
        assert result.confidence_level == 0.95
        assert result.baseline.label == "run_a" and result.candidates[0].label == "run_b"
        comparison = result.comparisons[0]
        key_row = next(row for row in comparison.metrics if row.is_key_metric)
        assert key_row.metric == "pass@1[avg-of-2]/accuracy"
        assert key_row.candidates[0].delta == pytest.approx(-50.0)
        assert comparison.flips[0].pass_to_fail_count == 1

    @pytest.mark.parametrize(
        "confidence_level, label", [(0.90, "90%"), (0.99, "99%"), (0.995, "99.5%"), (0.9999999, "99.99999%")]
    )
    def test_confidence_level_reaches_statistics_and_reports(self, tmp_path, confidence_level, label):
        rollouts = []
        for name, values, stored_ci in (
            ("baseline", [0.70, 0.80], (0.69, 0.81)),
            ("candidate", [0.20, 0.30], (0.19, 0.31)),
        ):
            rollouts.append(
                _write_run(
                    tmp_path,
                    name,
                    [
                        _entry(
                            agent_metrics={
                                "mean/reward": mean(values),
                                "mean_across_repeats/mean/reward": mean(values),
                                "ci_low_95_across_repeats/mean/reward": stored_ci[0],
                                "ci_high_95_across_repeats/mean/reward": stored_ci[1],
                                "pass@1/accuracy": 100 * mean(values),
                            },
                            key_metrics={"mean/reward": mean(values)},
                            repeat_level_metrics=[{"mean/reward": value} for value in values],
                        )
                    ],
                )
            )
        config = ComparisonConfig.model_validate(
            {
                "baseline_rollouts_jsonl_fpath": str(rollouts[0]),
                "candidate_rollouts_jsonl_fpaths": [str(rollouts[1])],
                "confidence_level": confidence_level,
            }
        )
        result = build_comparison_result(config, "gym eval compare ...")
        assert result.confidence_level == confidence_level
        row = next(row for row in result.comparisons[0].metrics if row.metric == "mean/reward")
        # Two observations per arm give df=2 and SE=sqrt(0.005), independently of the stored CIs.
        margin = t.ppf((1 + confidence_level) / 2, 2) * sqrt(0.005)
        assert row.candidates[0].delta_ci_low == pytest.approx(-0.5 - margin)
        assert row.candidates[0].delta_ci_high == pytest.approx(-0.5 + margin)
        assert (row.baseline.ci_low, row.baseline.ci_high) == (0.69, 0.81)
        assert (row.candidates[0].ci_low, row.candidates[0].ci_high) == (0.19, 0.31)

        written = write_reports(result, tmp_path / "reports", "both")
        payload = orjson.loads(next(path for path in written if path.suffix == ".json").read_bytes())
        assert payload["confidence_level"] == confidence_level
        json_row = next(row for row in payload["comparisons"][0]["metrics"] if row["metric"] == "mean/reward")
        assert json_row["candidates"][0]["delta_ci_low"] == pytest.approx(-0.5 - margin)
        markdown = next(path for path in written if path.suffix == ".md").read_text()
        # The key-metric and expandable other-metric table must use the same selected confidence.
        assert markdown.count(f"| {label} CI for Δ (cand − base) |") == 2
        assert f"two-sided independent-sample {label} Welch t-interval" in markdown
        assert "| Baseline 95% CI |" in markdown
        assert "| Candidate 95% CI |" in markdown
        assert "| 95% CI for Δ (cand − base) |" not in markdown
        (table,) = render_key_metrics_tables(result)
        columns = {column.header: list(column.cells) for column in table.columns}
        assert f"{label} CI for Δ (cand − base)" in columns
        assert columns["Baseline 95% CI"] == ["[0.6900, 0.8100]"]
        assert columns["Candidate 95% CI"] == ["[0.1900, 0.3100]"]

    def test_output_dir_defaults_to_the_candidate_directory(self, tmp_path):
        config, _ = self._result(tmp_path)
        assert resolve_output_dir(config) == tmp_path / "run_b"

    def test_output_dir_flag_wins(self, tmp_path):
        config, _ = self._result(tmp_path, output_dirpath=str(tmp_path / "elsewhere"))
        assert resolve_output_dir(config) == tmp_path / "elsewhere"

    @pytest.mark.parametrize(
        "report_format, expected",
        [
            ("both", ["compare_report.md", "compare_report.json"]),
            ("md", ["compare_report.md"]),
            ("json", ["compare_report.json"]),
        ],
    )
    def test_report_format_selects_the_artifacts(self, tmp_path, report_format, expected):
        _, result = self._result(tmp_path)
        output_dir = tmp_path / f"report_{report_format}"
        written = write_reports(result, output_dir, report_format)
        assert [path.name for path in written] == expected
        assert all(path.exists() and path.stat().st_size > 0 for path in written)
        # Only the requested artifacts are written.
        assert sorted(path.name for path in output_dir.iterdir()) == sorted(expected)

    def test_an_unwritable_output_dir_is_rejected_cleanly(self, tmp_path):
        _, result = self._result(tmp_path)
        readonly = tmp_path / "readonly"
        readonly.mkdir()
        readonly.chmod(0o500)
        try:
            if os.access(readonly, os.W_OK):
                pytest.skip("cannot make a directory read-only as this user (running as root?)")
            # mkdir of a child fails...
            with pytest.raises(ConfigError, match="Cannot write to --output-dir"):
                write_reports(result, readonly / "nested", "both")
            # ...and so does writing into an existing but read-only directory.
            with pytest.raises(ConfigError, match="Cannot write the report into"):
                write_reports(result, readonly, "both")
        finally:
            readonly.chmod(0o755)

    def test_run_comparison_returns_the_result_and_the_paths_it_wrote(self, tmp_path):
        from nemo_gym.eval.comparison.runner import run_comparison

        config, _ = self._result(tmp_path, output_dirpath=str(tmp_path / "out"))
        result, written = run_comparison(config, "gym eval compare ...")
        assert result.comparisons[0].baseline_agent == AGENT
        assert [path.name for path in written] == ["compare_report.md", "compare_report.json"]
        assert all(path.exists() for path in written)

    def test_invoked_command_records_the_resolved_invocation(self, monkeypatch):
        from nemo_gym.eval.comparison.runner import invoked_command

        # `dispatch` rewrites argv to the resolved Hydra overrides before the entry point runs.
        monkeypatch.setattr("sys.argv", ["gym", "+baseline_rollouts_jsonl_fpath=a b.jsonl"])
        assert invoked_command() == "gym eval compare '+baseline_rollouts_jsonl_fpath=a b.jsonl'"

    def test_invoked_command_redacts_secret_shaped_overrides(self, monkeypatch):
        from nemo_gym.eval.comparison.runner import invoked_command

        monkeypatch.setattr(
            "sys.argv",
            [
                "gym",
                "+baseline_rollouts_jsonl_fpath=a.jsonl",
                "++policy_api_key=sk-super-secret",
                "++some.nested.hf_token=hf_super_secret",
            ],
        )
        command = invoked_command()
        assert "sk-super-secret" not in command
        assert "hf_super_secret" not in command
        assert "+baseline_rollouts_jsonl_fpath=a.jsonl" in command
        assert "++policy_api_key=****" in command
        assert "++some.nested.hf_token=****" in command

    def test_key_metrics_table_is_rendered_per_agent(self, tmp_path):
        _, result = self._result(tmp_path)
        (table,) = render_key_metrics_tables(result)
        assert table.title == f"Key metrics — {AGENT}"
        assert [column.header for column in table.columns] == [
            "Metric",
            "Δ (cand − base)",
            "95% CI for Δ (cand − base)",
            "Baseline",
            "Baseline 95% CI",
            "Candidate",
            "Candidate 95% CI",
        ]
        # Only key metrics get a row, and `[avg-of-k]` survives Rich markup escaping.
        assert table.row_count == 1
        assert "pass@1\\[avg-of-2]/accuracy" in list(table.columns[0].cells)
        assert list(table.columns[2].cells) == ["—"]

    @pytest.mark.parametrize(
        "groups, expected",
        [
            ([_group(0, [0.25])], "Per-task changes: 1 of 1 common tasks moved"),
            ([_group(9, [1.0])], "Sample flips unavailable:"),
        ],
    )
    def test_summary_reports_every_flip_mode(self, tmp_path, groups, expected):
        baseline = _write_run(tmp_path / "modes", "run_a", [_entry(groups=[_group(0, [0.75])])])
        candidate = _write_run(tmp_path / "modes", "run_b", [_entry(groups=groups)])
        config = ComparisonConfig.model_validate(
            {
                "baseline_rollouts_jsonl_fpath": str(baseline),
                "candidate_rollouts_jsonl_fpaths": [str(candidate)],
            }
        )
        result = build_comparison_result(config, "gym eval compare ...")
        assert any(expected in line for line in summary_lines(result, []))

    def test_json_report_round_trips(self, tmp_path):
        _, result = self._result(tmp_path)
        (json_fpath,) = write_reports(result, tmp_path / "report", "json")
        payload = orjson.loads(json_fpath.read_bytes())
        assert payload["schema_version"] == "1"
        # Candidate-varying fields stay list-shaped so a second candidate needs no schema change.
        assert isinstance(payload["candidates"], list)
        assert isinstance(payload["comparisons"][0]["metrics"][0]["candidates"], list)
        rows = {row["metric"]: row for row in payload["comparisons"][0]["metrics"]}
        assert rows["mean/reward"]["baseline"]["value"] == pytest.approx(0.75)
        assert rows["mean/reward"]["baseline"]["mean_across_repeats"] == pytest.approx(0.75)
        delta = rows["mean/reward"]["candidates"][0]
        assert delta["delta_ci_low"] < delta["delta"] < delta["delta_ci_high"]
        assert (delta["delta_ci_low"] + delta["delta_ci_high"]) / 2 == pytest.approx(-0.5)
        assert rows["pass@1[avg-of-2]/accuracy"]["candidates"][0]["delta_ci_low"] is None
        assert payload == orjson.loads(result.model_dump_json())

    def test_output_dir_cannot_be_a_file(self, tmp_path):
        _, result = self._result(tmp_path)
        clash = tmp_path / "not_a_dir"
        clash.write_text("")
        with pytest.raises(ConfigError, match="is not a directory"):
            write_reports(result, clash, "md")

    def test_summary_mentions_flips_and_written_paths(self, tmp_path):
        _, result = self._result(tmp_path)
        written = write_reports(result, tmp_path / "report", "both")
        text = "\n".join(summary_lines(result, written))
        assert "Sample flips: 0 fail→pass, 1 pass→fail over 2 common tasks" in text
        assert "compare_report.md" in text

    def test_markdown_report_renders_the_expected_sections(self, tmp_path):
        _, result = self._result(tmp_path)
        markdown = render_markdown(result)
        assert "# gym eval compare" in markdown
        assert "### Key metrics" in markdown
        assert (
            "| Metric | Δ (cand − base) | 95% CI for Δ (cand − base) | Baseline | Baseline 95% CI | "
            "Candidate | Candidate 95% CI |" in markdown
        )
        # A metric with no recorded interval renders an em dash rather than a fabricated one.
        assert "| `pass@1[avg-of-2]/accuracy` | -50.00 (-66.7%) | — | 75.00 | — | 25.00 | — |" in markdown
        assert (
            "| `mean/reward` | -0.5000 (-66.7%) | [-0.8042, -0.1958] | "
            "0.7500 | [0.7000, 0.8000] | 0.2500 | — |" in markdown
        )
        assert "### Sample flips" in markdown
        assert "1 pass→fail" in markdown


class TestReportEdgeCases:
    def _result(self, tmp_path, baseline_entry, candidate_entry, name="edge", **config_overrides):
        baseline_rollouts = _write_run(tmp_path / name, "run_a", [baseline_entry])
        candidate_rollouts = _write_run(tmp_path / name, "run_b", [candidate_entry])
        config = ComparisonConfig.model_validate(
            {
                "baseline_rollouts_jsonl_fpath": str(baseline_rollouts),
                "candidate_rollouts_jsonl_fpaths": [str(candidate_rollouts)],
                **config_overrides,
            }
        )
        return build_comparison_result(config, "gym compare ...")

    def test_screening_report_displays_bias_in_metric_units_for_key_and_other_rows(self, tmp_path: Path) -> None:
        def entry(values: tuple[float, float]) -> dict:
            mean = sum(values) / len(values)
            return _entry(
                key_metrics={"mean/reward": mean},
                agent_metrics={
                    "mean/reward": mean,
                    "mean_across_repeats/mean/reward": mean,
                    "mean/latency": 10 * mean,
                    "mean_across_repeats/mean/latency": 10 * mean,
                    "pass@2/accuracy": 100.0,
                },
                repeat_level_metrics=[{"mean/reward": value, "mean/latency": 10 * value} for value in values],
            )

        result = self._result(tmp_path, entry((0.0, 0.5)), entry((0.0, 1.0)), num_other_candidates=1)
        markdown = render_markdown(result)
        assert "Screening result from 2 candidates" in markdown
        assert "If candidate SEs differ, this estimate can be too high or too low" in markdown
        assert "fresh, independent repeats of both" in markdown
        assert markdown.count("| Metric | Screening Δ (cand − base) | 95% CI for Δ (cand − base) | Est. bias |") == 2
        lines = [line.strip("|").split(" | ") for line in markdown.splitlines() if line.startswith("| `")]
        bias_by_metric = {cells[0].strip(): cells[3] for cells in lines}
        # Two tied, independent normal candidates have expected winning error SE / sqrt(pi).
        assert bias_by_metric["`mean/reward`"] == "0.2821"
        assert bias_by_metric["`mean/latency`"] == "2.8209"
        assert bias_by_metric["`pass@2/accuracy`"] == "—"
        (table,) = render_key_metrics_tables(result)
        columns = {column.header: list(column.cells) for column in table.columns}
        assert columns["Screening Δ (cand − base)"] == ["+0.2500 (+100.0%)"]
        assert columns["Est. bias"] == ["0.2821"]

    @pytest.mark.parametrize("source_type", ["rollouts", "aggregate"])
    def test_report_cannot_overwrite_other_candidate_source(self, tmp_path: Path, source_type: str) -> None:
        other = _write_run(tmp_path, "other", [_entry(agent_metrics={"mean/reward": 0.1})])
        source = aggregate_metrics_path_for(other) if source_type == "aggregate" else other
        original = source.read_bytes()
        (tmp_path / "compare_report.json").symlink_to(source)
        result = self._result(tmp_path, _entry(), _entry(), other_candidate_runs=[str(other)])
        with pytest.raises(ConfigError, match="would overwrite a comparison input"):
            write_reports(result, tmp_path, "both")
        assert source.read_bytes() == original
        assert not (tmp_path / "compare_report.md").exists()

    @pytest.mark.parametrize(
        "candidate_mean, expected_delta, expected_candidate",
        [
            (1.0, "+0.5000 (+100.0%)", "1.0000"),
            (None, "+0.1000 (+20.0%)", "0.6000"),
            (0.0, "-0.5000 (-100.0%)", "0.0000"),
        ],
    )
    def test_displayed_values_match_delta_estimates(
        self, tmp_path, candidate_mean, expected_delta, expected_candidate
    ):
        baseline = _entry(
            agent_metrics={"mean/reward": 0.4, "mean_across_repeats/mean/reward": 0.5},
            key_metrics={"mean/reward": 0.4},
        )
        candidate_metrics = {"mean/reward": 0.6}
        if candidate_mean is not None:
            candidate_metrics["mean_across_repeats/mean/reward"] = candidate_mean
        candidate = _entry(agent_metrics=candidate_metrics, key_metrics={"mean/reward": 0.6})
        result = self._result(tmp_path, baseline, candidate)

        row = next(row for row in result.comparisons[0].metrics if row.metric == "mean/reward")
        assert row.baseline.value == pytest.approx(0.4)
        assert row.candidates[0].value == pytest.approx(0.6)
        # Each side falls back independently when its across-repeat mean is absent.
        assert row.candidates[0].delta == pytest.approx((candidate_mean if candidate_mean is not None else 0.6) - 0.5)

        markdown = render_markdown(result)
        header_line = next(line for line in markdown.splitlines() if line.startswith("| Metric |"))
        headers = [cell.strip() for cell in header_line.strip("|").split("|")]
        metric_line = next(line for line in markdown.splitlines() if line.startswith("| `mean/reward` |"))
        cells = [cell.strip() for cell in metric_line.strip("|").split("|")]
        markdown_values = dict(zip(headers, cells))
        assert markdown_values["Δ (cand − base)"] == expected_delta
        assert markdown_values["Baseline"] == "0.5000"
        assert markdown_values["Candidate"] == expected_candidate

        (table,) = render_key_metrics_tables(result)
        table_values = {column.header: list(column.cells) for column in table.columns}
        assert table_values["Δ (cand − base)"] == [expected_delta]
        assert table_values["Baseline"] == ["0.5000"]
        assert table_values["Candidate"] == [expected_candidate]

    def test_missing_values_and_zero_baseline_render_placeholders(self, tmp_path):
        baseline = _entry(
            agent_metrics={"mean/reward": 0.0, "pass@1/accuracy": 10.0},
            key_metrics={},
            groups=[_group(0, [0.0])],
        )
        candidate = _entry(
            agent_metrics={"mean/reward": 0.5},
            key_metrics={},
            groups=[_group(0, [0.0])],
        )
        markdown = render_markdown(self._result(tmp_path, baseline, candidate))
        # No key metrics were recorded, and the one-sided metric has no delta to show.
        assert "No key metrics were recorded for this agent." in markdown
        assert "mean_completion_tokens" not in markdown
        assert "mean_tokens_per_turn" not in markdown
        assert "| `pass@1/accuracy` | — | — | 10.00 | — | — | — |" in markdown
        # A zero baseline has no meaningful relative change.
        assert "| `mean/reward` | +0.5000 (n/a) |" in markdown
        assert "### Metrics present in only one run" in markdown

    def test_token_rows_use_existing_repeat_intervals_and_welch_delta(self, tmp_path):
        def token_entry(completion, per_turn, completion_ci, per_turn_ci):
            metrics = {"mean/reward": 0.5}
            repeat_rows = []
            for name, values, ci in (
                ("mean_completion_tokens", completion, completion_ci),
                ("mean_tokens_per_turn", per_turn, per_turn_ci),
            ):
                metrics[f"mean_across_repeats/{name}"] = sum(values) / len(values)
                metrics[f"ci_low_95_across_repeats/{name}"] = ci[0]
                metrics[f"ci_high_95_across_repeats/{name}"] = ci[1]
            for index, (tokens, ratio) in enumerate(zip(completion, per_turn)):
                repeat_rows.append(
                    {"_ng_rollout_index": index, "mean_completion_tokens": tokens, "mean_tokens_per_turn": ratio}
                )
            return _entry(agent_metrics=metrics, key_metrics={"mean/reward": 0.5}, repeat_level_metrics=repeat_rows)

        result = self._result(
            tmp_path,
            token_entry([100, 110, 120], [50, 55, 60], (100, 120), (50, 60)),
            token_entry([130, 140, 150], [60, 70, 80], (120, 160), (55, 85)),
        )
        rows = {row.metric: row for row in result.comparisons[0].metrics}
        for name, baseline_point, delta, base_ci, cand_ci in (
            ("mean_completion_tokens", 110.0, 30.0, (100, 120), (120, 160)),
            ("mean_tokens_per_turn", 55.0, 15.0, (50, 60), (55, 85)),
        ):
            row = rows[name]
            assert row.is_key_metric
            assert row.baseline.value == pytest.approx(baseline_point)
            assert row.candidates[0].value == pytest.approx(baseline_point + delta)
            assert (row.baseline.ci_low, row.baseline.ci_high) == base_ci
            assert (row.candidates[0].ci_low, row.candidates[0].ci_high) == cand_ci
            assert row.candidates[0].delta == pytest.approx(delta)
            assert row.candidates[0].delta_ci_low < delta < row.candidates[0].delta_ci_high

        markdown = render_markdown(result)
        assert "| `mean_completion_tokens` | +30.00 (+27.3%) |" in markdown
        assert "| `mean_tokens_per_turn` | +15.00 (+27.3%) |" in markdown

    def test_continuous_mode_section(self, tmp_path):
        baseline = _entry(groups=[_group(0, [0.20]), _group(1, [0.90])])
        candidate = _entry(groups=[_group(0, [0.55]), _group(1, [0.90])])
        markdown = render_markdown(self._result(tmp_path, baseline, candidate))
        assert "Rewards are not binary" in markdown
        assert "2 common tasks · 1 changed · 1 unchanged" in markdown

    def test_unavailable_flips_explain_themselves(self, tmp_path):
        baseline = _entry(groups=[_group(0, [1.0])])
        candidate = _entry(groups=[_group(9, [1.0])])
        markdown = render_markdown(self._result(tmp_path, baseline, candidate))
        assert "Not available: no overlapping task indices" in markdown

    def test_flip_table_is_capped_per_direction(self, tmp_path):
        """The cap applies to each direction, so improvements are never crowded out by regressions."""
        from nemo_gym.eval.comparison.report import MAX_FLIPS_SHOWN

        over_cap = MAX_FLIPS_SHOWN + 3
        # Regressions first in task order, then the same number of improvements. A single global cap
        # would show only regressions; a per-direction cap shows MAX_FLIPS_SHOWN of each.
        baseline_groups = [_group(i, [1.0, 1.0]) for i in range(over_cap)]
        candidate_groups = [_group(i, [0.0, 0.0]) for i in range(over_cap)]
        baseline_groups += [_group(over_cap + i, [0.0, 0.0]) for i in range(over_cap)]
        candidate_groups += [_group(over_cap + i, [1.0, 1.0]) for i in range(over_cap)]

        markdown = render_markdown(
            self._result(tmp_path, _entry(groups=baseline_groups), _entry(groups=candidate_groups))
        )
        assert markdown.count("| pass→fail |") == MAX_FLIPS_SHOWN
        assert markdown.count("| fail→pass |") == MAX_FLIPS_SHOWN
        assert f"… and {2 * over_cap - 2 * MAX_FLIPS_SHOWN} more (full list in `compare_report.json`)." in markdown

    def test_binary_detection_falls_back_to_task_means(self, tmp_path):
        """Older runs may not record per-task min/max; the task mean still identifies 0/1 rewards."""
        baseline_groups = [_group(0, [1.0]), _group(1, [0.0])]
        candidate_groups = [_group(0, [0.0]), _group(1, [0.0])]
        for group in baseline_groups + candidate_groups:
            group.pop("min/reward")
            group.pop("max/reward")
        summary = build_flip_summary(
            _load(tmp_path / "fb", "base", [_entry(groups=baseline_groups)]),
            _load(tmp_path / "fb", "cand", [_entry(groups=candidate_groups)], role="candidate"),
        )
        assert summary.mode == "binary"
        assert summary.pass_to_fail_count == 1

    def test_binary_detection_survives_a_task_missing_only_one_of_min_or_max(self, tmp_path):
        """A task recording just one of min/reward, max/reward (not neither) must still be read as
        binary -- the missing companion must not make the whole comparison look continuous."""
        baseline_groups = [_group(0, [1.0, 1.0]), _group(1, [0.0, 0.0])]
        candidate_groups = [_group(0, [0.0, 0.0]), _group(1, [0.0, 0.0])]
        # Drop only `max/reward` from task 0's group on each side; `min/reward` is still present.
        baseline_groups[0].pop("max/reward")
        candidate_groups[0].pop("max/reward")
        summary = build_flip_summary(
            _load(tmp_path / "asym", "base", [_entry(groups=baseline_groups)]),
            _load(tmp_path / "asym", "cand", [_entry(groups=candidate_groups)], role="candidate"),
        )
        assert summary.mode == "binary"
        assert summary.pass_to_fail_count == 1

    def test_flip_rows_without_rollout_infos_render_placeholders(self, tmp_path):
        baseline = _entry(groups=[_group(0, [1.0], with_rollout_infos=False)])
        candidate = _entry(groups=[_group(0, [0.0], with_rollout_infos=False)])
        markdown = render_markdown(self._result(tmp_path, baseline, candidate))
        assert "| 0 | pass→fail | 1.0000 | 0.0000 | -1.0000 | — | — |" in markdown

    def test_multiple_agents_each_get_their_own_section(self, tmp_path):
        baseline = _write_run(
            tmp_path / "multi",
            "run_a",
            [_entry(agent="a", groups=[_group(0, [1.0])]), _entry(agent="b", groups=[_group(0, [1.0])])],
        )
        candidate = _write_run(
            tmp_path / "multi",
            "run_b",
            [_entry(agent="a", groups=[_group(0, [0.0])]), _entry(agent="b", groups=[_group(0, [0.0])])],
        )
        config = ComparisonConfig.model_validate(
            {
                "baseline_rollouts_jsonl_fpath": str(baseline),
                "candidate_rollouts_jsonl_fpaths": [str(candidate)],
            }
        )
        markdown = render_markdown(build_comparison_result(config, "gym compare ..."))
        assert "## Agent: `a`" in markdown
        assert "## Agent: `b`" in markdown

    def test_warnings_section_lists_skipped_agents(self, tmp_path):
        baseline = _write_run(
            tmp_path / "warn",
            "run_a",
            [_entry(agent="a", groups=[_group(0, [1.0])]), _entry(agent="extra", groups=[_group(0, [1.0])])],
        )
        candidate = _write_run(tmp_path / "warn", "run_b", [_entry(agent="a", groups=[_group(0, [0.0])])])
        config = ComparisonConfig.model_validate(
            {
                "baseline_rollouts_jsonl_fpath": str(baseline),
                "candidate_rollouts_jsonl_fpaths": [str(candidate)],
            }
        )
        result = build_comparison_result(config, "gym compare ...")
        assert result.skipped_agents == {"baseline": ["extra"]}
        markdown = render_markdown(result)
        assert "## Warnings" in markdown
        assert "extra" in markdown


@pytest.mark.parametrize("legacy_alias_sidecars", [False, True])
def test_comparison_uses_reverification_metrics_through_alias(tmp_path, legacy_alias_sidecars):
    from nemo_gym.eval.rollout_reverification import _prepare_output_fpaths
    from nemo_gym.utils.path_utils import failures_path_for

    target = tmp_path / "original.jsonl"
    target.touch()
    alias = tmp_path / "latest.jsonl"
    alias.symlink_to(target)
    if legacy_alias_sidecars:
        failures_path_for(alias).touch()
    output = _prepare_output_fpaths("", str(alias), True, False, False).output
    aggregate_metrics_path_for(output).write_bytes(orjson.dumps([_entry()]))
    loaded = load_agg_metrics_file(str(alias), role="baseline")
    assert build_loaded_run(loaded, AGENT).key_metrics == {"mean/reward": 0.5}


def test_explicit_comparison_metrics_override_keeps_its_path(tmp_path):
    from nemo_gym.eval.comparison.loading import resolve_aggregate_metrics_fpath

    override = tmp_path / "custom_metrics.json"
    assert resolve_aggregate_metrics_fpath(str(tmp_path / "absent.jsonl"), str(override)) == override


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("stale_metrics", [False, True])
async def test_compare_reads_fresh_metrics_after_aggregation_through_alias(
    tmp_path, monkeypatch, merge, stale_metrics
):
    from unittest.mock import AsyncMock

    from nemo_gym.rollouts.rollout_collection import RolloutAggregationConfig, RolloutAggregationHelper
    from nemo_gym.rollouts.rollout_records import coverage_path_for
    from tests.unit_tests.rollouts.test_rollout_collection import (
        FakeResponse,
        compute_aggregate_metrics,
        failing_row,
        install_fake_server_client,
    )

    source = tmp_path / "source.jsonl"
    source.write_bytes(orjson.dumps(failing_row(0) | {"reward": 1.0, "response": {}}) + b"\n")
    target = tmp_path / "merged.jsonl" if merge else source
    if merge:
        target.touch()
    alias = tmp_path / "latest.jsonl"
    alias.symlink_to(target)
    if stale_metrics:
        aggregate_metrics_path_for(target).write_bytes(
            orjson.dumps([_entry(agent="my_agent", key_metrics={"mean/reward": 0.0})])
        )

    async def post(**kwargs):
        assert kwargs["url_path"] == "/aggregate_metrics"
        return FakeResponse(
            200, compute_aggregate_metrics([dict(row) for row in kwargs["json"].verify_responses]).model_dump()
        )

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    metrics = await RolloutAggregationHelper().run_from_config(
        RolloutAggregationConfig(
            input_glob=str(source), output_jsonl_fpath=str(alias), merge_shards=merge, disable_health_check=True
        )
    )
    assert metrics == aggregate_metrics_path_for(target)
    assert (
        build_loaded_run(load_agg_metrics_file(str(alias), role="baseline"), "my_agent").key_metrics["mean/reward"]
        == 1.0
    )
    assert not aggregate_metrics_path_for(alias).exists()
    coverage = coverage_path_for(target if merge else target.with_stem(target.stem + "_aggregate"))
    assert coverage.exists()
    assert alias.is_symlink()


async def test_aggregation_and_compare_retain_legacy_alias_sidecars(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from nemo_gym.rollouts.rollout_collection import RolloutAggregationConfig, RolloutAggregationHelper
    from nemo_gym.rollouts.rollout_records import coverage_path_for
    from nemo_gym.utils.path_utils import failures_path_for
    from tests.unit_tests.rollouts.test_rollout_collection import (
        FakeResponse,
        compute_aggregate_metrics,
        failing_row,
        install_fake_server_client,
    )

    target = tmp_path / "source.jsonl"
    target.write_bytes(orjson.dumps(failing_row(0) | {"reward": 1.0, "response": {}}) + b"\n")
    alias = tmp_path / "latest.jsonl"
    alias.symlink_to(target)
    failures_path_for(alias).touch()

    async def post(**kwargs):
        return FakeResponse(
            200, compute_aggregate_metrics([dict(row) for row in kwargs["json"].verify_responses]).model_dump()
        )

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    result = await RolloutAggregationHelper().run_from_config(
        RolloutAggregationConfig(
            input_glob=str(alias), output_jsonl_fpath=str(alias), merge_shards=False, disable_health_check=True
        )
    )
    assert result == aggregate_metrics_path_for(alias)
    assert (
        build_loaded_run(load_agg_metrics_file(str(alias), role="baseline"), "my_agent").key_metrics["mean/reward"]
        == 1.0
    )
    assert coverage_path_for(alias.with_stem(alias.stem + "_aggregate")).exists()
    assert not aggregate_metrics_path_for(target).exists()


@pytest.mark.parametrize("merge", [False, True])
async def test_aggregate_destination_with_competing_alias_companions_is_unchanged(tmp_path, monkeypatch, merge):
    from unittest.mock import AsyncMock

    from nemo_gym.eval.comparison.loading import resolve_aggregate_metrics_fpath
    from nemo_gym.rollouts.rollout_collection import RolloutAggregationConfig, RolloutAggregationHelper
    from nemo_gym.utils.path_utils import failures_path_for
    from tests.unit_tests.rollouts.test_rollout_collection import (
        FakeResponse,
        compute_aggregate_metrics,
        failing_row,
        install_fake_server_client,
    )

    async def post(**kwargs):
        return FakeResponse(
            200, compute_aggregate_metrics([dict(row) for row in kwargs["json"].verify_responses]).model_dump()
        )

    install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    source = tmp_path / "source.jsonl"
    source.write_bytes(orjson.dumps(failing_row(0) | {"reward": 1.0, "response": {}}) + b"\n")
    target = tmp_path / "target.jsonl"
    target.write_text("target data\n")
    alias = tmp_path / "latest.jsonl"
    alias.symlink_to(target)
    failures_path_for(alias).write_text("alias evidence\n")
    failures_path_for(target).write_text("target evidence\n")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ConfigError, match="beside the rollout alias"):
        await RolloutAggregationHelper().run_from_config(
            RolloutAggregationConfig(input_glob=str(source), output_jsonl_fpath=str(alias), merge_shards=merge)
        )
    with pytest.raises(ConfigError, match="beside the rollout alias"):
        resolve_aggregate_metrics_fpath(str(alias), None)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def _rows(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"_ng_task_index": i, "_ng_rollout_index": 0, "agent_ref": {"name": "agent"}} for i in range(count)]
    path.write_bytes(b"".join(orjson.dumps(row | {"reward": 1.0, "response": {}}) + b"\n" for row in rows))
    path.with_name(path.stem + "_materialized_inputs.jsonl").write_bytes(
        b"".join(orjson.dumps(row) + b"\n" for row in rows)
    )


def _snapshot(root: Path) -> dict:
    return {
        path: (path.readlink() if path.is_symlink() else path.read_bytes())
        for path in root.rglob("*")
        if path.is_symlink() or path.is_file()
    }


@pytest.fixture
def fake_aggregation(monkeypatch):
    # Same destination rule as the real _call_aggregate_metrics: beside the path it is given.
    async def aggregate(self, results, rows, path, *, raise_on_error=True, export=True, timeout_s=None):
        metrics = aggregate_metrics_path_for(path)
        metrics.write_bytes(orjson.dumps([{"agent_ref": {"name": "agent"}, "rows": len(results)}]))
        return metrics

    monkeypatch.setattr(collection.RolloutCollectionHelper, "_call_aggregate_metrics", aggregate)
    monkeypatch.setattr(collection, "get_exporters", list)


@pytest.mark.parametrize("target_kind", ["other_run", "one_of_two_inputs"])
async def test_metrics_only_aggregation_refuses_a_symlink_to_another_run(tmp_path, fake_aggregation, target_kind):
    _rows(tmp_path / "shards" / "a.jsonl", 2)
    _rows(tmp_path / "shards" / "b.jsonl", 3)
    if target_kind == "other_run":
        target = tmp_path / "runs" / "run3" / "rollouts.jsonl"
        _rows(target, 2)
        target.with_name("rollouts_manifest.json").write_text('{"run_id": "run3"}')
        (target.parent / "quality_summary.json").write_text('{"run3": "own health report"}')
    else:
        target = tmp_path / "shards" / "a.jsonl"
    aggregate_metrics_path_for(target).write_bytes(b'[{"agent_ref": {"name": "agent"}, "own": true}]')
    alias = tmp_path / "results" / "latest.jsonl"
    alias.parent.mkdir()
    alias.symlink_to(target)
    before = _snapshot(tmp_path)

    with pytest.raises(ConfigError, match="Metrics-only aggregation through"):
        await collection.RolloutAggregationHelper().run_from_config(
            collection.RolloutAggregationConfig(
                input_glob=str(tmp_path / "shards" / "*.jsonl"),
                output_jsonl_fpath=str(alias),
                merge_shards=False,
            )
        )

    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("destination_kind", ["dangling_alias", "direct", "directory_alias"])
async def test_metrics_only_aggregation_allows_explicit_or_new_output(tmp_path, fake_aggregation, destination_kind):
    from nemo_gym.rollouts.rollout_records import coverage_path_for

    source = tmp_path / "shards" / "source.jsonl"
    _rows(source, 2)
    target = tmp_path / "reports" / "combined.jsonl"
    target.parent.mkdir()
    target_before = None
    if destination_kind != "dangling_alias":
        _rows(target, 1)
        target_before = target.read_bytes()
    if destination_kind == "dangling_alias":
        destination = tmp_path / "latest.jsonl"
        destination.symlink_to(target)
    elif destination_kind == "directory_alias":
        alias_dir = tmp_path / "reports-alias"
        alias_dir.symlink_to(target.parent, target_is_directory=True)
        destination = alias_dir / target.name
    else:
        destination = target

    metrics = await collection.RolloutAggregationHelper().run_from_config(
        collection.RolloutAggregationConfig(
            input_glob=str(source),
            output_jsonl_fpath=str(destination),
            merge_shards=False,
            disable_health_check=True,
        )
    )
    assert metrics == aggregate_metrics_path_for(target)
    assert orjson.loads(metrics.read_bytes())[0]["rows"] == 2
    assert coverage_path_for(target.with_stem(target.stem + "_aggregate")).exists()
    if target_before is None:
        assert destination.is_symlink() and not target.exists()
    else:
        assert target.read_bytes() == target_before


async def test_merge_into_input_alias_names_the_given_output_in_refusal(tmp_path, fake_aggregation):
    source = tmp_path / "source.jsonl"
    _rows(source, 2)
    alias = tmp_path / "latest.jsonl"
    alias.symlink_to(source)
    before = _snapshot(tmp_path)
    with pytest.raises(ConfigError, match="Merged output") as error:
        await collection.RolloutAggregationHelper().run_from_config(
            collection.RolloutAggregationConfig(input_glob=str(source), output_jsonl_fpath=str(alias))
        )
    assert str(alias) in str(error.value)
    assert _snapshot(tmp_path) == before
