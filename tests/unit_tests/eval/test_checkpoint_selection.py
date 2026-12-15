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

from math import pi, sqrt
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import AggregateMetricsRequest, ConfigError
from nemo_gym.eval.comparison.diff import selection_score_and_standard_error
from nemo_gym.eval.comparison.loading import LoadedRun
from nemo_gym.eval.comparison.report import render_key_metrics_tables, render_markdown, summary_lines
from nemo_gym.eval.comparison.runner import build_comparison_result
from nemo_gym.eval.comparison.schema import ComparisonConfig
from nemo_gym.utils.path_utils import aggregate_metrics_path_for, provenance_path_for
from resources_servers.mcqa.app import MCQAResourcesServer, MCQAResourcesServerConfig
from tests.unit_tests.eval.test_comparison_pooling import METRIC, _entry, _write_run


async def test_pass_at_one_accuracy_selection_uses_mcqa_aggregate_standard_errors(tmp_path: Path) -> None:
    metric = "pass@1[avg-of-2]/accuracy"
    server = MCQAResourcesServer(
        config=MCQAResourcesServerConfig(host="127.0.0.1", port=12345, entrypoint="app.py", name="mcqa"),
        server_client=MagicMock(spec=ServerClient),
    )

    async def write_checkpoint(name: str, task_rewards: list[list[int]]) -> str:
        responses = [
            {
                "_ng_task_index": task,
                "_ng_rollout_index": repeat,
                "reward": reward,
                "extracted_answer": "A" if reward else "B",
            }
            for task, rewards in enumerate(task_rewards)
            for repeat, reward in enumerate(rewards)
        ]
        aggregate = await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=responses))
        return _write_run(tmp_path, name, [{"agent_ref": {"name": name}, **aggregate.model_dump()}])

    baseline = await write_checkpoint("baseline", [[1, 0], [1, 0]])
    stable = await write_checkpoint("stable", [[1, 1], [0, 0]])
    best = await write_checkpoint("best", [[1, 1], [1, 0]])
    result = build_comparison_result(
        ComparisonConfig(
            baseline_rollouts_jsonl_fpath=baseline, candidate_rollouts_jsonl_fpaths=[stable, best], maximize=metric
        ),
        "gym eval compare",
    )

    # Repeat accuracies in percentage points are (50, 50) and (100, 50).
    assert result.selection.winner_index == 1
    assert [candidate.standard_error for candidate in result.selection.candidates] == pytest.approx([0.0, 25.0])
    value = next(row for row in result.comparisons[0].metrics if row.metric == metric).candidates[0]
    assert value.delta == pytest.approx(25.0)
    assert value.expected_selection_bias == pytest.approx(25.0 / sqrt(2 * pi))
    assert value.delta_ci_low is None and value.delta_ci_high is None
    assert f"| `{metric}` | +25.00 | +9.974 |" in render_markdown(result)


@pytest.mark.parametrize(
    ("whole_run_se", "repeat_mean", "repeat_scores", "expected"),
    [
        (5.0, None, [72.0, 78.0], (75.0, 5.0)),
        (5.0, 80.0, [], (80.0, None)),
        (5.0, 80.0, [73.0, 87.0], (80.0, 7.0)),
        (0.0, None, [], (75.0, 0.0)),
        (-5.0, None, [], (75.0, None)),
        (float("inf"), None, [], (75.0, None)),
        (float("nan"), None, [], (75.0, None)),
    ],
)
def test_whole_run_standard_error_matches_the_selected_score(whole_run_se, repeat_mean, repeat_scores, expected):
    metrics = {"score": 75.0, "score/std_err_across_runs": whole_run_se}
    if repeat_mean is not None:
        metrics["mean_across_repeats/score"] = repeat_mean
    run = LoadedRun(
        agent_name="agent",
        agent_metrics=metrics,
        key_metrics={},
        group_level_metrics=[],
        repeat_level_metrics=[{"score": value} for value in repeat_scores],
    )
    assert selection_score_and_standard_error(run, "score") == pytest.approx(expected)


@pytest.mark.parametrize("all_candidates", [False, True])
@pytest.mark.parametrize("winner_agent", ["code_agent", "math_agent"])
def test_winner_recap_names_the_resolved_agents(tmp_path: Path, all_candidates: bool, winner_agent: str) -> None:
    def entry(agent: str, score: float) -> dict:
        return {"agent_ref": {"name": agent}, "agent_metrics": {METRIC: score}, "repeat_level_metrics": []}

    baseline = _write_run(tmp_path, "baseline", [entry("math_agent", 0.4), entry("unused_agent", 0.8)])
    first = _write_run(tmp_path, "first", [entry("math_agent", 0.6)])
    best = _write_run(tmp_path, "best", [entry(winner_agent, 0.9)])
    result = build_comparison_result(
        ComparisonConfig(
            baseline_rollouts_jsonl_fpath=baseline,
            candidate_rollouts_jsonl_fpaths=[first, best],
            agent_name="math_agent",
            all_candidates=all_candidates,
        ),
        "gym eval compare",
    )

    recap = summary_lines(result, [])
    winner_line = next(line for line in recap if line.startswith("Winner for highest"))
    label = "candidate" if all_candidates else "checkpoint"
    expected = f"Winner for highest {METRIC}: {label} 2 ({best})"
    if winner_agent == "math_agent":
        assert "Agents compared: math_agent" in recap
        assert winner_line == f"{expected}."
    else:
        assert "Baseline agent: math_agent" in recap
        assert winner_line == f"{expected} (candidate agent 'code_agent', baseline agent 'math_agent')."


def test_pooled_candidate_uses_all_repeats_and_skips_incomplete_metrics(tmp_path):
    baseline, competitor = [
        _write_run(
            tmp_path,
            name,
            [{"agent_ref": {"name": name}, "agent_metrics": {METRIC: score}, "repeat_level_metrics": []}],
        )
        for name, score in (("baseline", 0.1), ("competitor", 0.6))
    ]
    first = _entry([0.0, 0.2], agent="alpha")
    first["repeat_level_metrics"][0]["aux"] = 0.3
    second = _entry([1.0, 1.0, 1.0, 1.0], agent="beta")
    left = _write_run(tmp_path, "left", [first])
    right = _write_run(tmp_path, "right", [second])
    incomplete = _entry([1.0, 1.0], agent="partial")
    del incomplete["repeat_level_metrics"][1][METRIC]
    partial = _write_run(tmp_path, "partial", [incomplete])
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=baseline,
        candidate_rollouts_jsonl_fpaths=[competitor, [left, right], [partial]],
        maximize=METRIC,
        candidates_without_runs=5,
    )
    result = build_comparison_result(config, "gym eval compare")
    assert result.selection.winner_index == 1
    assert result.selection.excluded_indices == [2]
    assert result.selection.missing_standard_error_indices == [0]
    assert result.selection.candidates_without_runs == 5
    assert result.selection.imputed_standard_error is None
    assert result.selection.candidates[1].score == pytest.approx(0.7)
    assert result.selection.candidates[1].standard_error == pytest.approx(sqrt(1.1 / 30))
    assert result.selection.candidates[1].agents == ["alpha", "beta"]
    (row,) = result.comparisons[0].metrics
    assert row.metric == METRIC
    assert row.candidates[0].delta == pytest.approx(0.6)
    assert row.candidates[0].expected_selection_bias is None


def test_selects_ambiguous_environment_and_keeps_different_singletons(tmp_path):
    base = _write_run(tmp_path, "base", [_entry([0.1, 0.2], agent="baseline_agent")])
    keep = _entry([0.6, 0.8], agent="a")
    keep.update(_ng_environment_server="chosen_environment")
    keep["agent_metrics"].update({"mean_across_repeats/mean/reward": 0.7, "se_across_repeats/mean/reward": 0.123})
    discard = _entry([0.2, 0.3], agent="b")
    first = _write_run(tmp_path, "first", [discard, keep])
    excluded = _write_run(tmp_path, "excluded", [{"agent_ref": {"name": "own_agent"}, "repeat_level_metrics": []}])
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=base,
        candidate_rollouts_jsonl_fpaths=[first, excluded],
        maximize=METRIC,
    )
    with pytest.raises(ConfigError, match="multiple aggregate entries.*--candidate-agents.*chosen_environment"):
        build_comparison_result(config, "gym eval compare")
    config.candidate_agent_names = ["chosen_environment"]
    result = build_comparison_result(config, "gym eval compare")
    assert [record.agents for record in result.selection.candidates] == [["a"], ["own_agent"]]
    chosen = result.selection.candidates[0]
    assert (chosen.score, chosen.standard_error) == (0.7, 0.123)
    row = next(row for row in result.comparisons[0].metrics if row.metric == METRIC)
    assert row.candidates[0].expected_selection_bias == 0


@pytest.mark.parametrize("recorded_se", [None, 0])
@pytest.mark.parametrize(("without_runs", "expected_bias"), [(0, 0.0), (7, None)])
def test_one_supplied_score_without_an_estimable_se(tmp_path, recorded_se, without_runs, expected_bias):
    base = _write_run(
        tmp_path,
        "base",
        [{"agent_ref": {"name": "b"}, "agent_metrics": {"different": 17}, "repeat_level_metrics": []}],
    )
    entry = _entry([0.5], agent="c")
    if recorded_se is not None:
        entry["agent_metrics"][f"se_across_repeats/{METRIC}"] = recorded_se
    cand = _write_run(tmp_path, "cand", [entry])
    result = build_comparison_result(
        ComparisonConfig(
            baseline_rollouts_jsonl_fpath=base,
            candidate_rollouts_jsonl_fpaths=[cand],
            maximize=METRIC,
            candidates_without_runs=without_runs,
        ),
        "gym eval compare",
    )
    assert result.selection.competed == 1
    assert result.selection.missing_standard_error_indices == [0]
    row = next(row for row in result.comparisons[0].metrics if row.metric == METRIC)
    assert row.candidates[0].delta is None
    assert row.candidates[0].expected_selection_bias == expected_bias
    assert result.selection.imputed_standard_error is None


def test_no_eligible_checkpoint_names_every_exclusion(tmp_path):
    base, first, second = [_write_run(tmp_path, name, [_entry([0, 1])]) for name in ("b", "first", "second")]
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=base, candidate_rollouts_jsonl_fpaths=[first, second], minimize="latency"
    )
    with pytest.raises(ConfigError, match="0 competed") as exc:
        build_comparison_result(config, "gym eval compare")
    assert first in str(exc.value) and second in str(exc.value)


def test_repeated_source_across_checkpoint_groups_cannot_compete_twice(tmp_path):
    base, first, second = [_write_run(tmp_path, name, [_entry([0, 1])]) for name in ("b", "first", "second")]
    link = tmp_path / "alias"
    link.symlink_to(Path(first).parent, target_is_directory=True)
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=base,
        candidate_rollouts_jsonl_fpaths=[first, [second, str(link / "rollouts.jsonl")]],
        maximize=METRIC,
    )
    with pytest.raises(ConfigError, match=r"reused by candidate\[0\] and candidate\[2\]"):
        build_comparison_result(config, "gym eval compare")


def test_pooled_tokens_require_repeat_rows_but_accept_missing_token_observations(tmp_path):
    token = "mean_completion_tokens"
    base = _write_run(
        tmp_path, "baseline", [{"agent_ref": {"name": "b"}, "agent_metrics": {token: 12}, "repeat_level_metrics": []}]
    )
    measured = _write_run(
        tmp_path,
        "measured",
        [
            {
                "agent_ref": {"name": "measured"},
                "repeat_level_metrics": [
                    {"_ng_rollout_index": 0, token: 4},
                    {"_ng_rollout_index": 1, token: 8},
                ],
            }
        ],
    )
    empty = _write_run(tmp_path, "empty", [{"agent_ref": {"name": "empty"}, "repeat_level_metrics": []}])
    unaccounted = _write_run(tmp_path, "unaccounted", [_entry([0.1, 0.2])])
    # This second checkpoint has token accounting but one of its sources has no repeat rows.
    lower = _write_run(
        tmp_path,
        "lower",
        [{"agent_ref": {"name": "lower"}, "repeat_level_metrics": [{"_ng_rollout_index": 0, token: 1}]}],
    )
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=base,
        candidate_rollouts_jsonl_fpaths=[[empty, lower], [unaccounted, measured]],
        minimize=token,
    )
    result = build_comparison_result(config, "gym eval compare")
    assert result.selection.winner_index == 1
    assert result.selection.excluded_indices == [0]
    excluded, winner = result.selection.candidates
    (reported,) = result.candidates
    assert reported.index == result.selection.winner_index
    assert [source.rollouts_jsonl_fpath for source in reported.sources] == winner.run_paths
    assert excluded.exclusion_reason.startswith("No repeat observations in")
    assert str(aggregate_metrics_path_for(Path(empty))) in excluded.exclusion_reason
    assert (winner.score, winner.standard_error) == (6, 2)
    row = next(row for row in result.comparisons[0].metrics if row.metric == token)
    assert row.candidates[0].delta == -6


def test_baseline_pooling_has_the_same_observation_requirements_with_selection(tmp_path):
    left = _write_run(tmp_path, "left", [_entry([0.1, 0.3])])
    right_entry = _entry([0.6, 0.7, 0.8])
    right = _write_run(tmp_path, "right", [right_entry])
    candidate = _write_run(tmp_path, "candidate", [_entry([0.3, 0.7])])

    def compare(**selection):
        return build_comparison_result(
            ComparisonConfig(
                baseline_rollouts_jsonl_fpaths=[left, right],
                candidate_rollouts_jsonl_fpaths=[candidate],
                **selection,
            ),
            "gym eval compare",
        )

    ordinary = compare()
    selected = compare(maximize=METRIC)
    assert selected.baseline == ordinary.baseline
    original = next(row for row in ordinary.comparisons[0].metrics if row.metric == METRIC)
    ranked = next(row for row in selected.comparisons[0].metrics if row.metric == METRIC)
    assert ranked.baseline == original.baseline
    assert ranked.candidates[0].delta == original.candidates[0].delta

    del right_entry["repeat_level_metrics"][1][METRIC]
    _write_run(tmp_path, "right", [right_entry])
    with pytest.raises(ConfigError, match="Cannot pool metric") as ordinary_error:
        compare()
    with pytest.raises(ConfigError) as selection_error:
        compare(maximize=METRIC)
    assert str(selection_error.value) == str(ordinary_error.value)


@pytest.mark.parametrize(("has_interval", "expected_se"), [(True, 0.0), (False, None)])
def test_stored_zero_se_needs_evidence_specific_to_selected_metric(tmp_path, has_interval, expected_se):
    base = _write_run(tmp_path, "baseline", [_entry([0.1, 0.2])])
    entry = _entry([0.3, 0.3, 0.3, 0.3])
    entry["repeat_level_metrics"] = []
    entry["agent_metrics"] = {METRIC: 0.3, f"se_across_repeats/{METRIC}": 0.0}
    if has_interval:
        entry["agent_metrics"].update(
            {f"ci_low_95_across_repeats/{METRIC}": 0.3, f"ci_high_95_across_repeats/{METRIC}": 0.3}
        )
    candidate = _write_run(tmp_path, "candidate", [entry])
    result = build_comparison_result(
        ComparisonConfig(
            baseline_rollouts_jsonl_fpath=base,
            candidate_rollouts_jsonl_fpaths=[candidate],
            maximize=METRIC,
            candidates_without_runs=2,
        ),
        "gym eval compare",
    )
    (winner,) = result.selection.candidates
    assert winner.standard_error == expected_se
    row = next(row for row in result.comparisons[0].metrics if row.metric == METRIC)
    assert row.candidates[0].expected_selection_bias == expected_se
    if has_interval:
        markdown = render_markdown(result)
        assert "+0 is the estimated average error in the selected score" in markdown
        assert "With these estimated standard errors, the model predicts no average selection error." in markdown
        assert "chance alone decides" not in markdown
        assert "Subtracting the estimated bias" not in markdown


def test_all_candidates_compare_independently_with_pooled_sources_and_overrides(tmp_path):
    base_paths = [
        _write_run(tmp_path, "b1", [_entry([0, 0.2], agent="b")]),
        _write_run(tmp_path, "b2", [_entry([0.4, 0.6], agent="b")]),
    ]
    first = _write_run(tmp_path, "first", [_entry([0, 0.2], agent="other"), _entry([0.6, 0.8], agent="a")])
    second = _write_run(tmp_path, "second", [_entry([0.9, 0.9], agent="z")])
    third_entry = _entry([0.3, 0.7], agent="c")
    third_entry["agent_metrics"][METRIC] = 0.5
    third = _write_run(tmp_path, "third", [third_entry])
    # Make the aggregate override necessary to read the final checkpoint.
    override = aggregate_metrics_path_for(Path(third)).rename(tmp_path / "separate.json")
    aggregates = [str(aggregate_metrics_path_for(Path(path))) for path in [first, second]] + [str(override)]

    def compare(**candidates):
        return build_comparison_result(
            ComparisonConfig(baseline_rollouts_jsonl_fpaths=base_paths, confidence_level=0.90, **candidates),
            "gym eval compare",
        )

    result = compare(
        candidate_rollouts_jsonl_fpaths=[[first, second], third],
        candidate_agent_names=["a"],
        candidate_aggregate_metrics_fpaths=aggregates,
        all_candidates=True,
    )
    expected_inputs = {Path(path).resolve() for path in (*base_paths, first, second, third, *aggregates)}
    expected_inputs.update(aggregate_metrics_path_for(Path(path)).resolve() for path in base_paths)
    # The model check reads each source's provenance file, so a confirmation's reports must not overwrite it either.
    expected_inputs.update(provenance_path_for(Path(path)).resolve() for path in (*base_paths, first, second, third))
    assert set(result.resolved_input_paths) == expected_inputs
    ordinary = [
        compare(pooled_candidate_rollouts_jsonl_fpaths=[first, second], candidate_agent_names=["a", "z"]),
        compare(
            candidate_rollouts_jsonl_fpaths=[third],
            candidate_agent_names=["c"],
            candidate_aggregate_metrics_fpaths=[str(override)],
        ),
    ]
    assert result.selection.metric == METRIC
    assert result.selection.winner_index == 0
    assert [candidate.index for candidate in result.candidates] == [0, 1]
    assert [comparison.candidate_index for comparison in result.comparisons] == [0, 1]
    rewards = [next(row for row in comparison.metrics if row.metric == METRIC) for comparison in result.comparisons]
    assert [row.candidates[0].delta for row in rewards] == pytest.approx([0.5, 0.2])
    # Compare the ordinary pairwise results independently of screening bias and checkpoint references.
    references = {
        "candidate_index": True,
        "metrics": {"__all__": {"present_in": True, "candidates": {"__all__": {"expected_selection_bias"}}}},
        "flips": {"__all__": {"candidate_index"}},
    }
    for index, expected in enumerate(ordinary):
        assert result.baseline == expected.baseline
        assert result.candidates[index].model_dump(exclude={"index"}) == expected.candidates[0].model_dump(
            exclude={"index"}
        )
        pair = result.comparisons[index]
        (standalone,) = expected.comparisons
        assert pair.model_dump(exclude=references) == standalone.model_dump(exclude=references)
        assert [summary.candidate_index for summary in pair.flips] == [index]
        for row, original in zip(pair.metrics, standalone.metrics, strict=True):
            assert row.present_in == [
                f"candidate[{index}]" if side == "candidate[0]" else side for side in original.present_in
            ]


def test_all_candidates_report_bias_only_for_the_best_metric_and_keep_excluded_checkpoint(tmp_path):
    def write(name, score, aux):
        metrics = {"aux": aux}
        repeats = [{"_ng_rollout_index": i, "aux": aux} for i in range(2)]
        if score is not None:
            metrics[METRIC] = score
            repeats[0][METRIC], repeats[1][METRIC] = score - 1, score + 1
        entry = {"agent_ref": {"name": name}, "agent_metrics": metrics, "repeat_level_metrics": repeats}
        return _write_run(tmp_path, name, [entry])

    base = write("baseline", 10, 4)
    others = [write("first", 12, 3), write("second", 9, 5), write("third", None, 10)]
    result = build_comparison_result(
        ComparisonConfig(
            baseline_rollouts_jsonl_fpath=base,
            candidate_rollouts_jsonl_fpaths=others,
            all_candidates=True,
            minimize=METRIC,
        ),
        "gym eval compare",
    )
    assert result.selection.winner_index == 1
    assert result.selection.excluded_indices == [2]
    assert result.selection.competed == 2
    assert [candidate.rollouts_jsonl_fpath for candidate in result.candidates] == list(map(Path, others))
    metrics = [{row.metric: row.candidates[0] for row in comparison.metrics} for comparison in result.comparisons]
    assert [rows["aux"].delta for rows in metrics] == [-1, 1, 6]
    assert all(rows["aux"].expected_selection_bias is None for rows in metrics)
    assert metrics[0][METRIC].delta == 2
    assert metrics[0][METRIC].expected_selection_bias is None
    assert metrics[1][METRIC].delta == -1
    assert metrics[1][METRIC].expected_selection_bias == pytest.approx(-1 / sqrt(pi), abs=1e-11)
    assert metrics[2][METRIC] is None
    markdown = render_markdown(result)
    assert "## Candidate 3 (third) vs baseline (excluded from selection)" in markdown
    assert f"Excluded candidate 3 ({others[2]})" in markdown


def test_default_screen_requires_independent_sources_across_checkpoints(tmp_path):
    base = _write_run(tmp_path, "baseline", [_entry([0, 0])])
    shared = _write_run(tmp_path, "shared", [_entry([0.2, 0.2])])
    left = _write_run(tmp_path, "left", [_entry([0.4, 0.4])])
    right = _write_run(tmp_path, "right", [_entry([0.8, 0.8])])
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=base,
        candidate_rollouts_jsonl_fpaths=[[shared, left], [shared, right]],
        all_candidates=True,
    )
    with pytest.raises(ConfigError, match=r"reused by candidate\[0\] and candidate\[2\]") as exc:
        build_comparison_result(config, "gym eval compare")
    message = str(exc.value)
    assert str(aggregate_metrics_path_for(Path(shared))) in message
    assert "selection assumes independent checkpoint scores" in message
    assert "overlap is only between candidate checkpoints" in message
    assert "separate comparison against the baseline for each checkpoint" in message

    within_group = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=base,
        candidate_rollouts_jsonl_fpaths=[left, [shared, shared]],
        all_candidates=True,
    )
    with pytest.raises(ConfigError, match=r"reused by candidate\[1\] and candidate\[2\]") as exc:
        build_comparison_result(within_group, "gym eval compare")
    assert str(aggregate_metrics_path_for(Path(shared))) in str(exc.value)
    assert "Remove duplicate sources within a pooled run" in str(exc.value)


def test_disjoint_metrics_in_one_pair_preserve_other_candidate_comparisons(tmp_path):
    def write(name, metric, value, *, missing_count=0):
        repeats = [{"_ng_rollout_index": 0, metric: value, "sample_count": 1, "missing_count": missing_count}]
        entry = {"agent_ref": {"name": "agent"}, "agent_metrics": {metric: value}, "repeat_level_metrics": repeats}
        return _write_run(tmp_path, name, [entry])

    base = write("baseline", METRIC, 3)
    comparable = write("comparable", METRIC, 7)
    different = write("different", "aux", 8, missing_count=1)

    def compare(candidates):
        return build_comparison_result(
            ComparisonConfig(
                baseline_rollouts_jsonl_fpath=base, candidate_rollouts_jsonl_fpaths=candidates, all_candidates=True
            ),
            "gym eval compare",
        )

    with pytest.warns(UserWarning, match=r"Candidate\[0\] agent 'agent' has incomplete"):
        with pytest.raises(ConfigError, match="Baseline and candidate share no metric keys"):
            compare([different])
    with pytest.warns(UserWarning, match=r"Candidate\[1\] agent 'agent' has incomplete"):
        result = compare([comparable, different])
    first, second = result.comparisons
    assert first.metrics[0].candidates[0].delta == 4
    only_baseline, only_candidate = second.metrics
    assert (only_baseline.metric, only_baseline.baseline.value, only_baseline.candidates) == (METRIC, 3, [None])
    assert only_baseline.present_in == ["baseline"]
    assert (only_candidate.metric, only_candidate.baseline, only_candidate.candidates[0].value) == ("aux", None, 8)
    assert only_candidate.present_in == ["candidate[1]"]
    assert only_candidate.candidates[0].delta is None

    first_table, second_table = render_key_metrics_tables(result)
    assert first_table.caption is None
    assert "no metrics in common" in second_table.caption
    first_section, second_section = render_markdown(result).split("## Candidate 2 (different)")
    assert second_table.caption not in first_section
    assert second_table.caption in second_section


@pytest.mark.parametrize(
    ("scores_and_ses", "imputed_se", "expected_max"),
    [
        pytest.param([(2, 5)], 5, 7.11800153022639, id="only-winner"),
        pytest.param([(6, 1), (2, 5)], 3, 4.56636428238014, id="two-supplied"),
        pytest.param([(2, 1), (6, 9), (4, 2), (None, 100)], 2, 5.05322839877358, id="three-with-scores"),
    ],
)
@pytest.mark.parametrize(("direction", "extreme"), [("maximize", max), ("minimize", min)])
def test_additional_candidates_use_median_competing_se_without_entering_the_ranking(
    tmp_path, scores_and_ses, imputed_se, expected_max, direction, extreme
):
    base = _write_run(tmp_path, "baseline", [_entry([0, 0])])
    paths = []
    for i, (score, se) in enumerate(scores_and_ses):
        entry = {
            "agent_ref": {"name": "agent"},
            "agent_metrics": {METRIC: score, f"se_across_repeats/{METRIC}": se},
            "repeat_level_metrics": [],
        }
        paths.append(_write_run(tmp_path, f"checkpoint{i}", [entry]))
    scores = [score for score, _ in scores_and_ses]
    eligible_scores = [score for score in scores if score is not None]
    without_runs = 8 - len(eligible_scores)
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=base,
        candidate_rollouts_jsonl_fpaths=paths,
        candidates_without_runs=without_runs,
        **{direction: METRIC},
    )
    result = build_comparison_result(config, "gym eval compare")
    selection = result.selection
    assert [entry.score for entry in selection.candidates] == scores
    assert selection.winner_index == scores.index(extreme(eligible_scores))
    assert selection.competed == len(eligible_scores)
    assert selection.excluded_indices == [i for i, score in enumerate(scores) if score is None]
    assert selection.candidates_without_runs == without_runs
    assert selection.imputed_standard_error == imputed_se
    # Independent reference: integrate x against the maximum density, Σᵢ fᵢ(x) ∏ⱼ≠ᵢ Fⱼ(x),
    # for the eight scales in each screen (five 2s are added for the last case).
    expected_bias = expected_max if direction == "maximize" else -expected_max
    (candidate,) = result.candidates
    assert candidate.rollouts_jsonl_fpath == Path(paths[selection.winner_index])
    row = next(row for row in result.comparisons[0].metrics if row.metric == METRIC)
    assert row.candidates[0].expected_selection_bias == pytest.approx(expected_bias, abs=1e-10)


@pytest.mark.parametrize(("without_runs", "expected"), [(1, 3 / (2 * sqrt(pi))), (30, None)])
def test_extreme_finite_ses_preserve_winner_and_representable_bias(tmp_path, without_runs, expected):
    # The median is 1e308, even though summing its two central values would overflow.
    scale = 1e308

    def write(name, score):
        entry = {
            "agent_ref": {"name": name},
            "agent_metrics": {METRIC: score, f"se_across_repeats/{METRIC}": scale},
            "repeat_level_metrics": [],
        }
        return _write_run(tmp_path, name, [entry])

    base = write("baseline", 0.0)
    paths = [write("low", 1.0), write("high", 2.0)]
    result = build_comparison_result(
        ComparisonConfig(
            baseline_rollouts_jsonl_fpath=base,
            candidate_rollouts_jsonl_fpaths=paths,
            candidates_without_runs=without_runs,
            maximize=METRIC,
        ),
        "gym eval compare",
    )
    assert result.selection.winner_index == 1
    assert result.selection.imputed_standard_error == scale
    metric = next(row for row in result.comparisons[0].metrics if row.metric == METRIC).candidates[0]
    assert metric.delta == 2.0
    if expected is None:
        assert "expected_selection_bias" not in metric.model_dump()
        assert "estimate exceeds the floating-point range" in render_markdown(result)
    else:
        assert metric.expected_selection_bias / scale == pytest.approx(expected, abs=1e-11)


def test_no_default_score_explains_metric_override_and_can_show_all_pairs(tmp_path):
    def write(name, score):
        return _write_run(
            tmp_path,
            name,
            [{"agent_ref": {"name": "agent"}, "agent_metrics": {"latency": score}, "repeat_level_metrics": []}],
        )

    baseline, fast, slow = (write(name, value) for name, value in [("baseline", 10), ("fast", 8), ("slow", 11)])
    config = ComparisonConfig(
        baseline_rollouts_jsonl_fpath=baseline, candidate_rollouts_jsonl_fpaths=[fast, slow], candidates_without_runs=3
    )
    with pytest.raises(ConfigError, match=r"mean/reward.*--maximize METRIC or --minimize METRIC"):
        build_comparison_result(config, "gym eval compare")
    result = build_comparison_result(config.model_copy(update={"all_candidates": True}), "gym eval compare")
    serialized = result.model_dump()
    assert "selection" not in serialized
    reason = serialized["selection_unavailable_reason"]
    assert "mean/reward" in reason and "No winner or selection bias" in reason
    assert "Additional checkpoints without runs: 3" in reason
    assert [pair.metrics[0].candidates[0].delta for pair in result.comparisons] == [-2, 1]
    assert all(pair.metrics[0].candidates[0].expected_selection_bias is None for pair in result.comparisons)


def test_no_default_score_keeps_independence_checks_within_each_pooled_pair(tmp_path):
    def write(name, latency):
        entry = {
            "agent_ref": {"name": "agent"},
            "agent_metrics": {"latency": latency},
            "repeat_level_metrics": [{"_ng_rollout_index": 0, "latency": latency}],
        }
        return _write_run(tmp_path, name, [entry])

    base, shared, first, second = [
        write(name, value) for name, value in (("base", 10), ("shared", 8), ("first", 6), ("second", 14))
    ]

    def compare(groups, **baseline):
        config = ComparisonConfig(
            candidate_rollouts_jsonl_fpaths=groups,
            all_candidates=True,
            **(baseline or {"baseline_rollouts_jsonl_fpath": base}),
        )
        return build_comparison_result(config, "gym eval compare")

    result = compare([base, [shared, first], [shared, second]])
    assert result.selection is None
    assert [pair.metrics[0].candidates[0].delta for pair in result.comparisons] == [0, -3, 1]

    with pytest.raises(ConfigError, match=r"reused by candidate\[1\] and candidate\[2\]") as exc:
        compare([first, [shared, shared]])
    assert "selection assumes independent checkpoint scores" not in str(exc.value)
    with pytest.raises(ConfigError, match=r"reused by baseline\[0\] and candidate\[1\]"):
        compare([first, [base, shared]])
    with pytest.raises(ConfigError, match=r"reused by baseline\[0\] and candidate\[1\]"):
        compare([first, base], baseline_rollouts_jsonl_fpaths=[base, shared])
