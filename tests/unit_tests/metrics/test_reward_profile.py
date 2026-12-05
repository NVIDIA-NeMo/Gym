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


import math
import os
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
import pytest

from nemo_gym.config.global_config import ROLLOUT_ID_KEY_NAME, ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME
from nemo_gym.metrics.reward_profile import (
    RewardProfiler,
    compute_aggregate_metrics,
    coverage_by_agent,
    select_measured,
)


def _row(task_idx: int, rollout_idx: int) -> dict:
    return {
        "_ng_task_index": task_idx,
        "_ng_rollout_index": rollout_idx,
        "responses_create_params": {"input": []},
        "agent_ref": {"name": "my_agent"},
        "task": task_idx,
    }


def _result(task_idx: int, rollout_idx: int, reward: float = 1.0, total_tokens: int = 7) -> dict:
    return {
        "_ng_task_index": task_idx,
        "_ng_rollout_index": rollout_idx,
        "response": {"usage": {"total_tokens": total_tokens}},
        "reward": reward,
    }


def _binary_profile_data(outcomes: list[list[float]]) -> tuple[list[dict], list[dict]]:
    rows, results = [], []
    for task, rewards in enumerate(outcomes):
        for rollout, reward in enumerate(rewards):
            rows.append(_row(task, rollout))
            results.append(_result(task, rollout, reward))
    return rows, results


class TestBayesAtNProfile:
    @pytest.mark.parametrize(
        "outcomes, mean, variance",
        [
            ([[0, 0], [1, 1]], Fraction(1, 2), Fraction(3, 160)),
            ([[0, 1], [0, 1]], Fraction(1, 2), Fraction(1, 40)),
            ([[0]], Fraction(1, 3), Fraction(1, 18)),
            ([[True]], Fraction(2, 3), Fraction(1, 18)),
            ([[0, 0], [0, 0]], Fraction(1, 4), Fraction(3, 160)),
            ([[1, 1], [1, 1]], Fraction(3, 4), Fraction(3, 160)),
        ],
    )
    def test_exact_question_posteriors(self, outcomes, mean, variance) -> None:
        rows, results = _binary_profile_data(outcomes)
        original = deepcopy((rows, results))
        metrics = RewardProfiler().compute_bayes_at_n_metrics(rows[::-1], results[::-1])["my_agent"]
        n = len(outcomes[0])
        assert metrics[f"bayes@{n}/reward"] == pytest.approx(float(mean), abs=1e-15)
        assert metrics[f"std/bayes@{n}/reward"] == pytest.approx(math.sqrt(variance), abs=1e-15)
        assert (rows, results) == original

    @pytest.mark.parametrize("shape", [(1, 5), (17, 8), (164, 64)])
    def test_fraction_oracle(self, shape) -> None:
        m, n = shape
        outcomes = np.random.default_rng(2026).integers(0, 2, size=shape).tolist()
        successes = [sum(row) for row in outcomes]
        expected_mean = sum(Fraction(s + 1, n + 2) for s in successes) / m
        expected_variance = sum(Fraction((s + 1) * (n - s + 1), (n + 2) ** 2 * (n + 3)) for s in successes) / m**2
        metrics = RewardProfiler().compute_bayes_at_n_metrics(*_binary_profile_data(outcomes))["my_agent"]
        assert metrics[f"bayes@{n}/reward"] == pytest.approx(float(expected_mean), rel=1e-14)
        assert metrics[f"std/bayes@{n}/reward"] == pytest.approx(math.sqrt(expected_variance), rel=1e-14)

    @pytest.mark.parametrize("reward", [None, "1", 0.5, -1, 2, float("nan"), float("inf"), 1 + 0j])
    def test_requires_binary_numeric_rewards(self, reward) -> None:
        rows, results = _binary_profile_data([[reward]])
        with pytest.raises(ValueError, match="binary rewards"):
            RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    def test_missing_reward_is_not_a_failure(self) -> None:
        rows, results = _binary_profile_data([[0]])
        results[0].pop("reward")
        with pytest.raises(ValueError, match="binary rewards"):
            RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    @pytest.mark.parametrize("field", ["mask_sample", "_ng_failure_class", "_ng_no_persist"])
    def test_rejects_unmeasured_results(self, field) -> None:
        rows, results = _binary_profile_data([[0, 1]])
        results[0][field] = True
        with pytest.raises(ValueError, match="measured, unmasked"):
            RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    @pytest.mark.parametrize("missing_task", [False, True])
    def test_manifest_keeps_missing_trials_and_whole_tasks(self, missing_task) -> None:
        rows, results = _binary_profile_data([[0, 0], [1, 1]])
        results = results[:2] if missing_task else results[:-1]
        with pytest.raises(ValueError, match="Missing rollout results"):
            RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    @pytest.mark.parametrize("kind", ["input", "result", "extra", "ragged", "empty"])
    def test_rejects_invalid_cohorts(self, kind) -> None:
        rows, results = _binary_profile_data([[0, 0], [1, 1]])
        if kind == "input":
            rows.append(deepcopy(rows[0]))
        elif kind == "result":
            results.append(deepcopy(results[0]))
        elif kind == "extra":
            results.append(_result(5, 0))
        elif kind == "ragged":
            rows.pop()
            results.pop()
        else:
            rows, results = [], []
        with pytest.raises(ValueError):
            RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    @pytest.mark.parametrize("value", [None, True, -1, "0", 0.5])
    @pytest.mark.parametrize("key", [TASK_INDEX_KEY_NAME, ROLLOUT_INDEX_KEY_NAME])
    @pytest.mark.parametrize("side", ["input", "result"])
    def test_requires_integer_identities(self, value, key, side) -> None:
        rows, results = _binary_profile_data([[0]])
        (rows if side == "input" else results)[0][key] = value
        with pytest.raises(ValueError, match="nonnegative integer"):
            RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    def test_requires_a_run_identity(self) -> None:
        rows, results = _binary_profile_data([[0]])
        rows[0].pop("agent_ref")
        with pytest.raises(ValueError, match="identity"):
            RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    @pytest.mark.parametrize("field", ["input", "temperature", "verifier_metadata"])
    def test_repeated_inputs_must_agree(self, field) -> None:
        rows, results = _binary_profile_data([[0, 1]])
        if field == "verifier_metadata":
            rows[1][field] = {"answer": "changed"}
        else:
            rows[1]["responses_create_params"][field] = "changed"
        with pytest.raises(ValueError, match="identical repeated task inputs"):
            RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    @pytest.mark.parametrize("seeds, valid", [([0, 1], True), ([0, 0], False), ([True, 1], False)])
    def test_native_seed_variation(self, seeds, valid) -> None:
        rows, results = _binary_profile_data([[0, 1]])
        for row, seed in zip(rows, seeds):
            row["responses_create_params"]["metadata"] = {"extra_body": orjson.dumps({"seed": seed}).decode()}
        original = deepcopy(rows)
        if valid:
            metrics = RewardProfiler().compute_bayes_at_n_metrics(rows, results)["my_agent"]
            assert metrics["bayes@2/reward"] == 0.5
            assert rows == original
        else:
            with pytest.raises(ValueError, match="distinct integer RNG seeds"):
                RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    @pytest.mark.parametrize("extra_body", ["not json", "[]", "null"])
    def test_invalid_native_seed_container(self, extra_body) -> None:
        rows, results = _binary_profile_data([[0]])
        rows[0]["responses_create_params"]["metadata"] = {"extra_body": extra_body}
        with pytest.raises(ValueError, match="metadata.extra_body"):
            RewardProfiler().compute_bayes_at_n_metrics(rows, results)

    @pytest.mark.parametrize("environment_servers", [False, True])
    def test_fan_out_runs_have_separate_posteriors(self, environment_servers) -> None:
        rows, results = _binary_profile_data([[0, 0, 1]])
        for i, row in enumerate(rows):
            name = "first" if i < 2 else "second"
            row["agent_ref"] = {"name": "shared" if environment_servers else name}
            if environment_servers:
                row["_ng_environment_server"] = name
        metrics = RewardProfiler().compute_bayes_at_n_metrics(rows, results)
        assert metrics["first"]["bayes@2/reward"] == 0.25
        assert metrics["first"]["std/bayes@2/reward"] == pytest.approx(math.sqrt(Fraction(3, 80)))
        assert metrics["second"]["bayes@1/reward"] == pytest.approx(2 / 3)
        assert metrics["second"]["std/bayes@1/reward"] == pytest.approx(math.sqrt(Fraction(1, 18)))

    @pytest.mark.parametrize("add_seed", [False, True])
    def test_collection_rollout_ids_preserve_question_identity(self, add_seed) -> None:
        from nemo_gym.rollouts.rollout_collection import RolloutCollectionHelper

        example = {**_row(0, 0), ROLLOUT_ID_KEY_NAME: "question-0"}
        original = deepcopy(example)
        rows = RolloutCollectionHelper().preprocess_examples([example], num_repeats=2, num_repeats_add_seed=add_seed)
        assert [row[ROLLOUT_ID_KEY_NAME] for row in rows] == ["question-0-r0", "question-0-r1"]
        results = [_result(0, i, reward) for i, reward in enumerate([0, 1])]
        metrics = RewardProfiler().compute_bayes_at_n_metrics(rows, results)["my_agent"]
        assert metrics["bayes@2/reward"] == 0.5
        assert metrics["std/bayes@2/reward"] == pytest.approx(math.sqrt(Fraction(1, 20)))
        assert example == original

    @pytest.mark.parametrize("runtime_ids", [False, True])
    @pytest.mark.parametrize("invalid", [None, "masked", "partial"])
    def test_profile_cli_exports_posterior_moments(self, tmp_path, invalid, runtime_ids) -> None:
        rows, results = _binary_profile_data([[0, 0], [1, 1]])
        if runtime_ids:
            from nemo_gym.rollouts.rollout_collection import RolloutCollectionHelper

            examples = [{**_row(task, 0), ROLLOUT_ID_KEY_NAME: f"question-{task}"} for task in range(2)]
            rows = RolloutCollectionHelper().preprocess_examples(examples, num_repeats=2)
        inputs_path, results_path = tmp_path / "inputs.jsonl", tmp_path / "rollouts.jsonl"
        inputs_path.write_bytes(b"\n".join(orjson.dumps(row) for row in rows) + b"\n")
        if invalid == "masked":
            results[0]["mask_sample"] = True
        elif invalid == "partial":
            results.pop()
        results_path.write_bytes(b"\n".join(orjson.dumps(result) for result in results[::-1]) + b"\n")
        command = [
            sys.executable,
            "-c",
            "from nemo_gym.cli.main import main; main()",
            "eval",
            "profile",
            "--inputs",
            str(inputs_path),
            "--rollouts",
            str(results_path),
        ]
        env = {key: value for key, value in os.environ.items() if key != "NEMO_GYM_CONFIG_DICT"}
        output_path = tmp_path / "rollouts_agent_metrics.json"
        if invalid:
            completed = subprocess.run(
                [*command, "--bayes-at-n", "+allow_partial_rollouts=true"], env=env, capture_output=True, text=True
            )
            assert completed.returncode != 0
            expected_error = "unmasked" if invalid == "masked" else "Missing rollout results"
            assert expected_error in completed.stderr
            assert not output_path.exists()
        else:
            subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            default_metrics = orjson.loads(output_path.read_bytes())[0]
            assert not any("bayes@" in key for key in default_metrics)
            subprocess.run([*command, "--bayes-at-n"], env=env, check=True, capture_output=True, text=True)
            metrics = orjson.loads(output_path.read_bytes())[0]
            assert metrics["bayes@2/reward"] == 0.5
            assert metrics["std/bayes@2/reward"] == pytest.approx(math.sqrt(Fraction(3, 160)))
            assert {key: value for key, value in metrics.items() if "bayes@" not in key} == default_metrics


class TestRewardProfile:
    @pytest.mark.parametrize("values", [[-1.0e308, 1.0e308], [0.0, 1.0, float("inf")]])
    def test_histogram_skips_nonfinite_ranges(self, values: list[float], caplog) -> None:
        pytest.importorskip("wandb")
        data = pd.Series(values, name="reward")
        original = data.copy()

        with caplog.at_level("WARNING", logger="nemo_gym.metrics.reward_profile"):
            assert RewardProfiler().histogram(data) is None

        assert any("Skipping histogram for column 'reward'" in record.message for record in caplog.records)
        pd.testing.assert_series_equal(data, original)

    def test_profile_from_data_survives_near_equal_repeat_rewards(self) -> None:
        pytest.importorskip("wandb")
        rewards = [0.32926325483301333, 0.32926325483301333, 0.3292632548330132]
        rows = [_row(0, index) for index in range(3)]
        results = [_result(0, index, reward=reward) for index, reward in enumerate(rewards)]

        group_metrics, agent_metrics, _ = RewardProfiler().profile_from_data(rows, results)

        assert len(group_metrics) == 1
        assert agent_metrics[0]["mean/reward"] == pytest.approx(sum(rewards) / 3)

    def test_histogram_adjacent_floats(self) -> None:
        pytest.importorskip("wandb")
        data = pd.Series([1.0, np.nextafter(1.0, 2.0), float("nan")])
        original = data.copy()
        histogram = RewardProfiler().histogram(data)
        assert histogram.histogram == [2]
        assert histogram.bins[0] <= 1.0
        assert histogram.bins[-1] >= np.nextafter(1.0, 2.0)
        pd.testing.assert_series_equal(data, original)

    def test_histogram_normal_range_unchanged(self) -> None:
        wandb = pytest.importorskip("wandb")
        data = pd.Series([0.0, 0.5, 1.0])
        assert RewardProfiler().histogram(data).to_json() == wandb.Histogram(data).to_json()

    def test_histogram_unrelated_error_propagates(self, monkeypatch) -> None:
        wandb = pytest.importorskip("wandb")

        def invalid_histogram(data):
            raise ValueError("unrelated histogram failure")

        monkeypatch.setattr(wandb, "Histogram", invalid_histogram)
        with pytest.raises(ValueError, match="unrelated histogram failure"):
            RewardProfiler().histogram(pd.Series([0.0, 1.0]))

    def _clean_metrics(self, metrics: list[dict]) -> None:
        for row in metrics:
            for key in list(row):
                if key.startswith("histogram"):
                    row[key] = None
                elif key.startswith("ci_low_95") or key.startswith("ci_high_95"):
                    row.pop(key)
                elif key in {
                    "_ng_task_index",
                    "expected_num_rollouts",
                    "missing_num_rollouts",
                    "num_rollouts",
                    "reward_profile_completion_pct",
                    "rollout_infos",
                }:
                    row.pop(key)

    def test_profile_from_data(self) -> None:
        rows = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "x": 0,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 1}'},
                    "temperature": 0.1,
                },
                "x": 0,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "x": 1,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 1,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 1}'},
                    "temperature": 0.1,
                },
                "x": 1,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "x": 2,
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 1,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 1}'},
                    "temperature": 0.1,
                },
                "x": 2,
                "agent_ref": {"name": "my_agent"},
            },
        ]
        results = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "reward": 0,
                "bool": True,
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
                "reward": 1,
                "bool": False,
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "reward": 0,
                "bool": True,
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
                "reward": 1,
                "bool": False,
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "reward": 0,
                "bool": True,
            },
            {
                "_ng_task_index": 2,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
                "reward": 1,
                "bool": False,
            },
        ]

        actual_group_level_metrics, actual_agent_level_metrics, _ = RewardProfiler().profile_from_data(rows, results)

        self._clean_metrics(actual_group_level_metrics)
        self._clean_metrics(actual_agent_level_metrics)

        expected_group_level_metrics = [
            {
                "mean/bool": 0.5,
                "mean/reward": 0.5,
                "mean/abc usage": 1.0,
                "max/bool": True,
                "max/reward": 1,
                "max/abc usage": 1,
                "min/bool": False,
                "min/reward": 0,
                "min/abc usage": 1,
                "median/bool": 0.5,
                "median/reward": 0.5,
                "median/abc usage": 1.0,
                "std/bool": 0.7071067811865476,
                "std/reward": 0.7071067811865476,
                "std/abc usage": 0.0,
                "histogram/bool": None,
                "histogram/reward": None,
                "histogram/abc usage": None,
                "sample": {
                    "responses_create_params": {
                        "input": [],
                        "metadata": {"extra_body": '{"seed": 0}'},
                        "temperature": 0.1,
                    },
                    "x": 0,
                    "agent_ref": {"name": "my_agent"},
                },
            },
            {
                "mean/bool": 0.5,
                "mean/reward": 0.5,
                "mean/abc usage": 1.0,
                "max/bool": True,
                "max/reward": 1,
                "max/abc usage": 1,
                "min/bool": False,
                "min/reward": 0,
                "min/abc usage": 1,
                "median/bool": 0.5,
                "median/reward": 0.5,
                "median/abc usage": 1.0,
                "std/bool": 0.7071067811865476,
                "std/reward": 0.7071067811865476,
                "std/abc usage": 0.0,
                "histogram/bool": None,
                "histogram/reward": None,
                "histogram/abc usage": None,
                "sample": {
                    "responses_create_params": {
                        "input": [],
                        "metadata": {"extra_body": '{"seed": 0}'},
                        "temperature": 0.1,
                    },
                    "x": 1,
                    "agent_ref": {"name": "my_agent"},
                },
            },
            {
                "mean/bool": 0.5,
                "mean/reward": 0.5,
                "mean/abc usage": 1.0,
                "max/bool": True,
                "max/reward": 1,
                "max/abc usage": 1,
                "min/bool": False,
                "min/reward": 0,
                "min/abc usage": 1,
                "median/bool": 0.5,
                "median/reward": 0.5,
                "median/abc usage": 1.0,
                "std/bool": 0.7071067811865476,
                "std/reward": 0.7071067811865476,
                "std/abc usage": 0.0,
                "histogram/bool": None,
                "histogram/reward": None,
                "histogram/abc usage": None,
                "sample": {
                    "responses_create_params": {
                        "input": [],
                        "metadata": {"extra_body": '{"seed": 0}'},
                        "temperature": 0.1,
                    },
                    "x": 2,
                    "agent_ref": {"name": "my_agent"},
                },
            },
        ]
        assert expected_group_level_metrics == actual_group_level_metrics

        # profile_from_data also merges in cross-repeat aggregates (mean/median/se of each
        # per-repeat estimate, e.g. "mean_across_repeats/mean/reward") since there are 2 rollout_indices here.
        # Check those separately below rather than pinning the full exploded key set.
        assert len(actual_agent_level_metrics) == 1
        actual_agent_metrics = actual_agent_level_metrics[0]
        expected_agent_level_metrics = {
            "agent_ref": {"name": "my_agent"},
            "mean/bool": 0.5,
            "mean/reward": 0.5,
            "mean/abc usage": 1.0,
            "max/bool": True,
            "max/reward": 1,
            "max/abc usage": 1,
            "min/bool": False,
            "min/reward": 0,
            "min/abc usage": 1,
            "median/bool": 0.5,
            "median/reward": 0.5,
            "median/abc usage": 1.0,
            "std/bool": 0.5477225575051661,
            "std/reward": 0.5477225575051661,
            "std/abc usage": 0.0,
            "histogram/bool": None,
            "histogram/reward": None,
            "histogram/abc usage": None,
        }
        assert expected_agent_level_metrics == {k: actual_agent_metrics[k] for k in expected_agent_level_metrics}

        # rollout_index 0 always has reward=0/bool=1 across all 3 tasks, rollout_index 1 always
        # has reward=1/bool=0 -- so the per-repeat mean is constant within each repeat but differs
        # by 1.0 between the two repeats, giving a cross-repeat mean of 0.5 and se of 0.5.
        assert actual_agent_metrics["mean_across_repeats/mean/reward"] == pytest.approx(0.5)
        assert actual_agent_metrics["median_across_repeats/mean/reward"] == pytest.approx(0.5)
        assert actual_agent_metrics["se_across_repeats/mean/reward"] == pytest.approx(0.5)
        assert actual_agent_metrics["mean_across_repeats/mean/abc usage"] == pytest.approx(1.0)
        assert actual_agent_metrics["se_across_repeats/mean/abc usage"] == pytest.approx(0.0)

    def test_profile_labels_rows_without_agent_ref_by_environment_server(self) -> None:
        """Episode rows carry no agent_ref and may lack a response; profiling labels them by server."""
        rows = [
            {"_ng_task_index": 0, "_ng_rollout_index": r, "_ng_environment_server": "environment"} for r in range(2)
        ]
        results = [
            {"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 1.0, "response": {"usage": {"total_tokens": 3}}},
            {"_ng_task_index": 0, "_ng_rollout_index": 1, "reward": 0.0},
        ]

        _, agent_level_metrics, _ = RewardProfiler().profile_from_data(rows, results)

        assert [m["agent_ref"]["name"] for m in agent_level_metrics] == ["environment"]
        assert agent_level_metrics[0]["mean/reward"] == 0.5

    def test_profile_keeps_two_servers_that_front_one_agent_apart(self) -> None:
        rows = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": r,
                "agent_ref": {"name": "hermes"},
                "_ng_environment_server": server,
            }
            for r, server in enumerate(("hermes_relay", "hermes_turn"))
        ]
        results = [
            {"_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 1.0},
            {"_ng_task_index": 0, "_ng_rollout_index": 1, "reward": 0.0},
        ]

        _, agent_level_metrics, _ = RewardProfiler().profile_from_data(rows, results)

        rewards = {m["agent_ref"]["name"]: m["mean/reward"] for m in agent_level_metrics}
        assert rewards == {"hermes_relay": 1.0, "hermes_turn": 0.0}

    def test_profile_from_data_series(self) -> None:
        rows = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "agent_ref": {"name": "my_agent"},
            },
        ]
        results = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "response": {"usage": {"abc usage": 1}},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
            },
        ]

        # We just check that this doesn't error
        RewardProfiler().profile_from_data(rows, results)

    def test_rollout_infos_are_sorted_and_pass_rate_is_recoverable(self) -> None:
        rows = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "responses_create_params": {"input": []},
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "responses_create_params": {"input": []},
                "agent_ref": {"name": "my_agent"},
            },
        ]
        results = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "response": {"usage": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12}},
                "reward": 1.0,
                "verifier_score": 3.5,
            },
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "response": {"usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}},
                "reward": 0.0,
                "verifier_score": 1.5,
            },
        ]

        group_level_metrics, _, __ = RewardProfiler().profile_from_data(rows, results)
        row = RewardProfiler().prepare_for_serialization(group_level_metrics)[0]

        assert row["_ng_task_index"] == 0
        assert row["num_rollouts"] == 2
        assert row["rollout_infos"] == [
            {
                "rollout_id": "0:0",
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "reward": 0.0,
                "input_tokens": 3,
                "output_tokens": 4,
                "total_tokens": 7,
                "verifier_score": 1.5,
            },
            {
                "rollout_id": "0:1",
                "_ng_task_index": 0,
                "_ng_rollout_index": 1,
                "reward": 1.0,
                "input_tokens": 5,
                "output_tokens": 7,
                "total_tokens": 12,
                "verifier_score": 3.5,
            },
        ]
        assert row["mean/input_tokens"] == 4.0
        assert row["mean/verifier_score"] == 2.5

    def test_private_retry_metadata_is_excluded_from_all_metric_levels(self) -> None:
        rows = [{"_ng_task_index": 0, "_ng_rollout_index": i, "agent_ref": {"name": "agent"}} for i in range(2)]
        results = [
            row
            | {
                "response": {},
                "reward": 1.0,
                "verifier_score": 3.0,
                "_ng_group_attempt": 2,
                "_ng_attempt_index": 3,
                "_private_value": 4,
            }
            for row in rows
        ]
        group, agent, dataset = RewardProfiler().profile_from_data(rows, results)
        assert group[0]["_ng_task_index"] == 0
        assert [r["_ng_rollout_index"] for r in group[0]["rollout_infos"]] == [0, 1]
        assert group[0]["mean/verifier_score"] == 3.0
        for record in [*group, *agent, *dataset, *group[0]["rollout_infos"]]:
            assert not any(
                field in key
                for key in record
                for field in ("_ng_group_attempt", "_ng_attempt_index", "_private_value")
            )

    def test_profile_from_data_missing_rollouts_requires_partial_flag(self) -> None:
        rows = [_row(0, 0), _row(0, 1)]
        results = [_result(0, 0)]

        with pytest.raises(ValueError, match=r"\+\+allow_partial_rollouts=True"):
            RewardProfiler().profile_from_data(rows, results)

    def test_profile_from_data_allow_partial_profiles_completed_rollouts(self) -> None:
        rows = [_row(task_idx, rollout_idx) for task_idx in range(3) for rollout_idx in range(2)]
        results = [_result(0, 0, reward=0.0, total_tokens=5), _result(0, 1), _result(1, 0)]

        profiler = RewardProfiler()
        group_level_metrics, _, __ = profiler.profile_from_data(rows, results, allow_partial_rollouts=True)
        profile_rows = profiler.prepare_for_serialization(group_level_metrics)
        summary = profiler.profile_completion_summary(rows, results)

        # Task 2 saved no rollout: its row names it with counts only.
        assert [row["_ng_task_index"] for row in profile_rows] == [0, 1, 2]
        assert [
            (row["num_rollouts"], row["expected_num_rollouts"], row["missing_num_rollouts"]) for row in profile_rows
        ] == [(2, 2, 0), (1, 2, 1), (0, 2, 2)]
        assert [row["reward_profile_completion_pct"] for row in profile_rows] == [100.0, 50.0, 0.0]
        assert "mean/reward" not in profile_rows[2] and "rollout_infos" not in profile_rows[2]

        assert summary == {
            "expected_rollout_rows": 6,
            "completed_rollout_rows": 3,
            "missing_rollout_rows": 3,
            "extra_rollout_rows": 0,
            "reward_profile_completion_pct": 50.0,
            "total_input_rows": 3,
            "complete_input_rows": 1,
            "partial_input_rows": 1,
            "missing_input_rows": 1,
        }

    def test_a_task_without_any_saved_rollout_keeps_its_row_and_the_scores(self) -> None:
        # 66 tasks, one repeat each; one task saved nothing (a run whose last task never finished).
        rows = [_row(task_idx, 0) for task_idx in range(66)]
        results = [_result(task_idx, 0, reward=float(task_idx % 2)) for task_idx in range(66) if task_idx != 40]

        profiler = RewardProfiler()
        group, agent, _ = profiler.profile_from_data(rows, results, allow_partial_rollouts=True)
        complete_group, complete_agent, _ = profiler.profile_from_data(
            [row for row in rows if row["_ng_task_index"] != 40], results
        )

        assert [g["_ng_task_index"] for g in group] == list(range(66))
        [missing] = [g for g in group if g["missing_num_rollouts"]]
        assert missing == {
            "_ng_task_index": 40,
            "num_rollouts": 0,
            "expected_num_rollouts": 1,
            "missing_num_rollouts": 1,
            "reward_profile_completion_pct": 0.0,
        }
        # The other rows and the agent statistics are those of the 65 saved tasks (histograms aside).
        serialize = profiler.prepare_for_serialization
        assert serialize([g for g in group if g["_ng_task_index"] != 40]) == serialize(complete_group)
        assert serialize(agent) == serialize(complete_agent)

    def test_profile_from_data_allow_partial_rejects_extra_rollout_rows(self) -> None:
        rows = [_row(0, 0)]
        results = [_result(0, 0), _result(1, 0)]

        with pytest.raises(ValueError, match="no matching materialized input"):
            RewardProfiler().profile_from_data(rows, results, allow_partial_rollouts=True)

    def test_profile_from_data_mismatched_keys(self) -> None:
        rows = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "agent_ref": {"name": "my_agent"},
            },
            {
                "_ng_task_index": 1,
                "_ng_rollout_index": 0,
                "responses_create_params": {
                    "input": [],
                    "metadata": {"extra_body": '{"seed": 0}'},
                    "temperature": 0.1,
                },
                "agent_ref": {"name": "my_agent"},
            },
        ]
        results = [
            {
                "_ng_task_index": 0,
                "_ng_rollout_index": 0,
                "response": {"usage": {"abc usage": 1}},
                "first_col": 1,
            },
            {"_ng_task_index": 1, "_ng_rollout_index": 0, "response": {"usage": {"abc usage": 1}}, "second_col": 2},
        ]

        actual_group_level_metrics, actual_agent_level_metrics, _ = RewardProfiler().profile_from_data(rows, results)

        self._clean_metrics(actual_group_level_metrics)
        self._clean_metrics(actual_agent_level_metrics)

        expected_group_level_metrics = [
            {
                "mean/first_col": 1.0,
                "mean/abc usage": 1.0,
                "max/first_col": 1.0,
                "max/abc usage": 1.0,
                "min/first_col": 1.0,
                "min/abc usage": 1.0,
                "median/first_col": 1.0,
                "median/abc usage": 1.0,
                "std/first_col": 0.0,
                "std/abc usage": 0.0,
                "histogram/first_col": None,
                "histogram/abc usage": None,
                "sample": {
                    "responses_create_params": {
                        "input": [],
                        "metadata": {"extra_body": '{"seed": 0}'},
                        "temperature": 0.1,
                    },
                    "agent_ref": {"name": "my_agent"},
                },
            },
            {
                "mean/abc usage": 1.0,
                "mean/second_col": 2.0,
                "max/abc usage": 1.0,
                "max/second_col": 2.0,
                "min/abc usage": 1.0,
                "min/second_col": 2.0,
                "median/abc usage": 1.0,
                "median/second_col": 2.0,
                "std/abc usage": 0.0,
                "std/second_col": 0.0,
                "histogram/abc usage": None,
                "histogram/second_col": None,
                "sample": {
                    "responses_create_params": {
                        "input": [],
                        "metadata": {"extra_body": '{"seed": 0}'},
                        "temperature": 0.1,
                    },
                    "agent_ref": {"name": "my_agent"},
                },
            },
        ]
        assert expected_group_level_metrics == actual_group_level_metrics

        expected_agent_level_metrics = [
            {
                "mean/first_col": 1.0,
                "mean/abc usage": 1.0,
                "mean/second_col": 2.0,
                "max/first_col": 1.0,
                "max/abc usage": 1.0,
                "max/second_col": 2.0,
                "min/first_col": 1.0,
                "min/abc usage": 1.0,
                "min/second_col": 2.0,
                "median/first_col": 1.0,
                "median/abc usage": 1.0,
                "median/second_col": 2.0,
                "std/abc usage": 0.0,
                "histogram/first_col": None,
                "histogram/abc usage": None,
                "histogram/second_col": None,
                "agent_ref": {"name": "my_agent"},
            }
        ]
        assert expected_agent_level_metrics == actual_agent_level_metrics

    def _fan_out_row(self, task_idx: int, rollout_idx: int, agent: str) -> dict:
        row = _row(task_idx, rollout_idx)
        row["agent_ref"] = {"name": agent}
        return row

    def test_profile_from_data_fan_out_groups_per_task_and_agent(self) -> None:
        """Fan-out copies of a task share a task index but not an agent; each (task, agent)
        pair must keep its own profile row instead of being pooled per task."""
        # 2 tasks x 2 agents x 2 repeats; rollout indexes are unique within a task across
        # agents, matching how fan-out stamps dispatch copies.
        rows = [
            self._fan_out_row(task, rollout, agent)
            for task in (0, 1)
            for rollout, agent in [(0, "agent_a"), (1, "agent_a"), (2, "agent_b"), (3, "agent_b")]
        ]
        rewards = {"agent_a": 1.0, "agent_b": 0.0}
        results = [
            _result(row["_ng_task_index"], row["_ng_rollout_index"], reward=rewards[row["agent_ref"]["name"]])
            for row in rows
        ]

        group_level_metrics, agent_level_metrics, _ = RewardProfiler().profile_from_data(rows, results)

        assert len(group_level_metrics) == 4
        seen = {}
        for group in group_level_metrics:
            key = (group["_ng_task_index"], group["agent_ref"]["name"])
            seen[key] = group
            assert group["num_rollouts"] == 2
            assert group["expected_num_rollouts"] == 2
            assert group["mean/reward"] == rewards[group["agent_ref"]["name"]]
            # The sample must be the materialized input row of the SAME agent.
            assert group["sample"]["agent_ref"]["name"] == group["agent_ref"]["name"]
        assert set(seen) == {(0, "agent_a"), (0, "agent_b"), (1, "agent_a"), (1, "agent_b")}

        # Agent-level metrics keep their own split, one entry per agent.
        by_agent = {m["agent_ref"]["name"]: m for m in agent_level_metrics}
        assert by_agent["agent_a"]["mean/reward"] == 1.0
        assert by_agent["agent_b"]["mean/reward"] == 0.0

    def test_profile_from_data_single_agent_rows_carry_no_agent_ref(self) -> None:
        """Without fan-out, output must stay byte-identical to before: plain per-task rows,
        no agent_ref field added."""
        rows = [_row(0, 0), _row(0, 1), _row(1, 0), _row(1, 1)]
        results = [_result(r["_ng_task_index"], r["_ng_rollout_index"]) for r in rows]

        group_level_metrics, _, _ = RewardProfiler().profile_from_data(rows, results)

        assert len(group_level_metrics) == 2
        for group in group_level_metrics:
            assert "agent_ref" not in group
            assert "agent_name" not in group

    def test_completion_summary_counts_per_task_and_agent_under_fan_out(self) -> None:
        """One agent's missing rollouts must not hide behind another agent's completed ones."""
        rows = [
            self._fan_out_row(0, 0, "agent_a"),
            self._fan_out_row(0, 1, "agent_a"),
            self._fan_out_row(0, 2, "agent_b"),
            self._fan_out_row(0, 3, "agent_b"),
        ]
        # agent_b's rollouts never completed.
        results = [_result(0, 0), _result(0, 1)]

        summary = RewardProfiler().profile_completion_summary(rows, results)

        assert summary["total_input_rows"] == 2  # (task 0, agent_a) and (task 0, agent_b)
        assert summary["complete_input_rows"] == 1
        assert summary["missing_input_rows"] == 1
        assert summary["partial_input_rows"] == 0


class TestHistogram:
    def test_returns_a_wandb_histogram_when_wandb_is_installed(self) -> None:
        from wandb import Histogram

        result = RewardProfiler().histogram(pd.Series([1, 2, 3]))

        assert isinstance(result, Histogram)

    def test_falls_back_to_none_when_wandb_is_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # wandb is an optional extra (`nemo-gym[wandb]`); this stat is always dropped by
        # prepare_for_serialization before it reaches any JSON output or exporter, so a plain
        # Gym install must be able to skip it instead of failing.
        monkeypatch.setitem(sys.modules, "wandb", None)

        assert RewardProfiler().histogram(pd.Series([1, 2, 3])) is None

    def test_warns_when_wandb_is_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "wandb", None)

        with pytest.warns(UserWarning, match=r"pip install nemo-gym\[wandb\]"):
            RewardProfiler().histogram(pd.Series([1, 2, 3]))

    def test_empty_data_returns_none(self) -> None:
        assert RewardProfiler().histogram(pd.Series([], dtype=float)) is None


class TestWriteToDisk:
    def test_writes_three_files(self, tmp_path: Path) -> None:
        group_level_metrics = [{"_ng_task_index": 0, "mean/reward": 1.0}]
        agent_level_metrics = [{"agent_ref": {"name": "agent"}, "mean/reward": 1.0}]
        repeat_level_metrics = [
            {"agent_ref": {"name": "agent"}, "_ng_rollout_index": 0, "mean/reward": 1.0},
            {"agent_ref": {"name": "agent"}, "_ng_rollout_index": 1, "mean/reward": 1.0},
        ]
        base_output_fpath = tmp_path / "rollouts.jsonl"

        reward_profiling_fpath, agent_level_metrics_fpath, repeat_level_metrics_fpath = RewardProfiler().write_to_disk(
            group_level_metrics, agent_level_metrics, repeat_level_metrics, base_output_fpath
        )

        assert reward_profiling_fpath == tmp_path / "rollouts_reward_profiling.jsonl"
        assert agent_level_metrics_fpath == tmp_path / "rollouts_agent_metrics.json"
        assert repeat_level_metrics_fpath == tmp_path / "rollouts_repeat_level_metrics.json"
        assert reward_profiling_fpath.exists()
        assert agent_level_metrics_fpath.exists()
        assert repeat_level_metrics_fpath.exists()

    def test_reward_profiling_file_is_jsonl(self, tmp_path: Path) -> None:
        group_level_metrics = [
            {"_ng_task_index": 0, "mean/reward": 1.0},
            {"_ng_task_index": 1, "mean/reward": 0.0},
        ]
        base_output_fpath = tmp_path / "rollouts.jsonl"

        reward_profiling_fpath, _, _ = RewardProfiler().write_to_disk(group_level_metrics, [], [], base_output_fpath)

        lines = reward_profiling_fpath.read_text().splitlines()
        assert len(lines) == 2
        assert [orjson.loads(line) for line in lines] == group_level_metrics

    def test_agent_level_metrics_file_is_json_array(self, tmp_path: Path) -> None:
        agent_level_metrics = [{"agent_ref": {"name": "agent"}, "mean/reward": 1.0}]
        base_output_fpath = tmp_path / "rollouts.jsonl"

        _, agent_level_metrics_fpath, _ = RewardProfiler().write_to_disk(
            [], agent_level_metrics, [], base_output_fpath
        )

        assert orjson.loads(agent_level_metrics_fpath.read_bytes()) == agent_level_metrics

    def test_repeat_level_metrics_file_is_json_array(self, tmp_path: Path) -> None:
        repeat_level_metrics = [
            {"agent_ref": {"name": "agent"}, "_ng_rollout_index": 0, "mean/reward": 0.5},
            {"agent_ref": {"name": "agent"}, "_ng_rollout_index": 1, "mean/reward": 0.7},
        ]
        base_output_fpath = tmp_path / "rollouts.jsonl"

        _, _, repeat_level_metrics_fpath = RewardProfiler().write_to_disk(
            [], [], repeat_level_metrics, base_output_fpath
        )

        assert orjson.loads(repeat_level_metrics_fpath.read_bytes()) == repeat_level_metrics

    def test_repeat_level_metrics_file_empty_list_when_single_repeat(self, tmp_path: Path) -> None:
        """repeat_level_metrics is [] when there's only one rollout_index -- the file should
        still be written, just containing an empty JSON array.
        """
        base_output_fpath = tmp_path / "rollouts.jsonl"

        _, _, repeat_level_metrics_fpath = RewardProfiler().write_to_disk([], [], [], base_output_fpath)

        assert repeat_level_metrics_fpath.exists()
        assert orjson.loads(repeat_level_metrics_fpath.read_bytes()) == []

    def test_histograms_stripped_from_repeat_level_metrics_file(self, tmp_path: Path) -> None:
        repeat_level_metrics = [
            {"agent_ref": {"name": "agent"}, "_ng_rollout_index": 0, "mean/reward": 1.0, "histogram/reward": "x"}
        ]
        base_output_fpath = tmp_path / "rollouts.jsonl"

        _, _, repeat_level_metrics_fpath = RewardProfiler().write_to_disk(
            [], [], repeat_level_metrics, base_output_fpath
        )

        written = orjson.loads(repeat_level_metrics_fpath.read_bytes())
        assert "histogram/reward" not in written[0]


class TestTheTwoViewsAgree:
    """`gym eval profile` and `/aggregate_metrics` read the same saved rollouts."""

    def _verify_response(self, task: int, rollout: int, reward: float, masked: bool) -> dict:
        return {
            TASK_INDEX_KEY_NAME: task,
            ROLLOUT_INDEX_KEY_NAME: rollout,
            "reward": reward,
            "mask_sample": masked,
            "response": {},
        }

    @pytest.mark.parametrize(
        ("mask_fields", "expected_mean", "masked_count"), [({}, 0.5, 0), ({"mask_sample": True}, 1.0, 1)]
    )
    def test_the_same_rollouts_give_the_same_mean_either_way(
        self, mask_fields: dict[str, bool], expected_mean: float, masked_count: int
    ) -> None:
        """Only a mask excludes an infrastructure zero from either mean."""
        verify_responses = [
            self._verify_response(0, 0, reward=1.0, masked=False),
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 1,
                "reward": 0.0,
                "response": {},
                "evaluation_completed": False,
                **mask_fields,
            },
        ]

        aggregated = compute_aggregate_metrics(verify_responses)

        rows = [
            {
                TASK_INDEX_KEY_NAME: vr[TASK_INDEX_KEY_NAME],
                ROLLOUT_INDEX_KEY_NAME: vr[ROLLOUT_INDEX_KEY_NAME],
                "agent_ref": {"name": "agent"},
            }
            for vr in verify_responses
        ]
        measured_rows, measured_results, masked, coverage = select_measured(rows, verify_responses)
        _, agent_level_metrics, _ = RewardProfiler().profile_from_data(measured_rows, measured_results)

        # The point is that the two views agree, not the scale either one uses.
        assert aggregated.key_metrics["mean/reward"] == expected_mean
        assert agent_level_metrics[0]["mean/reward"] == aggregated.key_metrics["mean/reward"]
        assert len(masked) == masked_count
        assert coverage.get("coverage/masked_rollouts", 0) == masked_count

    def test_the_profiling_view_does_not_publish_the_flag_as_a_metric(self) -> None:
        measured_rows, measured_results, _, _ = select_measured(
            [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "agent_ref": {"name": "agent"}}],
            [self._verify_response(0, 0, reward=1.0, masked=False)],
        )
        _, agent_level_metrics, _ = RewardProfiler().profile_from_data(measured_rows, measured_results)

        assert "mask_sample" not in measured_results[0]
        assert not any("mask_sample" in key for key in agent_level_metrics[0])

    def test_masking_does_not_make_a_complete_collection_look_partial(self) -> None:
        """A masked rollout ran. Dropping its row alongside it keeps the keys aligned, so
        profiling does not demand `allow_partial_rollouts` for a run that lost nothing."""
        verify_responses = [
            self._verify_response(0, 0, reward=1.0, masked=False),
            self._verify_response(0, 1, reward=0.0, masked=True),
        ]
        rows = [
            {
                TASK_INDEX_KEY_NAME: vr[TASK_INDEX_KEY_NAME],
                ROLLOUT_INDEX_KEY_NAME: vr[ROLLOUT_INDEX_KEY_NAME],
                "agent_ref": {"name": "agent"},
            }
            for vr in verify_responses
        ]
        measured_rows, measured_results, _, _ = select_measured(rows, verify_responses)

        # Would raise ValueError about missing rollout results if the rows were left behind.
        RewardProfiler().profile_from_data(measured_rows, measured_results, allow_partial_rollouts=False)

    def test_nothing_masked_leaves_both_sides_untouched(self) -> None:
        rows = [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "agent_ref": {"name": "agent"}}]
        results = [self._verify_response(0, 0, reward=1.0, masked=False)]

        measured_rows, _, masked, coverage = select_measured(rows, results)

        assert measured_rows == rows
        assert masked == []
        assert coverage == {}


class TestMaskingDoesNotHideAnIncompleteCollection:
    """Narrowing what is measured must not change what counts as collected."""

    def _row(self, task: int, rollout: int, agent: str = "agent") -> dict:
        return {TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: rollout, "agent_ref": {"name": agent}}

    def _result(self, task: int, rollout: int, reward: float = 1.0, masked: bool = False) -> dict:
        return {
            TASK_INDEX_KEY_NAME: task,
            ROLLOUT_INDEX_KEY_NAME: rollout,
            "reward": reward,
            "mask_sample": masked,
            "response": {},
        }

    def test_a_missing_rollout_survives_the_masking_filter(self) -> None:
        """One measured, one masked, one never collected: the third is still missing."""
        rows = [self._row(0, 0), self._row(0, 1), self._row(0, 2)]
        results = [self._result(0, 0), self._result(0, 1, reward=0.0, masked=True)]

        measured_rows, measured_results, masked, _ = select_measured(rows, results)

        assert len(masked) == 1
        assert self._row(0, 2) in measured_rows
        with pytest.raises(ValueError, match="Missing rollout results"):
            RewardProfiler().profile_from_data(measured_rows, measured_results, allow_partial_rollouts=False)

    def test_only_the_masked_pair_is_removed(self) -> None:
        rows = [self._row(0, 0), self._row(0, 1)]
        results = [self._result(0, 0), self._result(0, 1, reward=0.0, masked=True)]

        measured_rows, _, _, _ = select_measured(rows, results)

        assert measured_rows == [self._row(0, 0)]

    def test_a_masked_result_with_no_input_row_is_still_a_foreign_result(self) -> None:
        """Validation runs on the originals, so filtering cannot accept it by removing it."""
        rows = [self._row(0, 0)]
        results = [self._result(0, 0), self._result(9, 9, reward=0.0, masked=True)]

        with pytest.raises(ValueError, match="no matching materialized input"):
            RewardProfiler().align_rows_and_results(rows, results, allow_partial_rollouts=False)


class TestCoverageBelongsToTheAgentThatEarnedIt:
    def _row(self, task: int, rollout: int, agent: str) -> dict:
        return {TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: rollout, "agent_ref": {"name": agent}}

    def _result(self, task: int, rollout: int, reward: float = 1.0, masked: bool = False) -> dict:
        return {
            TASK_INDEX_KEY_NAME: task,
            ROLLOUT_INDEX_KEY_NAME: rollout,
            "reward": reward,
            "mask_sample": masked,
            "response": {},
        }

    def test_one_agents_mask_is_not_attributed_to_another(self) -> None:
        rows = [self._row(0, 0, "agent_a"), self._row(0, 1, "agent_b")]
        results = [self._result(0, 0), self._result(0, 1, reward=0.0, masked=True)]

        coverage = coverage_by_agent(rows, results)

        assert "agent_a" not in coverage
        assert coverage["agent_b"]["coverage/masked_rollouts"] == 1

    def test_a_fully_masked_agent_still_has_coverage(self) -> None:
        """Its quality metrics are gone; the record of why must not be."""
        rows = [self._row(0, 0, "broken_agent")]
        results = [self._result(0, 0, reward=0.0, masked=True)]

        coverage = coverage_by_agent(rows, results)

        assert coverage["broken_agent"]["coverage/masked_rollouts"] == 1
        assert coverage["broken_agent"]["coverage/measured_rollouts"] == 0

    def test_a_run_with_no_masking_reports_no_coverage_at_all(self) -> None:
        rows = [self._row(0, 0, "agent_a")]
        results = [self._result(0, 0)]

        assert coverage_by_agent(rows, results) == {}


def test_importing_reward_profile_loads_no_numpy_pandas_or_scipy() -> None:
    """Every agent server imports this module for AggregateMetricsMixin, including a loop that runs in a sandbox."""
    import subprocess

    probe = (
        "import sys\n"
        "import nemo_gym.metrics.reward_profile\n"
        "print(sorted({'numpy', 'pandas', 'scipy', 'pyarrow'} & {name.split('.')[0] for name in sys.modules}))\n"
    )
    loaded = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, timeout=120)

    assert loaded.stdout.strip() == "[]"
