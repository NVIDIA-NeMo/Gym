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
import statistics
import warnings
from copy import deepcopy
from unittest.mock import MagicMock

import pytest

from nemo_gym.agents.base_responses_api_agent import BaseResponsesAPIAgentConfig, SimpleResponsesAPIAgent
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
)
from nemo_gym.metrics.metrics_config import ACROSS_REPEATS_MARKER
from nemo_gym.metrics.reward_profile import (
    RewardProfiler,
    add_avg_sample_std_dev,
    add_perf_metrics,
    compute_aggregate_metrics,
    compute_pass_majority_metrics,
    compute_perf_summary,
    compute_subset_metrics,
    highest_k_metrics,
    is_repeat_aggregatable_metric,
)
from nemo_gym.server_runtime.base_resources_server import (
    AggregateMetrics,
    AggregateMetricsRequest,
    BaseResourcesServerConfig,
    SimpleResourcesServer,
)


class _TestResourcesServer(SimpleResourcesServer):
    async def verify(self, body):
        pass


def _make_server():
    config = BaseResourcesServerConfig(host="127.0.0.1", port=12345, entrypoint="app.py", name="test_server")
    return _TestResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _make_verify_responses(tasks, rollouts_per_task, reward_fn=None):
    if reward_fn is None:
        reward_fn = lambda t, r: float((t + r) % 2)

    responses = []
    for task_idx in range(tasks):
        for rollout_idx in range(rollouts_per_task):
            responses.append(
                {
                    TASK_INDEX_KEY_NAME: task_idx,
                    ROLLOUT_INDEX_KEY_NAME: rollout_idx,
                    "reward": reward_fn(task_idx, rollout_idx),
                }
            )
    return responses


class TestAggregateMetricsRoute:
    @pytest.mark.asyncio
    async def test_basic_route(self) -> None:
        server = _make_server()
        responses = _make_verify_responses(tasks=2, rollouts_per_task=4)
        body = AggregateMetricsRequest(verify_responses=responses)

        result = await server.aggregate_metrics(body)

        assert isinstance(result, AggregateMetrics)
        assert len(result.group_level_metrics) == 2
        # Agent metrics should have reward stats
        assert "mean/reward" in result.agent_metrics

    @pytest.mark.asyncio
    async def test_group_level_has_reward_stats(self) -> None:
        server = _make_server()
        responses = _make_verify_responses(tasks=2, rollouts_per_task=3)
        body = AggregateMetricsRequest(verify_responses=responses)

        result = await server.aggregate_metrics(body)

        assert len(result.group_level_metrics) == 2
        group0 = result.group_level_metrics[0]
        assert "mean/reward" in group0

    @pytest.mark.asyncio
    async def test_empty_input(self) -> None:
        server = _make_server()
        body = AggregateMetricsRequest(verify_responses=[])

        result = await server.aggregate_metrics(body)

        assert result.group_level_metrics == []
        assert result.agent_metrics == {}

    @pytest.mark.asyncio
    async def test_agent_metrics_has_overall_stats(self) -> None:
        server = _make_server()
        responses = _make_verify_responses(tasks=3, rollouts_per_task=5, reward_fn=lambda t, r: 1.0)
        body = AggregateMetricsRequest(verify_responses=responses)

        result = await server.aggregate_metrics(body)

        assert result.agent_metrics["mean/reward"] == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_key_metrics_default(self) -> None:
        server = _make_server()
        responses = _make_verify_responses(tasks=2, rollouts_per_task=3, reward_fn=lambda t, r: 1.0)
        body = AggregateMetricsRequest(verify_responses=responses)

        result = await server.aggregate_metrics(body)

        assert "mean/reward" in result.key_metrics
        assert result.key_metrics["mean/reward"] == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_histograms_stripped(self) -> None:
        """RewardProfiler produces histograms; they should be stripped from the response."""
        server = _make_server()
        responses = _make_verify_responses(tasks=2, rollouts_per_task=3)
        body = AggregateMetricsRequest(verify_responses=responses)

        result = await server.aggregate_metrics(body)

        for group in result.group_level_metrics:
            assert not any(k.startswith("histogram") for k in group), f"Histogram key found in group: {group.keys()}"
        assert not any(k.startswith("histogram") for k in result.agent_metrics)


class TestComputeMetricsHook:
    @pytest.mark.asyncio
    async def test_compute_metrics_receives_grouped_responses(self) -> None:
        """compute_metrics receives the full run once, grouped by task."""

        group_sizes = []

        class _MathServer(SimpleResourcesServer):
            async def verify(self, body):
                pass

            def compute_metrics(self, tasks):
                # tasks[i] is a list of rollout dicts for task i
                assert len(tasks) == 3
                group_sizes.append(tuple(len(rollouts) for rollouts in tasks))

                # Compute pass@k: fraction of tasks where any rollout got reward=1
                pass_at_k = sum(1 for rollouts in tasks if any(r["reward"] >= 1.0 for r in rollouts)) / len(tasks)

                # Compute pass@1 avg-of-k: average of per-task mean rewards
                pass_at_1 = sum(sum(r["reward"] for r in rollouts) / len(rollouts) for rollouts in tasks) / len(tasks)

                return {"pass@k": pass_at_k, "pass@1_avg_of_k": pass_at_1}

            def get_key_metrics(self, agent_metrics):
                return {k: agent_metrics[k] for k in ("pass@k", "pass@1_avg_of_k") if k in agent_metrics}

        config = BaseResourcesServerConfig(host="127.0.0.1", port=12345, entrypoint="app.py", name="test_server")
        server = _MathServer(config=config, server_client=MagicMock(spec=ServerClient))

        # Task 0: all correct, Task 1: all wrong, Task 2: mixed
        def reward_fn(t, r):
            if t == 0:
                return 1.0
            if t == 1:
                return 0.0
            return float(r % 2)

        responses = _make_verify_responses(tasks=3, rollouts_per_task=4, reward_fn=reward_fn)
        body = AggregateMetricsRequest(verify_responses=responses)
        result = await server.aggregate_metrics(body)

        # 2 of 3 tasks have at least one correct rollout (task 0 and task 2)
        assert result.agent_metrics["pass@k"] == pytest.approx(2.0 / 3.0)
        assert "pass@k" in result.key_metrics
        assert "pass@1_avg_of_k" in result.key_metrics
        assert group_sizes == [(4, 4, 4)]
        assert all("mean/reward" in repeat for repeat in result.repeat_level_metrics)
        assert all("pass@k" not in repeat for repeat in result.repeat_level_metrics)
        assert "mean_across_repeats/mean/reward" in result.agent_metrics
        assert "mean_across_repeats/pass@k" not in result.agent_metrics

    @pytest.mark.asyncio
    async def test_compute_metrics_sees_custom_verify_fields(self) -> None:
        """compute_metrics has access to custom fields from verify responses."""

        class _JudgeServer(SimpleResourcesServer):
            async def verify(self, body):
                pass

            def compute_metrics(self, tasks):
                # Verify we can see custom fields
                for rollouts in tasks:
                    for r in rollouts:
                        assert "judgement" in r
                return {"custom_metric": 42.0}

        config = BaseResourcesServerConfig(host="127.0.0.1", port=12345, entrypoint="app.py", name="test_server")
        server = _JudgeServer(config=config, server_client=MagicMock(spec=ServerClient))

        responses = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0, "judgement": "[[A>>B]]"},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0, "judgement": "[[B>A]]"},
        ]
        body = AggregateMetricsRequest(verify_responses=responses)
        result = await server.aggregate_metrics(body)

        assert result.agent_metrics["custom_metric"] == 42.0

    @pytest.mark.asyncio
    async def test_custom_metric_is_recomputed_and_summarized_by_repeat_when_opted_in(self) -> None:
        class _CustomServer(SimpleResourcesServer):
            async def verify(self, body):
                pass

            def compute_metrics(self, tasks):
                values = [row["custom_score"] for task in tasks for row in task]
                return {"custom_score": sum(values) / len(values)}

            def compute_repeat_metrics(self, tasks):
                return self.compute_metrics(tasks)

        config = BaseResourcesServerConfig(host="127.0.0.1", port=12345, entrypoint="app.py", name="test_server")
        server = _CustomServer(config=config, server_client=MagicMock(spec=ServerClient))
        responses = [
            {
                TASK_INDEX_KEY_NAME: task_idx,
                ROLLOUT_INDEX_KEY_NAME: rollout_idx,
                "reward": 0.0,
                "custom_score": float(rollout_idx + task_idx),
            }
            for task_idx in range(2)
            for rollout_idx in range(3)
        ]

        result = await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=responses))

        assert [entry["custom_score"] for entry in result.repeat_level_metrics] == pytest.approx([0.5, 1.5, 2.5])
        assert result.agent_metrics["custom_score"] == pytest.approx(1.5)
        assert result.agent_metrics["mean_across_repeats/custom_score"] == pytest.approx(1.5)
        assert result.agent_metrics["median_across_repeats/custom_score"] == pytest.approx(1.5)
        assert result.agent_metrics["std_across_repeats/custom_score"] == pytest.approx(1.0)
        assert result.agent_metrics["se_across_repeats/custom_score"] == pytest.approx(1 / 3**0.5)
        assert "ci_low_95_across_repeats/custom_score" in result.agent_metrics
        assert "ci_high_95_across_repeats/custom_score" in result.agent_metrics

    def test_key_metrics_are_selected_before_repeat_calls_mutate_hook_state(self) -> None:
        selected_names = []
        events = []

        def compute_metrics(tasks):
            selected_names[:] = ["full_metric"]
            events.append("compute_full")
            return {"full_metric": 1.0, "repeat_metric": 2.0}

        def compute_repeat_metrics(tasks):
            selected_names[:] = ["repeat_metric"]
            events.append("compute_repeat")
            return {"full_metric": 1.0, "repeat_metric": 2.0}

        def get_key_metrics(agent_metrics):
            events.append("get_key_metrics")
            return {name: agent_metrics[name] for name in selected_names}

        result = compute_aggregate_metrics(
            _make_verify_responses(tasks=2, rollouts_per_task=2),
            compute_metrics_fn=compute_metrics,
            get_key_metrics_fn=get_key_metrics,
            compute_repeat_metrics_fn=compute_repeat_metrics,
        )

        assert result.key_metrics == {"full_metric": 1.0}
        assert events == ["compute_full", "get_key_metrics", "compute_repeat", "compute_repeat"]

    def test_repeat_metrics_are_opt_in_and_positional_callbacks_remain_supported(self) -> None:
        calls = []

        def compute_metrics(tasks):
            calls.append(tuple(len(task) for task in tasks))
            return {"mean/reward": 11.0}

        result = compute_aggregate_metrics(
            _make_verify_responses(tasks=2, rollouts_per_task=2),
            compute_metrics,
            lambda metrics: {"mean/reward": metrics["mean/reward"]},
        )

        assert calls == [(2, 2)]
        assert result.agent_metrics["mean/reward"] == 11.0
        assert result.key_metrics == {"mean/reward": 11.0}
        assert [repeat["mean/reward"] for repeat in result.repeat_level_metrics] == [0.5, 0.5]
        assert result.agent_metrics["mean_across_repeats/mean/reward"] == 0.5

    def test_repeat_only_hook_runs_without_full_run_hook(self) -> None:
        def compute_repeat_metrics(tasks):
            return {"repeat_only": float(tasks[0][0][ROLLOUT_INDEX_KEY_NAME])}

        result = compute_aggregate_metrics(
            _make_verify_responses(tasks=2, rollouts_per_task=2),
            compute_repeat_metrics_fn=compute_repeat_metrics,
        )

        assert [repeat["repeat_only"] for repeat in result.repeat_level_metrics] == [0.0, 1.0]
        assert result.agent_metrics["mean_across_repeats/repeat_only"] == 0.5

    @pytest.mark.parametrize(("full_value", "repeat_value"), [(None, 99.0), (99.0, None)])
    def test_custom_suppression_removes_generic_repeat_values_and_stale_aggregates(
        self, full_value, repeat_value
    ) -> None:
        def compute_metrics(tasks):
            return {"mean/reward": full_value}

        def compute_repeat_metrics(tasks):
            return {"mean/reward": repeat_value}

        result = compute_aggregate_metrics(
            _make_verify_responses(tasks=2, rollouts_per_task=2),
            compute_metrics_fn=compute_metrics,
            compute_repeat_metrics_fn=compute_repeat_metrics,
        )

        assert all("mean/reward" not in repeat for repeat in result.repeat_level_metrics)
        assert not any(ACROSS_REPEATS_MARKER in name and name.endswith("mean/reward") for name in result.agent_metrics)
        if full_value is None:
            assert result.agent_metrics["mean/reward"] is None
        else:
            assert result.agent_metrics["mean/reward"] == full_value

    def test_a_rejected_repeat_fails_aggregation(self) -> None:
        def compute_metrics(tasks):
            return {"mean/reward": 11.0}

        def compute_repeat_metrics(tasks):
            rollout_idx = tasks[0][0][ROLLOUT_INDEX_KEY_NAME]
            if rollout_idx == 0:
                raise ValueError("repeat is not independently scoreable")
            return {"mean/reward": 11.0}

        with pytest.raises(ValueError, match="repeat is not independently scoreable"):
            compute_aggregate_metrics(
                _make_verify_responses(tasks=2, rollouts_per_task=2, reward_fn=lambda _task, _repeat: 4.0),
                compute_metrics_fn=compute_metrics,
                compute_repeat_metrics_fn=compute_repeat_metrics,
            )

    def test_missing_custom_repeat_does_not_publish_partial_aggregate(self) -> None:
        def compute_repeat_metrics(tasks):
            if tasks[0][0][ROLLOUT_INDEX_KEY_NAME] == 0:
                return {"mean/reward": 11.0}
            return {}

        result = compute_aggregate_metrics(
            _make_verify_responses(tasks=2, rollouts_per_task=2),
            compute_repeat_metrics_fn=compute_repeat_metrics,
        )

        assert all("mean/reward" not in repeat for repeat in result.repeat_level_metrics)
        assert "mean_across_repeats/mean/reward" not in result.agent_metrics


class TestComputePassMajorityMetrics:
    def test_pass_at_k_binary(self) -> None:
        """Combinatorial pass@k for binary rewards."""
        tasks = [
            [{"reward": 1.0}, {"reward": 1.0}, {"reward": 1.0}, {"reward": 1.0}],
            [{"reward": 0.0}, {"reward": 0.0}, {"reward": 0.0}, {"reward": 0.0}],
            [{"reward": 1.0}, {"reward": 0.0}, {"reward": 1.0}, {"reward": 0.0}],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks)

        assert m["pass@1/accuracy"] == pytest.approx(50.0)
        assert m["pass@4/accuracy"] == pytest.approx(200.0 / 3.0, abs=0.01)

    def test_pass_at_1_avg_of_k(self) -> None:
        """Mean of individual scores across k rollouts."""
        tasks = [
            [{"reward": 1.0}, {"reward": 0.0}],
            [{"reward": 0.0}, {"reward": 1.0}],
            [{"reward": 1.0}, {"reward": 1.0}],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks)

        assert m["pass@1[avg-of-2]/accuracy"] == pytest.approx(200.0 / 3.0, abs=0.01)

    def test_majority_at_k(self) -> None:
        """Majority voting with extracted_answer."""
        tasks = [
            [
                {"reward": 1.0, "extracted_answer": "A"},
                {"reward": 1.0, "extracted_answer": "A"},
                {"reward": 0.0, "extracted_answer": "B"},
            ],
            [
                {"reward": 0.0, "extracted_answer": "C"},
                {"reward": 0.0, "extracted_answer": "C"},
                {"reward": 1.0, "extracted_answer": "D"},
            ],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks, answer_key="extracted_answer")

        assert m["majority@3/accuracy"] == pytest.approx(50.0)

    def test_no_answer(self) -> None:
        """no_answer tracks tasks where all rollouts failed to extract an answer."""
        tasks = [
            [{"reward": 1.0, "extracted_answer": "A"}, {"reward": 0.0, "extracted_answer": "B"}],
            [{"reward": 0.0, "extracted_answer": None}, {"reward": 0.0, "extracted_answer": None}],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks, answer_key="extracted_answer")

        # no_answer is a binary score: Task 0 has 0/2, Task 1 has 2/2
        # pass@1[avg-of-2]/no_answer: Task 0: avg(0,0)=0, Task 1: avg(1,1)=1. Mean = 50%
        assert m["pass@1[avg-of-2]/no_answer"] == pytest.approx(50.0)

    def test_std_dev_across_runs(self) -> None:
        """Variance statistics are flat keys matching AIME format."""
        tasks = [
            [{"reward": 1.0}, {"reward": 0.0}],
            [{"reward": 0.0}, {"reward": 0.0}],
            [{"reward": 1.0}, {"reward": 1.0}],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks)

        assert m["pass@1[avg-of-2]/accuracy/std_dev_across_runs"] > 0
        assert m["pass@1[avg-of-2]/accuracy/std_err_across_runs"] > 0

    def test_empty_input(self) -> None:
        assert compute_pass_majority_metrics([])[0] == {}

    def test_no_answer_key_skips_majority(self) -> None:
        """Without answer_key, majority@k and no_answer are not computed."""
        tasks = [
            [{"reward": 1.0, "extracted_answer": "A"}, {"reward": 0.0, "extracted_answer": "B"}],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks)

        assert not any(k.startswith("majority@") for k in m)
        assert not any("no_answer" in k for k in m)

    def test_multiple_score_methods(self) -> None:
        """Multiple score methods produce separate keys under each agg mode."""
        tasks = [
            [{"reward": 1.0, "library_reward": 1.0}, {"reward": 0.0, "library_reward": 0.0}],
            [{"reward": 0.0, "library_reward": 1.0}, {"reward": 1.0, "library_reward": 1.0}],
        ]

        def score_fn(r):
            return {"accuracy": r["reward"], "symbolic_accuracy": r["library_reward"]}

        m, _, _, _ = compute_pass_majority_metrics(tasks, score_fn=score_fn)

        assert "pass@1/accuracy" in m
        assert "pass@1/symbolic_accuracy" in m
        assert "pass@1[avg-of-2]/accuracy" in m
        assert "pass@1[avg-of-2]/symbolic_accuracy" in m

    @pytest.mark.parametrize(
        ("rewards_by_task", "masked", "expected_by_repeat", "expected_avg_of_k"),
        # Each task maps rollout index to reward, in the order its rows arrive. None stands for a row without an index.
        [
            pytest.param([{0: 1, 1: 1, 2: 0}, {0: 0, 1: 1, 2: 0}], [], [50, 100, 0], [50, 75, 50], id="complete"),
            pytest.param(
                [{0: 1, 1: 1, 2: 0}, {0: 0, 1: 1, 2: 0}], [(1, 0)], [100, 100, 0], [100, 75, 175 / 3], id="masked"
            ),
            pytest.param([{0: 1, 1: 1, 2: 0}, {1: 1, 2: 0}], [], [100, 100, 0], [100, 75, 175 / 3], id="missing"),
            pytest.param([{2: 0, 1: 1, 0: 1}, {0: 0, 1: 1, 2: 0}], [], [50, 100, 0], [0, 50, 50], id="reordered"),
            pytest.param(
                [{0: 1, 1: 1, 2: 0}, {0: 0, 1: 1, 2: 0}],
                [(0, 1), (1, 1)],
                [50, 0],
                [50, 25],
                id="whole repeat masked",
            ),
            pytest.param([{0: 0, 1: 0}, {0: 0, 2: 1}, {1: 0, 2: 1}], [], [0, 0, 100], [0, 100 / 3], id="no full task"),
            # Fan-out counts a task's indices across agents, so one agent's tasks can have different index ranges.
            pytest.param([{0: 1, 1: 1}, {2: 1, 3: 0}], [], [100, 100, 100, 0], [100, 75], id="different index ranges"),
            pytest.param([{1: 1, None: 1}, {0: 0, 1: 0}], [], [50, 50], [50, 50], id="row without an index"),
        ],
    )
    def test_per_sample_aggregate_has_one_score_per_repeat(
        self,
        rewards_by_task: list[dict[int | None, int]],
        masked: list[tuple[int, int]],
        expected_by_repeat: list[int],
        expected_avg_of_k: list[float],
    ) -> None:
        """Rollouts are matched by rollout index, whichever are left and whatever order they arrive in.

        ``pass@1[avg-of-k]`` instead averages the first k rollouts each task has, in the order received.
        """
        responses = [
            {
                TASK_INDEX_KEY_NAME: task,
                **({} if repeat is None else {ROLLOUT_INDEX_KEY_NAME: repeat}),
                "reward": float(reward),
                "mask_sample": (task, repeat) in masked,
            }
            for task, rewards in enumerate(rewards_by_task)
            for repeat, reward in rewards.items()
        ]
        result = compute_aggregate_metrics(
            responses, compute_metrics_fn=lambda tasks: compute_pass_majority_metrics(tasks)[0]
        )

        metrics = result.agent_metrics
        assert metrics["per_sample_aggregate"] == {"accuracy": expected_by_repeat}
        assert [100 * row["mean/reward"] for row in result.repeat_level_metrics] == expected_by_repeat
        for k, expected in enumerate(expected_avg_of_k, start=1):
            assert metrics[f"pass@1[avg-of-{k}]/accuracy"] == pytest.approx(expected)
        # The spread covers the first k repeats. The largest k averages every rollout, so there it covers every repeat.
        max_k = len(expected_avg_of_k)
        for k in range(2, max_k + 1):
            scores = expected_by_repeat[:k] if k < max_k else expected_by_repeat
            std_dev = statistics.stdev(scores)
            assert metrics[f"pass@1[avg-of-{k}]/accuracy/std_dev_across_runs"] == pytest.approx(std_dev)
            assert metrics[f"pass@1[avg-of-{k}]/accuracy/std_err_across_runs"] == pytest.approx(
                std_dev / len(scores) ** 0.5
            )

    @pytest.mark.parametrize("indices", [(0, 1, 2), (3, 4, 5), (0, None, 2), (0, None, None)])
    def test_complete_run_ignores_missing_or_offset_indices(self, indices: tuple[int | None, ...]) -> None:
        """Any row may lack a rollout index, and fan-out starts an agent's indices above 0."""
        rewards_by_task = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        unindexed = [[{"reward": reward} for reward in rewards] for rewards in rewards_by_task]
        indexed = [
            [
                row if index is None else {**row, ROLLOUT_INDEX_KEY_NAME: index}
                for index, row in zip(indices, rows, strict=True)
            ]
            for rows in unindexed
        ]

        metrics, _, _, _ = compute_pass_majority_metrics(unindexed)
        assert metrics["per_sample_aggregate"] == {"accuracy": [50, 100, 0]}
        assert compute_pass_majority_metrics(indexed)[0] == metrics


class TestDefaultAgentAggregateMetrics:
    @pytest.mark.asyncio
    async def test_default_fallback(self) -> None:
        """Base agent uses the same RewardProfiler logic as the resources server."""

        class TestAgent(SimpleResponsesAPIAgent):
            async def responses(self, body=None):
                pass

            async def run(self, body=None):
                pass

        config = BaseResponsesAPIAgentConfig(host="127.0.0.1", port=12345, entrypoint="app.py", name="test_agent")
        agent = TestAgent(config=config, server_client=MagicMock(spec=ServerClient))

        responses = _make_verify_responses(tasks=2, rollouts_per_task=3, reward_fn=lambda t, r: 1.0)
        body = AggregateMetricsRequest(verify_responses=responses)
        result = await agent.aggregate_metrics(body)

        assert isinstance(result, AggregateMetrics)
        assert result.agent_metrics["mean/reward"] == pytest.approx(1.0)
        assert len(result.group_level_metrics) == 2
        assert "mean/reward" in result.key_metrics


class TestTaskIndexInGroupMetrics:
    def test_task_index_preserved(self) -> None:
        responses = [
            {TASK_INDEX_KEY_NAME: 5, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0, "response": {}},
            {TASK_INDEX_KEY_NAME: 5, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0, "response": {}},
            {TASK_INDEX_KEY_NAME: 10, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.5, "response": {}},
            {TASK_INDEX_KEY_NAME: 10, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.5, "response": {}},
        ]
        result = compute_aggregate_metrics(responses)

        assert len(result.group_level_metrics) == 2
        indices = [g[TASK_INDEX_KEY_NAME] for g in result.group_level_metrics]
        assert indices == [5, 10]

    def test_non_sequential_indices(self) -> None:
        responses = [
            {TASK_INDEX_KEY_NAME: 100, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0, "response": {}},
            {TASK_INDEX_KEY_NAME: 200, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0, "response": {}},
            {TASK_INDEX_KEY_NAME: 300, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.5, "response": {}},
        ]
        result = compute_aggregate_metrics(responses)

        indices = [g[TASK_INDEX_KEY_NAME] for g in result.group_level_metrics]
        assert indices == [100, 200, 300]


class TestMajorityNoAnswerCounting:
    """majority@k should count tasks with no valid answers as incorrect (score 0) and as no_answer (score 1)."""

    def test_no_answer_tasks_count_as_incorrect(self) -> None:
        tasks = [
            # Task 0: all answers present, majority correct
            [{"reward": 1.0, "extracted_answer": "A"}, {"reward": 1.0, "extracted_answer": "A"}],
            # Task 1: no answers at all
            [{"reward": 0.0, "extracted_answer": None}, {"reward": 0.0, "extracted_answer": None}],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks, answer_key="extracted_answer")
        # Task 0 correct (100), Task 1 no-answer should be 0 → average = 50
        assert m["majority@2/accuracy"] == pytest.approx(50.0)

    def test_all_no_answer_is_zero(self) -> None:
        tasks = [
            [{"reward": 0.0, "extracted_answer": None}, {"reward": 0.0, "extracted_answer": None}],
            [{"reward": 0.0, "extracted_answer": None}, {"reward": 0.0, "extracted_answer": None}],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks, answer_key="extracted_answer")
        assert m["majority@2/accuracy"] == pytest.approx(0.0)

    def test_majority_no_answer_counts_tasks_without_answers(self) -> None:
        tasks = [
            [{"reward": 0.0, "extracted_answer": None}, {"reward": 0.0, "extracted_answer": None}],
            [{"reward": 0.0, "extracted_answer": None}, {"reward": 0.0, "extracted_answer": None}],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks, answer_key="extracted_answer")
        assert m["majority@1/no_answer"] == pytest.approx(100.0)
        assert m["majority@2/no_answer"] == pytest.approx(100.0)

    def test_majority_no_answer_only_when_all_k_answers_missing(self) -> None:
        tasks = [
            # Task 0: both answers present
            [{"reward": 1.0, "extracted_answer": "A"}, {"reward": 1.0, "extracted_answer": "A"}],
            # Task 1: first answer missing, second present
            [{"reward": 0.0, "extracted_answer": None}, {"reward": 1.0, "extracted_answer": "B"}],
            # Task 2: no answers at all
            [{"reward": 0.0, "extracted_answer": None}, {"reward": 0.0, "extracted_answer": None}],
            # Task 3: both answers present
            [{"reward": 0.0, "extracted_answer": "C"}, {"reward": 0.0, "extracted_answer": "C"}],
        ]
        m, _, _, _ = compute_pass_majority_metrics(tasks, answer_key="extracted_answer")
        # k=1: tasks 1 and 2 have no first answer. k=2: only task 2 has no answer at all.
        assert m["majority@1/no_answer"] == pytest.approx(50.0)
        assert m["majority@2/no_answer"] == pytest.approx(25.0)
        # Accuracy still counts unanswered votes as wrong.
        assert m["majority@1/accuracy"] == pytest.approx(25.0)
        assert m["majority@2/accuracy"] == pytest.approx(50.0)


class TestComputeAggregateMetricsPerTask:
    """Test that compute_aggregate_metrics merges per_task_metrics from compute_metrics_fn."""

    def test_per_task_metrics_merged(self) -> None:
        responses = [
            {TASK_INDEX_KEY_NAME: 0, "_ng_rollout_index": 0, "reward": 1.0, "response": {}},
            {TASK_INDEX_KEY_NAME: 1, "_ng_rollout_index": 0, "reward": 0.0, "response": {}},
        ]

        def metrics_fn(tasks):
            return {
                "custom_agg": 99,
                "per_task_metrics": [
                    {TASK_INDEX_KEY_NAME: 0, "difficulty": "easy"},
                    {TASK_INDEX_KEY_NAME: 1, "difficulty": "hard"},
                ],
            }

        result = compute_aggregate_metrics(responses, compute_metrics_fn=metrics_fn)
        assert result.agent_metrics["custom_agg"] == 99
        assert "per_task_metrics" not in result.agent_metrics
        groups_by_idx = {g[TASK_INDEX_KEY_NAME]: g for g in result.group_level_metrics}
        assert groups_by_idx[0]["difficulty"] == "easy"
        assert groups_by_idx[1]["difficulty"] == "hard"


class TestHighestKMetrics:
    def test_basic(self) -> None:
        am = {
            "pass@1/accuracy": 50.0,
            "pass@2/accuracy": 75.0,
            "pass@4/accuracy": 90.0,
            "pass@4/no_answer": 5.0,
            "pass@1[avg-of-4]/accuracy/std_dev_across_runs": 1.5,
        }
        result = highest_k_metrics(am, "pass@{k}", score_names=["accuracy"])
        assert result == {"pass@4/accuracy": 90.0}

    def test_exclude_names(self) -> None:
        am = {"majority@2/accuracy": 80.0, "majority@2/no_answer": 3.0}
        result = highest_k_metrics(am, "majority@{k}", exclude_names=["no_answer"])
        assert result == {"majority@2/accuracy": 80.0}

    def test_avg_of_k(self) -> None:
        am = {
            "pass@1[avg-of-2]/accuracy": 60.0,
            "pass@1[avg-of-4]/accuracy": 65.0,
            "pass@1[avg-of-4]/no_answer": 1.0,
            "pass@1[avg-of-4]/accuracy/std_dev_across_runs": 2.0,
        }
        result = highest_k_metrics(am, "pass@1[avg-of-{k}]")
        assert "pass@1[avg-of-4]/accuracy" in result
        assert "pass@1[avg-of-4]/no_answer" in result
        assert "pass@1[avg-of-4]/accuracy/std_dev_across_runs" not in result

    def test_empty(self) -> None:
        assert highest_k_metrics({}, "pass@{k}") == {}
        assert highest_k_metrics({"unrelated": 1.0}, "pass@{k}") == {}


class TestComputeSubsetMetrics:
    def test_groups_by_field(self) -> None:
        tasks = [
            [{"reward": 1.0, "difficulty": "easy"}, {"reward": 1.0, "difficulty": "easy"}],
            [{"reward": 0.0, "difficulty": "hard"}, {"reward": 0.0, "difficulty": "hard"}],
            [{"reward": 1.0, "difficulty": "easy"}, {"reward": 0.0, "difficulty": "easy"}],
        ]
        m = compute_subset_metrics(tasks, "difficulty")
        assert "easy/pass@1/accuracy" in m
        assert "hard/pass@1/accuracy" in m
        assert m["easy/pass@1/accuracy"] > m["hard/pass@1/accuracy"]
        assert "per_sample_aggregate" not in m

    def test_no_subset_field(self) -> None:
        tasks = [[{"reward": 1.0}, {"reward": 0.0}]]
        m = compute_subset_metrics(tasks, "nonexistent")
        assert m == {}

    def test_a_first_rollout_without_the_field_keeps_its_task_in_the_subset(self) -> None:
        """A row counted as zero for a rollout that never ran can come first and lack verifier fields."""
        tasks = [[{"reward": 0.0}, {"reward": 1.0, "difficulty": "easy"}]]
        m = compute_subset_metrics(tasks, "difficulty")
        assert m["easy/pass@1/accuracy"] == 50.0


class TestRepeatMetricEligibility:
    def test_statistics_produced_by_gym_benchmarks_are_excluded(self) -> None:
        assert not is_repeat_aggregatable_metric("max/reward")
        assert not is_repeat_aggregatable_metric("sem/reward")
        assert not is_repeat_aggregatable_metric("ci_low_95/reward")
        assert not is_repeat_aggregatable_metric("response_tokens/median")
        assert not is_repeat_aggregatable_metric("response_tokens/p5")
        assert not is_repeat_aggregatable_metric("response_tokens/p25")
        assert not is_repeat_aggregatable_metric("response_tokens/p75")
        assert not is_repeat_aggregatable_metric("response_tokens/p95")
        assert not is_repeat_aggregatable_metric("tok/ci_low_95")
        assert not is_repeat_aggregatable_metric("tok/ci_high_95")
        assert not is_repeat_aggregatable_metric("arena_elo/ci_lower")
        assert not is_repeat_aggregatable_metric("x_ci_lower")
        assert not is_repeat_aggregatable_metric("x_ci_upper")
        assert not is_repeat_aggregatable_metric("win_rate_ci95_upper")
        assert not is_repeat_aggregatable_metric("pass@1/accuracy/std_err_across_runs")
        assert not is_repeat_aggregatable_metric(ROLLOUT_INDEX_KEY_NAME)
        assert not is_repeat_aggregatable_metric("_ng_attempt_index")
        assert not is_repeat_aggregatable_metric("mean/_ng_attempt_index")
        assert is_repeat_aggregatable_metric("mean/sample_count")
        assert not is_repeat_aggregatable_metric("sample_count")
        assert not is_repeat_aggregatable_metric("missing_count")
        assert not is_repeat_aggregatable_metric("token_usage_version")
        assert not is_repeat_aggregatable_metric(f"mean{ACROSS_REPEATS_MARKER}reward")

    def test_point_estimates_produced_by_gym_benchmarks_are_included(self) -> None:
        assert is_repeat_aggregatable_metric("subtask_accuracy")
        assert is_repeat_aggregatable_metric("telecom/reward")
        assert is_repeat_aggregatable_metric("mean/reward")
        assert is_repeat_aggregatable_metric("response_tokens/mean")
        assert is_repeat_aggregatable_metric("max_token_reached_rate")

    def test_statistics_do_not_get_cross_repeat_aggregates(self) -> None:
        excluded = (
            "response_tokens/p5",
            "response_tokens/p25",
            "response_tokens/p75",
            "response_tokens/p95",
            "tok/ci_low_95",
            "x_ci_upper",
        )
        repeats = [
            {AGENT_REF_KEY_NAME: {"name": "agent"}, "mean/reward": reward, **dict.fromkeys(excluded, reward)}
            for reward in (0.2, 0.8)
        ]

        [aggregate] = RewardProfiler()._aggregate_repeat_level_metrics(repeats)

        assert aggregate["mean_across_repeats/mean/reward"] == pytest.approx(0.5)
        for name in excluded:
            assert f"mean_across_repeats/{name}" not in aggregate


class TestRepeatLevelMetrics:
    def test_num_repeats_in_agent_metrics(self) -> None:
        responses = _make_verify_responses(tasks=4, rollouts_per_task=3)
        result = compute_aggregate_metrics(responses)
        assert result.agent_metrics["num_repeats"] == 3

    def test_absent_for_single_repeat(self) -> None:
        responses = _make_verify_responses(tasks=4, rollouts_per_task=1)
        result = compute_aggregate_metrics(responses)
        assert result.agent_metrics["num_repeats"] == 1
        assert result.repeat_level_metrics == []

    def test_present_for_multi_repeat(self) -> None:
        responses = _make_verify_responses(tasks=4, rollouts_per_task=3)
        result = compute_aggregate_metrics(responses)
        assert len(result.repeat_level_metrics) == 3

    def test_repeat_entry_structure(self) -> None:
        responses = _make_verify_responses(tasks=4, rollouts_per_task=2)
        result = compute_aggregate_metrics(responses)
        for i, entry in enumerate(result.repeat_level_metrics):
            assert entry[ROLLOUT_INDEX_KEY_NAME] == i
            assert entry["sample_count"] == 4
            assert entry["missing_count"] == 0
            for stat in ("mean", "median", "std", "sem", "ci_low_95", "ci_high_95", "min", "max", "p25", "p75"):
                assert f"{stat}/reward" in entry, f"{stat}/reward missing from repeat entry"

    def test_known_values(self) -> None:
        """Spot-check mean and std for a controlled 2-repeat case."""
        # repeat 0 rewards: task 0→0, 1→1, 2→0, 3→1  ⟹ mean=0.5, std≈0.577
        responses = [
            {TASK_INDEX_KEY_NAME: t, ROLLOUT_INDEX_KEY_NAME: r, "reward": float((t + r) % 2)}
            for t in range(4)
            for r in range(2)
        ]
        result = compute_aggregate_metrics(responses)
        assert len(result.repeat_level_metrics) == 2
        r0 = next(e for e in result.repeat_level_metrics if e[ROLLOUT_INDEX_KEY_NAME] == 0)
        assert r0["mean/reward"] == pytest.approx(0.5)
        assert r0["std/reward"] == pytest.approx((1 / 3) ** 0.5, rel=1e-3)
        assert r0["sample_count"] == 4

    def test_repeat_descriptive_stats_are_not_aggregated_as_point_estimates(self) -> None:
        responses = _make_verify_responses(
            tasks=4,
            rollouts_per_task=3,
            reward_fn=lambda task_idx, rollout_idx: float(task_idx + rollout_idx),
        )
        result = compute_aggregate_metrics(responses)

        # Each repeat describes its task-level reward distribution. SEM and its CI are
        # companions of that repeat's mean/reward point estimate, not additional estimands.
        for entry in result.repeat_level_metrics:
            assert "mean/reward" in entry
            assert "sem/reward" in entry
            assert "ci_low_95/reward" in entry
            assert "ci_high_95/reward" in entry

        assert "mean_across_repeats/mean/reward" in result.agent_metrics
        for stat in ("median", "std", "sem", "min", "max", "p25", "p75", "ci_low_95", "ci_high_95"):
            assert f"mean_across_repeats/{stat}/reward" not in result.agent_metrics

    def test_ci_narrower_with_more_samples(self) -> None:
        """Wider sample set → narrower CI (same reward variance)."""
        small = _make_verify_responses(tasks=3, rollouts_per_task=2)
        large = _make_verify_responses(tasks=20, rollouts_per_task=2)

        def ci_width(metrics):
            return metrics[0]["ci_high_95/reward"] - metrics[0]["ci_low_95/reward"]

        assert ci_width(compute_aggregate_metrics(small).repeat_level_metrics) > ci_width(
            compute_aggregate_metrics(large).repeat_level_metrics
        )

    def test_missing_count(self) -> None:
        """Tasks absent for a rollout_index are reflected in missing_count."""
        responses = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.5},
        ]
        result = compute_aggregate_metrics(responses)
        assert len(result.repeat_level_metrics) == 2
        by_idx = {e[ROLLOUT_INDEX_KEY_NAME]: e for e in result.repeat_level_metrics}
        assert by_idx[0]["sample_count"] == 2
        assert by_idx[0]["missing_count"] == 0
        assert by_idx[1]["sample_count"] == 1
        assert by_idx[1]["missing_count"] == 1

    def test_no_ci_with_one_sample(self) -> None:
        """With only 1 task per repeat, sem is 0.0 (degenerate) and CI is not emitted."""
        responses = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.5},
        ]
        result = compute_aggregate_metrics(responses)
        for entry in result.repeat_level_metrics:
            assert entry["sem/reward"] == pytest.approx(0.0)
            assert "ci_low_95/reward" not in entry
            assert "ci_high_95/reward" not in entry


class TestMissingRolloutWarning:
    """When some repeats are missing tasks, repeat_level_metrics stats are computed from
    unequal sample sizes -- RewardProfiler should warn rather than silently produce
    metrics that look comparable but aren't.
    """

    def test_warns_when_a_repeat_is_missing_tasks(self) -> None:
        responses = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.5},
            # task 1, rollout 1 is missing.
        ]
        with pytest.warns(UserWarning, match="missing_count"):
            result = compute_aggregate_metrics(responses)

        by_idx = {e[ROLLOUT_INDEX_KEY_NAME]: e for e in result.repeat_level_metrics}
        assert by_idx[1]["missing_count"] == 1

    def test_no_warning_when_all_repeats_complete(self) -> None:
        responses = [
            {TASK_INDEX_KEY_NAME: t, ROLLOUT_INDEX_KEY_NAME: r, "reward": float(t + r)}
            for t in range(3)
            for r in range(2)
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = compute_aggregate_metrics(responses)

        assert not any("missing_count" in str(w.message) for w in caught)
        assert all(entry["missing_count"] == 0 for entry in result.repeat_level_metrics)

    def test_no_warning_for_single_repeat(self) -> None:
        """A single rollout_index never produces repeat_level_metrics at all, so there's
        nothing to warn about even though every task is trivially "complete" for it.
        """
        responses = _make_verify_responses(tasks=4, rollouts_per_task=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = compute_aggregate_metrics(responses)

        assert not any("missing_count" in str(w.message) for w in caught)
        assert result.repeat_level_metrics == []


class TestConfidenceIntervalZeroSem:
    """When sem is exactly 0 (every value in the sample is identical), scipy's t.interval
    returns NaN due to an internal ±inf * 0, rather than the mathematically-correct degenerate
    interval. RewardProfiler._confidence_interval should special-case this to (mean, mean)
    and warn, rather than silently serializing the CI as null.
    """

    def test_collapses_to_mean_and_warns(self) -> None:
        with pytest.warns(UserWarning, match="Standard error is 0"):
            ci = RewardProfiler()._confidence_interval(mean=0.5, sem=0.0, n=4)

        assert ci == (0.5, 0.5)

    def test_no_warning_for_nonzero_sem(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ci = RewardProfiler()._confidence_interval(mean=0.5, sem=0.1, n=4)

        assert ci is not None
        assert not any("Standard error is 0" in str(w.message) for w in caught)

    def test_n_le_1_returns_none_without_warning(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ci = RewardProfiler()._confidence_interval(mean=0.5, sem=0.0, n=1)

        assert ci is None
        assert not any("Standard error is 0" in str(w.message) for w in caught)

    def test_end_to_end_identical_per_repeat_means_yield_point_ci(self) -> None:
        """Reproduces the exact case from production: 2 repeats whose per-task rewards differ
        but whose per-repeat means happen to be identical (both 0.5) -> se_across_repeats/mean/reward == 0.0,
        so the cross-repeat CI should collapse to a point instead of being null.
        """
        responses = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 1.0},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0},
        ]
        with pytest.warns(UserWarning, match="Standard error is 0"):
            result = compute_aggregate_metrics(responses)

        assert result.agent_metrics["se_across_repeats/mean/reward"] == pytest.approx(0.0)
        assert result.agent_metrics["ci_low_95_across_repeats/mean/reward"] == pytest.approx(0.5)
        assert result.agent_metrics["ci_high_95_across_repeats/mean/reward"] == pytest.approx(0.5)


class TestAggregateRepeatLevelMetrics:
    """Unit tests for RewardProfiler._aggregate_repeat_level_metrics, which collapses the
    per-repeat estimates in repeat_level_metrics (one row per rollout_index) down to a single
    mean/median/se per agent -- how consistent the repeat-level estimates are with each other.
    """

    def test_empty_input(self) -> None:
        assert RewardProfiler()._aggregate_repeat_level_metrics([]) == []

    def test_single_repeat_metric_is_degenerate(self) -> None:
        """A single repeat has nothing to vary across, so se is 0 and mean == median == the value."""
        repeat_level_metrics = [
            {AGENT_REF_KEY_NAME: {"name": "agent"}, ROLLOUT_INDEX_KEY_NAME: 0, "mean/reward": 0.75},
        ]
        result = RewardProfiler()._aggregate_repeat_level_metrics(repeat_level_metrics)

        assert len(result) == 1
        assert result[0][AGENT_REF_KEY_NAME] == {"name": "agent"}
        assert result[0]["mean_across_repeats/mean/reward"] == pytest.approx(0.75)
        assert result[0]["median_across_repeats/mean/reward"] == pytest.approx(0.75)
        assert result[0]["se_across_repeats/mean/reward"] == pytest.approx(0.0)
        assert result[0]["std_across_repeats/mean/reward"] == pytest.approx(0.0)
        assert result[0]["min_across_repeats/mean/reward"] == pytest.approx(0.75)
        assert result[0]["max_across_repeats/mean/reward"] == pytest.approx(0.75)

    def test_known_values_across_repeats(self) -> None:
        """3 repeats with per-repeat means 1, 2, 3 -> mean=2, median=2, se=std([1,2,3])/sqrt(3)."""
        repeat_level_metrics = [
            {AGENT_REF_KEY_NAME: {"name": "agent"}, ROLLOUT_INDEX_KEY_NAME: i, "mean/reward": float(i + 1)}
            for i in range(3)
        ]
        result = RewardProfiler()._aggregate_repeat_level_metrics(repeat_level_metrics)

        assert len(result) == 1
        entry = result[0]
        assert entry["mean_across_repeats/mean/reward"] == pytest.approx(2.0)
        assert entry["median_across_repeats/mean/reward"] == pytest.approx(2.0)
        assert entry["se_across_repeats/mean/reward"] == pytest.approx(1.0 / (3**0.5))
        assert entry["std_across_repeats/mean/reward"] == pytest.approx(1.0)
        assert entry["min_across_repeats/mean/reward"] == pytest.approx(1.0)
        assert entry["max_across_repeats/mean/reward"] == pytest.approx(3.0)

    def test_skewed_repeats_median_differs_from_mean(self) -> None:
        """An outlier repeat pulls the mean away from the median, demonstrating both are useful."""
        repeat_level_metrics = [
            {AGENT_REF_KEY_NAME: {"name": "agent"}, ROLLOUT_INDEX_KEY_NAME: 0, "mean/reward": 0.0},
            {AGENT_REF_KEY_NAME: {"name": "agent"}, ROLLOUT_INDEX_KEY_NAME: 1, "mean/reward": 0.0},
            {AGENT_REF_KEY_NAME: {"name": "agent"}, ROLLOUT_INDEX_KEY_NAME: 2, "mean/reward": 9.0},
        ]
        result = RewardProfiler()._aggregate_repeat_level_metrics(repeat_level_metrics)

        entry = result[0]
        assert entry["median_across_repeats/mean/reward"] == pytest.approx(0.0)
        assert entry["mean_across_repeats/mean/reward"] == pytest.approx(3.0)
        assert entry["mean_across_repeats/mean/reward"] != entry["median_across_repeats/mean/reward"]

    def test_per_agent_grouping(self) -> None:
        """Repeats from different agents are aggregated independently, not pooled together."""
        repeat_level_metrics = [
            {AGENT_REF_KEY_NAME: {"name": "agent_a"}, ROLLOUT_INDEX_KEY_NAME: 0, "mean/reward": 0.0},
            {AGENT_REF_KEY_NAME: {"name": "agent_a"}, ROLLOUT_INDEX_KEY_NAME: 1, "mean/reward": 2.0},
            {AGENT_REF_KEY_NAME: {"name": "agent_b"}, ROLLOUT_INDEX_KEY_NAME: 0, "mean/reward": 10.0},
            {AGENT_REF_KEY_NAME: {"name": "agent_b"}, ROLLOUT_INDEX_KEY_NAME: 1, "mean/reward": 10.0},
        ]
        result = RewardProfiler()._aggregate_repeat_level_metrics(repeat_level_metrics)

        by_agent = {entry[AGENT_REF_KEY_NAME]["name"]: entry for entry in result}
        assert set(by_agent) == {"agent_a", "agent_b"}
        assert by_agent["agent_a"]["mean_across_repeats/mean/reward"] == pytest.approx(1.0)
        assert by_agent["agent_a"]["se_across_repeats/mean/reward"] > 0
        assert by_agent["agent_b"]["mean_across_repeats/mean/reward"] == pytest.approx(10.0)
        assert by_agent["agent_b"]["se_across_repeats/mean/reward"] == pytest.approx(0.0)

    def test_merged_into_agent_level_metrics_via_compute_aggregate_metrics(self) -> None:
        """End-to-end: the aggregated repeat-level stats land in the public agent_metrics dict,
        without disturbing the original (non-repeat-aggregated) agent_metrics keys.
        """
        # 4 tasks x 3 repeats; each repeat has a different, internally-constant reward so the
        # per-repeat "mean/reward" values are exactly 0.0, 1.0, 2.0.
        responses = [
            {TASK_INDEX_KEY_NAME: t, ROLLOUT_INDEX_KEY_NAME: r, "reward": float(r)} for t in range(4) for r in range(3)
        ]
        result = compute_aggregate_metrics(responses)

        # Original per-rollout agent-level stat is untouched.
        assert result.agent_metrics["mean/reward"] == pytest.approx(1.0)
        # Cross-repeat aggregate of the per-repeat means [0, 1, 2].
        assert result.agent_metrics["mean_across_repeats/mean/reward"] == pytest.approx(1.0)
        assert result.agent_metrics["median_across_repeats/mean/reward"] == pytest.approx(1.0)
        assert result.agent_metrics["se_across_repeats/mean/reward"] == pytest.approx(1.0 / (3**0.5))


class TestAddAvgSampleStdDev:
    def test_adds_stats(self) -> None:
        tasks = [
            [{"reward": 1.0}, {"reward": 0.0}],
            [{"reward": 0.0}, {"reward": 0.0}],
            [{"reward": 1.0}, {"reward": 1.0}],
        ]
        metrics, all_score_dicts, score_names, max_k = compute_pass_majority_metrics(tasks)
        assert "pass@1[avg-of-2]/accuracy/avg_sample_std_dev" not in metrics
        add_avg_sample_std_dev(metrics, all_score_dicts, score_names, max_k)
        assert "pass@1[avg-of-2]/accuracy/avg_sample_std_dev" in metrics
        assert metrics["pass@1[avg-of-2]/accuracy/avg_sample_std_dev"] > 0

    def test_noop_for_k1(self) -> None:
        tasks = [[{"reward": 1.0}], [{"reward": 0.0}]]
        metrics, all_score_dicts, score_names, max_k = compute_pass_majority_metrics(tasks)
        before = dict(metrics)
        add_avg_sample_std_dev(metrics, all_score_dicts, score_names, max_k)
        assert metrics == before


class TestComputePerfSummary:
    def test_zero_total_rollouts_returns_none(self) -> None:
        assert compute_perf_summary([], total_rollouts=0) is None

    def test_zero_total_rollouts_returns_none_even_with_inconsistent_ng_perf_records(self) -> None:
        # A caller could in principle pass ng_perf_records inconsistent with total_rollouts
        # (never happens via compute_aggregate_metrics, which derives both from the same
        # verify_responses list) -- this must return None rather than divide by zero.
        assert compute_perf_summary([{"num_turns": 1}], total_rollouts=0) is None

    def test_no_ng_perf_returns_none_even_with_nonzero_rollouts(self) -> None:
        # No rollout in this batch carried ng_perf (observability off for the whole run, or on
        # but nothing was collected) so perf_summary stays absent.
        assert compute_perf_summary([], total_rollouts=10) is None

    def test_overall_observability_coverage_counts_ng_perf_bearing_rollouts(self) -> None:
        # 3 of 10 rollouts in this batch carried ng_perf at all.
        ng_perf_records = [{"num_turns": 1}, {"num_turns": 1}, {"num_turns": 1}]

        summary = compute_perf_summary(ng_perf_records, total_rollouts=10)

        assert summary["overall_observability_coverage"] == 0.3

    def test_token_observability_coverage_denominated_by_all_rollouts(self) -> None:
        # Of 4 total rollouts: one has ng_perf with token data (coverage > 0), one has ng_perf
        # but zero resolved token data, two have no ng_perf at all. Only the first counts.
        ng_perf_records = [
            {"num_turns": 1, "token_observability_coverage": 1.0},
            {"num_turns": 1, "token_observability_coverage": 0.0},
        ]

        summary = compute_perf_summary(ng_perf_records, total_rollouts=4)

        assert summary["token_observability_coverage"] == 0.25

    def test_percentiles_and_means_over_five_rollouts(self) -> None:
        # total_latency_ms = 100, 200, 300, 400, 500 -> exact quartile/percentile boundaries at
        # this size make the expected linear-interpolation values easy to hand-verify.
        ng_perf_records = [{"total_latency_ms": ms, "num_turns": 1} for ms in (100, 200, 300, 400, 500)]

        summary = compute_perf_summary(ng_perf_records, total_rollouts=len(ng_perf_records))

        assert summary["total_latency_mean_ms"] == 300.0
        assert summary["total_latency_p50_ms"] == 300.0
        assert summary["total_latency_p90_ms"] == 460.0
        assert summary["total_latency_p99_ms"] == 496.0

    def test_single_rollout_std_is_zero_not_nan(self) -> None:
        summary = compute_perf_summary([{"num_turns": 4}], total_rollouts=1)

        assert summary["mean_num_turns"] == 4.0
        assert summary["std_num_turns"] == 0.0
        assert summary["min_num_turns"] == 4.0
        assert summary["max_num_turns"] == 4.0
        assert summary["p90_num_turns"] == 4.0

    def test_token_totals_and_means(self) -> None:
        ng_perf_records = [
            {"prompt_tokens": 100, "completion_tokens": 20, "num_turns": 2},
            {"prompt_tokens": 300, "completion_tokens": 60, "num_turns": 4},
        ]

        summary = compute_perf_summary(ng_perf_records, total_rollouts=len(ng_perf_records))

        assert summary["total_prompt_tokens"] == 400
        assert summary["mean_prompt_tokens"] == 200.0
        assert summary["median_prompt_tokens"] == 200.0
        assert summary["total_completion_tokens"] == 80
        assert summary["mean_completion_tokens"] == 40.0
        # tokens_per_turn is a per-rollout ratio, averaged after division: 20/2=10, 60/4=15.
        assert summary["mean_tokens_per_turn"] == 12.5
        assert summary["median_tokens_per_turn"] == 12.5

    def test_field_absent_when_no_rollout_reports_it(self) -> None:
        # No rollout reports cached_prompt_tokens or reasoning_tokens (e.g. the provider never
        # surfaces cache usage) -- those stats must be missing, not present as 0 or None.
        ng_perf_records = [{"prompt_tokens": 100, "completion_tokens": 20, "num_turns": 2}]

        summary = compute_perf_summary(ng_perf_records, total_rollouts=len(ng_perf_records))

        for absent_key in (
            "mean_cached_prompt_tokens",
            "total_cached_prompt_tokens",
            "mean_reasoning_tokens",
            "total_latency_mean_ms",
        ):
            assert absent_key not in summary

    def test_tokens_per_turn_skips_zero_turn_rollouts(self) -> None:
        # A rollout with num_turns == 0 would divide by zero; it must be excluded from the ratio
        # rather than raising or being silently treated as some default.
        ng_perf_records = [
            {"completion_tokens": 10, "num_turns": 0},
            {"completion_tokens": 20, "num_turns": 2},
        ]

        summary = compute_perf_summary(ng_perf_records, total_rollouts=len(ng_perf_records))

        assert summary["mean_tokens_per_turn"] == 10.0

    def test_mixed_presence_only_averages_over_reporting_rollouts(self) -> None:
        # Rollout 2 never reports cached_prompt_tokens -- the mean must be computed over the
        # rollouts that did report it (just rollout 1's value), not treat the missing one as 0.
        ng_perf_records = [
            {"cached_prompt_tokens": 40, "num_turns": 1},
            {"num_turns": 1},
        ]

        summary = compute_perf_summary(ng_perf_records, total_rollouts=len(ng_perf_records))

        assert summary["mean_cached_prompt_tokens"] == 40.0
        assert summary["total_cached_prompt_tokens"] == 40


class TestPerfSummaryInAggregateMetrics:
    def test_absent_when_no_rollout_carries_ng_perf(self) -> None:
        # No rollout in this batch carried ng_perf -- observability off for the whole run, or on
        # but nothing was collected, are indistinguishable here. Either way perf_summary stays
        # absent rather than present with a 0.0 coverage.
        responses = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0, "response": {}},
        ]

        result = compute_aggregate_metrics(responses)

        assert result.perf_summary is None
        assert "mean_completion_tokens" not in result.key_metrics
        assert "mean_tokens_per_turn" not in result.key_metrics

    def test_present_when_a_rollout_carries_ng_perf(self) -> None:
        responses = [
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": 1.0,
                "response": {},
                "ng_perf": {"num_turns": 3, "prompt_tokens": 90, "total_latency_ms": 1000.0},
            },
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0, "response": {}},
        ]

        result = compute_aggregate_metrics(responses)

        assert result.perf_summary is not None
        assert result.perf_summary["mean_num_turns"] == 3.0
        assert result.perf_summary["total_prompt_tokens"] == 90
        assert result.perf_summary["total_latency_mean_ms"] == 1000.0
        # 1 of 2 rollouts carried ng_perf at all; that one doesn't itself set
        # token_observability_coverage (hand-built dict), so it doesn't count as token-covered.
        assert result.perf_summary["overall_observability_coverage"] == 0.5
        assert result.perf_summary["token_observability_coverage"] == 0.0


class TestCompletionTokenMetrics:
    def test_ng_perf_repeat_means_have_intervals(self) -> None:
        responses = [
            {
                TASK_INDEX_KEY_NAME: task_idx,
                ROLLOUT_INDEX_KEY_NAME: repeat_idx,
                "reward": 1.0,
                "response": {"usage": {"output_tokens": 1000}},
                "ng_perf": {"completion_tokens": tokens, "num_turns": turns},
            }
            for task_idx, repeat_idx, tokens, turns in (
                (0, 0, 4, 1),
                (1, 0, 8, 2),
                (0, 1, 12, 2),
                (1, 1, 20, 4),
            )
        ]

        result = compute_aggregate_metrics(
            responses,
            get_key_metrics_fn=lambda metrics: {"mean/reward": metrics["mean/reward"]},
        )

        for name, value, repeat_values in (
            ("mean_completion_tokens", 11.0, [6.0, 16.0]),
            ("mean_tokens_per_turn", 4.75, [4.0, 5.5]),
        ):
            assert result.perf_summary[name] == pytest.approx(value)
            assert name not in result.agent_metrics
            assert name not in result.key_metrics
            assert [row[name] for row in result.repeat_level_metrics] == pytest.approx(repeat_values)
            assert result.agent_metrics[f"mean_across_repeats/{name}"] == pytest.approx(value)
            assert result.agent_metrics[f"ci_low_95_across_repeats/{name}"] < value
            assert result.agent_metrics[f"ci_high_95_across_repeats/{name}"] > value

    def test_masked_only_repeat_contributes_usage_but_not_quality(self) -> None:
        responses = [
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": 1.0,
                "ng_perf": {"completion_tokens": 10, "num_turns": 2},
            },
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": 0.0,
                "mask_sample": True,
                "ng_perf": {"completion_tokens": 20, "num_turns": 2},
            },
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 1,
                "reward": 0.0,
                "mask_sample": True,
                "ng_perf": {"completion_tokens": 30, "num_turns": 3},
            },
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 1,
                "reward": 0.0,
                "mask_sample": True,
            },
        ]

        result = compute_aggregate_metrics(responses)

        assert result.key_metrics["mean/reward"] == 1.0
        assert "mean_completion_tokens" not in result.key_metrics
        assert "mean_tokens_per_turn" not in result.key_metrics
        assert result.perf_summary["mean_completion_tokens"] == pytest.approx(20.0)
        assert "mean_completion_tokens" not in result.agent_metrics
        assert result.agent_metrics["mean_across_repeats/mean_completion_tokens"] == pytest.approx(22.5)
        assert result.perf_summary["mean_tokens_per_turn"] == pytest.approx(25.0 / 3.0)
        assert "mean_tokens_per_turn" not in result.agent_metrics
        assert result.agent_metrics["mean_across_repeats/mean_tokens_per_turn"] == pytest.approx(8.75)
        assert [row["mean_completion_tokens"] for row in result.repeat_level_metrics] == pytest.approx([15.0, 30.0])
        assert [row[ROLLOUT_INDEX_KEY_NAME] for row in result.repeat_level_metrics] == [0, 1]
        assert "mean/reward" not in result.repeat_level_metrics[1]
        assert "ci_low_95_across_repeats/mean_completion_tokens" in result.agent_metrics
        assert "ci_high_95_across_repeats/mean_tokens_per_turn" in result.agent_metrics

    def test_single_observed_repeat_has_point_without_interval(self) -> None:
        responses = [
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": 1.0,
                "ng_perf": {"completion_tokens": 12, "num_turns": 3},
            }
        ]

        result = compute_aggregate_metrics(responses)

        assert "mean_completion_tokens" not in result.agent_metrics
        assert "mean_tokens_per_turn" not in result.agent_metrics
        assert result.agent_metrics["mean_across_repeats/mean_completion_tokens"] == pytest.approx(12.0)
        assert result.agent_metrics["mean_across_repeats/mean_tokens_per_turn"] == pytest.approx(4.0)
        assert result.repeat_level_metrics[0]["mean_completion_tokens"] == pytest.approx(12.0)
        assert "ci_low_95_across_repeats/mean_completion_tokens" not in result.agent_metrics
        assert "ci_low_95_across_repeats/mean_tokens_per_turn" not in result.agent_metrics

    def test_fully_masked_run_keeps_original_coverage_only_result(self) -> None:
        responses = [
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: repeat_idx,
                "reward": 0.0,
                "mask_sample": True,
                "ng_perf": {"completion_tokens": tokens, "num_turns": 2},
            }
            for repeat_idx, tokens in enumerate((10, 30))
        ]

        result = compute_aggregate_metrics(responses)

        assert "mean_completion_tokens" not in result.agent_metrics
        assert "mean_tokens_per_turn" not in result.key_metrics
        assert result.repeat_level_metrics == []
        assert result.perf_summary["mean_completion_tokens"] == pytest.approx(20.0)


class TestAddPerfMetrics:
    @pytest.mark.parametrize("observations", [None, {}, {"completion_tokens": 12, "num_turns": 3}])
    def test_missing_observations_and_immutable_benchmark_result(self, observations: dict | None) -> None:
        rows = [{TASK_INDEX_KEY_NAME: 0, "reward": 1.0}, {TASK_INDEX_KEY_NAME: 1, "reward": 0.0}]
        benchmark = compute_aggregate_metrics(rows)
        if observations is not None:
            rows[0]["ng_perf"] = observations
        original_rows = deepcopy(rows)
        original_metrics = benchmark.model_dump()

        result = add_perf_metrics(benchmark, rows)

        assert rows == original_rows
        assert benchmark.model_dump() == original_metrics
        assert result.group_level_metrics == benchmark.group_level_metrics
        assert result.key_metrics == benchmark.key_metrics
        if observations is None:
            assert result == benchmark
        else:
            assert result.perf_summary["overall_observability_coverage"] == 0.5
            if observations:
                assert result.perf_summary["mean_completion_tokens"] == 12
                assert result.repeat_level_metrics[0]["mean_completion_tokens"] == 12
            else:
                assert "mean_completion_tokens" not in result.perf_summary
                assert result.repeat_level_metrics == benchmark.repeat_level_metrics

    def test_benchmark_repeat_rows_without_a_rollout_index_pass_through_when_nothing_was_observed(self) -> None:
        # A resources server may publish repeat rows of its own. With no observations there is
        # nothing to merge, so the rows come back as they were instead of failing the request.
        benchmark = AggregateMetrics(repeat_level_metrics=[{"mean/reward": 1.0}])

        result = add_perf_metrics(benchmark, [{TASK_INDEX_KEY_NAME: 0, "reward": 1.0}])

        assert result == benchmark

    def test_repeats_missing_from_the_benchmark_rows_are_added_in_order_without_agent_ref(self) -> None:
        # Repeat 0 is fully masked, so The resources server publishes repeat rows for repeats 1 and 2 only.
        rows = [
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: repeat,
                "reward": float(repeat == 2),
                "mask_sample": repeat == 0,
                "ng_perf": {"completion_tokens": 10 * (repeat + 1), "num_turns": 2},
            }
            for repeat in range(3)
        ]
        benchmark = compute_aggregate_metrics([{k: v for k, v in row.items() if k != "ng_perf"} for row in rows])
        assert [row[ROLLOUT_INDEX_KEY_NAME] for row in benchmark.repeat_level_metrics] == [1, 2]

        result = add_perf_metrics(benchmark, rows)

        assert [row[ROLLOUT_INDEX_KEY_NAME] for row in result.repeat_level_metrics] == [0, 1, 2]
        assert all(AGENT_REF_KEY_NAME not in row for row in result.repeat_level_metrics)
        assert [row["mean_completion_tokens"] for row in result.repeat_level_metrics] == [10, 20, 30]
        assert "mean/reward" not in result.repeat_level_metrics[0]
        assert [row["mean/reward"] for row in result.repeat_level_metrics[1:]] == [0.0, 1.0]

    def test_a_benchmark_perf_summary_survives_only_when_nothing_was_observed(self) -> None:
        # Performance accounting replaces a summary Resources published itself, but a batch without
        # observations has nothing to replace it with.
        benchmark = AggregateMetrics(perf_summary={"from_resources": 1.0})
        unobserved = [{TASK_INDEX_KEY_NAME: 0, "reward": 1.0}]
        observed = [{**unobserved[0], "ng_perf": {"completion_tokens": 10, "num_turns": 2}}]

        assert add_perf_metrics(benchmark, unobserved).perf_summary == {"from_resources": 1.0}
        replaced = add_perf_metrics(benchmark, observed).perf_summary
        assert "from_resources" not in replaced
        assert replaced["total_completion_tokens"] == 10

    def test_a_mixed_batch_keeps_the_results_the_reducer_published_before_it_was_split(self) -> None:
        # Frozen from compute_aggregate_metrics before add_perf_metrics existed (origin/main):
        # one masked sample, one rollout without observations, two repeats.
        def perf(tokens: int, turns: int, prompt: int, latency: float) -> dict:
            return {
                "completion_tokens": tokens,
                "num_turns": turns,
                "prompt_tokens": prompt,
                "total_latency_ms": latency,
                "token_observability_coverage": 1.0,
            }

        rows = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0, "ng_perf": perf(10, 2, 100, 1000.0)},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0, "ng_perf": perf(30, 3, 120, 3000.0)},
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": 0.5,
                "mask_sample": True,
                "ng_perf": perf(50, 5, 200, 5000.0),
            },
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 1.0},
        ]

        result = compute_aggregate_metrics(rows)

        assert result.key_metrics == pytest.approx(
            {
                "mean/reward": 2 / 3,
                "coverage/measured_rollouts": 3,
                "coverage/masked_rollouts": 1,
                "coverage/measured_tasks": 2,
                "coverage/fully_masked_tasks": 0,
            }
        )
        assert result.perf_summary == pytest.approx(
            {
                "overall_observability_coverage": 0.75,
                "token_observability_coverage": 0.75,
                "mean_prompt_tokens": 140.0,
                "median_prompt_tokens": 120,
                "total_prompt_tokens": 420,
                "mean_completion_tokens": 30.0,
                "median_completion_tokens": 30,
                "total_completion_tokens": 90,
                "mean_num_turns": 10 / 3,
                "median_num_turns": 3,
                "std_num_turns": 1.247219128924647,
                "min_num_turns": 2,
                "p90_num_turns": 4.6,
                "max_num_turns": 5,
                "mean_tokens_per_turn": 25 / 3,
                "median_tokens_per_turn": 10.0,
                "total_latency_p50_ms": 3000.0,
                "total_latency_p90_ms": 4600.0,
                "total_latency_p99_ms": 4960.0,
                "total_latency_mean_ms": 3000.0,
            }
        )
        execution_columns = ("mean_completion_tokens", "mean_tokens_per_turn")
        assert [
            {k: v for k, v in row.items() if k in (ROLLOUT_INDEX_KEY_NAME, "mean/reward", *execution_columns)}
            for row in result.repeat_level_metrics
        ] == [
            pytest.approx(
                {
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    "mean/reward": 1.0,
                    "mean_completion_tokens": 30.0,
                    "mean_tokens_per_turn": 7.5,
                }
            ),
            pytest.approx(
                {
                    ROLLOUT_INDEX_KEY_NAME: 1,
                    "mean/reward": 0.5,
                    "mean_completion_tokens": 30.0,
                    "mean_tokens_per_turn": 10.0,
                }
            ),
        ]
        assert all(AGENT_REF_KEY_NAME not in row for row in result.repeat_level_metrics)
        token_stats = {k: v for k, v in result.agent_metrics.items() if "across_repeats/mean_" in k}
        assert token_stats == pytest.approx(
            {
                "mean_across_repeats/mean_completion_tokens": 30.0,
                "median_across_repeats/mean_completion_tokens": 30.0,
                "std_across_repeats/mean_completion_tokens": 0.0,
                "min_across_repeats/mean_completion_tokens": 30.0,
                "max_across_repeats/mean_completion_tokens": 30.0,
                "se_across_repeats/mean_completion_tokens": 0.0,
                "ci_low_95_across_repeats/mean_completion_tokens": 30.0,
                "ci_high_95_across_repeats/mean_completion_tokens": 30.0,
                "mean_across_repeats/mean_tokens_per_turn": 8.75,
                "median_across_repeats/mean_tokens_per_turn": 8.75,
                "std_across_repeats/mean_tokens_per_turn": 1.7677669529663689,
                "min_across_repeats/mean_tokens_per_turn": 7.5,
                "max_across_repeats/mean_tokens_per_turn": 10.0,
                "se_across_repeats/mean_tokens_per_turn": 1.25,
                "ci_low_95_across_repeats/mean_tokens_per_turn": -7.132755920218369,
                "ci_high_95_across_repeats/mean_tokens_per_turn": 24.63275592021837,
            }
        )
        assert result.agent_metrics["num_repeats"] == 2
        assert [group["mean/reward"] for group in result.group_level_metrics] == [0.5, 1.0]


class TestMaskedSamplesAreNotScored:
    """A masked sample is a completed rollout whose reward is not a valid measurement."""

    def _vr(self, task, rollout, reward, mask=False):
        return {
            TASK_INDEX_KEY_NAME: task,
            ROLLOUT_INDEX_KEY_NAME: rollout,
            "reward": reward,
            "mask_sample": mask,
        }

    def test_a_masked_zero_does_not_halve_the_score(self) -> None:
        result = compute_aggregate_metrics([self._vr(0, 0, 1.0), self._vr(0, 1, 0.0, mask=True)])

        assert result.key_metrics["mean/reward"] == 1.0
        assert result.key_metrics["coverage/measured_rollouts"] == 1
        assert result.key_metrics["coverage/masked_rollouts"] == 1

    def test_the_flag_is_not_published_as_a_quality_metric(self) -> None:
        result = compute_aggregate_metrics([self._vr(0, 0, 1.0), self._vr(0, 1, 0.0, mask=True)])

        assert not [key for key in result.agent_metrics if key.endswith("/mask_sample")]

    def test_a_run_that_masks_nothing_is_unchanged(self) -> None:
        """No masking means no new keys, so an existing dashboard reads what it read before."""
        plain = compute_aggregate_metrics(_make_verify_responses(2, 2))
        flagged = compute_aggregate_metrics([{**vr, "mask_sample": False} for vr in _make_verify_responses(2, 2)])

        assert flagged.key_metrics == plain.key_metrics
        assert not [key for key in flagged.key_metrics if key.startswith("coverage/")]

    def test_a_fully_masked_run_reports_coverage_instead_of_a_zero(self) -> None:
        result = compute_aggregate_metrics([self._vr(0, 0, 0.0, mask=True), self._vr(1, 0, 0.0, mask=True)])

        assert "mean/reward" not in result.key_metrics
        assert result.key_metrics["coverage/measured_rollouts"] == 0
        assert result.key_metrics["coverage/fully_masked_tasks"] == 2

    def test_a_fully_masked_task_is_counted_but_not_scored(self) -> None:
        result = compute_aggregate_metrics(
            [self._vr(0, 0, 1.0), self._vr(1, 0, 0.0, mask=True), self._vr(1, 1, 0.0, mask=True)]
        )

        assert result.key_metrics["mean/reward"] == 1.0
        assert result.key_metrics["coverage/measured_tasks"] == 1
        assert result.key_metrics["coverage/fully_masked_tasks"] == 1
        # The scored task keeps its own index rather than inheriting the masked one's.
        assert [group[TASK_INDEX_KEY_NAME] for group in result.group_level_metrics] == [0]

    def test_custom_metrics_see_only_the_scored_samples(self) -> None:
        seen = {}

        def _compute_metrics(tasks):
            seen["rollouts"] = sum(len(task) for task in tasks)
            return {}

        compute_aggregate_metrics(
            [self._vr(0, 0, 1.0), self._vr(0, 1, 0.0, mask=True)],
            compute_metrics_fn=_compute_metrics,
        )

        assert seen["rollouts"] == 1

    def test_a_fully_masked_run_still_reports_observability_coverage(self) -> None:
        """A masked sample still executed, so it still counts for perf coverage."""
        result = compute_aggregate_metrics([{**self._vr(0, 0, 0.0, mask=True), "ng_perf": {"num_turns": 3}}])

        assert result.perf_summary is not None
        assert result.perf_summary["overall_observability_coverage"] == 1.0
