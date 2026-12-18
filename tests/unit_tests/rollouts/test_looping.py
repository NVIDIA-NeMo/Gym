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
import asyncio
import gc
import os
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from random import Random
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from nemo_gym.eval.comparison.loading import LoadedRun
from nemo_gym.eval.comparison.pooling import pool_loaded_runs
from nemo_gym.metrics.looping import LoopingLimits, assess_text, collect_response_text
from nemo_gym.metrics.reward_profile import compute_aggregate_metrics
from nemo_gym.rollouts.looping import LoopingAssessmentConfig, LoopingAssessmentStats, LoopingAssessor
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig, _counted_failure_row


@pytest.mark.parametrize("period", [1, 73, 4096])
def test_periodic_span_at_an_unaligned_boundary(period):
    unit = "".join(Random(period).choices("abcdefghijklmnopqrstuvwxyz0123456789", k=period))
    assert assess_text(("prefix " * 9 + unit * max(16, (2048 + period - 1) // period) + "partial",)) is True


def test_paragraph_rules_and_work_exhaustion():
    paragraph = "".join(Random(17).choices("abcdefghijklmnopqrstuvwxyz ", k=2100))
    assert assess_text(("\n\n".join([paragraph] * 5),)) is True
    assert assess_text(("\n\n".join([paragraph] * 4),)) is False
    negative = (paragraph[:256] + paragraph[:256].upper()) * 8
    assert assess_text((negative,)) is False
    assert assess_text((negative,), LoopingLimits(search_work=2)) is None


def test_content_defaults_selection_and_unreadable_text():
    message = {"content": [{"text": " a "}, {"refusal": "b"}], "status": "incomplete"}
    response = {
        "output": [
            message,
            {"type": "reasoning", "content": [{"text": "think"}], "summary": []},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "summary"}]},
        ]
    }
    assert collect_response_text(response, LoopingLimits()) == (" a b", "think", "summary")
    ignored = [{"role": "user", "content": "x"}, {"type": "function_call", "arguments": "x"}]
    assert collect_response_text({"output": ignored}, LoopingLimits()) == ()
    assert collect_response_text({"output": [{"content": [{"text": 3}]}]}, LoopingLimits()) is None
    assert collect_response_text({"output": [{"content": "long"}]}, LoopingLimits(max_text_chars=2)) is None


async def test_spawned_assessment_recovers_after_worker_crash():
    assessor = LoopingAssessor()
    processes = set()
    try:
        assert (await assessor.assess({"output": [{"content": "loop " * 600}]})) is True
        broken_pool = assessor._pool
        processes.update(broken_pool._processes.values())
        with pytest.raises(BrokenProcessPool):
            await asyncio.wait_for(asyncio.wrap_future(broken_pool.submit(os._exit, 1)), timeout=30)
        assert (await assessor.assess({"output": []})) is None
        assert (await assessor.assess({"output": []})) is False
        assert assessor._pool is not broken_pool
        assert (await assessor.assess({})) is None
        assert assessor.stats.outcomes == {"assessed": 2, "worker_error": 1, "input_unavailable": 1}
    finally:
        if assessor._pool is not None:
            processes.update((assessor._pool._processes or {}).values())
        assessor.close()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("late_error", [False, True], ids=["worker-success", "late-worker-error"])
async def test_interrupted_assessment_reserves_capacity_until_work_finishes(monkeypatch, cancel, late_error):
    import nemo_gym.rollouts.looping as module

    future = Future()
    future.set_running_or_notify_cancel()
    ready = Future()
    ready.set_result(False)
    pool = Mock()
    pool.submit.side_effect = [future, ready]
    monkeypatch.setattr(module, "ProcessPoolExecutor", Mock(return_value=pool))
    reader = Mock(wraps=module.collect_response_text)
    monkeypatch.setattr(module, "collect_response_text", reader)
    # Log capture must not retain the timeout traceback while we check future cleanup.
    monkeypatch.setattr(module.logger, "warning", Mock())
    exception_handler = Mock()
    monkeypatch.setattr(asyncio.get_running_loop(), "call_exception_handler", exception_handler)
    assessor = LoopingAssessor(max_workers=1, timeout_s=30 if cancel else 0)
    task = asyncio.create_task(assessor.assess({"output": []}))
    await asyncio.sleep(0)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert (await asyncio.wait_for(task, 5)) is None
    assessor._timeout_s = 30
    second = asyncio.create_task(assessor.assess({"output": []}))
    await asyncio.sleep(0)
    assert reader.call_count == 1
    assert pool.submit.call_args.args[1] == ()
    if late_error:
        future.set_exception(ValueError("late worker failure"))
    else:
        future.set_result(False)
    assert (await second) is False
    assessor.close()
    pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
    pool.submit.side_effect = None
    del future, task
    gc.collect()
    await asyncio.sleep(0)
    exception_handler.assert_not_called()


@pytest.mark.parametrize("limit_name", ["max_resident_rollout_tasks", "num_samples_in_parallel"])
@pytest.mark.parametrize("worker_options, workers", [({}, 4), ({"looping_workers": 1}, 1)])
def test_collection_checks_nominal_responses_per_worker(limit_name, worker_options, workers):
    options = {
        "input_jsonl_fpath": "inputs.jsonl",
        "output_jsonl_fpath": "rollouts.jsonl",
        "assess_looping": True,
        **worker_options,
        limit_name: 256 * workers,
    }
    assert RolloutCollectionConfig(**options).looping_workers == workers
    options[limit_name] += 1
    with pytest.raises(
        ValidationError, match=rf"Set looping_workers to at least {workers + 1}, or lower {limit_name}"
    ):
        RolloutCollectionConfig(**options)


def test_collection_uses_resident_task_cap_before_request_concurrency():
    options = {
        "input_jsonl_fpath": "inputs.jsonl",
        "output_jsonl_fpath": "rollouts.jsonl",
        "assess_looping": True,
        "looping_workers": 1,
        "max_resident_rollout_tasks": 256,
        "num_samples_in_parallel": 1024,
    }
    assert RolloutCollectionConfig(**options).num_samples_in_parallel == 1024
    options.update(max_resident_rollout_tasks=257, num_samples_in_parallel=1)
    with pytest.raises(ValidationError, match="max_resident_rollout_tasks=257"):
        RolloutCollectionConfig(**options)


def test_collection_without_bounds_warns_without_changing_concurrency(caplog):
    config = RolloutCollectionConfig(
        input_jsonl_fpath="inputs.jsonl", output_jsonl_fpath="rollouts.jsonl", assess_looping=True
    )
    assert "cannot check nominal assessment load" in caplog.text
    assert "end-to-end admission cap" in caplog.text
    assert config.num_samples_in_parallel is config.max_resident_rollout_tasks is None


def test_disabled_assessment_does_not_check_load_or_warn(caplog):
    options = {"input_jsonl_fpath": "inputs.jsonl", "output_jsonl_fpath": "rollouts.jsonl"}
    assert not RolloutCollectionConfig(**options, max_resident_rollout_tasks=100_000).assess_looping
    assert not RolloutCollectionConfig(**options, num_samples_in_parallel=100_000).assess_looping
    assert not RolloutCollectionConfig(**options).assess_looping
    assert "nominal assessment load" not in caplog.text


def test_shared_assessment_options_do_not_apply_collection_heuristic(caplog):
    assert LoopingAssessmentConfig(assess_looping=True).looping_workers == 4
    assert "nominal assessment load" not in caplog.text


async def test_classifies_timeouts_before_and_after_acquiring_a_slot(monkeypatch):
    pending = Future()
    pool = Mock()
    pool.submit.return_value = pending
    monkeypatch.setattr("nemo_gym.rollouts.looping.ProcessPoolExecutor", Mock(return_value=pool))
    assessor = LoopingAssessor(max_workers=1, timeout_s=0)
    try:
        assert await assessor.assess({"output": []}) is None
        assert await assessor.assess({"output": []}) is None
        assert await assessor.assess(None) is None
        pool.submit.assert_called_once()
        metrics = assessor.stats.metrics()
        assert metrics["looping/attempted_total"] == 2
        assert metrics["looping/execution_timeout_total"] == 1
        assert metrics["looping/queue_timeout_total"] == 1
        assert metrics["looping/timeout_rate"] == 1
        assert metrics["looping/timeout_budget_exceeded"] == 1
    finally:
        pending.set_result(False)
        assessor.close()
        await asyncio.sleep(0)


def test_timeout_budget_uses_merged_attempts_and_keeps_unassessed_attempts_separate():
    stats = LoopingAssessmentStats()
    for _ in range(98):
        stats.record("assessed", queue_wait_ms=8)
    stats.record("search_budget", queue_wait_ms=5)
    stats.record("queue_timeout", queue_wait_ms=30_000)
    assert stats.metrics()["looping/timeout_budget_exceeded"] == 0
    assert stats.metrics()["looping/assessed_total"] == 98
    assert stats.metrics()["looping/coverage"] == 0.98
    other = LoopingAssessmentStats()
    other.record("execution_timeout", queue_wait_ms=5)
    stats.merge(other)
    metrics = stats.metrics()
    assert metrics["looping/timeout_rate"] == pytest.approx(2 / 101)
    assert metrics["looping/timeout_budget_exceeded"] == 1
    assert metrics["looping/p95_queue_wait_ms"] == 10
    assert "degraded" in stats.summary()
    assert "98/101 assessed" in stats.summary()


def test_metrics_include_masked_outputs_and_exclude_imputed_zeros():
    failure = {"_ng_failure_class": "request_failure"}
    imputed = _counted_failure_row(failure)
    assert "_ng_no_persist" not in imputed
    assert failure == {"_ng_failure_class": "request_failure"}
    rows = [
        {"reward": 1, "is_looping": True, "mask_sample": True},
        {"reward": 1, "is_looping": False},
        {"reward": 1},
        imputed,
    ]
    rows = [row | {"_ng_rollout_index": index} for index, row in enumerate(rows)]
    metrics = compute_aggregate_metrics(rows).agent_metrics
    assert metrics["looping/rate"] == 0.5
    assert metrics["looping/coverage"] == pytest.approx(2 / 3)
    assert metrics["mean/reward"] == pytest.approx(2 / 3)
    assert "mean/is_looping" not in metrics
    runs = []
    for labels in ([True, False], [False] * 8):
        data = [dict(reward=1, is_looping=flag, _ng_rollout_index=index) for index, flag in enumerate(labels)]
        aggregate = compute_aggregate_metrics(data)
        repeat_rows = [row | {"looping/rate": 0.5} for row in aggregate.repeat_level_metrics]
        runs.append(LoadedRun("agent", aggregate.agent_metrics, aggregate.key_metrics, [], repeat_rows))
    pooled = pool_loaded_runs(runs, source_labels=["a", "b"]).agent_metrics
    assert pooled["looping/rate"] == 0.1
    assert "mean_across_repeats/looping/rate" not in pooled
