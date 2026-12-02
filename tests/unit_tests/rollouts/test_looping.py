# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import gc
import os
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from random import Random
from unittest.mock import Mock

import pytest

from nemo_gym.eval.comparison.loading import LoadedRun
from nemo_gym.eval.comparison.pooling import pool_loaded_runs
from nemo_gym.metrics.looping import LoopingLimits, assess_text, collect_response_text
from nemo_gym.metrics.reward_profile import compute_aggregate_metrics
from nemo_gym.rollouts.looping import LoopingAssessor
from nemo_gym.rollouts.rollout_collection import _counted_failure_row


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
    assessor = LoopingAssessor(timeout_s=30 if cancel else 0)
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
