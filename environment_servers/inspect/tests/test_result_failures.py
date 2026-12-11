# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A finished sample whose result the worker cannot build: its episode fails at once, and other samples still run."""

from pathlib import Path

import pytest

from environment_servers.inspect.tests.conftest import expected_reward, live_server, prepare, requires_worker, toy_ref


# Far below the default episode timeout, so an episode left without a reply fails the test; far above what starting
# a worker and running a toy sample take.
EPISODE_TIMEOUT_SECONDS = 300


@requires_worker
@pytest.mark.parametrize(
    ("task", "cause"),
    [("toy_reducer_raises", "the reducer refuses this sample"), ("toy_unserializable_score", "serialize")],
)
def test_a_result_the_worker_cannot_build_fails_its_episode_at_once_and_the_next_sample_runs(
    tmp_path: Path, task: str, cause: str
):
    rows = prepare(tmp_path, toy_ref(task), task_args={"count": 2})["rows"]

    with live_server(tmp_path, max_workers=1, default_episode_timeout_seconds=EPISODE_TIMEOUT_SECONDS) as live:
        failed_status, failed = live.run(rows[0], "r0")
        next_status, following = live.run(rows[1], "r1")

    # One explicit failure of the eval, not a masked sample and not a wait for the episode timeout.
    assert failed_status == 200
    assert failed.get("result") is None
    assert failed["failure"]["failure_kind"] == "environment_server_failed"
    assert "result_not_built" in failed["failure"]["failure_reason"]
    assert cause in failed["failure"]["failure_reason"]
    assert next_status == 200
    # Shown when the sample that follows has no result, so the reason is in the test's output.
    assert following.get("result") is not None, following.get("failure")
    assert following["result"]["mask_sample"] is False
    assert following["result"]["inspect_samples"][0]["id"] == "q1"
    # The reducer that refuses q0 takes the mean of q1's two attempts; the other task has one attempt per sample.
    prompt = "Say the word output. (1)"
    attempts = [expected_reward(f"{prompt} attempt {epoch}") for epoch in (1, 2)]
    expected = sum(attempts) / 2 if task == "toy_reducer_raises" else expected_reward(prompt)
    assert following["result"]["reward"] == expected
