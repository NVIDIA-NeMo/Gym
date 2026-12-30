# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A sample a batched worker cannot hand to Inspect fails its own episode at once; the worker keeps taking samples."""

import time
from pathlib import Path

from environment_servers.inspect.tests.conftest import expected_reward, live_server, prepare, requires_worker, toy_ref


# Far below the default episode timeout, so an episode left without a reply fails the test; far above what starting
# a worker and running a toy sample take.
EPISODE_TIMEOUT_SECONDS = 300


@requires_worker
def test_a_sample_that_cannot_start_in_a_batched_worker_fails_at_once_and_the_next_sample_runs(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_first_sample_cannot_start"), task_args={"count": 3})["rows"]

    with live_server(
        tmp_path, samples_per_worker=3, max_workers=1, default_episode_timeout_seconds=EPISODE_TIMEOUT_SECONDS
    ) as live:
        # A healthy sample first, so the worker is up and reading commands when the one that cannot start arrives.
        first_status, first = live.run(rows[1], "r1")
        started = time.monotonic()
        failed_status, failed = live.run(rows[0], "r0")
        waited = time.monotonic() - started
        next_status, following = live.run(rows[2], "r2")

    assert first_status == 200 and first["result"]["mask_sample"] is False
    # One explicit failure, not a wait for the episode timeout.
    assert failed_status == 200
    assert failed.get("result") is None
    assert "sample_not_started" in failed["failure"]["failure_reason"]
    assert "this metadata cannot be copied" in failed["failure"]["failure_reason"]
    assert waited < EPISODE_TIMEOUT_SECONDS / 2
    # The same worker still takes the sample that follows.
    assert next_status == 200
    assert following["result"]["inspect_samples"][0]["id"] == "q2"
    assert following["result"]["reward"] == expected_reward("Say the word output. (2)")
