# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A task metric that never returns does not hold the end of the run: the metrics step has a time limit."""

import time
from pathlib import Path

from environment_servers.inspect.tests.conftest import live_server, prepare, requires_worker, toy_ref


TIME_LIMIT_SECONDS = 20


@requires_worker
def test_a_metric_that_never_returns_ends_at_the_time_limit_and_gyms_own_metrics_are_still_reported(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_metric_never_returns"))["rows"]

    with live_server(tmp_path, max_workers=1, metrics_timeout_seconds=TIME_LIMIT_SECONDS) as live:
        result = {**live.run(rows[0], "r0")[1]["result"], "_ng_task_index": 0, "_ng_rollout_index": 0}
        started = time.monotonic()
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": [result]})
        waited = time.monotonic() - started

    assert status == 200
    assert TIME_LIMIT_SECONDS <= waited < TIME_LIMIT_SECONDS + 60
    assert f"did not finish `metrics` in {TIME_LIMIT_SECONDS} s" in metrics["agent_metrics"]["inspect/metrics_error"]
    assert "mean/reward" in metrics["agent_metrics"]
