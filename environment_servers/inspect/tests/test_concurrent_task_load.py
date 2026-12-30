# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workers that start together load one task one at a time: an eval's loader is written for one process."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from environment_servers.inspect.tests.conftest import live_server, prepare, requires_worker


TASKS = Path(__file__).parent / "fixtures" / "shared_cache_tasks.py"
WORKERS = 4
SAMPLES = 40
# Each worker's load starts this long after the one before. A load writes the shared file for 0.6 seconds and reads
# it back 0.6 seconds later, so without a lock every load but the last reads the file while the next rewrites it.
STAGGER_SECONDS = 0.9


@requires_worker
def test_workers_started_together_on_a_loader_that_rewrites_a_shared_file_all_load_the_full_dataset(tmp_path: Path):
    shared = tmp_path / "shared-cache.jsonl"

    def load(worker: int) -> dict:
        # The wait is a task argument: workers of one task serialize their loads whatever its arguments.
        task_args = {"shared_file": str(shared), "count": SAMPLES, "wait": worker * STAGGER_SECONDS}
        return prepare(tmp_path / f"worker{worker}", f"inspect:{TASKS}@toy_rewrites_shared_file", task_args=task_args)

    with ThreadPoolExecutor(WORKERS) as pool:
        loaded = list(pool.map(load, range(WORKERS)))

    # No worker read the file while another was rewriting it: each one lists every sample.
    assert [message["type"] for message in loaded] == ["prepared"] * WORKERS
    assert [len(message["rows"]) for message in loaded] == [SAMPLES] * WORKERS


@requires_worker
def test_the_wait_for_another_workers_load_does_not_count_against_a_workers_start_limit(tmp_path: Path):
    shared = tmp_path / "shared-cache.jsonl"
    # One load takes about 16 seconds, so the fourth of four workers waits about 48 seconds for its turn: longer
    # than the start limit, which each worker's own start-up and load stay inside on a busy machine too.
    task_args = {"shared_file": str(shared), "count": 4, "wait": 15.0}
    rows = prepare(tmp_path, f"inspect:{TASKS}@toy_rewrites_shared_file", task_args=task_args)["rows"]

    with live_server(tmp_path, max_workers=4, worker_start_timeout_seconds=40) as live:
        replies = live.run_all(rows)

    assert [status for status, _ in replies] == [200] * 4
    assert [(reply.get("failure") or {}).get("failure_reason") for _, reply in replies] == [None] * 4
    assert sorted(reply["result"]["sample_id"] for _, reply in replies) == ["q0", "q1", "q2", "q3"]


# Well above a worker's own start-up on a busy machine, so only the load that never ends passes it.
HUNG_LOAD_START_LIMIT_SECONDS = 45


@requires_worker
def test_workers_waiting_for_a_load_that_never_ends_fail_with_it_and_not_one_start_limit_after_another(
    tmp_path: Path,
):
    marker = tmp_path / "loader-hangs"
    rows = prepare(tmp_path, f"inspect:{TASKS}@toy_load_never_returns", task_args={"marker": str(marker), "count": 3})[
        "rows"
    ]
    marker.write_text("from now on the loader never returns")

    with live_server(tmp_path, max_workers=3, worker_start_timeout_seconds=HUNG_LOAD_START_LIMIT_SECONDS) as live:
        started = time.monotonic()
        replies = live.run_all(rows)
        waited = time.monotonic() - started
        load_failures = dict(live.server._load_failures)

    reasons = sorted(reply["failure"]["failure_reason"] for _, reply in replies)
    # One worker held the load and passed its start limit. The two that waited for their turn fail with it.
    assert [reason.count("did not wait for its turn") for reason in reasons] == [1, 1, 0]
    assert all(f"not ready within {HUNG_LOAD_START_LIMIT_SECONDS} s" in reason for reason in reasons)
    # Each in turn would take three start limits and three stops; together they take one of each, with room
    # for a busy machine.
    assert waited < 3 * HUNG_LOAD_START_LIMIT_SECONDS
    # None is final, and the three count as one failed load toward the limit that stops the run.
    assert [reply["failure"]["terminal"] for _, reply in replies] == [False] * 3
    assert list(load_failures.values()) == [1]
