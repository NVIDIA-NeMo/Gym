# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What is left behind when an episode times out or its worker dies: no process, no folder, and a usable server."""

import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from environment_servers.inspect.tests.conftest import (
    Live,
    expected_reward,
    live_server,
    prepare,
    requires_worker,
    toy_ref,
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _gone(pids: list[int], folders: list[Path], *, within: float = 20) -> bool:
    deadline = time.time() + within
    while time.time() < deadline:
        if not any(_alive(pid) for pid in pids) and not any(folder.exists() for folder in folders):
            return True
        time.sleep(0.1)
    return False


def _start_slow_episode(
    live: Live, row: dict[str, Any], tmp_path: Path, seconds: float = 60.0
) -> tuple[threading.Thread, list, list[int], list[Path]]:
    """Run ``row`` with a model call that hangs; returns once that call is in flight, with the worker's pid and folder."""
    live.stub.slow_text, live.stub.slow_seconds = "(0)", seconds
    reply: list[tuple[int, dict]] = []
    thread = threading.Thread(target=lambda: reply.append(live.run(row, "slow")))
    thread.start()
    deadline = time.time() + 60
    while not live.stub.requests and time.time() < deadline:
        time.sleep(0.05)
    workers = list(live.server._pool._workers)
    pids = [worker.info["pid"] for worker in workers]
    folders = [tmp_path / "artifacts" / "workers" / worker.worker_id for worker in workers]
    assert pids and all(_alive(pid) for pid in pids) and all(folder.is_dir() for folder in folders)
    return thread, reply, pids, folders


@requires_worker
@pytest.mark.parametrize("samples_per_worker", [1, 2])
def test_an_episode_that_times_out_leaves_no_worker_process_or_folder(tmp_path: Path, samples_per_worker: int):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 2})["rows"]

    # The timeout also covers starting a worker and loading the task, here and for the episode that follows, so
    # it leaves room for a busy machine; the model call hangs for far longer.
    with live_server(
        tmp_path, samples_per_worker=samples_per_worker, max_workers=1, default_episode_timeout_seconds=60
    ) as live:
        thread, reply, pids, folders = _start_slow_episode(live, rows[0], tmp_path, seconds=240)
        thread.join(120)
        cleaned = _gone(pids, folders, within=40)
        # The server is still usable, with a fresh worker.
        live.stub.slow_text = ""
        status, healthy = live.run(rows[1], "next")

    assert reply[0][0] == 200
    assert reply[0][1]["failure"]["failure_reason"] == "Episode timed out"
    assert reply[0][1]["failure"]["terminal"] is False
    # Stopping the worker ended the sample that was still running in it.
    assert cleaned
    assert (status, healthy["result"]["reward"]) == (200, expected_reward("Say the word output. (1)"))


@requires_worker
@pytest.mark.parametrize("samples_per_worker", [1, 2])
def test_a_worker_that_dies_mid_sample_fails_only_that_episode(tmp_path: Path, samples_per_worker: int):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 2})["rows"]

    with live_server(tmp_path, samples_per_worker=samples_per_worker, max_workers=1) as live:
        thread, reply, pids, folders = _start_slow_episode(live, rows[0], tmp_path)
        os.kill(pids[0], signal.SIGKILL)
        thread.join(60)
        cleaned = _gone(pids, folders)
        live.stub.slow_text = ""
        status, healthy = live.run(rows[1], "next")

    assert reply[0][0] == 200
    failure = reply[0][1]["failure"]
    assert "The Inspect worker failed" in failure["failure_reason"]
    # Worth another try: nothing says the sample itself is at fault.
    assert failure["terminal"] is False
    assert cleaned
    assert (status, healthy["result"]["reward"]) == (200, expected_reward("Say the word output. (1)"))


@requires_worker
def test_shutting_the_server_down_stops_every_worker_and_removes_its_folder(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 3})["rows"]

    with live_server(tmp_path, max_workers=3) as live:
        assert [status for status, _ in live.run_all(rows)] == [200] * 3
        workers = list(live.server._pool._workers)
        pids = [worker.info["pid"] for worker in workers]
        folders = [tmp_path / "artifacts" / "workers" / worker.worker_id for worker in workers]
        assert pids and all(_alive(pid) for pid in pids)

    assert _gone(pids, folders)


@requires_worker
def test_a_request_that_names_an_episode_of_another_worker_stops_the_run(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 1})["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        thread, reply, _, _ = _start_slow_episode(live, rows[0], tmp_path, seconds=6.0)
        # The running episode belongs to worker w1; this request claims it from another worker's address.
        status, refusal = live.post(
            "/model/w2/policy/v1/chat/completions",
            {"model": "policy", "messages": [{"role": "user", "content": "hi"}]},
            headers={"x-session-id": "slow"},
        )
        forwarded = len(live.client.calls)
        thread.join(90)

    assert status == 400
    assert "names no running episode" in refusal["error"]["message"]
    # Only the episode's own request was forwarded.
    assert forwarded == 1


def test_a_request_inspect_recorded_on_a_sample_but_gym_filed_elsewhere_masks_the_sample(tmp_path: Path):
    from environment_servers.inspect.app import InspectEpisodeRequest, _Episode

    request = InspectEpisodeRequest.model_validate(
        {
            "episode_id": {"rollout_id": "r0"},
            "task": {
                "task_id": {"taskset": "t", "task_id": "a"},
                "task_input": {"task": "inspect:inspect_evals/bbq", "sample_id": "a", "sample_hash": "0" * 64},
            },
        }
    )
    call = {"model": "m", "error": None, "statuses": [200], "stop_reason": "stop", "request_ids": ["r1-abc"]}
    message = {"epochs": [{"epoch": 1, "error": None, "model_calls": [call], "sample": {}}], "scores": {"s": 1.0}}

    with live_server(tmp_path, worker_python=Path("/nonexistent/python")) as live:
        mismatch = live.server._outcome(request, _Episode(key="r0", request_ids={"r0-123"}), message)
        matching = live.server._outcome(request, _Episode(key="r0", request_ids={"r1-abc"}), message)

    assert mismatch.result.mask_sample is True
    assert mismatch.result.failure_kind == "inspect:model_call_attribution_mismatch"
    assert (matching.result.mask_sample, matching.result.reward) == (False, 1.0)
