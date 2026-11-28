# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model requests that name no episode while a worker runs several samples at once (batched mode)."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from environment_servers.inspect.app import InspectEnvironmentServer, InspectEpisodeRequest
from environment_servers.inspect.tests.conftest import live_server, prepare, requires_worker
from environment_servers.inspect.tests.test_app import JUDGE, assert_not_admitted
from environment_servers.inspect.tests.test_collector import collect


TASKS = Path(__file__).parent / "fixtures" / "late_call_tasks.py"
REF = f"inspect:{TASKS}@toy_plain_http_after"
# The sample that is given up makes its request this long after it starts, well after its own deadline.
DEADLINE_SECONDS = 2.0
LATE_CALL_AFTER_SECONDS = 6.0
# The other sample's model call is answered this late, so it is still running when the late request arrives.
PEER_ANSWER_AFTER_SECONDS = 16.0


@requires_worker
@pytest.mark.parametrize("late_call_fails", [False, True])
def test_a_late_request_of_a_sample_that_timed_out_is_not_filed_under_the_sample_still_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late_call_fails: bool
):
    late, peer = prepare(tmp_path, REF, task_args={"waits": [LATE_CALL_AFTER_SECONDS, None]})["rows"]

    async def deadline(self: InspectEnvironmentServer, request: InspectEpisodeRequest) -> float:
        return DEADLINE_SECONDS if request.episode_id.capture_key == "late" else 600.0

    monkeypatch.setattr(InspectEnvironmentServer, "episode_timeout_seconds", deadline)
    with live_server(tmp_path, judge_model_server=JUDGE, samples_per_worker=2, max_workers=1) as live:
        live.stub.slow_text = "(s1)"
        live.stub.slow_seconds = PEER_ANSWER_AFTER_SECONDS
        if late_call_fails:
            live.stub.fault = "500"
            live.stub.fault_model = "plain-http-model"
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(live.run, peer, "peer")
            # The worker is up and the peer is running in it once its model call has reached the endpoint.
            give_up = time.time() + 300
            while not any("(s1)" in request["text"] for request in live.stub.requests) and time.time() < give_up:
                time.sleep(0.1)
            late_status, late_reply = live.run(late, "late")
            status, reply = running.result(timeout=300)
        workers_left = set(live.server._pool._workers)
        samples_left = live.server._pool.running("w1")
        episodes_left = dict(live.server._episodes)

    assert late_status == 200
    assert late_reply["failure"]["failure_reason"] == "Episode timed out"
    # The request of the sample that was given up arrived while only the peer's episode was open. It is forwarded
    # under no episode, not as the peer's.
    (call,) = [call for call in live.model_calls("judge_model") if call["body"]["model"] == "plain-http-model"]
    assert call["path"] == "/v1/chat/completions"
    assert call["headers"] == {}
    assert status == 200
    result = reply["result"]
    assert "plain-http-model" not in [call["model"] for call in result["inspect_model_calls"]]
    # The peer shared its worker with a sample that could still call, so its score is not counted.
    assert result["mask_sample"] is True
    assert result["failure_kind"] == "inspect:model_call_unattributed"
    # Once the peer has finished, nothing of either sample is left.
    assert workers_left == set()
    assert samples_left == set()
    assert episodes_left == {}


@requires_worker
def test_a_request_under_no_episode_that_no_model_server_takes_stops_the_run_at_the_samples_of_its_worker(
    tmp_path: Path,
):
    # Both samples are running in the worker when the first makes its request; the second asks later.
    rows = prepare(tmp_path, REF, task_args={"waits": [1.0, 3.0]})["rows"]

    with live_server(tmp_path, samples_per_worker=2, max_workers=1) as live:
        replies = live.run_all(rows)
        later_status, later_reply = live.run(rows[0], "later")

    # The request is no one sample's, so the episodes that shared the worker return the stop.
    assert [status for status, _ in replies] == [503, 503]
    assert all("model_not_routed" in reply["detail"] for _, reply in replies)
    assert_not_admitted(later_status, later_reply, "model_not_routed")
    # No request left Gym, before the stop or after it.
    assert live.stub.requests == []


@requires_worker
@pytest.mark.parametrize(("fault", "status"), [("401", 401), ("403empty", 403)])
def test_a_request_under_no_episode_that_the_endpoint_refuses_stops_the_run_at_the_samples_of_its_worker(
    tmp_path: Path, fault: str, status: int
):
    rows = prepare(tmp_path, REF, task_args={"waits": [1.0, 3.0]})["rows"]

    with live_server(tmp_path, judge_model_server=JUDGE, samples_per_worker=2, max_workers=1) as live:
        live.stub.fault = fault
        live.stub.fault_model = "plain-http-model"
        replies = live.run_all(rows)
        later_status, later_reply = live.run(rows[0], "later")

    assert [code for code, _ in replies] == [503, 503]
    assert all(f"HTTP {status}" in reply["detail"] for _, reply in replies)
    assert_not_admitted(later_status, later_reply, "model_endpoint_refused")
    # Only the request that met the refusal reached the endpoint: the second sample's came after the stop.
    assert [request["model"] for request in live.stub.requests] == ["plain-http-model"]


@requires_worker
@pytest.mark.parametrize("route_failures_to_sidecar", [False, True])
def test_a_stop_under_no_episode_ends_the_collectors_run_with_failure_routing_off_and_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route_failures_to_sidecar: bool
):
    # Two samples share the worker when the first makes a request no Model Server takes; two more rows wait.
    rows = prepare(tmp_path, REF, task_args={"waits": [1.0, 3.0, 3.0, 3.0]})["rows"]

    with live_server(tmp_path, samples_per_worker=2, max_workers=1) as live:
        error, rollouts, failures = collect(
            live,
            rows,
            tmp_path,
            monkeypatch,
            route_failures_to_sidecar=route_failures_to_sidecar,
            num_samples_in_parallel=2,
        )

    # Nothing was scored and no request left Gym: the stop reached the collector through a real episode.
    assert rollouts == []
    assert live.stub.requests == []
    if route_failures_to_sidecar:
        # Every row is recorded with the reason, and none as final: a rerun tries them all again.
        assert "None of the 4 dispatched rollouts produced a result" in str(error)
        assert len(failures) == 4
        assert [row["_ng_failure_record"]["failure"]["terminal"] for row in failures] == [False] * 4
        assert all("model_not_routed" in json.dumps(row) for row in failures)
    else:
        assert error is not None
        # The collector stops at the first failed /run, which is one of the episodes that shared the worker, and
        # records why.
        assert "503" in str(error)
        assert failures and all("model_not_routed" in json.dumps(row) for row in failures)
