# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The server under Gym's own rollout collector: repeats, and a run stop with failure routing off and on."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from aiohttp import ClientSession
from omegaconf import OmegaConf

import nemo_gym.client.http_client as transport
import nemo_gym.rollouts.rollout_collection as collection
from environment_servers.inspect.tests.conftest import (
    Live,
    expected_reward,
    live_server,
    prepare,
    requires_worker,
    toy_ref,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from nemo_gym.rollouts import RolloutCollectionConfig, RolloutCollectionHelper


def collect(
    live: Live, rows: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides: Any
) -> tuple[BaseException | None, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the collector over ``rows`` against the live server; returns its error, the rollouts and the failures."""
    port = int(live.url.rsplit(":", 1)[1])
    global_config = OmegaConf.create(
        {"inspect_environment_server": {"environment_servers": {"inspect": {"host": "127.0.0.1", "port": port}}}}
    )
    client = ServerClient(head_server_config=BaseServerConfig(host="head", port=1), global_config_dict=global_config)
    monkeypatch.setattr(collection, "setup_server_client_utils", lambda *args, **kwargs: client)
    out = tmp_path / "collected"
    out.mkdir(parents=True, exist_ok=True)
    source = out / "tasks.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(out / "rollouts.jsonl"),
        environment_server_routes={rows[0]["task_id"]["taskset"]: "inspect_environment_server"},
        require_complete=False,
        disable_aggregation=True,
        disable_health_check=True,
        **overrides,
    )

    async def run() -> None:
        async with ClientSession() as session:
            monkeypatch.setattr(transport, "get_global_aiohttp_client", lambda: session)
            await asyncio.wait_for(RolloutCollectionHelper().run_from_config(config), timeout=300)

    error: BaseException | None = None
    try:
        asyncio.run(run())
    except Exception as raised:
        error = raised

    def read(path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []

    return error, read(out / "rollouts.jsonl"), read(out / "rollouts_failures.jsonl")


@requires_worker
def test_repeats_through_the_collector_are_separate_episodes_with_per_repeat_metrics(tmp_path, monkeypatch):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 3})["rows"]

    with live_server(tmp_path, max_workers=2) as live:
        error, rollouts, failures = collect(live, rows, tmp_path, monkeypatch, num_repeats=2)
        status, metrics = live.post("/aggregate_metrics", {"verify_responses": rollouts})

    assert error is None
    assert failures == []
    assert sorted((row["sample_id"], row["_ng_rollout_index"]) for row in rollouts) == [
        (f"q{index}", repeat) for index in range(3) for repeat in (0, 1)
    ]
    for row in rollouts:
        assert row["reward"] == expected_reward(f"Say the word output. ({row['sample_id'][1:]})")
    # Six episodes, six model calls, each under its own rollout.
    assert len({request["session"] for request in live.stub.requests}) == 6
    assert status == 200
    assert sorted(row["_ng_rollout_index"] for row in metrics["repeat_level_metrics"]) == [0, 1]
    assert all("inspect/toy/includes/accuracy" in row for row in metrics["repeat_level_metrics"])


@requires_worker
@pytest.mark.parametrize("route_failures_to_sidecar", [False, True])
def test_a_run_stop_holds_whether_the_collector_stops_at_a_failed_run_or_records_it(
    tmp_path, monkeypatch, route_failures_to_sidecar: bool
):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 5})["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        live.stub.fault = "401"
        error, rollouts, failures = collect(
            live,
            rows,
            tmp_path,
            monkeypatch,
            route_failures_to_sidecar=route_failures_to_sidecar,
            num_samples_in_parallel=1,
        )

    # Only the first sample's request reached the endpoint: no row after the stop makes a model call.
    assert len(live.stub.requests) == 1
    assert rollouts == []
    if route_failures_to_sidecar:
        # Every row is recorded, and none as final: a rerun with a working key tries them all again. The run
        # still ends as a failed one, because nothing was scored.
        assert "None of the 5 dispatched rollouts produced a result" in str(error)
        assert len(failures) == 5
        assert [row["_ng_failure_record"]["failure"]["terminal"] for row in failures] == [False] * 5
        # Each failure row says why the run stopped. The row that met the stop is a failed /run; the four after it
        # were not admitted.
        stages = [row["_ng_failure_record"]["failure"].get("stage") for row in failures]
        assert stages.count("admission") == 4
        assert all("model_endpoint_refused" in json.dumps(row) for row in failures)
    else:
        assert error is not None
        assert "503" in str(error)


@requires_worker
def test_rows_refused_by_a_run_stop_spend_no_attempt_however_often_the_run_stops(tmp_path, monkeypatch):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 4})["rows"]
    settings = {"route_failures_to_sidecar": True, "num_samples_in_parallel": 1, "resume_from_cache": True}

    with live_server(tmp_path, max_workers=1) as live:
        live.stub.fault = "401"
        # More stops than a row has attempts (three): the endpoint refuses the key on every run.
        for _ in range(4):
            collect(live, rows, tmp_path, monkeypatch, **settings)
            live.server._stop = None
        refused_requests = len(live.stub.requests)
        live.stub.fault = None
        _, rollouts, _ = collect(live, rows, tmp_path, monkeypatch, **settings)

    # One request per stopped run: the first row's. The rows after it never reached a model.
    assert refused_requests == 4
    # With a working key the rows that were only ever refused all run. The first row met the stop itself each
    # time, so it has used its attempts.
    assert sorted(row["sample_id"] for row in rollouts) == ["q1", "q2", "q3"]


@requires_worker
def test_a_run_stop_charges_no_row_that_was_only_waiting_at_the_collectors_default_parallelism(tmp_path, monkeypatch):
    rows = prepare(tmp_path, toy_ref("toy"), task_args={"count": 8})["rows"]
    # No num_samples_in_parallel: the collector sends every row at once, so all are admitted before the stop.
    settings = {"route_failures_to_sidecar": True, "resume_from_cache": True}

    with live_server(tmp_path, max_workers=1) as live:
        live.stub.fault = "401"
        requests_per_stop = []
        for _ in range(3):
            before = len(live.stub.requests)
            collect(live, rows, tmp_path, monkeypatch, **settings)
            requests_per_stop.append(len(live.stub.requests) - before)
            live.server._stop = None
            live.server._stopped_episodes.clear()
            live.server._cancelled_by_stop.clear()
        live.stub.fault = None
        _, rollouts, _ = collect(live, rows, tmp_path, monkeypatch, **settings)

    # Each stop cost one model request: the rows that waited for the worker never started a sample.
    assert requests_per_stop == [1, 1, 1]
    # Only a row that met the stop itself has spent attempts, at most one row per stop. Every other row runs.
    assert len(rollouts) >= 5


@requires_worker
def test_gyms_coverage_counts_an_unscored_sample_as_unscored_and_not_as_masked(tmp_path, monkeypatch):
    rows = prepare(tmp_path, toy_ref("toy_unreadable_grades"), task_args={"count": 12})["rows"]
    judge = {"type": "responses_api_models", "name": "judge_model"}

    with live_server(tmp_path, max_workers=4, model_roles={"grader": judge}) as live:
        error, rollouts, failures = collect(live, rows, tmp_path, monkeypatch)

    assert error is None and failures == [] and len(rollouts) == 12
    unscored = [row for row in rollouts if row["failure_kind"] == "inspect:unscored"]
    assert 0 < len(unscored) < 12
    assert all("reward" not in row and row["mask_sample"] is True for row in unscored)
    coverage = json.loads((tmp_path / "collected" / "rollouts_coverage.json").read_text())
    assert coverage["successful"] == 12
    assert coverage["unscored"] == len(unscored)
    assert coverage["masked"] == 0
    assert coverage["measured"] == 12 - len(unscored)
