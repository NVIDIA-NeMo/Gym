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
import json
import subprocess
import sys

import aiohttp
import httpx
import pytest
from aiohttp import ClientSession, ClientTimeout, TraceConfig
from omegaconf import OmegaConf

import nemo_gym.client.http_client as transport
import nemo_gym.rollouts.rollout_collection as collection
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import BaseServerConfig
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig, RolloutCollectionHelper
from nemo_gym.rollouts.rollout_recovery import IncompleteEvaluationError
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.helpers.single_agent_turn import _environment_server, _request


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("lost_response", ["disconnect", "timeout"])
async def test_persisted_collection_reruns_a_possibly_delivered_episode_that_saved_no_response(
    tmp_path, monkeypatch, lost_response, routed
):
    environment, dependencies = _environment_server()
    # A dropped connection is sent once more in the same invocation; a timeout is not. Both lose every reply here.
    lost = 2 if lost_response == "disconnect" else 1
    dependencies.responses.extend(list(dependencies.responses) * lost)
    requests, results = [], []
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=environment.setup_webserver()), base_url="http://environment"
    ) as endpoint:

        async def handle(reader, writer):
            headers = await reader.readuntil(b"\r\n\r\n")
            length = int(
                next(
                    line.split(b":", 1)[1]
                    for line in headers.split(b"\r\n")
                    if line.lower().startswith(b"content-length:")
                )
            )
            body = json.loads(await reader.readexactly(length))
            requests.append(body)
            response = await endpoint.post("/run", json=body)
            assert response.status_code == 200, response.text
            results.append(response.json())
            if len(requests) > lost:
                payload = response.content
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                    + str(len(payload)).encode()
                    + b"\r\nConnection: close\r\n\r\n"
                    + payload
                )
                await writer.drain()
            if len(requests) == 1 and lost_response == "timeout":
                await asyncio.sleep(0.15)
            # The first episode finished, but its entire response was lost.
            writer.close()
            await writer.wait_closed()

        tcp = await asyncio.start_server(handle, "127.0.0.1", 0)
        global_config = OmegaConf.create(
            {
                "environment": {
                    "environment_servers": {
                        "single_agent_turn": {"host": "127.0.0.1", "port": tcp.sockets[0].getsockname()[1]}
                    }
                }
            }
        )
        client = ServerClient(
            head_server_config=BaseServerConfig(host="head", port=1), global_config_dict=global_config
        )
        assert not client.checkpoint_enabled()  # Default configuration; no checkpoint override.
        monkeypatch.setattr(collection, "setup_server_client_utils", lambda *args, **kwargs: client)
        source = tmp_path / "input.jsonl"
        source.write_text(_request().task.model_dump_json() + "\n")
        (tmp_path / "artifacts").mkdir()
        output = tmp_path / "artifacts" / "rollouts.jsonl"
        config = RolloutCollectionConfig(
            input_jsonl_fpath=str(source),
            output_jsonl_fpath=str(output),
            environment_server_routes={"test:source": "environment"},
            route_failures_to_sidecar=routed,
            require_complete=False,
            disable_aggregation=True,
            disable_health_check=True,
        )
        # Only the lost reply of the timeout case races a short client timeout; a disconnect and the rerun get a long
        # one, so a slow runner cannot turn a dropped connection into a timeout or fail the rerun.
        short = ClientTimeout(total=0.08 if lost_response == "timeout" else 30)
        async with tcp, ClientSession(timeout=short) as first, ClientSession(timeout=ClientTimeout(total=30)) as rerun:
            monkeypatch.setattr(transport, "get_global_aiohttp_client", lambda: first)
            expected_error = IncompleteEvaluationError if routed else (aiohttp.ClientError, asyncio.TimeoutError)
            with pytest.raises(expected_error):
                await asyncio.wait_for(RolloutCollectionHelper().run_from_config(config), timeout=5)
            # The episode's whole response was lost and the row keeps none: a second invocation runs it afresh.
            monkeypatch.setattr(transport, "get_global_aiohttp_client", lambda: rerun)
            try:
                await asyncio.wait_for(
                    RolloutCollectionHelper().run_from_config(config.model_copy(update={"resume_from_cache": True})),
                    timeout=5,
                )
            except IncompleteEvaluationError:
                pass
            await asyncio.sleep(0.16)

    agent_calls = [call for call in dependencies.calls if call[1].endswith("/v1/responses")]
    seeds = [call[2]["json"]["agent_session_id"] for call in dependencies.calls if call[1] == "/v1/agent_sessions"]
    # Session seeding is idempotent only for the same ID. Every /run, the in-run resend included, creates fresh handles.
    assert len(requests) == len(agent_calls) == len(seeds) == len(set(seeds)) == lost + 1
    store = RolloutStore.read(output)
    assert [row["_ng_attempt_index"] for row in store.selected("success")] == [1]
    assert store.coverage()["measured"] == 1
    assert store.coverage()["attempts"] == 2
    assert store.manifest.next_attempt["0-0"] == 2
    assert store.coverage()["max_rollout_attempts"] == 3
    assert store.pending() == []
    decision = decide_persisted(tmp_path)
    assert (decision.action.value, decision.counts) == ("noop", {"scored": 1})
    assert (decision.evidence[0].attempts, decision.evidence[0].max_attempts) == (int(routed), 3)
    failures = [json.loads(line) for line in output.with_name("rollouts_failures.jsonl").read_text().splitlines()]
    assert len(failures) == 1
    assert failures[0]["_ng_failure_type"] == (
        "ServerDisconnectedError" if lost_response == "disconnect" else "TimeoutError"
    )
    record = failures[0]["_ng_failure_record"]
    assert record["delivery"] == "possibly_delivered"
    assert record["source"] == "collector"
    assert record["episode_id"]["attempt"] == 0
    selected = failures[0]["_ng_failure_events"][failures[0]["_ng_failure_id"]]
    assert selected["boundary"] == "collection"
    assert selected["operation"] == "collection.run"
    assert failures[0].get("_ng_failure_counts_as_zero") is not True
    assert failures[0].get("_ng_failure_terminal") is not True


@pytest.mark.parametrize("routed", [False, True])
async def test_persisted_collection_bounds_never_connected_attempts(tmp_path, monkeypatch, routed):
    listener = await asyncio.start_server(lambda *_: None, "127.0.0.1", 0)
    port = listener.sockets[0].getsockname()[1]
    listener.close()
    await listener.wait_closed()
    config_dict = OmegaConf.create(
        {"environment": {"environment_servers": {"single_agent_turn": {"host": "127.0.0.1", "port": port}}}}
    )
    client = ServerClient(head_server_config=BaseServerConfig(host="head", port=1), global_config_dict=config_dict)
    monkeypatch.setattr(collection, "setup_server_client_utils", lambda *args, **kwargs: client)
    source = tmp_path / "input.jsonl"
    source.write_text(_request().task.model_dump_json() + "\n")
    (tmp_path / "artifacts").mkdir()
    output = tmp_path / "artifacts" / "rollouts.jsonl"
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(output),
        environment_server_routes={"test:source": "environment"},
        route_failures_to_sidecar=routed,
        require_complete=False,
        disable_aggregation=True,
        disable_health_check=True,
        # The strict limit alone; the connect grace period is covered in test_dispatch_connect_grace.py.
        dispatch_connect_grace_s=0,
    )
    connections = []
    trace = TraceConfig()

    async def on_connect(*args):
        connections.append(True)

    trace.on_connection_create_start.append(on_connect)
    async with ClientSession(trace_configs=[trace]) as session:
        monkeypatch.setattr(transport, "get_global_aiohttp_client", lambda: session)
        with pytest.raises(IncompleteEvaluationError if routed else aiohttp.ClientConnectorError):
            await asyncio.wait_for(RolloutCollectionHelper().run_from_config(config), timeout=30)
    # Without a grace period, one bounded resend of a refused connection; every attempt failed to connect, so
    # /run was never sent.
    assert len(connections) == 2
    failure = json.loads(output.with_name("rollouts_failures.jsonl").read_text())
    assert failure["_ng_failure_type"] == "ClientConnectorError"
    assert failure["_ng_failure_record"]["delivery"] == "not_sent"
    assert failure["_ng_failure_record"]["episode_id"]["attempt"] == 0
    assert failure.get("_ng_failure_counts_as_zero") is not True
    assert RolloutStore.read(output).coverage()["attempts"] == 1
    assert RolloutStore.read(output).manifest.next_attempt["0-0"] == 1
    assert len(RolloutStore.read(output).pending()) == 1
    decision = decide_persisted(tmp_path)
    assert decision.action.value == "resubmit"
    # One transport attempt was reserved, but a proven not-sent interruption spends no model/failure attempt.
    assert (decision.evidence[0].attempts, decision.evidence[0].max_attempts) == (0, 3)
    assert RolloutStore.read(output).coverage()["counted_failures"] == 0
    assert decide_persisted(tmp_path, max_infra_retries=0).action.value == "stop"


def decide_persisted(job, max_infra_retries=3):
    from nemo_gym.eval.recovery.evidence import (
        COLLECT_SCRIPT,
        CollectedEvidence,
        select_managed_evidence,
    )
    from nemo_gym.eval.recovery.planner import decide_from_collected

    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(job)], capture_output=True, text=True, check=True
    )
    selected = select_managed_evidence(CollectedEvidence.model_validate_json(raw.stdout), job)
    assert selected.managed_reader_error is None
    return decide_from_collected(selected, max_infra_retries=max_infra_retries, max_walltime_s=None, live_job=False)
