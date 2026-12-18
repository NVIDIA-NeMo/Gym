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
import time
from pathlib import Path
from typing import Any, Optional

import httpx
import orjson
import pytest
from fastapi import FastAPI
from omegaconf import OmegaConf

from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import BaseServerConfig
from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.server_runtime._checkpoint import coordination
from nemo_gym.server_runtime._checkpoint.control import (
    CheckpointParticipant,
    CheckpointRecord,
    CheckpointRequest,
    PrepareReport,
    install_participant,
    next_attempt,
)
from nemo_gym.server_runtime._checkpoint.coordination import CoordinationError


TOKEN = "t"


class Recorder(CheckpointParticipant):
    """A participant that is ready unless told otherwise and records the calls it receives."""

    mode = "exported"
    record_model = CheckpointRecord

    def __init__(self, kind: str, events: list[str], name: str) -> None:
        super().__init__()
        self.kind = kind
        self.name = name
        self.events = events
        self.blockers: list[str] = []
        self.restarts: list[str] = []
        self.fail_restore = False
        self.live: set[str] = set()

    async def close_admission(self, request: CheckpointRequest) -> None:
        self.events.append(f"close {self.name}")

    async def open_admission(self) -> None:
        self.events.append(f"open {self.name}")

    def readiness(self) -> PrepareReport:
        return PrepareReport(ready=not self.blockers, blockers=self.blockers, restarts=self.restarts)

    async def retire(self, episode_id: EpisodeId) -> None:
        self.events.append(f"retire {self.name}")

        def covered(key: str) -> bool:
            other = EpisodeId.from_capture_key(key)
            return other.rollout_id == episode_id.rollout_id and other.attempt <= episode_id.attempt

        self.blockers = [key for key in self.blockers if not covered(key)]
        self.live = {key for key in self.live if not covered(key)}

    def export_records(self, episode_ids: Optional[list[EpisodeId]]) -> list[CheckpointRecord]:
        return [CheckpointRecord(episode_id=episode_id) for episode_id in episode_ids or []]

    def restore_records(self, records: list[CheckpointRecord]) -> None:
        if self.fail_restore:
            raise ValueError("corrupt state")
        self.live = {next_attempt(record.episode_id).capture_key for record in records}


class _Response:
    def __init__(self, response: httpx.Response) -> None:
        self.status = response.status_code
        self._content = response.content

    async def read(self) -> bytes:
        return self._content


class InProcessClient(ServerClient):
    """Route ServerClient calls to in-process ASGI apps by server name."""

    apps: dict[str, Any]

    async def request(self, server_name: str, url_path: str, method: str, **kwargs: Any) -> _Response:
        transport = httpx.ASGITransport(app=self.apps[server_name])
        async with httpx.AsyncClient(transport=transport, base_url=f"http://{server_name}") as client:
            return _Response(
                await client.request(
                    method, url_path, json=kwargs.get("json"), content=kwargs.get("data"), headers=kwargs["headers"]
                )
            )


SERVER_TYPES = {
    "environment": "environment_servers",
    "model": "responses_api_models",
    "agent": "responses_api_agents",
    "resources": "resources_servers",
}


def deployment(*servers: tuple[str, Optional[str]]) -> tuple[InProcessClient, dict[str, Recorder], list[str]]:
    """Build one app per ``(name, kind)``; a kind of ``None`` is a server without a participant."""
    events: list[str] = []
    apps: dict[str, Any] = {}
    recorders: dict[str, Recorder] = {}
    global_config: dict[str, Any] = {}
    for name, kind in servers:
        app = FastAPI()
        if kind is not None:
            recorders[name] = Recorder(kind, events, name)
            install_participant(app, recorders[name], auth_token=TOKEN, instance_name=name, lease_grace_seconds=60)
        apps[name] = app
        global_config[name] = {SERVER_TYPES[kind or "model"]: {name: {}}}
    client = InProcessClient(
        head_server_config=BaseServerConfig(host="head", port=1),
        global_config_dict=OmegaConf.create(global_config),
        apps=apps,
    )
    return client, recorders, events


FULL = (("res", "resources"), ("agent", "agent"), ("policy", "model"), ("env", "environment"), ("judge", None))


def deadline(seconds: float = 5) -> float:
    return time.time() + seconds


async def test_discover_orders_participants_and_skips_servers_without_control_routes() -> None:
    client, _, _ = deployment(*FULL)

    participants = await coordination.discover(client, auth_token=TOKEN)

    assert [(member.server_name, member.kind) for member in participants.members] == [
        ("env", "environment"),
        ("policy", "model"),
        ("agent", "agent"),
        ("res", "resources"),
    ]


async def test_discover_carries_whether_a_server_s_checkpoints_keep_state_outside_gym() -> None:
    client, recorders, _ = deployment(*FULL)
    recorders["res"].keeps_external_state = True

    participants = await coordination.discover(client, auth_token=TOKEN)

    # The controller reads here which servers it has to release.
    assert {member.server_name: member.keeps_external_state for member in participants.members} == {
        "env": False,
        "policy": False,
        "agent": False,
        "res": True,
    }


async def test_discover_refuses_a_deployment_without_a_policy_model() -> None:
    client, _, _ = deployment(("env", "environment"), ("judge", None))

    with pytest.raises(CoordinationError, match="no policy model"):
        await coordination.discover(client, auth_token=TOKEN)


async def test_prepare_runs_in_gym_order_and_resume_reopens_in_reverse() -> None:
    client, _, events = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)

    result = await coordination.prepare(participants, "c1", deadline_ts=deadline())
    await coordination.resume(participants, "c1", deadline_ts=deadline())

    assert result.prepared
    assert events == [
        "close env",
        "close policy",
        "close agent",
        "close res",
        "open res",
        "open agent",
        "open policy",
        "open env",
    ]


async def test_prepare_stops_at_an_unready_stage_until_the_controller_retires_its_blockers() -> None:
    client, recorders, events = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)
    recorders["agent"].blockers = ["r-a1"]

    missed = await coordination.prepare(participants, "c1", deadline_ts=deadline(0.2))
    later_stage_untouched = "close res" not in events
    # A straggler is retired after the checkpoint is abandoned, never while it is open.
    with pytest.raises(CoordinationError, match="checkpoint_invalid_phase"):
        await coordination.retire(participants, "c1", [EpisodeId(rollout_id="r", attempt=1)], deadline_ts=deadline())
    await coordination.resume(participants, "c1", deadline_ts=deadline())
    await coordination.retire(participants, "retire", [EpisodeId(rollout_id="r", attempt=1)], deadline_ts=deadline())
    prepared = await coordination.prepare(participants, "c2", deadline_ts=deadline())

    assert not missed.prepared
    assert missed.blockers() == {"agent": ["r-a1"]}
    assert later_stage_untouched
    assert prepared.prepared


async def test_each_prepare_stage_carries_the_restarts_every_earlier_stage_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later stage leaves an episode an earlier stage reported as a restart out of its blockers.

    The commit leaves that episode out anyway, so waiting for it could only stall the checkpoint.
    A stage that follows no restart gets the same request as before.
    """
    client, recorders, _ = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)
    recorders["env"].restarts = ["r"]
    recorders["agent"].restarts = ["q"]
    prepares: dict[str, dict[str, Any]] = {}
    real_request = InProcessClient.request

    async def recording(self, server_name: str, url_path: str, method: str, **kwargs: Any) -> _Response:
        if url_path.endswith("/prepare"):
            prepares[server_name] = orjson.loads(kwargs["data"])
        return await real_request(self, server_name, url_path, method, **kwargs)

    monkeypatch.setattr(InProcessClient, "request", recording)
    result = await coordination.prepare(participants, "c1", deadline_ts=deadline())
    carried = {name: set(recorder.carried_restarts) for name, recorder in recorders.items()}
    await coordination.resume(participants, "c1", deadline_ts=deadline())

    assert result.prepared
    assert {name: body.get("restarts") for name, body in prepares.items()} == {
        "env": None,
        "policy": ["r"],
        "agent": ["r"],
        "res": ["q", "r"],
    }
    assert carried == {"env": set(), "policy": {"r"}, "agent": {"r"}, "res": {"q", "r"}}
    # Resume ends the checkpoint, and the restarts it carried with it.
    assert all(not recorder.carried_restarts for recorder in recorders.values())


async def test_resume_after_a_partial_prepare_fences_the_participants_it_never_reached() -> None:
    client, recorders, _ = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)
    recorders["agent"].blockers = ["r"]

    await coordination.prepare(participants, "c1", deadline_ts=deadline(0.2))
    await coordination.resume(participants, "c1", deadline_ts=deadline())
    # A prepare for the aborted checkpoint that arrives late must not close the resources server.
    res_only = coordination.Participants(
        client=client, auth_token=TOKEN, members=tuple(m for m in participants.members if m.kind == "resources")
    )

    with pytest.raises(CoordinationError, match="checkpoint_stale"):
        await coordination.prepare(res_only, "c1", deadline_ts=deadline())


async def test_commit_scopes_every_participant_to_the_continued_episodes(tmp_path: Path) -> None:
    client, _, _ = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)
    await coordination.prepare(participants, "c1", deadline_ts=deadline())

    replies = await coordination.commit(
        participants, "c1", str(tmp_path), [EpisodeId(rollout_id="r")], deadline_ts=deadline()
    )

    assert {server: reply["episode_ids"] for server, reply in replies.items()} == {
        "env": ["r"],
        "policy": ["r"],
        "agent": ["r"],
        "res": ["r"],
    }


async def test_restore_is_all_or_nothing(tmp_path: Path) -> None:
    source, _, _ = deployment(*FULL)
    participants = await coordination.discover(source, auth_token=TOKEN)
    await coordination.prepare(participants, "c1", deadline_ts=deadline())
    await coordination.commit(participants, "c1", str(tmp_path), [EpisodeId(rollout_id="r")], deadline_ts=deadline())

    fresh, recorders, _ = deployment(*FULL)
    recorders["agent"].fail_restore = True
    restarted = await coordination.discover(fresh, auth_token=TOKEN)

    with pytest.raises(CoordinationError, match="restore failed on 1"):
        await coordination.restore(restarted, "r1", str(tmp_path), [EpisodeId(rollout_id="r")], deadline_ts=deadline())
    # Nothing continues from a partial restore: the replacement attempt is gone everywhere.
    assert {name: recorder.live for name, recorder in recorders.items()} == {
        "env": set(),
        "policy": set(),
        "agent": set(),
        "res": set(),
    }
    # The replacement attempt stays refused everywhere until the controller forgets the rollout.
    assert all(len(recorder.retired) == 1 for recorder in recorders.values())


async def test_a_failed_restore_still_resumes_everyone_and_raises_the_restore_error(tmp_path: Path) -> None:
    source, _, _ = deployment(*FULL)
    participants = await coordination.discover(source, auth_token=TOKEN)
    await coordination.prepare(participants, "c1", deadline_ts=deadline())
    await coordination.commit(participants, "c1", str(tmp_path), [EpisodeId(rollout_id="r")], deadline_ts=deadline())

    fresh, recorders, events = deployment(*FULL)
    recorders["agent"].fail_restore = True

    async def unreachable(episode_id: EpisodeId) -> None:
        raise RuntimeError("cannot reach the sandbox")

    recorders["res"].retire = unreachable
    restarted = await coordination.discover(fresh, auth_token=TOKEN)

    with pytest.raises(CoordinationError, match="restore failed on 1"):
        await coordination.restore(restarted, "r1", str(tmp_path), [EpisodeId(rollout_id="r")], deadline_ts=deadline())
    assert {event for event in events if event.startswith("open ")} == {
        "open env",
        "open policy",
        "open agent",
        "open res",
    }


async def test_renew_extends_every_participants_lease() -> None:
    client, _, _ = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)
    await coordination.prepare(participants, "c1", deadline_ts=deadline(5))
    before = await _leases(client, participants)
    await coordination.renew(participants, "c1", deadline_ts=deadline(100))
    after = await _leases(client, participants)
    await coordination.resume(participants, "c1", deadline_ts=deadline())

    assert all(after[name] > before[name] + 90 for name in before)


async def _leases(client: "InProcessClient", participants: coordination.Participants) -> dict[str, float]:
    leases = {}
    for member in participants.members:
        response = await client.request(
            member.server_name, "/ng-control/v1/checkpoint/status", "GET", headers={"Authorization": f"Bearer {TOKEN}"}
        )
        leases[member.server_name] = orjson.loads(await response.read())["lease_expires_at"]
    return leases


async def test_retire_stops_callers_before_the_servers_they_call() -> None:
    client, _, events = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)

    await coordination.retire(participants, "retire", [EpisodeId(rollout_id="r")], deadline_ts=deadline())

    retires = [event for event in events if event.startswith("retire ")]
    assert retires[:2] == ["retire env", "retire agent"]
    assert sorted(retires[2:]) == ["retire policy", "retire res"]


async def test_forget_runs_callers_before_the_servers_they_call() -> None:
    client, recorders, events = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)
    await coordination.retire(participants, "retire", [EpisodeId(rollout_id="r")], deadline_ts=deadline())
    for name, recorder in recorders.items():
        forget = recorder.retired.forget

        def recording(rollout_ids, name=name, forget=forget) -> None:
            events.append(f"forget {name}")
            forget(rollout_ids)

        recorder.retired.forget = recording

    await coordination.forget(participants, "forget", ["r"], deadline_ts=deadline())

    forgets = [event for event in events if event.startswith("forget ")]
    assert forgets[:2] == ["forget env", "forget agent"]
    assert sorted(forgets[2:]) == ["forget policy", "forget res"]
    assert all(len(recorder.retired) == 0 for recorder in recorders.values())


async def test_discover_reports_a_server_that_is_down_instead_of_retrying_forever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import aiohttp

    calls: list[Optional[int]] = []

    async def refused(**kwargs: Any) -> Any:
        calls.append(kwargs.get("_max_num_tries"))
        raise aiohttp.ClientOSError(111, "connection refused")

    monkeypatch.setattr("nemo_gym.client.server_client.request", refused)
    client = ServerClient(
        head_server_config=BaseServerConfig(host="head", port=1),
        global_config_dict=OmegaConf.create(
            {"env": {"environment_servers": {"env": {"host": "127.0.0.1", "port": 9}}}}
        ),
    )

    with pytest.raises(CoordinationError, match="env"):
        await coordination.discover(client, auth_token=TOKEN)
    assert calls == [coordination._DISCOVER_TRIES]


async def test_discover_reports_a_server_that_never_replies(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    async def silent(**kwargs: Any) -> Any:
        await asyncio.Event().wait()

    monkeypatch.setattr("nemo_gym.client.server_client.request", silent)
    monkeypatch.setattr(coordination, "_DISCOVER_TIMEOUT_SECONDS", 0.05)
    client = ServerClient(
        head_server_config=BaseServerConfig(host="head", port=1),
        global_config_dict=OmegaConf.create(
            {"env": {"environment_servers": {"env": {"host": "127.0.0.1", "port": 9}}}}
        ),
    )

    with pytest.raises(CoordinationError, match="env: no status reply within 0.05 seconds"):
        await asyncio.wait_for(coordination.discover(client, auth_token=TOKEN), 5)


async def test_discover_reads_each_participants_checkpoint_mode() -> None:
    """A controller can tell from discovery alone which servers' rollouts start over after a crash."""
    client, recorders, _ = deployment(*FULL)
    recorders["res"].mode = "restart_only"
    recorders["env"].mode = "stateless"

    participants = await coordination.discover(client, auth_token=TOKEN)

    assert {member.server_name: member.mode for member in participants.members} == {
        "env": "stateless",
        "policy": "exported",
        "agent": "exported",
        "res": "restart_only",
    }


async def test_discover_reports_a_participant_whose_status_names_no_checkpoint_mode() -> None:
    client, recorders, _ = deployment(*FULL)
    # As a server from before the mode was reported would answer.
    recorders["agent"].mode = None

    with pytest.raises(CoordinationError, match="agent: participant reports no checkpoint mode"):
        await coordination.discover(client, auth_token=TOKEN)


async def test_discover_reports_a_participant_of_an_unknown_kind() -> None:
    client, recorders, _ = deployment(*FULL)
    recorders["agent"].kind = "planner"

    with pytest.raises(CoordinationError, match="agent: unknown participant kind 'planner'"):
        await coordination.discover(client, auth_token=TOKEN)


def test_the_commit_scope_leaves_out_every_restart_any_participant_reports() -> None:
    from nemo_gym.server_runtime._checkpoint.coordination import PrepareResult

    prepared = PrepareResult(
        prepared=True,
        replies={
            "env": {"phase": "prepared", "report": {"ready": True, "blockers": [], "restarts": []}},
            # The agent cannot capture s, so the environment server's part of s must not be continued either.
            "agent": {"phase": "prepared", "report": {"ready": True, "blockers": [], "restarts": ["s-a1"]}},
            "resources": {"phase": "prepared", "report": {"ready": True, "blockers": [], "restarts": ["t"]}},
        },
    )
    episodes = [EpisodeId(rollout_id="r"), EpisodeId(rollout_id="s", attempt=1), EpisodeId(rollout_id="t")]

    assert prepared.restarts() == {EpisodeId(rollout_id="s", attempt=1), EpisodeId(rollout_id="t")}
    assert prepared.continued(episodes) == [EpisodeId(rollout_id="r")]


async def test_a_fan_out_encodes_its_body_once_and_sends_every_participant_the_same_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, _ = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)
    sent: list[dict[str, Any]] = []
    real_request = InProcessClient.request

    async def recording(self, server_name: str, url_path: str, method: str, **kwargs: Any) -> _Response:
        sent.append(kwargs)
        return await real_request(self, server_name, url_path, method, **kwargs)

    encoded: list[object] = []
    real_dumps = orjson.dumps

    def counting(value: Any, *args: Any, **kwargs: Any) -> bytes:
        if isinstance(value, dict) and "checkpoint_dir" in value:
            encoded.append(value)
        return real_dumps(value, *args, **kwargs)

    monkeypatch.setattr(InProcessClient, "request", recording)
    monkeypatch.setattr(orjson, "dumps", counting)
    await coordination.prepare(participants, "c1", deadline_ts=deadline())
    sent.clear()
    episodes = [EpisodeId(rollout_id=f"r{index}") for index in range(3)]
    await coordination.commit(participants, "c1", str(tmp_path), episodes, deadline_ts=deadline())

    assert len(sent) == len(participants.members) and len(encoded) == 1
    assert all("json" not in kwargs and kwargs["data"] is sent[0]["data"] for kwargs in sent)
    assert all(kwargs["headers"]["Content-Type"] == "application/json" for kwargs in sent)


async def test_release_reaches_every_participant_and_returns_failures_instead_of_raising() -> None:
    client, recorders, _ = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)
    released: dict[str, frozenset[str]] = {}
    for name, recorder in recorders.items():

        async def record(kept: frozenset[str], name: str = name) -> None:
            if name == "res":
                raise RuntimeError("snapshot service unavailable")
            released[name] = kept

        recorder.release = record

    failures = await coordination.release(participants, "c2", ["c2", "c1", "c2"], deadline_ts=deadline())

    # Every participant was asked at once, and the one that failed is named without stopping the others.
    assert released == {name: frozenset({"c1", "c2"}) for name in ("agent", "policy", "env")}
    assert list(failures) == ["res"] and "snapshot service unavailable" in failures["res"]


async def test_release_is_refused_while_a_checkpoint_is_open() -> None:
    client, recorders, _ = deployment(*FULL)
    participants = await coordination.discover(client, auth_token=TOKEN)
    await coordination.prepare(participants, "c2", deadline_ts=deadline())

    failures = await coordination.release(participants, "c1", ["c1"], deadline_ts=deadline())
    await coordination.resume(participants, "c2", deadline_ts=deadline())

    assert set(failures) == set(recorders)
    assert all("checkpoint_invalid_phase" in failure for failure in failures.values())
