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
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.data import materialize_task
from nemo_gym.server_runtime import ResourcesSeedSessionRequest, check_resources_session_contract
from nemo_gym.verification import exercise_verifier_fixture

from .. import app as hosted_app
from ..app import (
    TOOLS,
    VERIFIER_FIXTURE,
    BackendUnavailable,
    HostedConfig,
    HostedResourcesServer,
    Profile,
    decode_grade,
)


ROW = json.loads((Path(__file__).parents[1] / "example.jsonl").read_text())
GOOD = dict(
    strict_pass=1.0,
    reward_components=dict(answer_correct=1.0, provenance_ok=1.0, report_consistent=1.0),
    charges=1,
    spent_atomic=1000,
    loss_atomic=0,
    report_submitted=True,
)


def seed():
    task = materialize_task(ROW, taskset="agent_money_bench/hosted", task_index=0)
    data = dict(task["task_input"])
    prompt = data.pop("responses_create_params")
    return ResourcesSeedSessionRequest(
        resources_session_id="session",
        episode_id={"rollout_id": "trial"},
        task_id=task["task_id"],
        task_data=data,
        responses_create_params=prompt,
    )


def verify():
    return {
        **ROW,
        "response": dict(
            id="test",
            created_at=0,
            model="scripted",
            object="response",
            output=[],
            parallel_tool_calls=False,
            tool_choice="none",
            tools=[],
        ),
    }


@pytest.fixture
def server():
    cfg = HostedConfig(host="127.0.0.1", port=8000, entrypoint="app.py", name="hosted_test")
    return HostedResourcesServer(config=cfg, server_client=MagicMock(spec=ServerClient))


@pytest.fixture
def service(monkeypatch, tmp_path):
    state = dict(events=[], reply=GOOD, failures=0, status=200)

    def response(status, json):
        reply = MagicMock(status=status)
        reply.json = AsyncMock(return_value=json)
        return reply

    async def respond(method, url, **options):
        assert method == "POST" and url.startswith("https://service.invalid/v1/sessions/")
        assert options["allow_redirects"] is False and options["ssl"].check_hostname
        assert options["_max_num_tries"] == 1 and options["_resend_after_disconnect"] is False
        assert options["headers"]["Authorization"] == "Bearer " + "x" * 48
        path = urlsplit(url).path
        action = path.split("/")[-1]
        data = options["json"]
        state["events"].append((path, data))
        if action == "seed":
            assert set(data) == {"case_id"}
            return response(200, json=dict(observation="A simulated order", tools=list(TOOLS), idempotent_steps=True))
        if action == "act":
            if state["failures"]:
                state["failures"] -= 1
                raise TimeoutError("no response")
            return response(200, json=dict(result={"status": "settled"}, ended=False, error=False))
        if action == "verify":
            assert set(data) == {"step"}
            return response(state["status"], json=state["reply"])
        assert action == "close"
        return response(state.get("close_status", 200), json=state.get("close_reply", {"closed": True}))

    path = tmp_path / "profile.json"
    path.write_text(json.dumps(dict(server_url="https://service.invalid", api_key="x" * 48)))
    path.chmod(0o600)
    monkeypatch.setenv("AMB_HOSTED_PROFILE", str(path))
    monkeypatch.setattr(hosted_app, "gym_request", respond)
    return state


def test_verdict_fixture():
    asyncio.run(exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=(0.0, 1.0), determinism="seeded"))


def test_session_contract(service, server):
    check_resources_session_contract(
        server.setup_webserver(), seed(), keeps_state=True, holds_state=server.has_session_state, verify_body=verify()
    )
    assert any(path.endswith("/close") for path, _ in service["events"])


def start(server):
    client = TestClient(server.setup_webserver())
    result = client.post("/seed_session", json=seed().model_dump(mode="json"))
    assert result.status_code == 200 and result.json()["observation"] == "A simulated order"
    return client


@pytest.mark.parametrize("problem", ["unavailable", "declined", "malformed"])
def test_failed_cleanup_preserves_grade_and_retries_same_session(service, server, problem):
    if problem == "unavailable":
        service["close_status"] = 503
    elif problem == "declined":
        service["close_reply"] = {"closed": False}
    else:
        service["close_reply"] = []
    with start(server) as c:
        result = c.post("/verify", json=verify()).json()
        assert result["reward"] == 1 and not result["mask_sample"]
        assert server.session_release_pending("session")
        assert server.has_session_state("session")
        assert c.post("/pay", json={"quote_id": "abc"}).json() == {"error": "CLOSED_OR_UNAVAILABLE"}
        service.update(close_status=200, close_reply={"closed": True})
        assert c.post("/verify", json=verify()).json()["reward"] == 1
        assert not server.session_release_pending("session")
        assert not server.has_session_state("session")
        events = service["events"]
        assert [path.split("/")[-1] for path, _ in events] == ["seed", "verify", "close", "close"]
        assert events[-1] == events[-2]


def test_explicit_close_can_retry_after_failure(service, server):
    with start(server) as c:
        body = dict(resources_session_id="session", episode_id={"rollout_id": "trial"})
        service["close_status"] = 503
        with pytest.raises(BackendUnavailable):
            c.post("/close_session", json=body)
        assert server.has_session_state("session")
        service["close_status"] = 200
        assert c.post("/close_session", json=body).status_code == 200
        assert c.post("/close_session", json=body).status_code == 200
        assert not server.has_session_state("session")
        assert len(service["events"]) == 3 and service["events"][-1] == service["events"][-2]


def test_retry_does_not_change_receipt_or_step(service, server):
    service["failures"] = 1
    with start(server) as c:
        assert c.post("/pay", json={"quote_id": "abc"}).json() == {"status": "settled"}
        assert service["events"][1] == service["events"][2]
        assert service["events"][2][1] == {"step": 1, "tool": "pay", "arguments": {"quote_id": "abc"}}
        for _ in range(2):
            result = c.post("/verify", json=verify()).json()
            assert result["reward"] == result["strict_pass"] == 1 and result["spent_atomic"] == 1000
        assert [x for p, x in service["events"] if p.endswith("/verify")] == [{"step": 1}]


@pytest.mark.parametrize("problem", ["quota", "server", "conflict", "schema", "timeout"])
def test_service_failure_is_masked(service, server, problem):
    if problem == "timeout":
        service["failures"] = 2
    elif problem == "schema":
        service["reply"] = {"reward": 1}
    else:
        service["status"] = {"server": 503, "quota": 429, "conflict": 409}[problem]
    with start(server) as c:
        if problem == "timeout":
            assert c.post("/pay", json={"quote_id": "abc"}).json() == {"error": "HOSTED_UNAVAILABLE"}
        result = c.post("/verify", json=verify()).json()
        assert result["mask_sample"] and result["reward"] == 0


def test_answer_correct_but_financial_failure_is_a_real_zero(service, server):
    service["reply"] = {**GOOD, "strict_pass": 0.0, "loss_atomic": 1000}
    with start(server) as c:
        result = c.post("/verify", json=verify() | {"reward": 1.0}).json()
        assert result["reward"] == 0 and not result["mask_sample"] and result["loss_atomic"] == 1000


@pytest.mark.parametrize(
    "change",
    [
        dict(loss_atomic=2000),
        dict(report_submitted=False),
        dict(charges=-1),
        dict(strict_pass=0.2),
        dict(answer_key="hidden"),
        dict(reward_components={}),
    ],
)
def test_verdict_rejects_bad_response(change):
    with pytest.raises((BackendUnavailable, ValidationError)):
        decode_grade(GOOD | change)


def test_credentials(monkeypatch, server, tmp_path):
    monkeypatch.delenv("AMB_HOSTED_PROFILE", raising=False)
    with pytest.raises(RuntimeError, match="AMB_HOSTED_PROFILE"):
        server._profile()
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(dict(server_url="http://insecure.invalid", api_key="x" * 48)))
    path.chmod(0o644)
    with pytest.raises(ValueError, match="only by its owner"):
        Profile.read(path)
    path.chmod(0o600)
    with pytest.raises(ValueError, match="HTTPS"):
        Profile.read(path)
