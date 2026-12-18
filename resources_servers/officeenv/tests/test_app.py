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
"""The HTTP wiring of the OfficeEnv resources server, driven the way Gym's agents and Environment
Servers drive it.

What an episode does (apps, faults, checks, reward) is OfficeEnv's and tested there; these tests
cover the routes, statuses, session cookies, the episode session contract, the MCP
exposure, artifact stores and Gym's response fields, and that the committed example rows still
match the pinned OfficeEnv release."""

import asyncio
import base64
import json
import shutil
import threading
import time
from http.cookiejar import CookieJar
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from omegaconf import DictConfig
from pydantic import ValidationError


# OfficeEnv installs apart from the server's locked dependencies until it is published: without it these tests skip.
pytest.importorskip("officeenv", reason="OfficeEnv is not installed (README.md, 'The OfficeEnv version')")

from officeenv import __version__ as officeenv_version
from officeenv.apps import available
from officeenv.artifacts import externalize
from officeenv.emit import gym_row

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import SESSION_LOST, EpisodeId, NeMoGymResponse, TaskId
from nemo_gym.core.run_token import RUN_TOKEN_ENV, RUN_TOKEN_HEADER
from nemo_gym.server_runtime import (
    NEMO_GYM_MCP_SESSION_TOKEN_HEADER,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
    maybe_auto_expose,
)
from resources_servers.officeenv.app import (
    LengthPenaltyConfig,
    OfficeEnvResourcesServer,
    OfficeEnvResourcesServerConfig,
    OfficeEnvSeedSessionRequest,
    length_penalty_fields,
    model_turns,
    tools_exposure_catalog,
)
from resources_servers.officeenv.task_data import TaskData


ME, AVA = "alex.morgan@example.com", "ava.rossi@example.com"
SPEC = {
    "task_id": "gym-smoke",
    "seed": 3,
    "actor": {"email": ME},
    "apps": {
        "slack": {
            "data": {
                "users": [
                    {"id": "U001", "name": "alex.morgan", "real_name": "Alex Morgan", "email": ME},
                    {"id": "U002", "name": "ava.rossi", "real_name": "Ava Rossi", "email": AVA},
                ],
                "channels": [
                    {"id": "C001", "name": "sales", "members": ["U001", "U002"]},
                    {"id": "C002", "name": "general", "members": ["U001", "U002"]},
                ],
            }
        }
    },
    "exposure": {"mode": "tools"},
    "faults": [{"kind": "transient_error", "match": {"op": "slack.post_message"}}],
    "checks": [
        {"check": "slack.message_posted", "args": {"channel": "#sales", "contains": "renewal"}},
        {"check": "slack.no_message_posted", "args": {"channel": "#general"}, "guard": True},
    ],
}
PROMPT = "Post 'renewal signed' in #sales"
POST = {"channel": "#sales", "text": "renewal signed"}
RESPONSE = {
    "id": "resp_1",
    "created_at": 0.0,
    "model": "x",
    "object": "response",
    "output": [],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}
EXAMPLES = Path(__file__).parents[1] / "data" / "example.jsonl"
RPC_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


class StatelessCookieJar(CookieJar):
    def extract_cookies(self, response: object, request: object) -> None:
        # Sessions must come from explicit request cookies, as the agent sends them.
        pass


def make_server(**config: object) -> OfficeEnvResourcesServer:
    settings = {"host": "0.0.0.0", "port": 8080, "entrypoint": "", "name": "officeenv", **config}
    return OfficeEnvResourcesServer(
        config=OfficeEnvResourcesServerConfig(**settings), server_client=MagicMock(spec=ServerClient)
    )


@pytest.fixture
def server() -> OfficeEnvResourcesServer:
    return make_server()


@pytest.fixture
def client(server: OfficeEnvResourcesServer) -> TestClient:
    return TestClient(server.setup_webserver(), cookies=StatelessCookieJar())


def seed_request(
    spec: dict = SPEC, *, session_id: str = "rs-1", rollout_id: str = "r1"
) -> ResourcesSeedSessionRequest:
    """The seed an Environment Server sends for ``spec``'s row: every row field besides the model's request."""
    row = gym_row(spec, PROMPT)
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id=rollout_id),
        task_id=TaskId(taskset="officeenv", task_id=row["task_id"]),
        task_data={key: value for key, value in row.items() if key != "responses_create_params"},
    )


def close_body(seed: ResourcesSeedSessionRequest, *, rollout_id: str | None = None) -> dict:
    episode_id = EpisodeId(rollout_id=rollout_id) if rollout_id else seed.episode_id
    return {"resources_session_id": seed.resources_session_id, "episode_id": episode_id.model_dump(mode="json")}


def environment_verify_body(seed: ResourcesSeedSessionRequest, response: dict = RESPONSE) -> dict:
    """The verify body an Environment Server sends: the task's fields, the model's request and its response."""
    row = gym_row(SPEC, PROMPT)
    return seed.task_data | {"responses_create_params": row["responses_create_params"], "response": response}


def test_a_row_runs_through_seed_tool_calls_and_verify(client: TestClient) -> None:
    row = gym_row(SPEC, PROMPT)
    seeded = client.post("/seed_session", json=row)
    assert seeded.status_code == 200, seeded.text
    cookies = seeded.cookies
    body = seeded.json()
    assert body["task_id"] == "gym-smoke" and body["apps"] == ["slack"]
    assert "slack_post_message" in body["tools"] and body["tool_drift"] == []
    assert body["officeenv_server_version"] == officeenv_version

    faulted = client.post("/slack_post_message", json=POST, cookies=cookies)
    assert faulted.status_code == 200 and faulted.json()["error"] == "service_unavailable"
    assert client.post("/slack_post_message", json=POST, cookies=cookies).json()["ok"] is True

    verified = client.post("/verify", json=dict(row, response=RESPONSE), cookies=cookies)
    assert verified.status_code == 200, verified.text
    out = verified.json()
    assert out["reward"] == 1.0 and out["mask_sample"] is False
    assert out["checks_passed"] == 2.0 and out["faults"] == 1.0 and out["policy_calls"] == 2.0
    assert [c["passed"] for c in out["officeenv_checks"]] == [True, True]
    assert out["officeenv_server_version"] == officeenv_version
    assert out["officeenv_version"] == row["officeenv_version"]  # the row round-trips
    assert out["officeenv"]["task_id"] == "gym-smoke"
    assert "reward_components" not in out and "length_penalty" not in out  # off by default


def _user_op(mode: str, op: str, params: dict) -> tuple[str, dict]:
    """The tool call that runs the user app's ``op`` under exposure ``mode``."""
    if mode == "tools":
        return f"user_{op}", params
    if mode == "api_search":
        return "api_call", {"endpoint": f"user.{op}", "params": params}
    if mode == "cli":
        flags = " ".join(f"--{k} {v}" for k, v in params.items())
        return "run_command", {"command": f"user {op.replace('_', '-')} {flags}".strip()}
    return "call_tool", {"server": "user", "name": op, "arguments": params}


@pytest.mark.parametrize("mode", ["tools", "api_search", "cli", "mcp"])
def test_every_exposure_reaches_the_apps_through_the_tool_route(client: TestClient, mode: str) -> None:
    spec = {
        "task_id": "gym-done",
        "seed": 1,
        "actor": {"email": ME},
        "apps": {"user": {}},
        "exposure": {"mode": mode},
        "checks": [{"check": "user.task_completed", "args": {}}],
    }
    row = gym_row(spec, "Tell me when you are done")
    seeded = client.post("/seed_session", json=row)
    assert seeded.json()["tools"] == [tool["name"] for tool in row["responses_create_params"]["tools"]]

    tool, args = _user_op(mode, "complete_task", {"answer": "done"})
    completed = client.post(f"/{tool}", json=args, cookies=seeded.cookies)
    assert completed.status_code == 200, completed.text
    verified = client.post("/verify", json=dict(row, response=RESPONSE), cookies=seeded.cookies).json()
    assert verified["reward"] == 1.0 and verified["policy_calls"] == 1.0, verified["officeenv_checks"]


# The user app beside SPEC's Slack, without its fault: a task the model ends with user_complete_task.
DONE_SPEC = {**SPEC, "apps": {**SPEC["apps"], "user": {}}, "faults": []}


@pytest.mark.parametrize("mode", ["tools", "api_search", "cli", "mcp"])
def test_the_task_state_says_when_complete_task_ended_the_task(client: TestClient, mode: str) -> None:
    seeded = client.post("/seed_session", json=gym_row({**DONE_SPEC, "exposure": {"mode": mode}}, PROMPT))
    assert client.get("/task_state", cookies=seeded.cookies).json() == {"task_ended": False}

    tool, args = _user_op(mode, "complete_task", {"answer": "done"})
    assert client.post(f"/{tool}", json=args, cookies=seeded.cookies).status_code == 200
    assert client.get("/task_state", cookies=seeded.cookies).json() == {"task_ended": True}


def test_a_task_without_the_user_app_never_ends_before_verification(client: TestClient) -> None:
    seeded = client.post("/seed_session", json=gym_row(SPEC, PROMPT))
    client.post("/slack_post_message", json=POST, cookies=seeded.cookies)
    assert client.get("/task_state", cookies=seeded.cookies).json() == {"task_ended": False}


def test_the_task_state_of_a_session_the_server_does_not_hold_is_refused(client: TestClient) -> None:
    seed = seed_request()
    seeded = client.post("/seed_session", json=seed.model_dump(mode="json"))
    client.post("/close_session", json=close_body(seed), cookies=seeded.cookies)
    assert client.get("/task_state", cookies=seeded.cookies).status_code == 404
    assert client.get("/task_state").status_code == 404


def test_a_run_that_requires_its_token_guards_the_task_state_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the Environment Server reads the task state and releases a held task end. With the run's token required,
    a session's cookie, which a harness's code may hold, does neither, and still reaches the tools."""
    monkeypatch.setenv(RUN_TOKEN_ENV, "the-run-token")
    server = make_server()
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    guarded = server.setup_run_token_check(app, DictConfig({"require_run_token": True}))
    assert {"/task_state", "/task_state/release"} <= set(guarded)

    client = TestClient(app, cookies=StatelessCookieJar())
    token = {RUN_TOKEN_HEADER: "the-run-token"}
    seeded = client.post("/seed_session", json=gym_row(DONE_SPEC, PROMPT), headers=token)
    assert client.get("/task_state", cookies=seeded.cookies).status_code == 401
    assert client.post("/task_state/release", cookies=seeded.cookies).status_code == 401
    assert client.get("/task_state", cookies=seeded.cookies, headers=token).json() == {"task_ended": False}
    assert client.post("/slack_post_message", json=POST, cookies=seeded.cookies).status_code == 200


def test_the_task_state_is_published_when_the_whole_call_is_over() -> None:
    # A call that ends the task and reopens it before returning (as a requester who wakes on complete_task and asks
    # one more thing will) never shows the end: neither to a read during the call nor after it, nor to tool closing.
    server = make_server(close_tools_on_task_end=True)
    client = TestClient(server.setup_webserver(), cookies=StatelessCookieJar())
    seeded = client.post("/seed_session", json=gym_row(DONE_SPEC, PROMPT))
    (session_id,) = server.service.store.sessions
    run = server.service.call
    seen_during: list[bool] = []

    def complete_then_reopen(session: str, tool: str, body: bytes | str) -> Any:
        reply = run(session, tool, body)
        assert server._task_ended(session)  # the op itself ended the task ...
        seen_during.append(_run_now(server.task_state(_request(session))).task_ended)
        for row in server.service.store.get(session).world.collection("user", "tasks").rows.values():
            row["status"] = "pending"  # ... and the rest of the call reopens it
        return reply

    server.service.call = complete_then_reopen
    assert client.post("/user_complete_task", json={"answer": "done"}, cookies=seeded.cookies).status_code == 200
    server.service.call = run
    assert seen_during == [False]
    assert client.get("/task_state", cookies=seeded.cookies).json() == {"task_ended": False}
    assert client.post("/slack_post_message", json=POST, cookies=seeded.cookies).json()["ok"] is True
    assert session_id in server._task_ends

    # the published end, then nothing kept once verification has released the world
    assert client.post("/user_complete_task", json={"answer": "done"}, cookies=seeded.cookies).status_code == 200
    assert client.get("/task_state", cookies=seeded.cookies).json() == {"task_ended": True}
    client.post("/verify", json=dict(gym_row(DONE_SPEC, PROMPT), response=RESPONSE), cookies=seeded.cookies)
    assert session_id not in server._task_ends


def _run_now(coroutine: Any) -> Any:
    """The result of a handler that awaits nothing, run from inside a call the event loop is already running."""
    try:
        coroutine.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("the handler awaited")


def _request(session_id: str) -> Any:
    """A request from Gym's node whose session names ``session_id``, for calling a handler directly."""
    request = MagicMock()
    request.session = {SESSION_ID_KEY: session_id}
    request.client.host = "127.0.0.1"
    return request


@pytest.mark.parametrize("close_tools", [False, True])
def test_tools_close_once_the_task_has_ended_only_when_configured(close_tools: bool) -> None:
    client = TestClient(
        make_server(close_tools_on_task_end=close_tools).setup_webserver(), cookies=StatelessCookieJar()
    )
    seeded = client.post("/seed_session", json=gym_row(DONE_SPEC, PROMPT))
    assert client.post("/slack_post_message", json=POST, cookies=seeded.cookies).json()["ok"] is True
    assert client.post("/user_complete_task", json={"answer": "done"}, cookies=seeded.cookies).status_code == 200

    after = client.post("/slack_post_message", json=POST, cookies=seeded.cookies)
    if close_tools:
        assert after.status_code == 409 and after.json()["detail"] == "The task has ended: its tools are closed"
    else:
        assert after.status_code == 200 and after.json()["ok"] is True
    verified = client.post("/verify", json=dict(gym_row(DONE_SPEC, PROMPT), response=RESPONSE), cookies=seeded.cookies)
    assert verified.json()["policy_calls"] == (2.0 if close_tools else 3.0)


@pytest.mark.parametrize("forbidden", [False, True])
def test_structured_reports_round_trip_through_http(client: TestClient, forbidden: bool) -> None:
    content = {"fields": ["answer"], "path": "rows", "key": "id", "expected": [{"id": "x", "tags": ["a", "b"]}]}
    spec = {
        "task_id": "gym-structured",
        "actor": {"email": ME},
        "apps": {"user": {}},
        "checks": [
            {"check": "world.records_match", "args": {"app": "user", "source": "reply", "content": content}},
            {
                "check": "world.records_match",
                "args": {
                    "app": "user",
                    "source": "reply",
                    "content": {
                        "fields": ["answer"],
                        "path": "rows",
                        "mode": "not_contains",
                        "expected": [{"citations": "bad"}],
                    },
                },
            },
            {
                "check": "world.records_match",
                "args": {
                    "app": "user",
                    "source": "reply",
                    "content": {
                        "fields": ["answer"],
                        "path": "totals",
                        "mode": "value",
                        "expected": {"net_amount": 1200},
                    },
                },
            },
        ],
    }
    row = gym_row(spec, "Return a structured review with rows and totals.")
    seeded = client.post("/seed_session", json=row)
    assert seeded.status_code == 200 and seeded.json()["tool_drift"] == []
    answer = {
        "Rows": [{"ID": "x", "tags": "B; A", "citations": ["good", "bad"] if forbidden else ["good"]}],
        "Totals": {"Net Amount": "$1,200", "extra": 1},
    }
    completed = client.post("/user_complete_task", json={"answer": answer}, cookies=seeded.cookies)
    assert completed.status_code == 200, completed.text
    verified = client.post("/verify", json=dict(row, response=RESPONSE), cookies=seeded.cookies)
    assert verified.status_code == 200
    assert [c["passed"] for c in verified.json()["officeenv_checks"]] == [True, not forbidden, True]


def test_integration_failures_keep_their_statuses(client: TestClient, server: OfficeEnvResourcesServer) -> None:
    row = gym_row(SPEC, "x")
    before_seed = client.post("/slack_list_channels", json={})
    assert before_seed.status_code == 404 and before_seed.json()["detail"]["failure_kind"] == SESSION_LOST

    cookies = client.post("/seed_session", json=row).cookies
    malformed = client.post(
        "/slack_list_channels", content=b"{not json", headers={"content-type": "application/json"}, cookies=cookies
    )
    assert malformed.status_code == 400 and malformed.json()["error"]["code"] == "invalid_arguments"
    unknown = client.post("/slack_fly", json={}, cookies=cookies)  # a model-visible tool output
    assert unknown.status_code == 200 and unknown.json()["error"]["code"] == "unknown_tool"

    stored = len(server.service.store)
    no_actor = json.loads(json.dumps(row))
    no_actor["officeenv"].pop("actor")
    invalid = client.post("/seed_session", json=no_actor)
    assert invalid.status_code == 400 and invalid.json()["detail"]["error"]["code"] == "invalid_task"
    other_major = dict(row, officeenv_version="99.0.0")
    refused = client.post("/seed_session", json=other_major)
    assert refused.status_code == 400 and refused.json()["detail"]["error"]["code"] == "incompatible_row"
    assert len(server.service.store) == stored  # a refused seed stores nothing


def test_verifying_a_lost_session_masks_the_sample(client: TestClient) -> None:
    row = gym_row(SPEC, "x")
    out = client.post("/verify", json=dict(row, response=RESPONSE)).json()
    assert out["reward"] == 0.0 and out["mask_sample"] is True
    assert out["failure_kind"] == SESSION_LOST and "no officeenv session" in out["failure_reason"]


def test_the_app_catalog_is_browsable(client: TestClient) -> None:
    apps = client.get("/officeenv/apps").json()["apps"]
    assert "slack" in apps and "post_message" in apps["slack"]["ops"]


def test_the_example_rows_match_the_pinned_officeenv(client: TestClient) -> None:
    rows = [json.loads(line) for line in EXAMPLES.read_text().splitlines()]
    assert len(rows) == 5
    for row in rows:
        seeded = client.post("/seed_session", json=row)
        assert seeded.status_code == 200, (row["task_id"], seeded.text)
        assert seeded.json()["tool_drift"] == [], (row["task_id"], "re-emit data/example.jsonl")
        assert row["officeenv_version"] == officeenv_version, "re-emit data/example.jsonl"


def test_the_row_schema_and_the_seed_request_declare_the_taskspec_alike() -> None:
    # task_data.py declares a row's fields for Gym's data tooling and the drift gate, OfficeEnvSeedSessionRequest the
    # row as the seed reads it: both require the TaskSpec as an object whose content OfficeEnv validates, and keep the
    # row's other fields.
    for model in (TaskData, OfficeEnvSeedSessionRequest):
        field = model.model_fields["officeenv"]
        assert field.annotation == dict[str, Any], model
        assert field.is_required(), model
        assert model.model_config["extra"] == "allow", model


# Episode sessions: episode seed and close.


def test_episode_sessions_keep_the_resources_session_contract(server: OfficeEnvResourcesServer) -> None:
    def holds_state(session_id: str) -> bool:
        return session_id in server.service.store.sessions or session_id in server.service.notes

    seed = seed_request()
    check_resources_session_contract(
        server.setup_webserver(),
        seed,
        keeps_state=True,
        holds_state=holds_state,
        verify_body=environment_verify_body(seed),
    )


def test_an_environment_server_episode_runs_under_its_resources_session_id(
    client: TestClient, server: OfficeEnvResourcesServer
) -> None:
    seed = seed_request()
    seeded = client.post("/seed_session", json=seed.model_dump(mode="json"))
    assert seeded.status_code == 200, seeded.text
    assert seeded.json() == {"resources_session_id": "rs-1", "resources_tools": None, "sandbox_access": None}
    assert server.service.store.get("rs-1") is not None

    cookies = seeded.cookies
    assert client.post("/slack_post_message", json=POST, cookies=cookies).json()["error"] == "service_unavailable"
    assert client.post("/slack_post_message", json=POST, cookies=cookies).json()["ok"] is True
    verified = client.post("/verify", json=environment_verify_body(seed), cookies=cookies)
    assert verified.status_code == 200 and verified.json()["reward"] == 1.0, verified.text
    assert verified.json()["officeenv"]["task_id"] == "gym-smoke"

    assert client.post("/close_session", json=close_body(seed), cookies=cookies).status_code == 200
    assert client.post("/seed_session", json=seed.model_dump(mode="json")).status_code == 409


@pytest.mark.parametrize("stale", [False, True])
def test_an_episode_seed_reports_the_tool_drift_of_its_rows_tools(client: TestClient, stale: bool) -> None:
    # The seed carries the task's responses_create_params, as a seed of the whole row does, so a row whose tools
    # differ from the ones the server serves is still flagged.
    params = gym_row(SPEC, PROMPT)["responses_create_params"]
    tools = [dict(tool) for tool in params["tools"]]
    if stale:
        tools[0]["description"] = "An old description of the tool"
    seed = seed_request().model_copy(update={"responses_create_params": {**params, "tools": tools}})
    seeded = client.post("/seed_session", json=seed.model_dump(mode="json"))
    assert seeded.status_code == 200, seeded.text

    verified = client.post("/verify", json=environment_verify_body(seed), cookies=seeded.cookies)

    assert verified.status_code == 200, verified.text
    assert verified.json()["tool_drift"] == (1.0 if stale else 0.0)


def test_a_seed_binds_its_id_to_one_episode_and_close_releases_an_unverified_world(
    client: TestClient, server: OfficeEnvResourcesServer
) -> None:
    seed = seed_request()
    assert client.post("/seed_session", json=seed.model_dump(mode="json")).status_code == 200
    other = seed_request(rollout_id="r2")
    assert client.post("/seed_session", json=other.model_dump(mode="json")).status_code == 409
    assert client.post("/close_session", json=close_body(seed, rollout_id="r2")).status_code == 409
    assert len(server.service.store) == 1

    assert client.post("/close_session", json=close_body(seed)).status_code == 200
    assert len(server.service.store) == 0 and server.service.notes == {}
    assert client.post("/close_session", json=close_body(seed, rollout_id="r2")).status_code == 409


def test_a_refused_episode_seed_keeps_officeenvs_code_and_leaves_the_id_free(
    client: TestClient, server: OfficeEnvResourcesServer
) -> None:
    seed = seed_request()
    unknown_app = seed.model_copy(update={"task_data": seed.task_data | {"officeenv": {**SPEC, "apps": {"nope": {}}}}})
    refused = client.post("/seed_session", json=unknown_app.model_dump(mode="json"))
    assert refused.status_code == 400 and refused.json()["detail"]["error"]["code"] == "unknown_app"
    assert len(server.service.store) == 0
    assert client.post("/seed_session", json=seed_request().model_dump(mode="json")).status_code == 200


def test_retiring_a_session_releases_its_world(client: TestClient, server: OfficeEnvResourcesServer) -> None:
    cookies = client.post("/seed_session", json=gym_row(SPEC, PROMPT)).cookies
    (session_id,) = server.service.store.sessions
    asyncio.run(server.retire_session_state(session_id))
    assert len(server.service.store) == 0
    assert client.post("/slack_list_channels", json={}, cookies=cookies).status_code == 404


def test_a_retired_attempts_ended_task_does_not_carry_into_its_replacement() -> None:
    # A retired attempt is never closed, and its replacement seeds the same session ID with its own episode: that
    # episode starts with its task open and its tools open, whatever the retired attempt did.
    server = make_server(close_tools_on_task_end=True)
    client = TestClient(server.setup_webserver(), cookies=StatelessCookieJar())
    attempt = seed_request(DONE_SPEC)
    cookies = client.post("/seed_session", json=attempt.model_dump(mode="json")).cookies
    assert client.post("/user_complete_task", json={"answer": "done"}, cookies=cookies).status_code == 200
    assert client.get("/task_state", cookies=cookies).json() == {"task_ended": True}

    asyncio.run(server.retire_session_state(attempt.resources_session_id))
    replacement = attempt.model_copy(update={"episode_id": EpisodeId(rollout_id="r1", attempt=1)})
    reseeded = client.post("/seed_session", json=replacement.model_dump(mode="json"))

    assert reseeded.status_code == 200, reseeded.text
    assert client.get("/task_state", cookies=reseeded.cookies).json() == {"task_ended": False}
    assert client.post("/slack_post_message", json=POST, cookies=reseeded.cookies).json()["ok"] is True


# Artifacts beside the rows: large TaskSpec strings named by SHA-256, read back at seed.


BOOK = bytes(range(256)) * 40  # 10 KB that are no UTF-8 text, as a workbook's are not
BOOK_B64 = base64.b64encode(BOOK).decode()
LEDGER = "invoice_id,vendor,amount\n" + "".join(f"INV-{n},Vendor {n % 7},{n}.25\n" for n in range(300))
DRIVE_SPEC = {
    "task_id": "artifacts",
    "actor": {"email": ME},
    "apps": {
        "gdrive": {
            "data": {
                "users": [{"emailAddress": ME, "displayName": "Alex Morgan"}],
                "files": [
                    {"id": "F_BOOK", "name": "ledger.xlsx", "owner": ME, "contentBase64": BOOK_B64},
                    {"id": "F_CSV", "name": "ledger.csv", "owner": ME, "content": LEDGER},
                ],
            }
        },
        "user": {},
    },
    "exposure": {"mode": "tools"},
}


def corpus_row(store: Path) -> dict:
    """The Drive task's row with its TaskSpec's large strings moved into ``store`` as artifacts."""
    row = gym_row(DRIVE_SPEC, "Total the ledger.")
    return row | {"officeenv": externalize(row["officeenv"], store, min_bytes=1024)}


def episode_seed(row: dict) -> dict:
    """The seed an Environment Server sends for ``row``."""
    return ResourcesSeedSessionRequest(
        resources_session_id="rs-1",
        episode_id=EpisodeId(rollout_id="r1"),
        task_id=TaskId(taskset="officeenv", task_id=row["task_id"]),
        task_data={key: value for key, value in row.items() if key != "responses_create_params"},
    ).model_dump(mode="json")


def drive_files(client: TestClient, cookies: object) -> tuple[str, str]:
    book = client.post("/gdrive_download_file", json={"file_id": "F_BOOK"}, cookies=cookies).json()
    csv = client.post("/gdrive_download_file", json={"file_id": "F_CSV"}, cookies=cookies).json()
    return book["contentBase64"], csv["content"]


def test_both_seeds_read_a_moved_corpus_back_from_the_store_beside_its_rows(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "rows.jsonl").write_text(json.dumps(corpus_row(corpus / "artifacts")) + "\n")
    assert len(list((corpus / "artifacts").iterdir())) == 2  # the workbook's bytes and the ledger's text
    moved = shutil.copytree(corpus, tmp_path / "elsewhere" / "corpus")
    shutil.rmtree(corpus)
    row = json.loads((moved / "rows.jsonl").read_text())

    server = make_server(artifacts_dirs=[str(tmp_path / "empty"), str(moved / "artifacts")])
    client = TestClient(server.setup_webserver(), cookies=StatelessCookieJar())
    seeded = client.post("/seed_session", json=row)
    assert seeded.status_code == 200, seeded.text
    assert drive_files(client, seeded.cookies) == (BOOK_B64, LEDGER)

    episode_seeded = client.post("/seed_session", json=episode_seed(row))
    assert episode_seeded.status_code == 200, episode_seeded.text
    assert drive_files(client, episode_seeded.cookies) == (BOOK_B64, LEDGER)


def test_stores_are_searched_in_order(tmp_path: Path) -> None:
    good, bad = tmp_path / "good", tmp_path / "bad"
    row = corpus_row(good)
    bad.mkdir()
    for artifact in good.iterdir():  # the same names holding other bytes
        (bad / artifact.name).write_bytes(b"tampered")

    def seed(**stores: object) -> object:
        return TestClient(make_server(**stores).setup_webserver()).post("/seed_session", json=row)

    refused = seed(artifacts_dirs=[str(bad), str(good)])
    assert refused.status_code == 400 and refused.json()["detail"]["error"]["code"] == "artifact_mismatch"
    assert seed(artifacts_dirs=[str(good), str(bad)]).status_code == 200
    assert seed(artifacts_dirs=[str(tmp_path / "empty"), str(good)]).status_code == 200


def test_a_row_whose_artifacts_cannot_be_read_is_refused_and_seeds_nothing(tmp_path: Path) -> None:
    row = corpus_row(tmp_path / "artifacts")
    for stores in ({}, {"artifacts_dirs": [str(tmp_path / "elsewhere")]}):
        server = make_server(**stores)
        client = TestClient(server.setup_webserver(), cookies=StatelessCookieJar())
        refused = client.post("/seed_session", json=row)
        assert refused.status_code == 400, refused.text
        assert refused.json()["detail"]["error"]["code"] == "missing_artifact"
        episode_seeded = client.post("/seed_session", json=episode_seed(row))
        assert (
            episode_seeded.status_code == 400
            and episode_seeded.json()["detail"]["error"]["code"] == "missing_artifact"
        )
        assert len(server.service.store) == 0 and server._episodes == {}
        assert client.post("/seed_session", json=gym_row(DRIVE_SPEC, "x")).status_code == 200  # no references


@pytest.mark.parametrize("stores", [["data/corpus/artifacts"], ["/srv/corpus/artifacts", "artifacts"]])
def test_artifact_stores_must_be_absolute_paths(stores: list[str]) -> None:
    with pytest.raises(ValidationError, match="absolute"):  # the server runs in its own directory
        OfficeEnvResourcesServerConfig(
            host="0.0.0.0", port=8080, entrypoint="", name="officeenv", artifacts_dirs=stores
        )


# The MCP exposure.


class MCPClient(TestClient):
    """A test client whose lifespan starts the MCP session manager, then the MCP handshake."""

    def __enter__(self) -> "MCPClient":
        super().__enter__()
        params = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}
        initialize = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": params}
        self.post("/mcp", headers=RPC_HEADERS, json=initialize)
        self.post("/mcp", headers=RPC_HEADERS, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        return self


def mcp_client(server: OfficeEnvResourcesServer) -> MCPClient:
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    return MCPClient(app, cookies=StatelessCookieJar())


def rpc(client: TestClient, method: str, params: dict, token: str) -> dict:
    headers = {**RPC_HEADERS, NEMO_GYM_MCP_SESSION_TOKEN_HEADER: token}
    return client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})


def test_the_mcp_catalog_serves_each_tool_as_rows_show_it_to_the_model() -> None:
    rows = [json.loads(line) for line in EXAMPLES.read_text().splitlines()] + [gym_row(SPEC, PROMPT)]
    shown = [
        tool
        for row in rows
        if row["officeenv"].get("exposure", {}).get("mode", "tools") == "tools"
        for tool in row["responses_create_params"]["tools"]
    ]
    catalog = tools_exposure_catalog()
    assert len(shown) > 80 and all(catalog[tool["name"]] == tool for tool in shown)
    assert {name for name in available() if not any(tool.startswith(f"{name}_") for tool in catalog)} == set()


def test_an_episode_token_admits_only_the_episodes_tools_over_mcp() -> None:
    server = make_server(expose_tools_over_mcp=True)
    with mcp_client(server) as client:
        seed = seed_request()
        seeded = client.post("/seed_session", json=seed.model_dump(mode="json"))
        assert seeded.status_code == 200, seeded.text
        access = seeded.json()["resources_tools"]
        assert access["server_name"] == "officeenv" and access["url_path"] == "/mcp"
        token = access["headers"][NEMO_GYM_MCP_SESSION_TOKEN_HEADER]

        listed = rpc(client, "tools/list", {}, token).json()["result"]["tools"]
        shown = {tool["name"]: tool for tool in gym_row(SPEC, PROMPT)["responses_create_params"]["tools"]}
        assert {tool["name"] for tool in listed} == set(shown)
        for tool in listed:
            assert (tool["description"], tool["inputSchema"]) == (
                shown[tool["name"]]["description"],
                shown[tool["name"]]["parameters"],
            )

        email = {"to": [AVA], "subject": "renewal", "body": "signed"}
        refused = rpc(client, "tools/call", {"name": "gmail_send_message", "arguments": email}, token).json()
        assert "not allowed" in json.dumps(refused)
        faulted = rpc(client, "tools/call", {"name": "slack_post_message", "arguments": POST}, token).json()
        assert faulted["result"]["structuredContent"]["error"] == "service_unavailable"
        posted = rpc(client, "tools/call", {"name": "slack_post_message", "arguments": POST}, token).json()
        assert posted["result"]["structuredContent"]["ok"] is True

        verified = client.post("/verify", json=environment_verify_body(seed), cookies=seeded.cookies)
        assert verified.status_code == 200 and verified.json()["reward"] == 1.0, verified.text


def test_an_agent_seed_carries_its_mcp_token() -> None:
    server = make_server(expose_tools_over_mcp=True)
    with mcp_client(server) as client:
        row = gym_row(SPEC, PROMPT)
        seeded = client.post("/seed_session", json=row)
        assert seeded.status_code == 200, seeded.text
        assert seeded.json()["tools"] == [tool["name"] for tool in row["responses_create_params"]["tools"]]
        token = seeded.json()["mcp"]["headers"][NEMO_GYM_MCP_SESSION_TOKEN_HEADER]
        listed = rpc(client, "tools/list", {}, token).json()["result"]["tools"]
        assert {tool["name"] for tool in listed} == set(seeded.json()["tools"])


@pytest.mark.parametrize("exposure", [{"mode": "api_search"}, {"mode": "tools", "options": {"separator": "__"}}])
def test_the_mcp_exposure_refuses_tools_it_does_not_serve(exposure: dict) -> None:
    server = make_server(expose_tools_over_mcp=True)
    with mcp_client(server) as client:
        refused = client.post(
            "/seed_session", json=seed_request({**SPEC, "exposure": exposure}).model_dump(mode="json")
        )
        assert refused.status_code == 400 and refused.json()["detail"]["error"]["code"] == "unsupported_exposure"
        assert len(server.service.store) == 0 and "rs-1" not in server._episodes


# The training length penalty.


def _reasoning(n: int) -> dict:
    return {"id": f"rs-{n}", "summary": [{"text": "plan", "type": "summary_text"}], "type": "reasoning"}


def _call(n: int) -> dict:
    return {
        "id": f"fc-{n}",
        "call_id": f"call-{n}",
        "name": "slack_post_message",
        "arguments": "{}",
        "type": "function_call",
    }


def _call_output(n: int) -> dict:
    return {"call_id": f"call-{n}", "output": "{}", "type": "function_call_output"}


# Three model responses: two calls at once, one call, then the closing message.
EPISODE = [
    _reasoning(1),
    _call(1),
    _call(2),
    _call_output(1),
    _call_output(2),
    _reasoning(2),
    _call(3),
    _call_output(3),
    _reasoning(3),
    {
        "id": "msg-1",
        "content": [{"annotations": [], "text": "done", "type": "output_text"}],
        "role": "assistant",
        "status": "completed",
        "type": "message",
    },
]


def _usage(output_tokens: int) -> dict:
    return {
        "input_tokens": 1000,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 1000 + output_tokens,
    }


def test_the_length_penalty_is_reported_as_its_own_reward_term() -> None:
    server = make_server(length_penalty={"enabled": True, "turn_scale": 20, "token_scale": 2000})
    client = TestClient(server.setup_webserver(), cookies=StatelessCookieJar())
    row = gym_row(SPEC, PROMPT)
    cookies = client.post("/seed_session", json=row).cookies
    for _ in range(2):  # the first post meets the injected fault
        client.post("/slack_post_message", json=POST, cookies=cookies)

    response = RESPONSE | {"output": EPISODE, "usage": _usage(500)}
    out = client.post("/verify", json=dict(row, response=response), cookies=cookies).json()
    # 3 turns / 20 + 500 tokens / 2000 = 0.4 off OfficeEnv's 1.0
    assert out["task_reward"] == 1.0 and out["length_penalty"] == pytest.approx(0.4)
    assert out["model_turns"] == 3.0 and out["generated_tokens"] == 500.0
    assert out["reward_components"] == pytest.approx({"task_reward": 1.0, "length_penalty": -0.4})
    assert sum(out["reward_components"].values()) == out["reward"] == pytest.approx(0.6)


def test_the_length_penalty_spares_low_rewards_and_is_capped() -> None:
    config = LengthPenaltyConfig(enabled=True, turn_scale=20, token_scale=2000)
    response = NeMoGymResponse.model_validate(RESPONSE | {"output": EPISODE, "usage": _usage(5000)})
    capped = length_penalty_fields(0.9, response, config)
    assert capped["length_penalty"] == 0.5 and capped["reward"] == pytest.approx(0.4)
    spared = length_penalty_fields(0.5, response, config)  # at the threshold: unchanged
    assert spared["reward"] == 0.5 and spared["reward_components"] == {"task_reward": 0.5, "length_penalty": 0.0}

    no_usage = NeMoGymResponse.model_validate(RESPONSE | {"output": EPISODE})
    failed = length_penalty_fields(0.0, no_usage, config)  # e.g. a lost session: nothing to deduct
    assert failed["reward"] == 0.0 and "generated_tokens" not in failed
    with pytest.raises(ValueError, match="usage"):
        length_penalty_fields(1.0, no_usage, config)
    with pytest.raises(ValidationError):
        LengthPenaltyConfig(enabled=True, turn_scal=400)


def test_model_turns_count_the_model_responses() -> None:
    assert model_turns(NeMoGymResponse.model_validate(RESPONSE | {"output": EPISODE})) == 3
    assert model_turns(NeMoGymResponse.model_validate(RESPONSE)) == 0


# A watched session (GET /task_state?watch=true): the environment server stops the session's run once its task ends,
# so the call that ends the task is answered only once that server releases it (POST /task_state/release).
def _in_thread(call: Any) -> tuple[threading.Thread, list[Any]]:
    """Run ``call`` in a thread of its own (a request the server holds): its result lands in the returned list."""
    results: list[Any] = []
    thread = threading.Thread(target=lambda: results.append(call()), daemon=True)
    thread.start()
    return thread, results


def test_the_call_that_ends_a_watched_task_is_answered_once_the_environment_server_releases_it() -> None:
    with TestClient(make_server().setup_webserver(), cookies=StatelessCookieJar()) as client:
        seeded = client.post("/seed_session", json=gym_row(DONE_SPEC, PROMPT))
        assert client.get("/task_state", params={"watch": "true"}, cookies=seeded.cookies).json() == {
            "task_ended": False
        }

        ending, answers = _in_thread(
            lambda: client.post("/user_complete_task", json={"answer": "done"}, cookies=seeded.cookies)
        )
        # A read waiting for the end answers once the call has ended the task, while the call itself is held.
        waited = client.get("/task_state", params={"watch": "true", "wait_s": "5"}, cookies=seeded.cookies)
        assert waited.json() == {"task_ended": True}
        ending.join(0.3)
        assert ending.is_alive() and answers == []

        assert client.post("/task_state/release", cookies=seeded.cookies).json() == {"released": True}
        ending.join(5)
        assert answers[0].status_code == 200 and answers[0].json()["status"] == "success"
        # Nothing waits any more, and the session is no longer watched.
        assert client.post("/task_state/release", cookies=seeded.cookies).json() == {"released": False}


def test_an_unwatched_sessions_ending_call_is_answered_at_once() -> None:
    server = make_server(task_end_hold_seconds=30)
    client = TestClient(server.setup_webserver(), cookies=StatelessCookieJar())
    seeded = client.post("/seed_session", json=gym_row(DONE_SPEC, PROMPT))

    assert client.post("/user_complete_task", json={"answer": "done"}, cookies=seeded.cookies).status_code == 200
    assert client.get("/task_state", cookies=seeded.cookies).json() == {"task_ended": True}
    assert client.post("/task_state/release", cookies=seeded.cookies).json() == {"released": False}
    assert server._task_end_releases == {}


def test_a_held_call_is_answered_after_the_hold_bound() -> None:
    with TestClient(make_server(task_end_hold_seconds=0.2).setup_webserver(), cookies=StatelessCookieJar()) as client:
        seeded = client.post("/seed_session", json=gym_row(DONE_SPEC, PROMPT))
        client.get("/task_state", params={"watch": "true"}, cookies=seeded.cookies)

        started = time.monotonic()
        answer = client.post("/user_complete_task", json={"answer": "done"}, cookies=seeded.cookies)

        assert answer.status_code == 200
        assert time.monotonic() - started >= 0.15
        assert client.post("/task_state/release", cookies=seeded.cookies).json() == {"released": False}


@pytest.mark.parametrize("ending", ["verify", "close"])
def test_a_held_call_and_a_waiting_read_are_answered_when_the_sessions_world_goes(ending: str) -> None:
    with TestClient(make_server().setup_webserver(), cookies=StatelessCookieJar()) as client:
        seed = seed_request(dict(DONE_SPEC))
        seeded = client.post("/seed_session", json=seed.model_dump(mode="json"))
        client.get("/task_state", params={"watch": "true"}, cookies=seeded.cookies)
        held, answers = _in_thread(
            lambda: client.post("/user_complete_task", json={"answer": "done"}, cookies=seeded.cookies)
        )
        assert client.get("/task_state", params={"wait_s": "5"}, cookies=seeded.cookies).json() == {"task_ended": True}

        if ending == "verify":
            client.post("/verify", json=environment_verify_body(seed), cookies=seeded.cookies)
        else:
            client.post("/close_session", json=close_body(seed), cookies=seeded.cookies)
        held.join(5)
        assert not held.is_alive() and answers[0].status_code == 200
        # A read that waits on a session the server no longer holds is refused as lost.
        assert client.get("/task_state", params={"wait_s": "5"}, cookies=seeded.cookies).status_code == 404


def test_a_waiting_read_answers_when_its_session_goes_before_the_task_ends() -> None:
    with TestClient(make_server().setup_webserver(), cookies=StatelessCookieJar()) as client:
        seed = seed_request(dict(DONE_SPEC))
        seeded = client.post("/seed_session", json=seed.model_dump(mode="json"))
        reading, answers = _in_thread(
            lambda: client.get("/task_state", params={"watch": "true", "wait_s": "5"}, cookies=seeded.cookies)
        )
        reading.join(0.2)
        assert reading.is_alive()

        client.post("/close_session", json=close_body(seed), cookies=seeded.cookies)
        reading.join(5)
        assert answers[0].status_code == 404


def test_a_waiting_read_answers_the_state_once_its_wait_runs_out() -> None:
    client = TestClient(make_server().setup_webserver(), cookies=StatelessCookieJar())
    seeded = client.post("/seed_session", json=gym_row(DONE_SPEC, PROMPT))

    started = time.monotonic()
    assert client.get("/task_state", params={"wait_s": "0.1"}, cookies=seeded.cookies).json() == {"task_ended": False}
    assert time.monotonic() - started >= 0.08
    assert client.get("/task_state", params={"wait_s": "61"}, cookies=seeded.cookies).status_code == 422


def test_a_reopened_task_is_waited_for_again(
    server: OfficeEnvResourcesServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(server.setup_webserver(), cookies=StatelessCookieJar())
    seeded = client.post("/seed_session", json=gym_row(DONE_SPEC, PROMPT))
    (session_id,) = server.service.store.sessions
    state = {"ended": True}
    monkeypatch.setattr(OfficeEnvResourcesServer, "_task_ended", lambda self, session: state["ended"])

    async def scenario() -> None:
        server._watched.add(session_id)
        assert server._publish_task_state(session_id) is True  # the call that ended it, held for the release
        assert server._task_end_signals[session_id].is_set() and session_id in server._task_end_releases
        assert server._publish_task_state(session_id) is False  # a later call leaves it ended
        state["ended"] = False
        assert server._publish_task_state(session_id) is False  # ... and one reopens it: a read waits again
        assert session_id not in server._task_end_signals

    asyncio.run(scenario())
    assert client.get("/task_state", cookies=seeded.cookies).json() == {"task_ended": False}
