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
"""Session settlement guarantees for SessionIDMiddleware on ownership conflicts and failed minted requests."""

import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Iterator
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from nemo_gym.client.server_client import SESSION_ID_KEY, ServerClient
from nemo_gym.server_runtime.base_resources_server import BaseResourcesServerConfig, SimpleResourcesServer
from nemo_gym.server_runtime.base_server import SimpleServer
from nemo_gym.server_runtime.request_handling.session_routing import (
    SESSION_ACQUIRE_SCOPE_KEY,
    SESSION_ID_SCOPE_KEY,
    SESSION_OWNERS_DIR,
    install_session_routing,
)


def _app_with_gym_middleware() -> FastAPI:
    app = FastAPI()
    server = MagicMock()
    server.get_session_middleware_key.return_value = "TestServer___test"
    server.get_session_secret.side_effect = lambda: SimpleServer.get_session_secret(server)
    server.session_secret = SimpleServer.get_session_secret(server)
    server.get_session_cookie_name.side_effect = lambda: SimpleServer.get_session_cookie_name(server)
    server.config.name = "test"
    SimpleServer.setup_session_middleware(server, app)
    SimpleServer.setup_exception_middleware(server, app)
    return app


def _routed_app(
    *,
    acquired: bool,
    acquires: list[str],
    chosen_session_id: str = "chosen-session",
    streamed: list[str] | None = None,
):
    streamed = [] if streamed is None else streamed
    app = _app_with_gym_middleware()

    @app.get("/uses-session")
    async def uses_session(request: Request) -> str:
        request.session["extra"] = "route-write"
        return request.session[SESSION_ID_KEY]

    @app.get("/refuses-session")
    async def refuses_session(request: Request) -> None:
        _ = request.session[SESSION_ID_KEY]
        request.session["extra"] = "partial-write"
        raise HTTPException(status_code=404, detail="no such seed")

    @app.get("/streams-session")
    async def streams_session(request: Request) -> StreamingResponse:
        _ = request.session[SESSION_ID_KEY]

        async def chunks() -> AsyncIterator[bytes]:
            streamed.append("chunk")
            yield b"chunk"

        return StreamingResponse(chunks())

    gym_app = app.build_middleware_stack()

    def acquire() -> bool:
        acquires.append("acquire")
        return acquired

    async def routed(scope, receive, send):
        await gym_app(
            {**scope, SESSION_ID_SCOPE_KEY: chosen_session_id, SESSION_ACQUIRE_SCOPE_KEY: acquire},
            receive,
            send,
        )

    return routed


def test_ownership_conflict_on_minted_session_hands_out_no_cookie() -> None:
    acquires: list[str] = []
    client = TestClient(_routed_app(acquired=False, acquires=acquires, chosen_session_id="other-worker-id"))

    response = client.get("/uses-session")

    assert response.status_code == 409
    assert response.json() == {"detail": "This session's ID is already owned by another worker. Retry it."}
    assert acquires == ["acquire"]
    assert "set-cookie" not in response.headers
    assert response.headers["vary"] == "Cookie"
    assert len(client.cookies) == 0


def test_ownership_conflict_on_existing_cookie_neither_mutates_nor_clears_cookie() -> None:
    acquires: list[str] = []
    acquire_results = iter([True, False])

    app = _app_with_gym_middleware()

    @app.get("/seed")
    async def seed(request: Request) -> str:
        return request.session[SESSION_ID_KEY]

    @app.get("/mutate")
    async def mutate(request: Request) -> str:
        request.session["dirty"] = "from-refused-worker"
        return request.session[SESSION_ID_KEY]

    gym_app = app.build_middleware_stack()

    def acquire() -> bool:
        acquires.append("acquire")
        return next(acquire_results)

    async def routed(scope, receive, send):
        await gym_app({**scope, SESSION_ACQUIRE_SCOPE_KEY: acquire}, receive, send)

    client = TestClient(routed)
    initial = client.get("/seed")
    assert initial.status_code == 200
    cookie_before = client.cookies["TestServer___test"]

    conflict = client.get("/mutate")

    assert conflict.status_code == 409
    assert "set-cookie" not in conflict.headers
    assert conflict.headers["vary"] == "Cookie"
    assert client.cookies["TestServer___test"] == cookie_before
    assert acquires == ["acquire", "acquire"]


def test_ownership_conflict_on_streaming_response_stops_before_streaming_without_cookie() -> None:
    acquires: list[str] = []
    streamed: list[str] = []
    response = TestClient(_routed_app(acquired=False, acquires=acquires, streamed=streamed)).get("/streams-session")

    assert response.status_code == 409
    assert streamed == []
    assert "set-cookie" not in response.headers
    assert acquires == ["acquire"]


@pytest.mark.parametrize("acquired", [True, False], ids=["unowned", "owned-by-other-worker"])
def test_failed_route_on_minted_session_does_not_acquire_ownership_or_hand_out_cookie(acquired: bool) -> None:
    acquires: list[str] = []
    response = TestClient(_routed_app(acquired=acquired, acquires=acquires)).get("/refuses-session")

    assert response.status_code == 404
    assert response.json() == {"detail": "no such seed"}
    assert "set-cookie" not in response.headers
    assert response.headers["vary"] == "Cookie"
    assert acquires == []


@pytest.mark.parametrize(
    ("second_acquired", "expected_status"),
    [(True, 404), (False, 409)],
    ids=["acquires-on-error", "conflicts-with-other-worker"],
)
def test_failed_route_on_existing_cookie_still_checks_ownership(second_acquired: bool, expected_status: int) -> None:
    acquires: list[str] = []
    acquire_results = iter([True, second_acquired])
    app = _app_with_gym_middleware()

    @app.get("/seed")
    async def seed(request: Request) -> str:
        return request.session[SESSION_ID_KEY]

    @app.get("/refuse")
    async def refuse(request: Request) -> None:
        _ = request.session[SESSION_ID_KEY]
        raise HTTPException(status_code=404, detail="missing")

    gym_app = app.build_middleware_stack()

    def acquire() -> bool:
        acquires.append("acquire")
        return next(acquire_results)

    async def routed(scope, receive, send):
        await gym_app({**scope, SESSION_ACQUIRE_SCOPE_KEY: acquire}, receive, send)

    client = TestClient(routed)
    assert client.get("/seed").status_code == 200
    cookie_before = client.cookies["TestServer___test"]

    response = client.get("/refuse")

    assert response.status_code == expected_status
    assert acquires == ["acquire", "acquire"]
    if expected_status == 409:
        assert "set-cookie" not in response.headers
        assert client.cookies["TestServer___test"] == cookie_before


def test_failed_route_on_single_worker_discards_extra_session_writes_for_minted_session() -> None:
    app = _app_with_gym_middleware()

    @app.get("/fail")
    async def fail(request: Request) -> None:
        _ = request.session[SESSION_ID_KEY]
        request.session["extra"] = "partial-write"
        raise HTTPException(status_code=400, detail="bad request")

    response = TestClient(app).get("/fail")

    assert response.status_code == 400
    assert "set-cookie" not in response.headers


class _StorePayload(BaseModel):
    value: int


class _TwoWorkerStateServer(SimpleResourcesServer):
    label: str = ""
    store: dict[str, int] = Field(default_factory=dict)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/store")(self.put)
        app.post("/take")(self.take)
        app.get("/refuse")(self.refuse)
        return app

    async def put(self, request: Request, body: _StorePayload) -> dict:
        self.store[request.session[SESSION_ID_KEY]] = body.value
        return {"worker": self.label, "session_id": request.session[SESSION_ID_KEY]}

    async def take(self, request: Request) -> dict:
        return {"worker": self.label, "value": self.store.get(request.session[SESSION_ID_KEY])}

    async def refuse(self, request: Request) -> None:
        _ = request.session[SESSION_ID_KEY]
        raise HTTPException(status_code=404, detail="missing")

    async def verify(self, request: Request) -> dict:
        return {"worker": self.label}


@pytest.fixture
def socket_dir() -> Iterator[str]:
    path = tempfile.mkdtemp(prefix="ng-sid-test-", dir="/tmp")
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _make_worker(label: str, socket_dir: str) -> tuple[_TwoWorkerStateServer, FastAPI, str]:
    config = BaseResourcesServerConfig(
        host="",
        port=0,
        entrypoint="",
        name="state",
        session_close_retry_window_seconds=300,
    )
    server = _TwoWorkerStateServer(config=config, server_client=MagicMock(spec=ServerClient), label=label)
    app = server.setup_webserver()
    routing_id = install_session_routing(
        app,
        socket_dir=socket_dir,
        session_cookie=server.get_session_cookie_name(),
        secret_key=server.get_session_secret(),
        **server.owned_session_routing(),
    )
    return server, app, routing_id


def test_two_workers_409_retry_does_not_hijack_other_workers_session(
    socket_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_a, app_a, routing_a = _make_worker("a", socket_dir)
    server_b, app_b, _ = _make_worker("b", socket_dir)
    with TestClient(app_a), TestClient(app_b) as client_b:
        assert app_a.state.nemo_gym_session_owners.acquire("taken-id") == routing_a
        server_a.store["taken-id"] = 100

        minted_ids = iter(["taken-id", "fresh-id"])
        monkeypatch.setattr("nemo_gym.server_runtime.request_handling.session_routing.uuid4", lambda: next(minted_ids))

        conflict = client_b.post("/store", json={"value": 999})
        assert conflict.status_code == 409
        assert "set-cookie" not in conflict.headers
        assert len(client_b.cookies) == 0

        # Retrying on the same HTTP client must create a fresh session rather than sending Worker A's cookie.
        retry = client_b.post("/store", json={"value": 200})
        assert retry.status_code == 200
        assert retry.json() == {"worker": "b", "session_id": "fresh-id"}
        assert server_a.store == {"taken-id": 100}
        assert server_b.store["fresh-id"] == 200


def test_two_workers_failed_request_without_cookie_leaves_no_owner_file_or_lifetime(socket_dir: str) -> None:
    _, app_a, _ = _make_worker("a", socket_dir)
    _, app_b, _ = _make_worker("b", socket_dir)
    with TestClient(app_a), TestClient(app_b) as client_b:
        response = client_b.get("/refuse")

        assert response.status_code == 404
        assert "set-cookie" not in response.headers
        owners_dir = os.path.join(socket_dir, SESSION_OWNERS_DIR)
        assert os.listdir(owners_dir) == []
        assert len(app_b.state.nemo_gym_resources_session_lifetimes) == 0
