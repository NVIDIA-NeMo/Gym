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
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.types import Message, Receive, Scope, Send

from nemo_gym.client.server_client import SESSION_ID_KEY, ServerClient
from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.web.api_models import (
    WebEvaluateResponse,
    WebSeedSessionResponse,
    WebSessionStatusResponse,
    WebStepResponse,
    WebVerifyRequest,
)
from nemo_gym.web.models import (
    WebArtifactRef,
    WebBenchmark,
    WebObservation,
    WebVerifierResult,
)
from nemo_gym.web.resource_config import WebResourcesServerConfig
from nemo_gym.web.resources_server import WebResourcesServer, _BearerAuthMiddleware, _error_response
from nemo_gym.web.session import (
    BenchmarkPreconditionError,
    CapacityUnavailableError,
    EvaluatorConfigurationError,
    EvaluatorInfrastructureError,
    SessionConflictError,
    SessionNotFoundError,
)


class FakeManager:
    def __init__(self) -> None:
        self.started = 0
        self.stopped = 0
        self.closed: list[str] = []
        self.calls: list[tuple[str, str]] = []
        self.failures: dict[str, Exception] = {}
        self.verifier_result = WebVerifierResult(reward=1.0, raw_score=0.75, task_success=True)

    def _record(self, method: str, session_id: str) -> None:
        self.calls.append((method, session_id))
        if method in self.failures:
            raise self.failures[method]

    async def start(self) -> None:
        self.started += 1

    async def stop(self) -> None:
        self.stopped += 1

    async def seed_session(self, session_id, body):
        self._record("seed_session", session_id)
        return WebSeedSessionResponse(
            session_id=session_id,
            task_id=body.task.task_id,
            status="ready",
            observation=WebObservation(url="https://example.test/start"),
            info={"seeded": True},
        )

    async def session_status(self, session_id):
        self._record("session_status", session_id)
        return WebSessionStatusResponse(
            session_id=session_id,
            task_id="7",
            benchmark="webarena",
            status="ready",
            created_at=1.0,
            last_access_at=2.0,
            site_lease_id="lease-1",
        )

    async def reset_session(self, session_id, body):
        self._record("reset_session", session_id)
        return WebSeedSessionResponse(
            session_id=session_id,
            task_id=body.task.task_id,
            status="ready",
            observation=WebObservation(url="https://example.test/reset"),
        )

    async def observe(self, session_id):
        self._record("observe", session_id)
        return WebObservation(url="https://example.test/observe")

    async def step(self, session_id, body):
        self._record("step", session_id)
        return WebStepResponse(
            operation_id=body.operation_id,
            observation=WebObservation(url="https://example.test/step"),
            execution_ok=True,
        )

    async def evaluate(self, session_id, final_answer=None):
        del final_answer
        self._record("evaluate", session_id)
        return WebEvaluateResponse(result=self.verifier_result)

    async def close_session(self, session_id):
        self._record("close_session", session_id)
        self.closed.append(session_id)
        return True

    async def recording_artifacts(self, session_id):
        self._record("recording_artifacts", session_id)
        return [
            WebArtifactRef(
                uri="file:///recording.webm",
                mime_type="video/webm",
                size_bytes=1,
                sha256="0" * 64,
            )
        ]

    async def health(self):
        if "health" in self.failures:
            raise self.failures["health"]
        return {"status": "ok", "sessions": 0}


def _config(**updates: Any) -> WebResourcesServerConfig:
    values = {
        "name": "web",
        "host": "localhost",
        "port": 8000,
        "entrypoint": "app.py",
        "domain": "agent",
    }
    values.update(updates)
    return WebResourcesServerConfig(**values)


def _server(manager: FakeManager, **config_updates: Any) -> WebResourcesServer:
    class TestWebResourcesServer(WebResourcesServer):
        def make_session_manager(self):
            return manager

    return TestWebResourcesServer(
        config=_config(**config_updates),
        server_client=MagicMock(spec=ServerClient),
    )


def _task_json(task_id: str = "7") -> dict[str, Any]:
    return {"benchmark": WebBenchmark.WEBARENA.value, "task_id": task_id}


def _verify_request() -> WebVerifyRequest:
    return WebVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="task"),
        response=NeMoGymResponse(
            id="response-1",
            created_at=1.0,
            model="test-model",
            object="response",
            output=[],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
        ),
        final_answer="done",
    )


def test_error_response_has_stable_machine_readable_shape() -> None:
    response = _error_response(status_code=503, detail="busy", error_kind="capacity", retryable=True)
    assert response.status_code == 503
    assert response.body == b'{"detail":"busy","error_kind":"capacity","retryable":true}'


def test_abstract_manager_factory_fails_explicitly() -> None:
    with pytest.raises(NotImplementedError):
        WebResourcesServer.make_session_manager(object())


def test_http_contract_routes_lifecycle_and_session_cookie() -> None:
    manager = FakeManager()
    app = _server(manager).setup_webserver()
    assert {
        "/seed_session",
        "/verify",
        "/healthz",
        "/session",
        "/reset",
        "/observe",
        "/step",
        "/evaluate",
        "/close",
    }.issubset({route.path for route in app.routes})

    with TestClient(app) as client:
        assert client.get("/healthz").json()["status"] == "ok"
        seed = client.post("/seed_session", json={"task": _task_json()})
        status = client.get("/session")
        observe = client.get("/observe")
        reset = client.post("/reset", json={"task": _task_json()})
        step = client.post(
            "/step",
            json={
                "operation_id": "operation-1",
                "action": {"name": "noop", "script": "noop()"},
            },
        )
        evaluate = client.post("/evaluate", json={"final_answer": "done"})
        close = client.post("/close")

    assert manager.started == 1
    assert manager.stopped == 1
    assert seed.status_code == status.status_code == observe.status_code == 200
    assert reset.status_code == step.status_code == evaluate.status_code == close.status_code == 200
    assert seed.json()["task_id"] == "7"
    assert observe.json()["url"].endswith("/observe")
    assert step.json()["operation_id"] == "operation-1"
    assert evaluate.json()["result"]["reward"] == 1.0
    assert close.json()["recording_artifacts"][0]["mime_type"] == "video/webm"
    session_ids = {session_id for _method, session_id in manager.calls}
    assert len(session_ids) == 1


def test_http_caller_identity_survives_lost_cookie_and_rejects_unauthorized_close(tmp_path) -> None:
    from tests.unit_tests.web.test_session_manager import _manager

    manager, backends = _manager(tmp_path)
    identity = {"_ng_session_id": "a" * 32, "_ng_session_close_token": "secret-capability-" * 3}
    with TestClient(_server(manager).setup_webserver()) as client:
        body = {"task": _task_json(), **identity}
        assert client.post("/seed_session", json=body).json()["session_id"] == identity["_ng_session_id"]
        assert client.get("/session").json()["session_id"] == identity["_ng_session_id"]
        client.cookies.clear()  # Simulate losing the response's Set-Cookie.
        assert client.post("/seed_session", json=body).status_code == 200
        assert len(backends) == 1
        changed = {**body, "task": _task_json("8")}
        assert client.post("/seed_session", json=changed).status_code == 409
        wrong_cookie = {**identity, "_ng_session_id": "b" * 32}
        assert client.post("/close", json=wrong_cookie).status_code == 409
        client.cookies.clear()
        wrong_token = {**identity, "_ng_session_close_token": "wrong-capability-" * 3}
        assert client.post("/close", json=wrong_token).status_code == 403
        assert client.post("/close", json=identity).json()["closed"] is True
        assert client.post("/close", json=identity).json()["closed"] is True
        assert client.post("/seed_session", json=body).status_code == 409
        assert backends[0].close_calls == 1


def test_http_close_failure_retains_handle_and_reports_retryable_cleanup(tmp_path) -> None:
    from tests.unit_tests.web.test_session_manager import FakeBrowserSessionProvider, _manager

    provider = FakeBrowserSessionProvider()
    manager, _ = _manager(tmp_path, browser_session_provider=provider)
    identity = {"_ng_session_id": "a" * 32, "_ng_session_close_token": "secret-capability-" * 3}
    with TestClient(_server(manager).setup_webserver()) as client:
        assert client.post("/seed_session", json={"task": _task_json(), **identity}).status_code == 200
        release = provider.release
        provider.release = AsyncMock(side_effect=RuntimeError("release failed"))
        response = client.post("/close", json=identity)
        assert response.status_code == 503
        assert response.json()["closed"] is False
        assert response.json()["failure_kind"] == "session_release_failed"
        assert client.get("/healthz").json()["cleanup_pending"] == 1
        provider.release = release
        assert client.post("/close", json=identity).json()["closed"] is True
        assert client.get("/healthz").json()["cleanup_pending"] == 0
        assert len(provider.released) == 1


def test_http_close_before_seed_and_invalid_capability_do_not_leak_or_resurrect() -> None:
    manager = FakeManager()
    identity = {"_ng_session_id": "a" * 32, "_ng_session_close_token": "secret-capability-" * 3}
    with TestClient(_server(manager).setup_webserver()) as client:
        assert client.post("/close", json=identity).status_code == 200
        assert client.post("/seed_session", json={"task": _task_json(), **identity}).status_code == 409
        invalid = {**identity, "_ng_session_close_token": "short-secret"}
        response = client.post("/close", json=invalid)
        assert response.status_code == 422
        assert "short-secret" not in response.text
        response = client.post("/close", json={"_ng_session_close_token": identity["_ng_session_close_token"]})
        assert response.status_code == 422
        assert identity["_ng_session_close_token"] not in response.text
        assert not any(method == "seed_session" for method, _sid in manager.calls)


def test_verify_cleanup_failure_does_not_overwrite_a_valid_policy_score() -> None:
    manager = FakeManager()
    manager.close_session = AsyncMock(return_value=False)
    with TestClient(_server(manager).setup_webserver()) as client:
        response = client.post("/verify", json=_verify_request().model_dump(mode="json"))
    assert response.status_code == 200
    result = response.json()
    assert result["reward"] == 1.0
    assert result["mask_sample"] is False
    assert result["failure_kind"] is None
    assert result["cleanup_failure_kind"] == "session_release_failed"


@pytest.mark.parametrize(
    ("method", "path", "body", "error", "status", "kind", "retryable"),
    [
        ("session_status", "/session", None, SessionNotFoundError("gone"), 404, "session_lost", True),
        (
            "reset_session",
            "/reset",
            {"task": _task_json()},
            SessionConflictError("busy"),
            409,
            "session_conflict",
            True,
        ),
        ("observe", "/observe", None, CapacityUnavailableError("full"), 503, "capacity_unavailable", True),
        (
            "step",
            "/step",
            {"operation_id": "op", "action": {"name": "noop", "script": "noop()"}},
            BenchmarkPreconditionError("bad task"),
            422,
            "benchmark_precondition",
            False,
        ),
        (
            "evaluate",
            "/evaluate",
            {},
            EvaluatorConfigurationError("judge missing"),
            422,
            "evaluator_configuration",
            False,
        ),
        (
            "observe",
            "/observe",
            None,
            EvaluatorInfrastructureError("judge down"),
            502,
            "evaluator_infrastructure",
            True,
        ),
        ("observe", "/observe", None, ValueError("invalid"), 400, "invalid_task", False),
    ],
)
def test_http_exception_handlers(
    method: str,
    path: str,
    body: dict[str, Any] | None,
    error: Exception,
    status: int,
    kind: str,
    retryable: bool,
) -> None:
    manager = FakeManager()
    manager.failures[method] = error
    with TestClient(_server(manager).setup_webserver(), raise_server_exceptions=False) as client:
        response = client.request("POST" if body is not None else "GET", path, json=body)

    assert response.status_code == status
    assert response.json()["error_kind"] == kind
    assert response.json()["retryable"] is retryable
    if isinstance(error, SessionNotFoundError):
        assert response.json()["detail"] == "unknown session: gone"
    else:
        assert response.json()["detail"] == str(error)


def test_bearer_auth_protects_stateful_routes_but_not_health(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_TEST_TOKEN", "expected-token")
    manager = FakeManager()
    app = _server(
        manager,
        require_auth=True,
        auth_token_env="WEB_TEST_TOKEN",
    ).setup_webserver()

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        for headers in ({}, {"Authorization": "Basic nope"}, {"Authorization": "Bearer wrong"}):
            response = client.get("/session", headers=headers)
            assert response.status_code == 401
            assert response.json() == {
                "detail": "invalid bearer token",
                "error_kind": "authentication_error",
                "retryable": False,
            }
        assert client.get("/session", headers={"Authorization": "bearer expected-token"}).status_code == 200


@pytest.mark.parametrize(
    ("path", "expected_status"),
    [("/", 404), ("/healthz", 200), ("/docs", 200), ("/openapi.json", 200), ("/redoc", 200)],
)
def test_bearer_auth_allows_public_paths_without_a_token(
    path: str, expected_status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WEB_TEST_TOKEN", "expected-token")
    app = _server(FakeManager(), require_auth=True, auth_token_env="WEB_TEST_TOKEN").setup_webserver()

    with TestClient(app) as client:
        assert client.get(path).status_code == expected_status


@pytest.mark.asyncio
@pytest.mark.parametrize("require_auth", [False, True])
async def test_bearer_auth_preserves_task_context_and_streamed_reply(
    require_auth: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WEB_TEST_TOKEN", "expected-token")
    caller_task = asyncio.current_task()
    state = ContextVar("bearer_test_state", default="before")
    observed_tasks = []
    messages: list[Message] = []

    async def application(scope: Scope, receive: Receive, send: Send) -> None:
        observed_tasks.append(asyncio.current_task())
        state.set("after")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"first", "more_body": True})
        await send({"type": "http.response.body", "body": b"last", "more_body": False})

    async def receive() -> Message:
        raise AssertionError("Bearer authentication must not consume the request body")

    async def send(message: Message) -> None:
        messages.append(message)

    scope: Scope = {
        "type": "http",
        "method": "GET",
        "path": "/session",
        "query_string": b"",
        "headers": [(b"authorization", b"Bearer expected-token" if require_auth else b"Basic ignored")],
    }
    middleware = _BearerAuthMiddleware(
        application, config=_config(require_auth=require_auth, auth_token_env="WEB_TEST_TOKEN")
    )
    await middleware(scope, receive, send)

    assert observed_tasks == [caller_task]
    assert state.get() == "after"
    assert messages == [
        {"type": "http.response.start", "status": 200, "headers": []},
        {"type": "http.response.body", "body": b"first", "more_body": True},
        {"type": "http.response.body", "body": b"last", "more_body": False},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope_type", ["websocket", "lifespan"])
async def test_bearer_auth_passes_non_http_scopes_to_the_application(scope_type: str) -> None:
    messages: list[Message] = []

    async def application(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "websocket.accept" if scope["type"] == "websocket" else "lifespan.startup.complete"})

    async def receive() -> Message:
        raise AssertionError("Bearer authentication must not consume non-HTTP messages")

    async def send(message: Message) -> None:
        messages.append(message)

    middleware = _BearerAuthMiddleware(application, config=_config(require_auth=True))
    await middleware({"type": scope_type}, receive, send)

    assert messages == [{"type": "websocket.accept" if scope_type == "websocket" else "lifespan.startup.complete"}]


def test_required_auth_token_is_checked_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WEB_MISSING_TOKEN", raising=False)
    app = _server(
        FakeManager(),
        require_auth=True,
        auth_token_env="WEB_MISSING_TOKEN",
    ).setup_webserver()

    with pytest.raises(RuntimeError, match="WEB_MISSING_TOKEN must be set"):
        with TestClient(app):
            pass


def test_session_id_requires_middleware_cookie() -> None:
    assert WebResourcesServer._session_id(SimpleNamespace(session={SESSION_ID_KEY: 123})) == "123"
    with pytest.raises(HTTPException, match="Gym session cookie is missing"):
        WebResourcesServer._session_id(SimpleNamespace(session={}))


@pytest.mark.asyncio
async def test_verify_maps_valid_invalid_and_infrastructure_results() -> None:
    manager = FakeManager()
    server = _server(manager)
    request = SimpleNamespace(session={SESSION_ID_KEY: "session-a"})
    body = _verify_request()

    valid = await server.verify(request, body)
    assert valid.reward == 1.0
    assert valid.raw_score == 0.75
    assert valid.task_success is True
    assert valid.mask_sample is False

    manager.verifier_result = WebVerifierResult(
        reward=1.0,
        raw_score=0.25,
        task_success=False,
        valid_sample=False,
        failure_kind="site_failure",
    )
    invalid = await server.verify(request, body)
    assert invalid.reward == 0.0
    assert invalid.mask_sample is True
    assert invalid.failure_kind == "site_failure"

    manager.failures["evaluate"] = RuntimeError("judge offline")
    failed = await server.verify(request, body)
    assert failed.reward == 0.0
    assert failed.raw_score == 0.0
    assert failed.task_success is False
    assert failed.mask_sample is True
    assert failed.failure_kind == "verifier_error"
    assert failed.failure_reason == "RuntimeError: judge offline"
    assert manager.closed == ["session-a", "session-a", "session-a"]


@pytest.mark.asyncio
async def test_verify_cleanup_failure_does_not_replace_successful_verdict() -> None:
    manager = FakeManager()
    manager.failures["close_session"] = RuntimeError("lease release failed")
    server = _server(manager)
    request = SimpleNamespace(session={SESSION_ID_KEY: "session-a"})

    result = await server.verify(request, _verify_request())

    assert result.reward == 1.0
    assert result.raw_score == 0.75
    assert result.task_success is True
    assert result.mask_sample is False
