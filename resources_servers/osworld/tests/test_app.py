# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from environment_servers.osworld_desktops.app import OSWorldWorkspaces
from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import FailureHeader, failure_report_for
from nemo_gym.server_runtime import ResourcesSessionConflictError
from resources_servers.osworld.config import OSWorldResourcesServerConfig
from resources_servers.osworld.models import OSWorldEvaluateResponse, OSWorldVerifyRequest
from resources_servers.osworld.session_manager import SessionConflictError, SessionNotFoundError


def test_health_is_public_and_session_routes_require_bearer_token(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TEST_OSWORLD_RESOURCES_TOKEN", "test-token")
    config = OSWorldResourcesServerConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="app.py",
        name="osworld",
        auth_token_env="TEST_OSWORLD_RESOURCES_TOKEN",
        require_auth=True,
        cache_dir=str(tmp_path / "cache"),
        state_dir=str(tmp_path / "state"),
        cleanup_orphans_on_start=False,
        discover_workers=False,
        workers=[
            {
                "name": "worker-a",
                "remote_host": "worker-a.example",
                "data_host": "10.0.0.8",
            }
        ],
    )
    server = OSWorldWorkspaces(
        config=config,
        server_client=MagicMock(spec=ServerClient),
    )
    manager = MagicMock()
    manager.start = AsyncMock()
    manager.stop = AsyncMock()
    manager.health = AsyncMock(
        return_value={
            "status": "ok",
            "deployment_id": "osworld-decoupled",
            "sessions": 0,
            "workers": [],
        }
    )
    server._manager = manager

    with TestClient(server.setup_webserver()) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        unauthorized = client.get("/session")
        assert unauthorized.status_code == 401
        assert unauthorized.json() == {"detail": "invalid bearer token"}

    manager.start.assert_awaited_once()
    manager.stop.assert_awaited_once()


def _verify_server(tmp_path, evaluate: AsyncMock) -> OSWorldWorkspaces:
    config = OSWorldResourcesServerConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="app.py",
        name="osworld",
        cache_dir=str(tmp_path / "cache"),
        state_dir=str(tmp_path / "state"),
        cleanup_orphans_on_start=False,
        discover_workers=False,
        workers=[{"name": "worker-a", "remote_host": "worker-a.example", "data_host": "10.0.0.8"}],
    )
    server = OSWorldWorkspaces(config=config, server_client=MagicMock(spec=ServerClient))
    server._manager = MagicMock(evaluate=evaluate, close_session=AsyncMock(return_value=True))
    return server


def _verify_request(**extra) -> OSWorldVerifyRequest:
    return OSWorldVerifyRequest(
        **extra,
        responses_create_params={"input": []},
        response={
            "id": "resp",
            "created_at": 0,
            "model": "test",
            "object": "response",
            "output": [],
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "tools": [],
        },
    )


async def test_a_scored_task_is_not_a_failure(tmp_path) -> None:
    server = _verify_server(tmp_path, AsyncMock(return_value=OSWorldEvaluateResponse(score=0.0)))

    result = await server.verify(SimpleNamespace(session={SESSION_ID_KEY: "s1"}), _verify_request())

    assert (result.reward, result.mask_sample, result.failure_kind, result.failure_reason) == (0.0, False, None, None)
    server._manager.close_session.assert_awaited_once_with("s1")


# The request accepts extra fields; one that already carries the failure fields still gets a masked result.
@pytest.mark.parametrize("extra", [{}, {"failure_kind": None, "failure_reason": None}])
async def test_a_failed_evaluation_is_masked_as_a_verifier_error(tmp_path, extra) -> None:
    server = _verify_server(tmp_path, AsyncMock(side_effect=RuntimeError("evaluator crashed")))

    result = await server.verify(SimpleNamespace(session={SESSION_ID_KEY: "s1"}), _verify_request(**extra))

    dumped = result.model_dump()
    assert (dumped["reward"], dumped["osworld_score"], dumped["mask_sample"]) == (0.0, 0.0, True)
    assert dumped["failure_kind"] == "verifier_error"
    assert dumped["failure_reason"] == "OSWorld evaluation raised RuntimeError"
    server._manager.close_session.assert_awaited_once_with("s1")


async def test_a_failed_evaluation_is_recorded_as_a_verifier_failure(tmp_path) -> None:
    server = _verify_server(tmp_path, AsyncMock(side_effect=RuntimeError("evaluator crashed")))

    with patch("environment_servers.osworld_desktops.app.observe_failure") as observed:
        await server.verify(SimpleNamespace(session={SESSION_ID_KEY: "s1"}), _verify_request())

    [failure] = [call.args[0] for call in observed.call_args_list]
    assert (failure.failure_kind, failure.operation, failure.stage) == ("verifier_error", "verify", "verification")
    assert failure.failure_reason == "OSWorld evaluation raised RuntimeError"
    assert failure.exception_type == "RuntimeError"
    assert isinstance(failure.__cause__, RuntimeError)


async def test_a_long_evaluation_error_is_not_copied_into_the_reason_or_the_event(tmp_path) -> None:
    marker = "private-response-body-marker"
    server = _verify_server(tmp_path, AsyncMock(side_effect=RuntimeError(marker + "x" * 5000)))

    with patch("environment_servers.osworld_desktops.app.observe_failure") as observed:
        result = await server.verify(SimpleNamespace(session={SESSION_ID_KEY: "s1"}), _verify_request())

    [failure] = [call.args[0] for call in observed.call_args_list]
    assert (result.reward, result.mask_sample, result.failure_kind) == (0.0, True, "verifier_error")
    assert result.failure_reason == failure.failure_reason == "OSWorld evaluation raised RuntimeError"
    # The cause stays linked; the selected diagnostics carry its type and no message.
    assert isinstance(failure.__cause__, RuntimeError)
    report = failure_report_for(failure)
    assert marker not in report.model_dump_json() and marker not in result.model_dump_json()
    assert report.events[failure.event_id].foreign_error.message == ""
    assert len(FailureHeader.encode(report)[FailureHeader.NAME]) < FailureHeader.MAX_BYTES
    server._manager.close_session.assert_awaited_once_with("s1")


# The request accepts extra fields; one that already carries the failure fields still gets a masked result.
@pytest.mark.parametrize("extra", [{}, {"failure_kind": None, "failure_reason": None}])
async def test_a_session_missing_at_verify_is_masked_as_lost(tmp_path, extra) -> None:
    server = _verify_server(tmp_path, AsyncMock(side_effect=SessionNotFoundError("s1")))

    result = await server.verify(SimpleNamespace(session={SESSION_ID_KEY: "s1"}), _verify_request(**extra))

    dumped = result.model_dump()
    assert (dumped["reward"], dumped["osworld_score"], dumped["mask_sample"]) == (0.0, 0.0, True)
    assert dumped["failure_kind"] == "session_lost"
    assert "s1" in dumped["failure_reason"]
    server._manager.close_session.assert_awaited_once_with("s1")


async def test_a_seed_conflict_raises_the_resources_session_conflict_error(tmp_path) -> None:
    server = _verify_server(tmp_path, AsyncMock())
    server._manager.seed_session = AsyncMock(side_effect=SessionConflictError("session s1 already owns task t1"))

    with pytest.raises(ResourcesSessionConflictError) as raised:
        await server.seed_session(SimpleNamespace(session={SESSION_ID_KEY: "s1"}), MagicMock())

    assert (raised.value.status_code, raised.value.detail) == (409, "session s1 already owns task t1")


def test_public_desktop_calls_keep_bearer_cookie_and_one_cleanup(tmp_path, monkeypatch) -> None:
    from omegaconf import OmegaConf

    from nemo_gym.config import GlobalConfigDictParser, get_first_server_config_dict
    from resources_servers.osworld.app import OSWorldResourcesServer
    from resources_servers.osworld.app import OSWorldResourcesServerConfig as InterfaceConfig

    monkeypatch.setenv("TEST_OSWORLD_RESOURCES_TOKEN", "fixture")
    cfg = OmegaConf.create(
        {
            "desktop": {
                "resources_servers": {
                    "osworld": {
                        "entrypoint": "app.py",
                        "host": "127.0.0.1",
                        "port": 8501,
                        "require_auth": True,
                        "auth_token_env": "TEST_OSWORLD_RESOURCES_TOKEN",
                        "cache_dir": str(tmp_path / "cache"),
                        "state_dir": str(tmp_path / "state"),
                        "cleanup_orphans_on_start": False,
                        "discover_workers": False,
                        "workers": [{"name": "fixture", "remote_host": "worker.invalid", "data_host": "127.0.0.1"}],
                    }
                }
            }
        }
    )
    GlobalConfigDictParser().place_workspace_servers(cfg)
    published = get_first_server_config_dict(cfg, "desktop")
    assert "workers" not in published
    name = published.workspace_environment.name
    settings = get_first_server_config_dict(cfg, name)
    owner = OSWorldWorkspaces(
        config=OSWorldResourcesServerConfig(name=name, port=8502, **settings),
        server_client=MagicMock(spec=ServerClient),
    )
    manager = MagicMock(
        start=AsyncMock(), stop=AsyncMock(), health=AsyncMock(return_value={"status": "ok"}), close_session=AsyncMock()
    )
    owner._manager = manager
    headers = {"Authorization": "Bearer fixture"}
    with TestClient(owner.setup_webserver()) as private:
        forwarded = []

        async def relay(*, server_name, method, url_path, data, cookies, headers, **options):
            assert server_name == name and options["_resend_after_disconnect"] is False
            forwarded.append((url_path, headers.get("authorization")))
            private.cookies.clear()
            reply = private.request(method, url_path, content=data, cookies=cookies, headers=headers)
            return SimpleNamespace(
                status=reply.status_code, headers=reply.headers, read=AsyncMock(return_value=reply.content)
            )

        transport = MagicMock(spec=ServerClient)
        transport.request = relay
        public = OSWorldResourcesServer(config=InterfaceConfig(name="desktop", **published), server_client=transport)
        with TestClient(public.setup_webserver()) as client:
            assert client.get("/healthz").json() == {"status": "ok"}
            assert client.get("/session").status_code == 401
            assert client.post("/close", headers={"Authorization": "Bearer wrong"}).status_code == 401
            assert client.get("/reverify_mode").status_code == 401
            assert client.post("/close", headers=headers).is_success
            assert client.post("/close", headers=headers).is_success
        assert forwarded == [("/healthz", None), ("/close", "Bearer fixture"), ("/close", "Bearer fixture")]
        sessions = [call.args[0] for call in manager.close_session.await_args_list]
        assert len(sessions) == 2 and sessions[0] == sessions[1]
    manager.stop.assert_awaited_once()
