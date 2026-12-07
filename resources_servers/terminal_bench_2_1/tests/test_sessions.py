# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientOSError, ServerDisconnectedError
from fastapi import HTTPException
from fastapi.testclient import TestClient

import nemo_gym.client.http_client
import resources_servers.terminal_bench_2_1.app as terminal_bench_app
from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesPrepareSandboxRequest,
    ResourcesSeedSessionRequest,
)
from nemo_gym.server_runtime.base_server import refuse_unsupported_num_workers
from resources_servers.terminal_bench_2_1.app import (
    TerminalBench21ResourcesServer,
    TerminalBench21ResourcesServerConfig,
    TerminalBench21VerifyRequest,
)


@pytest.fixture
def setup(tmp_path: Path, monkeypatch):
    task = tmp_path / "task"
    (task / "tests").mkdir(parents=True)
    (task / "tests/test.sh").write_text("exit 0\n")
    server = TerminalBench21ResourcesServer(
        config=TerminalBench21ResourcesServerConfig(host="", port=0, entrypoint="", name="tb21"),
        server_client=MagicMock(spec=ServerClient),
    )
    sandbox = SimpleNamespace(
        _handle=SimpleNamespace(sandbox_id="task-sandbox"),
        exec=AsyncMock(return_value=SimpleNamespace(stdout="/work/task\n", stderr="", return_code=0)),
        serialize=AsyncMock(return_value={"sandbox_id": "task-sandbox"}),
        download=AsyncMock(side_effect=lambda remote, local: Path(local).write_text("1")),
        stop=AsyncMock(),
    )

    sandbox.disconnect = AsyncMock()
    monkeypatch.setattr(terminal_bench_app, "borrow", AsyncMock(return_value=sandbox))
    server._upload_folder = AsyncMock()
    seed = ResourcesSeedSessionRequest(
        resources_session_id="resources-session",
        episode_id={"rollout_id": "rollout", "attempt": 0},
        task_id={"taskset": "tb21", "task_id": "0"},
        task_data={"task_name": "terminal-bench/regex-log", "docker_image": "task-image", "task_folder": str(task)},
    )
    request = SimpleNamespace(session={SESSION_ID_KEY: "cookie-session"})
    return server, sandbox, seed, request


def prepare_body(seed):
    return ResourcesPrepareSandboxRequest.model_validate(
        seed.model_dump(exclude={"responses_create_params"})
        | {
            "sandbox_access": {
                "connection": {"provider_config_ref": "sandbox", "descriptor": {"id": "tb"}},
                "workdir": "/work/task",
            }
        }
    )


def close_body(seed: ResourcesSeedSessionRequest) -> ResourcesCloseSessionRequest:
    return ResourcesCloseSessionRequest(resources_session_id=seed.resources_session_id, episode_id=seed.episode_id)


def verify_body(seed: ResourcesSeedSessionRequest) -> TerminalBench21VerifyRequest:
    return TerminalBench21VerifyRequest.model_validate(
        seed.task_data
        | {
            "responses_create_params": {"input": "Solve the task"},
            "response": {
                "output": [],
                "id": "response",
                "created_at": 0,
                "model": "model",
                "object": "response",
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
            },
        }
    )


@pytest.mark.parametrize("reward", [0, 1])
def test_resources_session_http_lifecycle_keeps_task_until_close(setup, reward: int) -> None:
    server, sandbox, seed, _ = setup
    sandbox.download.side_effect = lambda remote, local: Path(local).write_text(str(reward))
    with TestClient(server.setup_webserver()) as client:
        response = client.post("/seed_session", json=seed.model_dump(mode="json"))
        assert response.status_code == 200, response.text
        reply = response.json()
        assert reply["resources_session_id"] == seed.resources_session_id
        assert reply["sandbox_access"] is None and reply["verifier_mode"] == "shared"
        assert reply["sandbox_group"]["image"] == "task-image"
        assert reply["sandbox_group"]["prepare"] and reply["sandbox_group"]["use_image_workdir"]
        assert client.post("/prepare_sandbox", json=prepare_body(seed).model_dump(mode="json")).is_success
        assert client.cookies
        assert "task_folder" not in response.text
        server._upload_folder.assert_not_awaited()
        assert client.post("/seed_session", json=seed.model_dump(mode="json")).json() == response.json()
        result = client.post("/verify", json=verify_body(seed).model_dump(mode="json"))
        assert result.status_code == 200, result.text
        assert result.json()["reward"] == reward
        assert result.json()["evaluation_completed"] is True
        server._upload_folder.assert_awaited_once()
        assert server._upload_folder.await_args.args[2] == "/tests"
        sandbox.stop.assert_not_awaited()
        replay = client.post("/verify", json=verify_body(seed).model_dump(mode="json"))
        assert replay.status_code == 200
        assert replay.json() == result.json()
        server._upload_folder.assert_awaited_once()
        closed = client.post("/close_session", json=close_body(seed).model_dump(mode="json"))
        assert closed.status_code == 200
        assert closed.json() == {"resources_session_id": seed.resources_session_id}
        assert client.post("/close_session", json=close_body(seed).model_dump(mode="json")).json() == closed.json()
        assert client.post("/seed_session", json=seed.model_dump(mode="json")).status_code == 409
        assert client.post("/verify", json=verify_body(seed).model_dump(mode="json")).status_code == 409
    sandbox.stop.assert_not_awaited()
    assert not server._session_id_to_state


async def test_concurrent_seed_retries_create_only_one_sandbox(setup) -> None:
    server, sandbox, seed, request = setup
    results = await asyncio.gather(*(server.seed_session(request, seed) for _ in range(5)))
    assert all(result == results[0] for result in results)
    sandbox.serialize.assert_not_awaited()
    assert request.session[SESSION_ID_KEY] == seed.resources_session_id


@pytest.mark.parametrize("field", ["episode_id", "task_id", "task_data"])
async def test_seed_rejects_changed_request(setup, field: str) -> None:
    server, _, seed, request = setup
    await server.seed_session(request, seed)
    changed = seed.model_copy(deep=True)
    if field == "episode_id":
        changed.episode_id = changed.episode_id.model_copy(update={"rollout_id": "other"})
    elif field == "task_id":
        changed.task_id = changed.task_id.model_copy(update={"task_id": "other"})
    else:
        changed.task_data["docker_image"] = "other-image"
    with pytest.raises(HTTPException, match="different request"):
        await server.seed_session(request, changed)


async def test_close_fences_delayed_seed_and_checks_identity(setup) -> None:
    server, sandbox, seed, request = setup
    await server.close_resources_session(close_body(seed))
    with pytest.raises(HTTPException, match="already closed"):
        await server.seed_session(request, seed)
    wrong = close_body(seed)
    wrong.episode_id = wrong.episode_id.model_copy(update={"rollout_id": "other"})
    with pytest.raises(HTTPException, match="episode_id"):
        await server.close_resources_session(wrong)
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("disconnect", [ServerDisconnectedError, ClientOSError])
async def test_lost_verdict_response_replays_through_shared_http_retry(
    setup, monkeypatch: pytest.MonkeyPatch, disconnect: type[ServerDisconnectedError] | type[ClientOSError]
) -> None:
    server, sandbox, seed, _ = setup
    responses = []
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=seed.model_dump(mode="json")).status_code == 200

        assert client.post("/prepare_sandbox", json=prepare_body(seed).model_dump(mode="json")).is_success

        async def send(**kwargs):
            response = client.post("/verify", json=kwargs["json"])
            responses.append(response)
            if len(responses) == 1:
                assert response.status_code == 200
                raise disconnect("lost completed verdict")
            return response

        monkeypatch.setattr(
            "nemo_gym.client.http_client.get_global_aiohttp_client", lambda: SimpleNamespace(request=send)
        )
        response = await nemo_gym.client.http_client._request_with_retries(
            "POST",
            "http://testserver/verify",
            _internal=True,
            _max_connection_retries=2,
            json=verify_body(seed).model_dump(mode="json"),
        )
        assert [r.status_code for r in responses] == [200, 200]
        assert response.json() == responses[0].json()
        assert response.json()["reward"] == 1
        server._upload_folder.assert_awaited_once()
        sandbox.download.assert_awaited_once()
        sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("field", ["response", "responses_create_params", "docker_image"])
async def test_completed_verification_rejects_changed_request(setup, field: str) -> None:
    server, sandbox, seed, request = setup
    await server.seed_session(request, seed)
    await server.prepare_sandbox(prepare_body(seed))
    body = verify_body(seed)
    original = body.model_copy(deep=True)
    result = await server.verify(request, body)
    if field == "response":
        body.response.id = "other-response"
    elif field == "responses_create_params":
        body.responses_create_params.input = "different input"
    else:
        body.docker_image = "different image"
    with pytest.raises(HTTPException, match="does not match") as error:
        await server.verify(request, body)
    assert error.value.status_code == 409
    # Neither caller mutation of the first request nor of its result changes the cache.
    result.reward = 0
    result.response.id = "mutated returned response"
    replay = await server.verify(request, original)
    assert replay.reward == 1
    assert replay.response.id == original.response.id
    server._upload_folder.assert_awaited_once()
    sandbox.download.assert_awaited_once()


async def test_concurrent_verification_replays_only_after_first_finishes(setup) -> None:
    server, sandbox, seed, request = setup
    await server.seed_session(request, seed)
    await server.prepare_sandbox(prepare_body(seed))
    entered, release = asyncio.Event(), asyncio.Event()

    async def upload(*args):
        entered.set()
        await release.wait()

    server._upload_folder.side_effect = upload
    first = asyncio.create_task(server.verify(request, verify_body(seed)))
    await entered.wait()
    second = asyncio.create_task(server.verify(request, verify_body(seed)))
    await asyncio.sleep(0)
    assert not second.done()
    release.set()
    results = await asyncio.gather(first, second)
    assert results[0] == results[1]
    assert results[0].reward == 1
    server._upload_folder.assert_awaited_once()
    sandbox.download.assert_awaited_once()


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_interrupted_verification_requires_retrying_episode(
    setup, failure: type[RuntimeError] | type[asyncio.CancelledError]
) -> None:
    server, _, seed, request = setup
    await server.seed_session(request, seed)
    server._verify = AsyncMock(side_effect=failure("verification interrupted"))
    with pytest.raises(failure):
        await server.verify(request, verify_body(seed))
    with pytest.raises(HTTPException, match="retry the episode") as error:
        await server.verify(request, verify_body(seed))
    assert error.value.status_code == 503
    server._verify.assert_awaited_once()
    await server.close_resources_session(close_body(seed))
    record = server._session_id_to_state[seed.resources_session_id]
    assert record.closing and record.request is None
    assert record.verification_request is None


async def test_verify_rejects_different_task_without_consuming_session(setup) -> None:
    server, sandbox, seed, request = setup
    await server.seed_session(request, seed)
    await server.prepare_sandbox(prepare_body(seed))
    changed = verify_body(seed).model_copy(update={"docker_image": "other-image"})
    with pytest.raises(HTTPException, match="does not match"):
        await server.verify(request, changed)
    server._upload_folder.assert_not_awaited()
    result = await server.verify(request, verify_body(seed))
    assert result.reward == 1
    sandbox.stop.assert_not_awaited()


def test_several_workers_are_allowed(setup) -> None:
    """Session routing sends a seed and close by resources_session_id to the worker that holds the sandbox."""
    server, _, _, _ = setup
    refuse_unsupported_num_workers(
        TerminalBench21ResourcesServer(
            config=server.config.model_copy(update={"num_workers": 2}), server_client=server.server_client
        )
    )


@pytest.mark.parametrize("invalid_image", [None, 42])
def test_resources_seed_invalid_task_data_returns_422_without_allocating(setup, invalid_image: int | None) -> None:
    server, sandbox, seed, _ = setup
    body = seed.model_dump(mode="json")
    if invalid_image is None:
        body["task_data"].pop("docker_image")
    else:
        body["task_data"]["docker_image"] = invalid_image
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        response = client.post("/seed_session", json=body)
        assert response.status_code == 422, response.text
        assert response.json()["detail"][0]["loc"] == ["docker_image"]
        assert not server._session_id_to_state
        assert client.post("/seed_session", json=seed.model_dump(mode="json")).status_code == 200
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("mode", ["resources", "golden"])
@pytest.mark.parametrize("phase", ["upload", "execute", "download"])
async def test_verification_cancellation_propagates_and_preserves_cleanup(setup, mode: str, phase: str) -> None:
    server, sandbox, seed, request = setup
    server.config.is_verifying_golden_patch = mode == "golden"
    await server.seed_session(request, seed)
    await server.prepare_sandbox(prepare_body(seed))
    entered = asyncio.Event()

    async def blocked(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    if phase == "upload":
        server._upload_folder.side_effect = blocked
    elif phase == "download":
        sandbox.download.side_effect = blocked
    else:

        async def execute(command, **kwargs):
            if command == "bash /tests/test.sh":
                await blocked()
            return sandbox.exec.return_value

        sandbox.exec.side_effect = execute

    pending = asyncio.create_task(server.verify(request, verify_body(seed)))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    if mode == "resources":
        state = server._session_id_to_state[seed.resources_session_id]
        assert state.verification_request is not None
        assert state.verification_response is None
        calls = (server._upload_folder.await_count, sandbox.exec.await_count, sandbox.download.await_count)
        with pytest.raises(HTTPException, match="retry the episode") as error:
            await server.verify(request, verify_body(seed))
        assert error.value.status_code == 503
        assert calls == (server._upload_folder.await_count, sandbox.exec.await_count, sandbox.download.await_count)
        sandbox.stop.assert_not_awaited()
        await server.close_resources_session(close_body(seed))
    sandbox.stop.assert_not_awaited()


async def test_completed_close_records_expire_without_retry_renewal(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    server, sandbox, seed, request = setup
    now = 100.0
    monkeypatch.setattr(terminal_bench_app, "monotonic", lambda: now)
    await server.seed_session(request, seed)
    await server.close_resources_session(close_body(seed))
    record = server._session_id_to_state[seed.resources_session_id]
    assert record.expires_at == 400
    assert record.request is None and record.response is None
    now = 200
    await server.close_resources_session(close_body(seed))
    assert record.expires_at == 400
    with pytest.raises(HTTPException, match="already closed"):
        await server.seed_session(request, seed)
    now = 401
    other = close_body(seed).model_copy(update={"resources_session_id": "other"})
    await server.close_resources_session(other)
    assert seed.resources_session_id not in server._session_id_to_state
    assert seed.resources_session_id not in server._fenced_session_records
    with pytest.raises(HTTPException, match="unknown or closed"):
        await server.verify(request, verify_body(seed))
    sandbox.stop.assert_not_awaited()


async def test_expired_record_waiter_joins_replacement_lock(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    server, _, seed, request = setup
    now = 0.0
    monkeypatch.setattr(terminal_bench_app, "monotonic", lambda: now)
    await server.close_resources_session(close_body(seed))
    old = server._session_id_to_state[seed.resources_session_id]
    await old.lock.acquire()
    waiting = asyncio.create_task(server.seed_session(request, seed))
    try:
        try:
            await asyncio.sleep(0)
            assert not waiting.done()
            now = 301
            current = await asyncio.wait_for(server.seed_session(request, seed), timeout=5)
        finally:
            old.lock.release()
        assert await asyncio.wait_for(waiting, timeout=5) == current
        assert server._session_id_to_state[seed.resources_session_id] is not old
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        await server.close_resources_session(close_body(seed))


async def test_prepare_retries_failed_setup_and_refuses_another_workspace(setup):
    server, sandbox, seed, request = setup
    await server.seed_session(request, seed)
    grant = prepare_body(seed)
    sandbox.exec.side_effect = RuntimeError("provider unavailable")
    with pytest.raises(RuntimeError, match="provider unavailable"):
        await server.prepare_sandbox(grant)
    sandbox.exec.side_effect = None
    await server.prepare_sandbox(grant)
    count = sandbox.exec.await_count
    await server.prepare_sandbox(grant)
    assert sandbox.exec.await_count == count
    changed = grant.model_copy(deep=True)
    changed.sandbox_access.connection.descriptor["id"] = "another"
    with pytest.raises(HTTPException, match="another workspace"):
        await server.prepare_sandbox(changed)
    sandbox.stop.assert_not_awaited()
