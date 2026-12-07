# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed SWE-bench sessions preserve task ownership across retries and teardown."""

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import anyio
import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import SESSION_EXPIRED, SESSION_LOST, EpisodeId, TaskId
from nemo_gym.sandbox import SandboxExecResult
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.testing import FakeSandboxProvider, fake_sandbox
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesPrepareSandboxRequest,
    ResourcesSeedSessionRequest,
    ResourcesSessionConflictError,
)
from resources_servers.swebench import app as mod
from resources_servers.swebench.tests.grading_client import connect_patch_grader
from resources_servers.swebench.tests.test_app import VERIFY_BODY


PATCH = "diff --git a/chart.js b/chart.js\n--- a/chart.js\n+++ b/chart.js\n@@ -1 +1 @@\n-bug\n+fixed\n"


def _sandbox(provider: FakeSandboxProvider | None = None) -> AsyncSandbox:
    sandbox = fake_sandbox("task-box", provider=provider)

    async def execute(command, **kwargs):
        output = "/testbed\n" if command == "pwd" else "seed-head\n" if command == "git rev-parse HEAD" else PATCH
        return SandboxExecResult(return_code=0, stdout=output, stderr="")

    sandbox.exec = AsyncMock(side_effect=execute)
    sandbox.upload = AsyncMock()
    sandbox.serialize = AsyncMock(return_value={"sandbox_id": "task-box", "provider": "test-provider"})
    return sandbox


def _seed(*, session_id: str = "session", task_id: str = "caller-row-0") -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id="rollout", attempt=0),
        task_id=TaskId(taskset="swebench:multimodal", task_id=task_id),
        task_data=mod.SWEBenchInstanceRequest.model_validate(VERIFY_BODY).model_dump(),
    )


def _request(session_id: str = "session") -> SimpleNamespace:
    return SimpleNamespace(session={SESSION_ID_KEY: session_id})


def _close(session_id: str = "session") -> ResourcesCloseSessionRequest:
    return ResourcesCloseSessionRequest(resources_session_id=session_id, episode_id=_seed().episode_id)


def _prepare(seed: ResourcesSeedSessionRequest) -> ResourcesPrepareSandboxRequest:
    return ResourcesPrepareSandboxRequest(
        **seed.model_dump(exclude={"responses_create_params"}),
        sandbox_access={
            "connection": {"provider_config_ref": "owner", "descriptor": {"sandbox_id": "actor"}},
            "workdir": "/testbed",
        },
    )


async def _prepare_task(server, seed=None):
    seed = seed or _seed()
    await server.seed_session(_request(), seed)
    await server.prepare_sandbox(_prepare(seed))


@pytest.fixture
def session_server(monkeypatch: pytest.MonkeyPatch):
    server = mod.SwebenchResourcesServer(
        config=mod.SwebenchResourcesServerConfig(
            host="localhost",
            port=8000,
            name="swebench",
            entrypoint="app.py",
            num_workers=1,
            session_ttl_s=18000,
            apply_anti_cheating=False,
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    task, verifier = _sandbox(), _sandbox()
    server._make_test_spec = MagicMock(
        return_value=SimpleNamespace(
            repo="repo", base_commit="base", instance_id="task", instance_image_key="example/task"
        )
    )

    task.disconnect = AsyncMock()
    monkeypatch.setattr(mod, "borrow", AsyncMock(return_value=task))
    server._prepare_image = AsyncMock()

    def workspace():
        return _sandbox(provider=verifier.provider) if verifier.provider.closed else verifier

    private_grader = connect_patch_grader(server, workspace)
    private_grader._make_test_spec = server._make_test_spec
    private_grader._prepare_image = AsyncMock()
    grader = AsyncMock(return_value={"completed": True, "resolved": True})
    monkeypatch.setattr(mod, "run_instance", grader)
    return server, task, verifier, grader


async def test_environment_task_preparation_reuses_the_grant_and_disconnects_after_capture(
    session_server, monkeypatch
):
    server, sandbox, _, _ = session_server
    server._make_test_spec.return_value.instance_image_key = "example/task"
    server._prepare_image = AsyncMock()
    sandbox.disconnect = AsyncMock()
    monkeypatch.setattr(mod, "borrow", AsyncMock(return_value=sandbox))
    seed = _seed()
    response = await server.seed_session(_request(), seed)
    assert response.sandbox_access is None and response.sandbox_group.image == "example/task"
    assert response.sandbox_group.prepare and not response.sandbox_group.verifier_only
    prepare = _prepare(seed)
    with pytest.raises(mod.ResourcesSessionConflictError, match="restore state"):
        await server.prepare_sandbox(prepare.model_copy(update={"restored": True}))
    await server.prepare_sandbox(prepare)
    await server.prepare_sandbox(prepare)
    server._prepare_image.assert_awaited_once()
    result = await server.verify(_request(), mod.SWEBenchVerifyRequest.model_validate(VERIFY_BODY))
    assert result.model_patch == PATCH and result.reward == 1
    sandbox.disconnect.assert_awaited_once()
    sandbox.provider.on_close.assert_not_awaited()
    assert mod.borrow.await_count == 1


def test_episode_seed_over_http_reuses_sandbox_and_accepts_caller_assigned_task_id(session_server):
    server, task, _, _ = session_server
    with TestClient(server.setup_webserver()) as client:
        body = _seed().model_dump(mode="json")
        first = client.post("/seed_session", json=body)
        assert first.status_code == 200, first.text
        assert first.json()["resources_session_id"] == "session"
        assert first.json().get("sandbox_access") is None
        assert first.json()["sandbox_group"]["image"] == "example/task"
        assert client.post("/prepare_sandbox", json=_prepare(_seed()).model_dump(mode="json")).is_success
        assert client.post("/seed_session", json=body).json() == first.json()
        mod.borrow.assert_awaited_once()
        task.serialize.assert_not_awaited()
        # A lost seed reply may leave the Environment Server without its cookie.
        client.cookies.clear()
        closed = client.post("/close_session", json=_close().model_dump(mode="json"))
        assert closed.status_code == 200, closed.text
        assert client.post("/close_session", json=_close().model_dump(mode="json")).json() == closed.json()
        assert client.post("/seed_session", json=body).status_code == 409
    task.disconnect.assert_awaited_once()


def test_cookie_close_cannot_bypass_explicit_episode_identity(session_server):
    server, task, _, _ = session_server
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=_seed().model_dump(mode="json")).status_code == 200
        assert client.post("/prepare_sandbox", json=_prepare(_seed()).model_dump(mode="json")).is_success
        assert client.post("/close_session", json={}).status_code == 409
        assert client.post("/close_session", json={"resources_session_id": "session"}).status_code == 422
        assert client.post("/close_session", json={"unrelated": True}).status_code == 422
        task.disconnect.assert_not_awaited()
        owner_cookies = dict(client.cookies)
        assert client.post("/close_session", json=_close().model_dump(mode="json")).status_code == 200
        client.cookies.update(owner_cookies)
        assert client.post("/close_session", json={}).status_code == 409
    task.disconnect.assert_awaited_once()


@pytest.mark.parametrize("field", ["episode_id", "task_id", "task_data"])
def test_conflicting_http_seed_does_not_replace_existing_session(session_server, field):
    server, task, _, _ = session_server
    with TestClient(server.setup_webserver()) as client:
        body = _seed().model_dump(mode="json")
        assert client.post("/seed_session", json=body).status_code == 200
        assert client.post("/prepare_sandbox", json=_prepare(_seed()).model_dump(mode="json")).is_success
        changed = deepcopy(body)
        if field == "episode_id":
            changed[field]["rollout_id"] = "other"
        elif field == "task_id":
            changed[field]["task_id"] = "other"
        else:
            changed[field]["problem_statement"] = "different task"
        assert client.post("/seed_session", json=changed).status_code == 409
        assert client.post("/seed_session", json=body).status_code == 200
        assert client.post("/close_session", json=_close().model_dump(mode="json")).status_code == 200
    mod.borrow.assert_awaited_once()
    task.disconnect.assert_awaited_once()


def test_invalid_task_is_rejected_before_creating_sandbox(session_server):
    server, _, _, _ = session_server
    with TestClient(server.setup_webserver()) as client:
        body = _seed().model_dump(mode="json")
        body["task_data"] = {}
        assert client.post("/seed_session", json=body).status_code == 422
    mod.borrow.assert_not_awaited()


@pytest.mark.parametrize("session_state", ["never_seeded", "closed", "lost"])
def test_http_verify_masks_unavailable_session_without_creating_sandbox(session_server, session_state):
    server, _, _, grader = session_server
    with TestClient(server.setup_webserver()) as client:
        if session_state != "never_seeded":
            assert client.post("/seed_session", json=_seed().model_dump(mode="json")).status_code == 200
            if session_state == "closed":
                cookies = dict(client.cookies)
                assert client.post("/close_session", json=_close().model_dump(mode="json")).status_code == 200
                # Reuse the original cookie to exercise the retained closed-session fence.
                client.cookies.clear()
                client.cookies.update(cookies)
            else:
                assert client.post("/prepare_sandbox", json=_prepare(_seed()).model_dump(mode="json")).is_success
                server._session_id_to_sandbox.pop("session")
        mod.borrow.reset_mock()
        server._make_test_spec.reset_mock()
        response = client.post("/verify", json=VERIFY_BODY)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["mask_sample"] is True
        assert result["failure_kind"] == SESSION_LOST
        assert result["reward"] == 0.0
        assert result["evaluation_completed"] is False
        assert result["resolved"] is False
        assert result["model_patch"] is None
        assert result["model_patch_sha256"] is None
        assert result["eval_sandbox_start_time_taken"] == 0.0
        if session_state == "closed":
            assert "closed" in result["failure_reason"]
        server._make_test_spec.assert_not_called()
        mod.borrow.assert_not_awaited()
        grader.assert_not_awaited()


def test_reference_grade_requires_a_workspace_from_the_environment(session_server):
    server, _, _, grader = session_server
    server.config.is_verifying_golden_patch = True
    with TestClient(server.setup_webserver()) as client:
        response = client.post("/verify", json=VERIFY_BODY)
    assert response.status_code == 409
    assert "prepared environment workspace" in response.json()["detail"]
    grader.assert_not_awaited()
    mod.borrow.assert_not_awaited()


async def test_unknown_close_fences_late_seed_and_rejects_another_episode(session_server):
    server, _, _, _ = session_server
    await server.close_resources_session(_request(), _close())
    with pytest.raises(ResourcesSessionConflictError, match="closed"):
        await server.seed_session(_request(), _seed())
    with pytest.raises(ResourcesSessionConflictError, match="episode_id"):
        await server.close_resources_session(
            _request(),
            _close().model_copy(update={"episode_id": EpisodeId(rollout_id="other", attempt=0)}),
        )
    mod.borrow.assert_not_awaited()


@pytest.mark.parametrize(
    "pwd_result",
    [
        SandboxExecResult(return_code=1, stdout="/testbed", stderr=""),
        SandboxExecResult(return_code=0, stdout="/testbed", stderr="", error_type="timeout"),
        SandboxExecResult(return_code=0, stdout="relative/path", stderr=""),
    ],
)
async def test_invalid_workdir_stops_task_before_handoff(session_server, pwd_result):
    server, task, _, _ = session_server
    task.exec.side_effect = None
    task.exec.return_value = pwd_result
    with pytest.raises(RuntimeError, match="workdir"):
        await _prepare_task(server)
    task.disconnect.assert_awaited_once()
    task.serialize.assert_not_awaited()
    assert not server._session_id_to_sandbox


async def test_close_failure_keeps_session_and_does_not_fence(session_server):
    server, task, _, _ = session_server
    await _prepare_task(server)
    task.disconnect.side_effect = [RuntimeError("stop failed"), None]
    with pytest.raises(RuntimeError, match="stop failed"):
        await server.close_resources_session(_request(), _close())
    assert server._task_session_fences.get("session") is None
    assert server._session_id_to_sandbox["session"] is task
    await server.close_resources_session(_request(), _close())
    assert server._task_session_fences.get("session") == _seed().episode_id


async def test_close_cleanup_survives_anyio_cancellation(session_server):
    server, task, _, _ = session_server
    await _prepare_task(server)
    stopped = False

    async def stop():
        nonlocal stopped
        await anyio.sleep(0)
        stopped = True

    task.disconnect.side_effect = stop
    with anyio.CancelScope() as scope:
        scope.cancel()
        # The caller has already acquired ownership of cleanup; cancellation must not interrupt provider stop.
        await server._stop_task_sandbox("session")
    assert stopped
    assert not server._session_id_to_sandbox


async def test_verification_retry_reuses_patch_after_task_stop_failure(session_server):
    server, task, verifier, grader = session_server
    await _prepare_task(server)
    body = mod.SWEBenchVerifyRequest.model_validate(VERIFY_BODY)
    task.disconnect.side_effect = [RuntimeError("stop failed"), None]
    with pytest.raises(RuntimeError, match="stop failed"):
        await server.verify(_request(), body)
    assert server._task_sessions["session"].capture == PATCH
    grader.assert_not_awaited()
    extraction_calls = task.exec.await_count
    result = await server.verify(_request(), body)
    assert result.reward == 1 and result.model_patch == PATCH
    assert grader.await_args.kwargs["pred"]["model_patch"] == PATCH
    assert task.exec.await_count == extraction_calls
    assert "session" not in server._session_id_to_sandbox
    assert await server.verify(_request(), body) == result
    grader.assert_awaited_once()
    verifier.provider.on_close.assert_awaited_once()
    await server.close_resources_session(_request(), _close())
    assert not server._task_sessions


async def test_verification_rejects_changed_task_and_reseed(session_server):
    server, _, _, grader = session_server
    await _prepare_task(server)
    body = mod.SWEBenchVerifyRequest.model_validate(VERIFY_BODY)
    with pytest.raises(ResourcesSessionConflictError, match="task"):
        await server.verify(_request(), body.model_copy(update={"instance_id": "other"}))
    await server.verify(_request(), body)
    with pytest.raises(ResourcesSessionConflictError, match="verification"):
        await _prepare_task(server)
    with pytest.raises(ResourcesSessionConflictError, match="input"):
        await server.verify(
            _request(),
            body.model_copy(
                update={"responses_create_params": body.responses_create_params.model_copy(update={"input": "other"})}
            ),
        )
    grader.assert_awaited_once()
    await server.close_resources_session(_request(), _close())


async def test_verifier_failure_releases_verifier_and_can_retry_saved_patch(session_server):
    server, task, verifier, grader = session_server
    await _prepare_task(server)
    grader.side_effect = [RuntimeError("grading transport failed"), {"completed": True, "resolved": True}]
    body = mod.SWEBenchVerifyRequest.model_validate(VERIFY_BODY)
    with pytest.raises(RuntimeError, match="grading transport"):
        await server.verify(_request(), body)
    assert server._task_sessions["session"].capture == PATCH
    assert "session" not in server._verifier_sandboxes
    assert (await server.verify(_request(), body)).model_patch == PATCH
    task.disconnect.assert_awaited_once()
    assert verifier.provider.on_close.await_count == 2
    await server.close_resources_session(_request(), _close())


async def test_close_waits_for_the_grading_episode_to_release_its_workspace(session_server):
    server, _, verifier, grader = session_server
    await _prepare_task(server)
    started = asyncio.Event()
    finish = asyncio.Event()

    async def grade(**kwargs):
        started.set()
        await finish.wait()
        return {"completed": True, "resolved": True}

    grader.side_effect = grade
    async with asyncio.timeout(2):
        verification = asyncio.create_task(
            server.verify(_request(), mod.SWEBenchVerifyRequest.model_validate(VERIFY_BODY))
        )
        await started.wait()
        close = asyncio.create_task(server.close_resources_session(_request(), _close()))
        await asyncio.sleep(0)
        assert not close.done()
        finish.set()
        assert (await verification).reward == 1
        await close
    verifier.provider.on_close.assert_awaited_once()
    assert not server._task_sessions


async def test_shutdown_stops_abandoned_task_and_retains_failure(session_server):
    server, task, _, _ = session_server
    await _prepare_task(server)
    task.disconnect.side_effect = [RuntimeError("shutdown stop failed"), None]
    await server.shutdown()
    assert server._session_id_to_sandbox["session"] is task
    await server.shutdown()
    assert not server._session_id_to_sandbox
    assert not server._task_sessions


def _extraction_result(task: MagicMock, result: SandboxExecResult) -> None:
    """Make the patch-extraction command (neither `pwd` nor `git rev-parse HEAD`) return ``result``."""
    execute = task.exec.side_effect

    async def with_extraction(command, **kwargs):
        if command in ("pwd", "git rev-parse HEAD"):
            return await execute(command, **kwargs)
        return result

    task.exec.side_effect = with_extraction


@pytest.mark.parametrize(
    "rev_parse",
    [
        SandboxExecResult(return_code=0, stdout="seed-head\n", stderr=""),
        SandboxExecResult(return_code=128, stdout="", stderr="fatal: not a git repository"),
        SandboxExecResult(return_code=0, stdout="\n", stderr=""),
    ],
    ids=["seed-head", "git-unavailable", "empty-head"],
)
async def test_patch_is_diffed_against_the_seed_head_in_the_agent_workdir(session_server, rev_parse):
    server, task, _, _ = session_server
    execute = task.exec.side_effect

    async def exec_with_rev_parse(command, **kwargs):
        return rev_parse if command == "git rev-parse HEAD" else await execute(command, **kwargs)

    task.exec.side_effect = exec_with_rev_parse
    await _prepare_task(server)
    await server.verify(_request(), mod.SWEBenchVerifyRequest.model_validate(VERIFY_BODY))
    command = task.exec.await_args_list[-1].args[0]
    expected_base = "seed-head" if rev_parse.stdout.strip() else "base"  # falls back to the task's base commit
    assert command.startswith("cd /testbed && git add -u ")
    assert command.endswith(f"cd /testbed && git --no-pager diff --cached {expected_base}")


async def test_seed_head_is_recorded_after_the_anti_cheat_scrub(session_server):
    server, task, _, _ = session_server
    server.config.apply_anti_cheating = True
    await _prepare_task(server)
    commands = [call.args[0] for call in task.exec.await_args_list]
    assert commands == [
        "pwd",
        "git reset --hard && WORKING_DIRECTORY=/testbed bash anti_cheat_setup.sh && rm anti_cheat_setup.sh",
        "git rev-parse HEAD",
    ]
    assert task.upload.await_args.args[1] == "/testbed/anti_cheat_setup.sh"


def test_agent_run_seed_cannot_replace_an_episode_session(session_server):
    server, task, _, _ = session_server
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=_seed().model_dump(mode="json")).status_code == 200
        flat = client.post("/seed_session", json=_seed().task_data)
        assert flat.status_code == 422, flat.text
        assert client.post("/prepare_sandbox", json=_prepare(_seed()).model_dump(mode="json")).is_success
        task.disconnect.assert_not_awaited()
        assert client.post("/close_session", json=_close().model_dump(mode="json")).status_code == 200
        assert not server._session_id_to_seed_head
    task.disconnect.assert_awaited_once()


def test_http_verify_after_expiry_is_masked_as_expired(session_server, monkeypatch: pytest.MonkeyPatch):
    server, task, _, grader = session_server
    clock = [1000.0]
    monkeypatch.setattr(mod, "monotonic", lambda: clock[0])
    monkeypatch.setattr("resources_servers.swebench.sandbox_sessions.monotonic", lambda: clock[0])
    monkeypatch.setattr("nemo_gym.server_runtime.base_resources_server.monotonic", lambda: clock[0])
    with TestClient(server.setup_webserver()) as client:
        assert client.post("/seed_session", json=_seed().model_dump(mode="json")).status_code == 200
        assert client.post("/prepare_sandbox", json=_prepare(_seed()).model_dump(mode="json")).is_success
        cookies = dict(client.cookies)
        clock[0] += 18000 + 1  # the fixture's sandbox_config.ttl_s
        # The next session call closes the abandoned one.
        assert client.post("/seed_session", json=_seed(session_id="next").model_dump(mode="json")).status_code == 200
        task.disconnect.assert_awaited_once()
        client.cookies.clear()
        client.cookies.update(cookies)
        mod.borrow.reset_mock()
        response = client.post("/verify", json=VERIFY_BODY)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["mask_sample"] is True and result["failure_kind"] == SESSION_EXPIRED
        assert result["reward"] == 0.0 and result["evaluation_completed"] is False
        assert "expired" in result["failure_reason"]
        mod.borrow.assert_not_awaited()
        grader.assert_not_awaited()


async def test_grader_allocation_failure_retries_the_captured_patch(session_server):
    server, task, _, grader = session_server
    await _prepare_task(server)
    submit = server.server_client.post.side_effect
    server.server_client.post.side_effect = RuntimeError("verifier create failed")
    body = mod.SWEBenchVerifyRequest.model_validate(VERIFY_BODY)
    with pytest.raises(RuntimeError, match="verifier create failed"):
        await server.verify(_request(), body)
    grader.assert_not_awaited()
    # The patch was saved before the task sandbox stopped, so a fresh grading episode can retry it.
    task.disconnect.assert_awaited_once()
    server.server_client.post.side_effect = submit
    result = await server.verify(_request(), body)
    assert result.reward == 1 and result.model_patch == PATCH


async def test_extraction_error_is_masked_released_and_replayed(session_server):
    server, task, _, grader = session_server
    await _prepare_task(server)
    _extraction_result(task, SandboxExecResult(return_code=0, stdout="", stderr="", error_type="timeout"))
    # The empty patch cannot apply; the agent's patch was never collected, so that is no verdict on it.
    grader.return_value = {"completed": False, "resolved": False, "patch_apply_failed": True, "error": "apply"}
    body = mod.SWEBenchVerifyRequest.model_validate(VERIFY_BODY)
    first = await server.verify(_request(), body)
    assert first.mask_sample is True and first.failure_kind == "verifier_error"
    assert first.failure_reason == "Failed to extract the model patch from the agent sandbox"
    assert first.model_patch is None and first.model_patch_sha256 is None
    task.disconnect.assert_awaited_once()
    assert grader.await_args.kwargs["pred"]["model_patch"] == ""
    assert await server.verify(_request(), body) == first
    grader.assert_awaited_once()
    await server.close_resources_session(_request(), _close())


def test_task_data_matches_the_instance_request():
    from resources_servers.swebench.task_data import TaskData

    wire = mod.SWEBenchInstanceRequest.model_fields
    assert set(TaskData.model_fields) == set(wire)
    # The optional fields: image_assets, which only SWE-bench Multimodal rows carry, and a row's own evaluation.
    optional = {"image_assets", "image", "eval_script", "log_parser", "eval_type"}
    assert {n for n, f in TaskData.model_fields.items() if f.is_required()} == set(wire) - optional
    assert not any(TaskData.model_fields[name].is_required() for name in optional)
    assert {n: f.annotation for n, f in TaskData.model_fields.items()} == {n: f.annotation for n, f in wire.items()}


async def test_episode_seed_withholds_the_test_assets_from_the_task_sandbox_and_verify_uploads_them(session_server):
    from resources_servers.swebench.tests.test_app import CHART_ROW, PNG_A, PNG_B

    server, _, _, _ = session_server
    seed = _seed().model_copy(update={"task_data": mod.SWEBenchInstanceRequest.model_validate(CHART_ROW).model_dump()})
    await _prepare_task(server, seed)
    await server.verify(_request(), mod.SWEBenchVerifyRequest.model_validate(CHART_ROW))

    assert server._prepare_image.await_args.args[2] == ()
    grading_input = mod.SWEBenchVerifyRequest.model_validate(server.server_client.post.await_args.kwargs["json"])
    assert [asset.content for asset in grading_input.test_assets()] == [PNG_A, PNG_B]


EXAMPLE_ROWS = [
    json.loads(line) for line in (Path(mod.__file__).parent / "data/example.jsonl").read_text().splitlines()
]


@pytest.mark.parametrize("row", EXAMPLE_ROWS, ids=lambda row: row["instance_id"])
async def test_committed_rows_pass_the_episode_seed_and_verify_identity_check(session_server, row):
    server, _, _, grader = session_server
    task_data = {key: value for key, value in row.items() if key != "responses_create_params"}
    seed = _seed().model_copy(update={"task_data": task_data})
    await _prepare_task(server, seed)
    # The flat body single_agent_turn sends: the task's own fields plus the request and the agent's response.
    verify_body = (
        task_data | {"responses_create_params": row["responses_create_params"]} | {"response": VERIFY_BODY["response"]}
    )
    result = await server.verify(_request(), mod.SWEBenchVerifyRequest.model_validate(verify_body))
    assert result.instance_id == row["instance_id"] and result.reward == 1 and not result.mask_sample
    grader.assert_awaited_once()
    await server.close_resources_session(_request(), _close())


async def test_a_git_failure_in_the_agents_repository_is_its_graded_zero_not_a_masked_row(session_server):
    server, task, _, grader = session_server
    await _prepare_task(server)
    # What `git diff --cached <seed head>` returns once the agent removed .git or pruned the seed commit.
    _extraction_result(task, SandboxExecResult(return_code=128, stdout="", stderr="fatal: not a git repository"))
    grader.return_value = {"completed": False, "resolved": False, "patch_apply_failed": True, "error": "apply"}
    result = await server.verify(_request(), mod.SWEBenchVerifyRequest.model_validate(VERIFY_BODY))
    assert result.reward == 0 and result.mask_sample is False
    assert grader.await_args.kwargs["pred"]["model_patch"] == ""
    task.disconnect.assert_awaited_once()
