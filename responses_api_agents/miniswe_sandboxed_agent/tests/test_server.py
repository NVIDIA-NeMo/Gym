# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import HARNESS_TERMINATION_UNCONFIRMED, FailureReportRow
from nemo_gym.rollouts.trajectory_builder import _attach_trajectory_record, _trajectory_identity
from resources_servers.terminal_bench_4 import lifecycle, verifier
from resources_servers.terminal_bench_4.app import (
    TerminalBench4Config,
    TerminalBench4ResourcesServer,
    TerminalBench4RunRequest,
)
from resources_servers.terminal_bench_4.models import SandboxedVerifyRequest
from resources_servers.terminal_bench_4.task import TaskSettings
from resources_servers.terminal_bench_4.tests.test_environment import environment_config
from resources_servers.terminal_bench_4.tests.test_verified_response import _cleanup_failure_metadata
from responses_api_agents.miniswe_sandboxed_agent import app as module
from responses_api_agents.miniswe_sandboxed_agent.harness import HarnessOutcome


@pytest.fixture
async def fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "get_server_url", lambda name: "http://gym-model:8000")
    server = TerminalBench4ResourcesServer(
        config=TerminalBench4Config(
            host="localhost",
            port=1,
            name="tb4",
            entrypoint="app.py",
            environment=environment_config(sandbox_provider={"local": {}}),
            artifacts_dir=tmp_path,
            shutdown_timeout_sec=0.01,
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    agent = module.MiniSWESandboxedAgent(
        config=module.MiniSWESandboxedConfig(
            host="localhost",
            port=2,
            name="agent",
            entrypoint="app.py",
            resources_server={"type": "resources_servers", "name": "tb4"},
            model_server={"type": "responses_api_models", "name": "model"},
            agent_max_timeout_sec=2,
            shutdown_timeout_sec=0.01,
            artifacts_dir=tmp_path / "agent",
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    pin = next(iter(server._tasks.values()))
    body = TerminalBench4RunRequest(
        task_name="terminal-bench/" + pin["name"],
        task_ref=pin["ref"],
        dataset_ref=server._manifest["ref"],
        rollout_id="rollout",
        responses_create_params={"input": []},
    )
    request = SimpleNamespace(session={SESSION_ID_KEY: "owner"}, cookies={"session": "incoming"})
    task = SimpleNamespace(
        name=body.task_name,
        config=TaskSettings.model_validate(
            {
                "environment": {"docker_image": "agent"},
                "agent": {"timeout_sec": 28800, "user": "task-user"},
                "verifier": {"environment": {"docker_image": "verifier"}},
            }
        ),
        instruction="Solve task",
    )
    server._loader.load = AsyncMock(return_value=task)
    envs, events, harnesses = [], [], []

    def create(task, config, session_id, directory, verifier=False, *, placement_group=None):
        name = "verifier" if verifier else "agent"
        env = SimpleNamespace(
            task=task,
            session_id=session_id,
            placement_group=placement_group or session_id,
            closed=False,
            resources=[],
            cleanup_errors=[],
            shared_logs=None,
            efs_logs_fallback=None,
            build_spec=lambda: None,
            resource_identities=lambda: [],
            provider_config={"local": {}},
            main=SimpleNamespace(
                serialize=AsyncMock(return_value={"sandbox_id": session_id}),
                exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="/task\n")),
            ),
            healthcheck=AsyncMock(),
            quiesce_agent=AsyncMock(side_effect=lambda _: events.append("quiesce")),
        )

        async def start():
            events.append(name + "_start")

        async def stop():
            events.append(name + "_stop")
            env.closed = True

        env.start, env.stop = AsyncMock(side_effect=start), AsyncMock(side_effect=stop)
        envs.append(env)
        return env

    def harness(**kwargs):
        async def execute(budget):
            events.append("execute")
            assert 0 < budget <= 2
            response = module.empty_response(kwargs["params"], "model")
            return response, HarnessOutcome(reason="completed"), {"harness_version": "test"}

        instance = SimpleNamespace(
            **kwargs,
            setup=AsyncMock(side_effect=lambda: events.append("setup")),
            execute=AsyncMock(side_effect=execute),
        )
        harnesses.append(instance)
        return instance

    async def connect(descriptor, **kwargs):
        assert callable(kwargs["provider"].aclose)
        return next(e.main for e in envs if e.session_id == descriptor["sandbox_id"])

    monkeypatch.setattr(module.AsyncSandbox, "connect", AsyncMock(side_effect=connect))

    async def post(*, url_path, json, cookies, **kwargs):
        # Serialize at each boundary: the agent cannot access the resource's in-memory Session.
        resource_request = SimpleNamespace(
            session={
                SESSION_ID_KEY: "owner",
                "tb4_client_session_id": json.get("client_session_id", cookies.get("owner", "owner")),
            },
            cookies=cookies,
        )
        if url_path == "/seed_session":
            value = await server.seed_session(resource_request, TerminalBench4RunRequest.model_validate(json))
        elif url_path == "/verify":
            value = await server.verify(resource_request, SandboxedVerifyRequest.model_validate(json))
        else:
            raise AssertionError(url_path)
        return SimpleNamespace(
            value=value.model_dump(mode="json"),
            cookies={"session": "resource", "owner": resource_request.session["tb4_client_session_id"]},
        )

    agent.server_client.post = AsyncMock(side_effect=post)
    monkeypatch.setattr(module, "raise_for_status", AsyncMock())
    monkeypatch.setattr(module, "get_response_json", AsyncMock(side_effect=lambda r: r.value))
    monkeypatch.setattr(lifecycle, "Environment", create)
    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    monkeypatch.setattr(lifecycle, "download_dir", AsyncMock())
    monkeypatch.setattr(lifecycle, "collect", AsyncMock(side_effect=lambda *a: events.append("collect")))
    monkeypatch.setattr(lifecycle, "restore", AsyncMock(side_effect=lambda *a: events.append("restore")))

    async def grade(*args, **kwargs):
        events.append("grade")
        return {"rewards": {"reward": 0.75}}

    grader = AsyncMock(side_effect=grade)
    monkeypatch.setattr(lifecycle, "run_verifier", grader)
    yield SimpleNamespace(
        server=server,
        agent=agent,
        request=request,
        body=body,
        envs=envs,
        grade=grader,
        events=events,
        harnesses=harnesses,
    )
    await agent.shutdown()
    await lifecycle.shutdown(list(server._sessions.values()), 0.01)


async def test_agent_owns_loop_and_replays_exact_result(fixture):
    f = fixture
    result, retry = await asyncio.gather(f.agent.run(f.request, f.body), f.agent.run(f.request, f.body))
    assert result == retry
    assert result.reward == 0.75 and result.evaluation_completed
    assert result.harness_version == "test"
    assert len(f.harnesses) == 1
    assert f.harnesses[0].sandbox is f.envs[0].main
    assert f.harnesses[0].context.workdir == "/task"
    assert f.harnesses[0].context.user == "task-user"
    assert f.body.responses_create_params.input == []
    assert f.events == [
        "agent_start",
        "setup",
        "execute",
        "quiesce",
        "collect",
        "agent_stop",
        "verifier_start",
        "restore",
        "grade",
        "verifier_stop",
    ]
    assert all(env.closed for env in f.envs)
    assert f.envs[0].placement_group == f.envs[1].placement_group
    f.server._loader.load.assert_awaited_once()
    f.server.server_client.post.assert_not_called()
    session = f.server._sessions[result.session_id]
    assert (await f.server.verify(f.request, session.verify_body)).model_dump(mode="json") == result.model_dump(
        mode="json"
    )
    f.server._sessions.clear()
    f.server._by_identity.clear()
    f.agent._runs.clear()
    f.agent._runs.clear()
    assert await f.agent.run(f.request, f.body) == result
    assert len(f.harnesses) == 1


@pytest.mark.parametrize("field", ["task_name", "task_ref", "dataset_ref"])
async def test_bad_pins_rejected_before_allocation(fixture, field):
    f = fixture
    with pytest.raises(HTTPException) as err:
        await f.agent.run(f.request, f.body.model_copy(update={field: "untrusted"}))
    assert err.value.status_code == 422
    assert not f.envs


async def test_owner_isolation_and_conflicting_retry(fixture):
    f = fixture
    result = await f.agent.run(f.request, f.body)
    with pytest.raises(HTTPException) as err:
        await f.agent.run(f.request, f.body.model_copy(update={"artifact_directory": "different"}))
    assert err.value.status_code == 409
    stranger = SimpleNamespace(session={SESSION_ID_KEY: "stranger"}, cookies={})
    with pytest.raises(HTTPException) as err:
        f.server._session(stranger, result.session_id)
    assert err.value.status_code == 404
    other = await f.agent.run(stranger, f.body)
    assert other.session_id != result.session_id


@pytest.mark.parametrize("stage", ["provision", "setup", "execute", "grade"])
async def test_disconnected_http_caller_does_not_interrupt_episode(fixture, monkeypatch, stage):
    f = fixture
    entered, release = asyncio.Event(), asyncio.Event()

    async def block():
        entered.set()
        await release.wait()

    original_env, original_harness = lifecycle.Environment, module.MiniSWEHarness

    def environment(*a, **kw):
        env = original_env(*a, **kw)
        if stage == "provision" and not kw.get("verifier"):
            env.start.side_effect = block
        return env

    def harness(**kw):
        h = original_harness(**kw)
        if stage == "setup":
            h.setup.side_effect = block
        elif stage == "execute":
            execute = h.execute.side_effect

            async def run(budget):
                await block()
                return await execute(budget)

            h.execute.side_effect = run
        return h

    monkeypatch.setattr(lifecycle, "Environment", environment)
    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    if stage == "grade":

        async def grade(*args, **kwargs):
            await block()
            return {"rewards": {"reward": 0}}

        f.grade.side_effect = grade
    caller = asyncio.create_task(f.agent.run(f.request, f.body))
    await entered.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert not next(iter(f.agent._runs.values()))[1].done()
    release.set()
    result = await f.agent.run(f.request, f.body)
    assert result.evaluation_completed and all(e.closed for e in f.envs)
    assert len(f.harnesses) == 1


@pytest.mark.parametrize("stage", ["provision", "workdir", "setup", "execute", "collect", "restore", "grade"])
async def test_failures_cleanup_and_do_not_grade_failed_setup(fixture, monkeypatch, stage):
    f = fixture
    original_env, original_harness = lifecycle.Environment, module.MiniSWEHarness

    def environment(*a, **kw):
        env = original_env(*a, **kw)
        if not kw.get("verifier"):
            if stage == "provision":
                env.start.side_effect = RuntimeError(stage)
            if stage == "workdir":
                env.main.exec.side_effect = RuntimeError(stage)
        return env

    def harness(**kw):
        h = original_harness(**kw)
        if stage in ("setup", "execute"):
            getattr(h, stage).side_effect = RuntimeError(stage)
        return h

    monkeypatch.setattr(lifecycle, "Environment", environment)
    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    if stage in ("collect", "restore"):
        getattr(lifecycle, stage).side_effect = RuntimeError(stage)
    if stage == "grade":
        f.grade.side_effect = RuntimeError(stage)
    result = await f.agent.run(f.request, f.body)
    assert result.infrastructure_error
    assert all(env.closed for env in f.envs)
    assert f.server._slots._value == f.server.config.max_concurrent_sessions
    assert f.grade.await_count == int(stage in ("execute", "grade"))


@pytest.mark.parametrize("reason", ["completed", "timeout", "nonzero_exit", "cancelled", "infrastructure_error"])
async def test_agent_outcomes_still_collect_and_grade(fixture, monkeypatch, reason):
    f = fixture
    original = module.MiniSWEHarness

    def harness(**kw):
        h = original(**kw)
        h.execute.side_effect = None
        h.execute.return_value = module.empty_response(kw["params"], "model"), HarnessOutcome(reason=reason), {}
        return h

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    result = await f.agent.run(f.request, f.body)
    assert result.termination["reason"] == reason
    assert result.reward == 0.75 and result.evaluation_completed
    assert bool(result.infrastructure_error) == (reason == "infrastructure_error")
    assert all(env.closed for env in f.envs)


@pytest.mark.parametrize("reason", ["killed", "completed"])
async def test_collection_past_the_deadline_keeps_a_kill(fixture, monkeypatch, reason):
    """Slow artifact collection after the process ended makes any other outcome a verified timeout, but cannot turn
    a kill into one."""
    f = fixture
    offset = [0.0]
    monkeypatch.setattr(module, "monotonic", lambda: time.monotonic() + offset[0])
    original = module.MiniSWEHarness

    def harness(**kw):
        h = original(**kw)

        async def execute(budget):
            offset[0] += budget
            outcome = HarnessOutcome(reason=reason, exit_code=-9 if reason == "killed" else None)
            return module.empty_response(kw["params"], "model"), outcome, {}

        h.execute.side_effect = execute
        return h

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    result = await f.agent.run(f.request, f.body)
    assert result.evaluation_completed and not result.infrastructure_error
    if reason == "killed":
        assert result.termination["reason"] == "killed"
        assert result.reward == 0.0
        f.grade.assert_not_awaited()
    else:
        assert result.termination["reason"] == "timeout"
        assert result.reward == 0.75
        f.grade.assert_awaited_once()
    assert all(env.closed for env in f.envs)


@pytest.mark.parametrize("selected", [False, True])
async def test_a_harness_failure_past_the_agent_deadline_survives_a_verifier_timeout(fixture, monkeypatch, selected):
    f = fixture
    offset = [0.0]
    monkeypatch.setattr(module, "monotonic", lambda: time.monotonic() + offset[0])
    original_harness = module.MiniSWEHarness
    original_environment = lifecycle.Environment
    metadata = _cleanup_failure_metadata("process cleanup failed")
    if not selected:
        metadata.pop(FailureReportRow.FAILURE_ID)

    def harness(**kw):
        h = original_harness(**kw)

        async def execute(budget):
            offset[0] += budget
            outcome = HarnessOutcome(
                reason="infrastructure_error" if selected else "timeout", detail="process cleanup failed"
            )
            return module.empty_response(kw["params"], "model"), outcome, metadata

        h.execute.side_effect = execute
        return h

    def environment(*args, **kwargs):
        env = original_environment(*args, **kwargs)
        env.task.config.verifier.timeout_sec = 0.05

        async def execute(command, **kwargs):
            if command.startswith("/tests/test.sh"):
                await asyncio.sleep(1)
            return SimpleNamespace(return_code=0, error_type=None, stderr="", stdout="")

        env.exec = execute
        return env

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    monkeypatch.setattr(lifecycle, "Environment", environment)
    monkeypatch.setattr(lifecycle, "run_verifier", verifier.run_verifier)
    row = (await f.agent.run(f.request, f.body)).model_dump()

    assert row["termination"]["reason"] == ("infrastructure_error" if selected else "timeout")
    assert any(d.get("exception_type") == "VerifierTimeoutError" for d in row["verifier_diagnostics"])
    assert row["reward"] == 0.0
    assert row["evaluation_completed"] is not selected
    assert row[FailureReportRow.EVENTS] == metadata[FailureReportRow.EVENTS]
    assert all(env.closed for env in f.envs)
    if selected:
        assert row["failure_kind"] == HARNESS_TERMINATION_UNCONFIRMED
        assert row["failure_reason"] == "process cleanup failed"
        assert row[FailureReportRow.FAILURE_ID] == metadata[FailureReportRow.FAILURE_ID]
        assert row["_ng_failure_class"] == "infrastructure_error"
    else:
        assert row["mask_sample"] is False
        assert row["failure_kind"] is None and row["infrastructure_error"] is None
        assert FailureReportRow.FAILURE_ID not in row


@pytest.mark.parametrize("stage", ["setup", "execute", "grade"])
async def test_shutdown_cancels_worker_before_collection_and_cleans_up(fixture, monkeypatch, stage):
    f = fixture
    entered = asyncio.Event()

    async def block(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            f.events.append("worker_joined")

    original = module.MiniSWEHarness

    def harness(**kw):
        h = original(**kw)
        if stage != "grade":
            getattr(h, stage).side_effect = block
        return h

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    if stage == "grade":
        f.grade.side_effect = block
    caller = asyncio.create_task(f.agent.run(f.request, f.body))
    await entered.wait()
    await f.agent.shutdown()
    await lifecycle.shutdown(list(f.server._sessions.values()), 0.01)
    result = (await asyncio.gather(caller, return_exceptions=True))[0]
    if isinstance(result, asyncio.CancelledError):
        result = next(iter(f.server._sessions.values())).verified_response
    assert all(env.closed for env in f.envs)
    if stage == "setup":
        assert not result.evaluation_completed
        f.grade.assert_not_awaited()
    elif stage == "execute":
        assert f.events.index("worker_joined") < f.events.index("collect")
        assert result.evaluation_completed
    else:
        assert not result.evaluation_completed


async def test_setup_budget_covers_workdir_and_never_grades(fixture, monkeypatch):
    f = fixture
    f.agent.config.setup_timeout_sec = 0.01
    original = lifecycle.Environment

    async def block(*args, **kwargs):
        await asyncio.Event().wait()

    def environment(*a, **kw):
        env = original(*a, **kw)
        env.main.exec.side_effect = block
        return env

    monkeypatch.setattr(lifecycle, "Environment", environment)
    result = await f.agent.run(f.request, f.body)
    assert result.termination["reason"] == "timeout"
    assert result.infrastructure_error == "AgentSetupTimeoutError"
    f.grade.assert_not_awaited()
    assert all(env.closed for env in f.envs)


async def test_sandbox_model_url_keeps_training_capture_route(fixture, monkeypatch):
    f = fixture
    original = module.MiniSWEHarness
    model_response = module.empty_response(f.body.responses_create_params, "model")
    f.agent.server_client.global_config_dict = {"observability_enabled": True}
    monkeypatch.setattr(module.MiniSWESandboxedAgent, "_token_id_capture_enabled", lambda self: True)

    def harness(**kw):
        h = original(**kw)

        async def execute(budget):
            assert kw["model_base_url"] == "http://gym-model:8000/ng-rollout/rollout-1/training-token-capture/v1"
            return model_response, HarnessOutcome(reason="completed"), {}

        h.execute.side_effect = execute
        return h

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    body = f.body.model_copy(
        update={"capture_rollout_id": "rollout-1", "capture_model_calls": True, "capture_token_ids": True}
    )
    result = await f.agent.run(f.request, body)
    assert [c.kwargs["url_path"] for c in f.agent.server_client.post.await_args_list] == ["/seed_session", "/verify"]
    assert result.response == model_response
    f.server._sessions.clear()
    f.server._by_identity.clear()
    f.agent._runs.clear()
    assert await f.agent.run(f.request, body) == result


async def test_active_record_cannot_resume_after_process_restart(fixture):
    f = fixture
    result = await f.agent.run(f.request, f.body)
    session = f.server._sessions[result.session_id]
    path = f.server._state_path(session.identity)
    state = json.loads(path.read_text())
    state["phase"] = "agent_running"
    path.write_text(json.dumps(state))
    f.server._sessions.clear()
    f.server._by_identity.clear()
    f.agent._runs.clear()
    with pytest.raises(HTTPException, match="cannot resume"):
        await f.agent.run(f.request, f.body)


@pytest.mark.parametrize("failure", [None, "start", "prepare", "cleanup", "unsupported", "workload_cleanup"])
async def test_shared_logs_stay_owned_until_workload_cleanup(fixture, monkeypatch, failure):
    f = fixture
    f.server.config.environment.efs_logs_host_path = "/mnt/efs/data/shared"
    logs = SimpleNamespace(
        session_id="logs",
        closed=False,
        resources=[],
        cleanup_errors=[],
        resource_identities=lambda: [{"efs_subpath": "owned"}],
        restored_archive="/logs/snapshot",
    )

    async def initialize():
        f.events.append("logs_start")
        if failure == "start":
            raise RuntimeError("logs start failed")
        if failure == "unsupported":
            raise RuntimeError("VOLUME::HOST_PATH_NOT_ALLOWED /mnt/efs/data/shared")

    async def prepare():
        assert f.envs[0].closed and not f.envs[1].closed
        f.events.append("logs_prepare")
        if failure == "prepare":
            raise RuntimeError("snapshot unavailable")

    async def close(*, remove_data=True):
        f.events.append("logs_stop")
        assert remove_data == (failure != "workload_cleanup")
        if failure == "cleanup":
            raise RuntimeError("EFS cleanup failed")
        logs.closed = True

    logs.start = AsyncMock(side_effect=initialize)
    logs.prepare_verifier = AsyncMock(side_effect=prepare)
    logs.stop = AsyncMock(side_effect=close)
    monkeypatch.setattr(lifecycle, "SharedLogs", lambda env: logs)
    original = lifecycle.Environment

    def environment(*a, **kw):
        env = original(*a, **kw)
        if failure == "workload_cleanup" and not kw.get("verifier"):
            env.stop.side_effect = RuntimeError("delete failed")
        return env

    monkeypatch.setattr(lifecycle, "Environment", environment)
    result = await f.agent.run(f.request, f.body)
    if failure == "start":
        assert not result.evaluation_completed
        f.grade.assert_not_awaited()
    else:
        assert result.evaluation_completed
        if failure == "unsupported":
            assert all(env.shared_logs is None for env in f.envs)
        if failure != "workload_cleanup":
            assert f.events.index("agent_stop") < f.events.index("logs_prepare") < f.events.index("verifier_start")
    assert f.events[-1] == "logs_stop"
    assert f.server._slots._value == f.server.config.max_concurrent_sessions


@pytest.mark.parametrize("role", ["agent", "verifier"])
async def test_mount_fallback_is_recorded_for_either_role(fixture, monkeypatch, role):
    f = fixture
    original = lifecycle.Environment

    def environment(*a, **kw):
        env = original(*a, **kw)
        if kw.get("verifier", False) == (role == "verifier"):
            env.efs_logs_fallback = "unsupported host mount"
        return env

    monkeypatch.setattr(lifecycle, "Environment", environment)
    result = await f.agent.run(f.request, f.body)
    assert result.evaluation_completed
    session = f.server._sessions[result.session_id]
    assert {"operation": "efs_logs_fallback", "role": role, "error": "unsupported host mount"} in session.diagnostics


async def test_build_timeout_releases_slot_without_grading(fixture, monkeypatch):
    f = fixture
    f.server._loader.load.return_value.config.environment.build_timeout_sec = 0.01
    original = lifecycle.Environment

    async def block(*args, **kwargs):
        await asyncio.Event().wait()

    def environment(*a, **kw):
        env = original(*a, **kw)
        env.start.side_effect = block
        return env

    monkeypatch.setattr(lifecycle, "Environment", environment)
    result = await f.agent.run(f.request, f.body)
    assert result.infrastructure_error == "EnvironmentStartTimeoutError"
    assert all(env.closed for env in f.envs)
    assert f.server._slots._value == f.server.config.max_concurrent_sessions
    f.grade.assert_not_awaited()


async def test_optional_agent_logs_do_not_discard_official_grade(fixture, monkeypatch):
    monkeypatch.setattr(lifecycle, "download_dir", AsyncMock(side_effect=FileNotFoundError("no agent logs")))
    f = fixture
    result = await f.agent.run(f.request, f.body)
    assert result.reward == 0.75
    assert any(d.get("operation") == "agent_logs" for d in f.server._sessions[result.session_id].diagnostics)


@pytest.mark.parametrize("resource", ["storage", "memory"])
@pytest.mark.parametrize("stage", ["execute", "quiesce", "agent_logs", "collect", "collect_diagnostic", "stop"])
async def test_agent_sandbox_limit_death_is_a_replayable_zero(fixture, monkeypatch, resource, stage):
    f = fixture
    f.body = f.body.model_copy(update={"client_session_id": "owner"})
    detail = (
        "[SANDBOX::ENDED] Pod sandbox entered Failed phase (Evicted): "
        "Pod ephemeral local storage usage exceeds the total limit of containers 10Gi."
        if resource == "storage"
        else "Sandbox was OOM-killed. OpenSandbox status: state='Failed', reason='OOMKilled'"
    )
    if resource == "storage" and stage == "execute":
        detail = "Get command status failed: HTTP 410: " + json.dumps(
            {"code": "SANDBOX::ENDED", "message": detail.removeprefix("[SANDBOX::ENDED] ")}
        )
    seed = await f.server.seed_session(f.request, f.body)
    env = f.envs[0]
    if stage == "execute":
        original = module.MiniSWEHarness

        def harness(**kwargs):
            h = original(**kwargs)
            h.execute.side_effect = RuntimeError(detail)
            return h

        monkeypatch.setattr(module, "MiniSWEHarness", harness)
    elif stage == "quiesce":
        env.quiesce_agent.side_effect = RuntimeError(detail)
    elif stage == "agent_logs":
        lifecycle.download_dir.side_effect = RuntimeError(detail)
    elif stage == "collect":
        lifecycle.collect.side_effect = RuntimeError(detail)
    elif stage == "stop":
        stop = env.stop.side_effect

        async def stop_after_failure():
            if env.stop.await_count == 1:
                raise RuntimeError(detail)
            await stop()

        env.stop.side_effect = stop_after_failure
    else:
        lifecycle.collect.side_effect = lambda environment, directory, diagnostics: diagnostics.append(
            {"operation": "collect_artifact", "error": detail}
        )
    result = await f.agent.run(f.request, f.body)
    record = result.model_dump(mode="json")
    session = f.server._sessions[result.session_id]
    assert seed.session_id == result.session_id
    assert session.verify_body.agent_started
    assert result.reward == 0.0 and result.evaluation_completed
    assert record["sandbox_resource_limit"]["resource"] == resource
    assert record["sandbox_resource_limit"]["detail"].endswith(detail)
    assert result.infrastructure_error is None and record["failure_reason"] is None
    assert "_ng_failure_class" not in record and "_ng_failure_type" not in record
    assert record["num_tests_total"] is None
    assert session.result["verifier_result"] == {"rewards": {"reward": 0.0}, "source": "sandbox_resource_limit"}
    assert any(d.get("operation") == "sandbox_resource_limit" for d in session.diagnostics)
    assert session.result.get("verifier") is None
    assert all(env.closed for env in f.envs)
    assert f.server._slots._value == f.server.config.max_concurrent_sessions
    f.grade.assert_not_awaited()
    f.envs[1].start.assert_not_awaited()
    if stage == "execute":
        env.quiesce_agent.assert_not_awaited()
    # Both HTTP retry and process restart must retain the counted zero and evidence.
    assert (await f.server.verify(f.request, session.verify_body)).model_dump(mode="json") == record
    f.server._sessions.clear()
    f.server._by_identity.clear()
    f.agent._runs.clear()
    assert (await f.agent.run(f.request, f.body)).model_dump(mode="json") == record


@pytest.mark.parametrize("stage", ["provision", "setup", "verifier_setup", "restore", "grade"])
async def test_resource_failure_outside_agent_execution_remains_infrastructure(fixture, monkeypatch, stage):
    f = fixture
    f.body = f.body.model_copy(update={"client_session_id": "owner"})
    detail = "[SANDBOX::ENDED] container sandbox terminated with OOMKilled (exit code 137)"
    if stage == "provision":
        original = lifecycle.Environment

        def environment(*args, **kwargs):
            env = original(*args, **kwargs)
            if not kwargs.get("verifier"):
                env.start.side_effect = RuntimeError(detail)
            return env

        monkeypatch.setattr(lifecycle, "Environment", environment)
    elif stage == "setup":
        original = module.MiniSWEHarness

        def harness(**kwargs):
            h = original(**kwargs)
            h.setup.side_effect = RuntimeError(detail)
            h.close = AsyncMock()
            return h

        monkeypatch.setattr(module, "MiniSWEHarness", harness)
    else:
        await f.server.seed_session(f.request, f.body)
        if stage == "verifier_setup":
            f.envs[1].start.side_effect = RuntimeError(detail)
        elif stage == "restore":
            lifecycle.restore.side_effect = RuntimeError(detail)
        else:
            f.grade.side_effect = RuntimeError(detail)
    result = await f.agent.run(f.request, f.body)
    assert not result.evaluation_completed
    assert result.infrastructure_error
    if stage in {"verifier_setup", "restore", "grade"}:
        # A failed verifier did not grade the saved answer; #5402 keeps it masked and ungraded.
        assert "_ng_failure_class" not in result.model_dump()
        assert result.failure_kind == "verifier_error"
        assert result.mask_sample is True
        assert result.reward == 0.0
    else:
        assert result.model_dump()["_ng_failure_class"] == "infrastructure_error"
    assert result.sandbox_resource_limit is None
    assert all(env.closed for env in f.envs)


async def test_resource_routes_only_seed_and_verify(fixture):
    paths = {route.path for route in fixture.server.setup_webserver().routes}
    assert {"/seed_session", "/verify"} <= paths
    assert "/run" not in paths
    assert "/cancel_session" not in paths


@pytest.mark.parametrize("fault", ["owner", "version", "identity", "no_response"])
async def test_invalid_restart_records_cannot_be_replayed(fixture, fault):
    f = fixture
    result = await f.agent.run(f.request, f.body)
    session = f.server._sessions[result.session_id]
    path = f.server._state_path(session.identity)
    state = json.loads(path.read_text())
    if fault == "owner":
        state["owner"] = "another-owner"
    elif fault == "version":
        state["record_version"] = 1
    elif fault == "identity":
        (f.server.config.artifacts_dir / (session.session_id + ".state")).write_text("../bad")
    else:
        state["verified_response"] = None
    path.write_text(json.dumps(state))
    f.server._sessions.clear()
    f.server._by_identity.clear()
    f.agent._runs.clear()
    with pytest.raises(HTTPException):
        await f.agent.run(f.request, f.body)
    assert len(f.harnesses) == 1


async def test_task_identity_uses_name_instead_of_collector_index(fixture):
    f = fixture
    f.body = f.body.model_copy(update={"_ng_task_index": 25, "_ng_rollout_index": 0})
    result = await f.agent.run(f.request, f.body)
    expected = f.body.task_name
    assert expected.startswith("terminal-bench/")
    assert result.task_id == expected
    assert f.harnesses[0].context.task_id == expected
    # The response remains usable by the collector and by offline smoke tooling.
    record = result.model_dump(mode="json") | {"_ng_task_index": 25, "_ng_rollout_index": 0}
    assert _trajectory_identity(record)[0] == expected
    assert record["_ng_task_index"] == 25


@pytest.mark.parametrize("global_config", [{}, {"observability_enabled": False}, {"observability_enabled": True}])
async def test_harness_observability_follows_global_opt_in(fixture, global_config):
    f = fixture
    f.agent.server_client.global_config_dict = global_config
    await f.agent.run(f.request, f.body)
    assert f.harnesses[0].observability_enabled is global_config.get("observability_enabled", False)


async def test_seed_and_verify_retries_share_resource_work(fixture):
    f = fixture
    first, retry = await asyncio.gather(
        f.server.seed_session(f.request, f.body), f.server.seed_session(f.request, f.body)
    )
    assert first == retry
    assert first.instruction == "Solve task"
    assert first.user == "task-user"
    assert first.agent_timeout_sec == 28800
    assert first.sandbox_descriptor == {"sandbox_id": first.session_id}
    assert first.sandbox_provider == {"local": {}}
    assert f.events == ["agent_start"]
    assert not f.harnesses
    verify = SandboxedVerifyRequest(
        session_id=first.session_id,
        responses_create_params=f.body.responses_create_params,
        response=module.empty_response(f.body.responses_create_params, "model"),
        termination={"reason": "completed"},
        agent_started=True,
    )
    result, retry = await asyncio.gather(f.server.verify(f.request, verify), f.server.verify(f.request, verify))
    assert result == retry
    assert result.reward == 0.75
    f.grade.assert_awaited_once()
    with pytest.raises(HTTPException) as exc:
        await f.server.verify(f.request, verify.model_copy(update={"agent_started": False}))
    assert exc.value.status_code == 409
    assert all(e.closed for e in f.envs)


async def test_resource_shutdown_cleans_seeded_session_without_agent(fixture):
    f = fixture
    await f.server.seed_session(f.request, f.body)
    assert f.server._slots._value == f.server.config.max_concurrent_sessions - 1
    await lifecycle.shutdown(list(f.server._sessions.values()), 0.01)
    assert all(e.closed for e in f.envs)
    assert f.server._slots._value == f.server.config.max_concurrent_sessions
    f.grade.assert_not_awaited()


async def test_reconnect_failure_still_requests_cleanup(fixture, monkeypatch):
    f = fixture
    monkeypatch.setattr(module.AsyncSandbox, "connect", AsyncMock(side_effect=RuntimeError("reconnect failed")))
    result = await f.agent.run(f.request, f.body)
    assert result.termination["reason"] == "infrastructure_error"
    assert "reconnect failed" in result.termination["detail"]
    assert not result.evaluation_completed
    assert not f.harnesses
    assert all(e.closed for e in f.envs)
    f.grade.assert_not_awaited()
    assert [call.kwargs["url_path"] for call in f.agent.server_client.post.await_args_list] == [
        "/seed_session",
        "/verify",
    ]


async def test_abandoned_seed_expires_and_releases_slot(fixture):
    f = fixture
    assert f.server.config.seeded_session_timeout_sec == 10 * 60 * 60
    f.server.config.seeded_session_timeout_sec = 0.05
    f.server._slots = asyncio.Semaphore(1)
    seed = await f.server.seed_session(f.request, f.body)
    session = f.server._sessions[seed.session_id]
    deadline = session.agent_deadline
    retry = await f.server.seed_session(f.request, f.body)
    assert retry == seed and session.agent_deadline == deadline
    assert f.server._slots.locked()
    async with asyncio.timeout(1):
        await session.expiry_task
        await session.finalization
        await f.server._slots.acquire()
    f.server._slots.release()
    assert session.phase == "closed"
    assert session.termination.reason == "timeout"
    assert all(e.closed for e in f.envs)
    assert f.events.index("quiesce") < f.events.index("agent_stop")
    assert all(e.stop.await_count == 1 for e in f.envs)
    assert session.result["exception_info"]["exception_type"] == "SeededSessionExpired"
    state = json.loads(f.server._state_path(session.identity).read_text())
    assert state["deadlines"]["agent_expired_at"]
    assert state["deadlines"]["agent_expires_at"]
    f.grade.assert_not_awaited()
    for restarted in (False, True):
        if restarted:
            f.server._sessions.clear()
            f.server._by_identity.clear()
        with pytest.raises(HTTPException) as exc:
            await f.server.seed_session(f.request, f.body)
        assert exc.value.status_code == 410


async def test_verify_takes_over_before_seed_deadline(fixture):
    f = fixture
    f.server.config.seeded_session_timeout_sec = 0.1
    seed = await f.server.seed_session(f.request, f.body)
    session = f.server._sessions[seed.session_id]
    deadline = session.agent_deadline
    entered, release = asyncio.Event(), asyncio.Event()

    async def grade(*args, **kwargs):
        entered.set()
        await release.wait()
        return {"rewards": {"reward": 0.75}}

    f.grade.side_effect = grade
    body = SandboxedVerifyRequest(
        session_id=seed.session_id,
        responses_create_params=f.body.responses_create_params,
        response=module.empty_response(f.body.responses_create_params, "model"),
        termination={"reason": "completed"},
        agent_started=True,
    )
    caller = asyncio.create_task(f.server.verify(f.request, body))
    try:
        async with asyncio.timeout(1):
            await entered.wait()
        await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()) + 0.01)
        assert session.expiry_task.cancelled()
        assert session.agent_deadline is None
        assert "agent_expired_at" not in session.deadlines
        assert session.deadlines["verification_started_at"]
        assert not f.envs[1].closed
        assert session.termination.reason == "completed"
    finally:
        release.set()
    result = await caller
    assert result.reward == 0.75 and result.evaluation_completed
    assert all(e.closed for e in f.envs)


async def test_late_verify_cannot_race_expiry_cleanup(fixture):
    f = fixture
    seed = await f.server.seed_session(f.request, f.body)
    session = f.server._sessions[seed.session_id]
    # Simulate /verify winning scheduling ahead of an overdue timer callback.
    session.agent_deadline = asyncio.get_running_loop().time() - 1
    body = SandboxedVerifyRequest(
        session_id=seed.session_id,
        responses_create_params=f.body.responses_create_params,
        response=module.empty_response(f.body.responses_create_params, "model"),
        termination={"reason": "completed"},
        agent_started=True,
    )
    with pytest.raises(HTTPException) as exc:
        await f.server.verify(f.request, body)
    assert exc.value.status_code == 410
    await session.finalization
    with pytest.raises(HTTPException) as exc:
        await f.server.verify(f.request, body)
    assert exc.value.status_code == 410
    assert all(e.stop.await_count == 1 for e in f.envs)
    f.grade.assert_not_awaited()


@pytest.mark.parametrize("shutdown_timeout", [0, 0.02])
@pytest.mark.parametrize("blocked_stage", ["preparation", "response"])
async def test_shutdown_is_bounded_when_seed_response_never_arrives(
    fixture, monkeypatch, shutdown_timeout, blocked_stage
):
    f = fixture
    f.agent.config.shutdown_timeout_sec = shutdown_timeout
    entered, transport_cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    expire = asyncio.Event()
    watch_deadline = f.server._watch_agent_deadline

    async def expire_after_shutdown(server, session):
        # Slow setup must not expire the session before the seed-response wait is reached.
        await expire.wait()
        session.agent_deadline = asyncio.get_running_loop().time()
        await watch_deadline(session)

    monkeypatch.setattr(type(f.server), "_watch_agent_deadline", expire_after_shutdown)
    post = f.agent.server_client.post.side_effect
    if blocked_stage == "preparation":
        task = f.server._loader.load.return_value

        async def blocked_load(*args):
            entered.set()
            await release.wait()
            return task

        f.server._loader.load.side_effect = blocked_load

    async def lose_seed_response(**kwargs):
        try:
            response = await post(**kwargs)
            if kwargs["url_path"] == "/seed_session" and blocked_stage == "response":
                entered.set()
                await asyncio.Event().wait()
            return response
        except asyncio.CancelledError:
            transport_cancelled.set()
            raise

    f.agent.server_client.post.side_effect = lose_seed_response
    caller = asyncio.create_task(f.agent.run(f.request, f.body))
    async with asyncio.timeout(1):
        await entered.wait()
        await f.agent.shutdown()
        await transport_cancelled.wait()
        with pytest.raises(asyncio.CancelledError):
            await caller
    assert not f.harnesses
    assert [c.kwargs["url_path"] for c in f.agent.server_client.post.await_args_list] == ["/seed_session"]
    session = next(iter(f.server._sessions.values()))
    release.set()
    async with asyncio.timeout(1):
        await session.execution
        assert session.phase == "ready" and session.finalization is None
        expire.set()
        await session.expiry_task
        await session.finalization
    assert session.phase == "closed" and not session.owns_slot
    assert session.termination.reason == "timeout" and "agent_expired_at" in session.deadlines
    assert all(e.closed for e in f.envs)
    f.grade.assert_not_awaited()


async def test_shutdown_finishes_seeding_and_requests_cleanup_within_budget(fixture):
    f = fixture
    f.agent.config.shutdown_timeout_sec = 0.5
    entered, release = asyncio.Event(), asyncio.Event()
    post = f.agent.server_client.post.side_effect

    async def delay_seed(**kwargs):
        response = await post(**kwargs)
        if kwargs["url_path"] == "/seed_session":
            entered.set()
            await release.wait()
        return response

    f.agent.server_client.post.side_effect = delay_seed
    caller = asyncio.create_task(f.agent.run(f.request, f.body))
    async with asyncio.timeout(1):
        await entered.wait()
        shutdown = asyncio.create_task(f.agent.shutdown())
        await asyncio.sleep(0)
        release.set()
        await shutdown
        result = await caller
    assert result.termination["reason"] == "cancelled"
    assert not f.harnesses
    assert all(e.closed for e in f.envs)
    assert [c.kwargs["url_path"] for c in f.agent.server_client.post.await_args_list] == ["/seed_session", "/verify"]
    session = next(iter(f.server._sessions.values()))
    assert session.expiry_task.cancelled()
    f.grade.assert_not_awaited()


@pytest.mark.parametrize("graded", ["healthy", "wrong", "verifier_error", "cleanup_unconfirmed", "limit_then_cleanup"])
async def test_run_verify_reaches_registered_route_with_rollout_identity(fixture, monkeypatch, graded):
    """The /run path posts /verify through the real ServerClient into the registered, observed /verify route."""
    import re

    from fastapi import FastAPI
    from omegaconf import OmegaConf

    from nemo_gym.client import server_client
    from nemo_gym.config import BaseServerConfig
    from nemo_gym.core import (
        HARNESS_TERMINATION_UNCONFIRMED,
        FailureBoundary,
        FailureReportRow,
        NgFailureEvent,
        report_for_current_request,
        rollout_context,
    )
    from nemo_gym.eval.recovery.policy import _policy_evidence

    f = fixture
    if graded in {"cleanup_unconfirmed", "limit_then_cleanup"}:
        # Simulated harness result: what MiniSWEHarness.execute returns when its process cleanup failed, after no
        # native final status or after a native limit (the cleanup is then an unselected observation).
        def harness(**kwargs):
            async def execute(budget):
                failure = NgFailureEvent(
                    boundary=FailureBoundary.HARNESS,
                    failure_kind=HARNESS_TERMINATION_UNCONFIRMED,
                    failure_reason="mini-SWE harness termination was not confirmed",
                    operation="harness.terminate",
                )
                failure.__cause__ = TimeoutError("provider command timed out")
                report = report_for_current_request(failure)
                termination = HarnessOutcome(reason="infrastructure_error", detail="Process cleanup failed: timed out")
                if graded == "limit_then_cleanup":
                    report = report.model_copy(update={"failure_id": None})
                    termination = HarnessOutcome(reason="nonzero_exit", detail="LimitsExceeded")
                return (
                    module.empty_response(kwargs["params"], "model"),
                    termination,
                    {"harness_version": "test", **FailureReportRow.fields(report)},
                )

            return SimpleNamespace(**kwargs, setup=AsyncMock(), execute=AsyncMock(side_effect=execute))

        monkeypatch.setattr(module, "MiniSWEHarness", harness)
    if graded == "wrong":
        f.grade.side_effect = AsyncMock(return_value={"rewards": {"reward": 0.0}})
    elif graded == "verifier_error":
        f.grade.side_effect = RuntimeError("verifier container exited")
    f.server.server_client.global_config_dict = {"observability_enabled": True}
    routes = FastAPI()
    f.server.register_protocol_routes(routes)
    verify_route = next(r.endpoint for r in routes.routes if getattr(r, "path", None) == "/verify")
    client = ServerClient(
        head_server_config=BaseServerConfig(host="localhost", port=3),
        global_config_dict=OmegaConf.create({"observability_enabled": True, "tb4": {"resources_servers": {}}}),
    )
    monkeypatch.setattr(ServerClient, "_resolve_base_url", lambda self, name: "http://tb4")
    seen = []

    async def transport(*, method, url, json, cookies, **kwargs):
        match = re.fullmatch(r"http://tb4(?:/ng-rollout/(?P<rid>[^/]+))?(?P<path>/.*)", url)
        seen.append((match["rid"], match["path"]))
        resource_request = SimpleNamespace(
            session={SESSION_ID_KEY: "owner", "tb4_client_session_id": json.get("client_session_id", "owner")},
            cookies=cookies,
        )
        with rollout_context(match["rid"]):  # what RolloutContextMiddleware does for the prefixed path
            if match["path"] == "/seed_session":
                value = await f.server.seed_session(resource_request, TerminalBench4RunRequest.model_validate(json))
            else:
                value = await verify_route(resource_request, SandboxedVerifyRequest.model_validate(json))
        return SimpleNamespace(value=value.model_dump(mode="json"), cookies={"session": "resource"})

    monkeypatch.setattr(server_client, "request", transport)
    f.agent.server_client = client
    body = f.body.model_copy(update={"capture_rollout_id": "rollout-1", "capture_model_calls": True})
    with rollout_context(f.agent.rollout_id_from_run(body)):  # what the registered /run route does
        result = await f.agent.run(f.request, body)

    assert seen == [("rollout-1", "/seed_session"), ("rollout-1", "/verify")]
    dumped = result.model_dump(mode="json")
    (invocation,) = dumped["ng_verifier_invocations"]
    assert invocation["invocation_id"].startswith("verify-")
    # The verify reply of an agent infrastructure failure carries _ng_failure_class, so its invocation is failed.
    assert invocation["status"] == (
        "completed"
        if graded in {"healthy", "wrong", "limit_then_cleanup"}
        else "incomplete"
        if graded == "verifier_error"
        else "failed"
    )
    assert "ng_verifier_invocations" not in (dumped.get("ng_agent_observations") or {})
    # The collection writer moves the separate top-level field into ng_trajectory.verifier_invocations.
    record = {"_ng_task_index": 0, "_ng_rollout_index": 0, **dumped}
    _attach_trajectory_record(record, record)
    assert "ng_verifier_invocations" not in record
    assert [i["invocation_id"] for i in record["ng_trajectory"]["verifier_invocations"]] == [
        invocation["invocation_id"]
    ]
    assert record["reward"] == dumped["reward"]
    # Collection merges the /run reply header's report; the row's own failure_id wins, and recovery selects on it.
    row = FailureReportRow.merged_into(record)
    if graded == "cleanup_unconfirmed":
        (event_id,) = row[FailureReportRow.EVENTS]
        assert row[FailureReportRow.FAILURE_ID] == event_id
        assert row[FailureReportRow.EVENTS][event_id]["operation"] == "harness.terminate"
        assert _policy_evidence(row) == (HARNESS_TERMINATION_UNCONFIRMED, None)
        assert dumped["_ng_failure_class"] == "infrastructure_error"
        # TB4 still grades a started agent; the row names the harness's selected failure kind.
        assert (dumped["_ng_failure_class"], dumped["failure_kind"], dumped["reward"]) == (
            "infrastructure_error",
            HARNESS_TERMINATION_UNCONFIRMED,
            0.75,
        )
        return
    if graded == "limit_then_cleanup":
        # The native limit is graded as the agent's result; the cleanup event stays on the row, unselected.
        (event,) = row[FailureReportRow.EVENTS].values()
        assert event["operation"] == "harness.terminate" and FailureReportRow.FAILURE_ID not in row
        assert _policy_evidence(row) == (None, None)
        assert "_ng_failure_class" not in dumped and dumped["failure_kind"] is None
        assert (dumped["reward"], dumped["evaluation_completed"]) == (0.75, True)
        return
    assert FailureReportRow.FAILURE_ID not in row and FailureReportRow.EVENTS not in row
    if graded == "verifier_error":
        assert dumped["evaluation_completed"] is False
    else:
        assert dumped["reward"] == (0.75 if graded == "healthy" else 0.0)
        assert dumped["evaluation_completed"] is True


@pytest.mark.parametrize("reported", [True, False])
def test_episode_infrastructure_refusal_keeps_the_harness_failure_as_its_cause(reported):
    """The 503 stays; a harness-reported failure is its cause, and an unreported one is not invented."""
    from nemo_gym.core import (
        HARNESS_TERMINATION_UNCONFIRMED,
        FailureBoundary,
        FailureReportRow,
        NgFailureEvent,
        failure_report_for,
        report_for_current_request,
    )

    failure = NgFailureEvent(
        boundary=FailureBoundary.HARNESS,
        failure_kind=HARNESS_TERMINATION_UNCONFIRMED,
        failure_reason="mini-SWE harness termination was not confirmed",
        operation="harness.terminate",
    )
    failure.__cause__ = TimeoutError("provider command timed out")
    fields = FailureReportRow.fields(report_for_current_request(failure)) if reported else {}
    params = TerminalBench4RunRequest(
        task_name="t", task_ref="r", dataset_ref="d", rollout_id="r", responses_create_params={"input": []}
    ).responses_create_params
    result = module.AgentExecutionResult(
        responses_create_params=params,
        response=module.empty_response(params, "model"),
        termination=HarnessOutcome(reason="infrastructure_error", detail="Process cleanup failed: timed out"),
        agent_started=True,
        harness_metadata={"harness_version": "test", **fields},
    )
    with pytest.raises(HTTPException) as raised:
        module.MiniSWESandboxedAgent._episode_turn_response(SimpleNamespace(observations=None), result)
    assert raised.value.status_code == 503
    report = failure_report_for(raised.value)
    if reported:
        assert report.failure_id == fields[FailureReportRow.FAILURE_ID]
        assert report.events[report.failure_id].failure_kind == HARNESS_TERMINATION_UNCONFIRMED
    else:
        assert raised.value.__cause__ is None and report.failure_id is None


@pytest.mark.parametrize(
    "final,grade",
    [
        ("limits_exceeded", 0.75),
        ("limits_exceeded", 0.0),
        ("limits_exceeded", None),
        ("submitted", 0.75),
        ("no_answer", 0.75),
    ],
)
async def test_real_harness_cleanup_failure_reaches_verify_and_recovery(
    fixture, runner_factory, monkeypatch, tmp_path, final, grade
):
    """The real MiniSWEHarness.execute result after a failed cleanup, unchanged, through /run, /verify and recovery.

    A native limit stays graded (or ungraded when grading fails) with the cleanup unselected. A submission and a
    run with no model output keep the cleanup as the selected cause, which recovery stops on.
    """
    import re

    from fastapi import Body, FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient
    from omegaconf import OmegaConf

    from nemo_gym.client import server_client
    from nemo_gym.config import BaseServerConfig
    from nemo_gym.core import (
        HARNESS_TERMINATION_UNCONFIRMED,
        FailureReportRow,
        NeMoGymResponse,
        NeMoGymResponseCreateParamsNonStreaming,
        rollout_context,
    )
    from nemo_gym.eval.recovery.policy import (
        _policy_evidence,
        _policy_replay_is_unsupported,
    )
    from responses_api_agents.miniswe_sandboxed_agent.harness import HarnessContext, MiniSWEConfig

    f = fixture
    if grade is None:
        f.grade.side_effect = RuntimeError("verifier container exited")
    else:
        f.grade.side_effect = AsyncMock(return_value={"rewards": {"reward": grade}})
    scripted = FastAPI()
    calls = []

    @scripted.post("/v1/responses")
    async def model(body: dict = Body()):
        calls.append(body)
        if final == "no_answer":
            return JSONResponse({"error": {"message": "controlled failure"}}, status_code=503)
        command = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" if final == "submitted" else "exit 7"
        return {
            "id": f"response-{len(calls)}",
            "object": "response",
            "model": "controlled",
            "created_at": 0,
            "status": "completed",
            "parallel_tool_calls": False,
            "tools": [],
            "tool_choice": "auto",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "tool-1",
                    "name": "bash",
                    "arguments": json.dumps({"command": command}),
                }
            ],
        }

    model_client = TestClient(scripted)

    async def query(params):
        reply = await asyncio.to_thread(model_client.post, "/v1/responses", json=params)
        reply.raise_for_status()
        return NeMoGymResponse.model_validate(reply.json())

    real = await runner_factory(
        context=HarnessContext(session_id="invocation", task_id="0", rollout_id="0-0", instruction="work"),
        config=MiniSWEConfig(step_limit=1),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        query=query,
        model_name="model",
        directory=f.server.config.artifacts_dir / "real",
        observability_enabled=True,
    )
    execute_command = real.sandbox.exec

    async def exec_with_cleanup_timeout(command, **kwargs):
        if "kill -TERM" in command:
            raise TimeoutError("provider command timed out after 70s")
        return await execute_command(command, **kwargs)

    real.sandbox.exec = exec_with_cleanup_timeout
    produced = await real.execute(30)
    model_client.close()
    response, outcome, _ = produced
    assert outcome.reason == ("nonzero_exit" if final == "limits_exceeded" else "infrastructure_error")
    assert (response.output == []) is (final == "no_answer")

    def harness(**kwargs):
        # The agent's harness slot returns exactly the objects the real harness produced above.
        return SimpleNamespace(**kwargs, setup=AsyncMock(), execute=AsyncMock(return_value=produced))

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    f.server.server_client.global_config_dict = {"observability_enabled": True}
    routes = FastAPI()
    f.server.register_protocol_routes(routes)
    verify_route = next(r.endpoint for r in routes.routes if getattr(r, "path", None) == "/verify")
    client = ServerClient(
        head_server_config=BaseServerConfig(host="localhost", port=3),
        global_config_dict=OmegaConf.create({"observability_enabled": True, "tb4": {"resources_servers": {}}}),
    )
    monkeypatch.setattr(ServerClient, "_resolve_base_url", lambda self, name: "http://tb4")

    async def transport(*, method, url, json, cookies, **kwargs):
        match = re.fullmatch(r"http://tb4(?:/ng-rollout/(?P<rid>[^/]+))?(?P<path>/.*)", url)
        resource_request = SimpleNamespace(
            session={SESSION_ID_KEY: "owner", "tb4_client_session_id": json.get("client_session_id", "owner")},
            cookies=cookies,
        )
        with rollout_context(match["rid"]):
            if match["path"] == "/seed_session":
                value = await f.server.seed_session(resource_request, TerminalBench4RunRequest.model_validate(json))
            else:
                value = await verify_route(resource_request, SandboxedVerifyRequest.model_validate(json))
        return SimpleNamespace(value=value.model_dump(mode="json"), cookies={"session": "resource"})

    monkeypatch.setattr(server_client, "request", transport)
    f.agent.server_client = client
    body = f.body.model_copy(update={"capture_rollout_id": "rollout-1", "capture_model_calls": True})
    with rollout_context(f.agent.rollout_id_from_run(body)):
        result = await f.agent.run(f.request, body)
    from tests.unit_tests.eval.recovery.test_recovery_saved_generation import persist_producer_result

    decision, store, projected = await persist_producer_result(
        tmp_path / "persisted", monkeypatch, result.model_dump(mode="json")
    )
    assert decision.action.value == ("noop" if final == "limits_exceeded" and grade is not None else "stop")
    assert store.pending() == []
    # No response text or function arguments cross the remote projection.
    assert "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in json.dumps(projected.model_dump())
    row = FailureReportRow.merged_into({"_ng_task_index": 0, "_ng_rollout_index": 0, **result.model_dump(mode="json")})
    (event,) = row[FailureReportRow.EVENTS].values()
    assert (event["boundary"], event["operation"]) == ("harness", "harness.terminate")
    if final == "limits_exceeded":
        assert FailureReportRow.FAILURE_ID not in row
        assert _policy_evidence(row) == ((None, None) if grade is not None else (row.get("failure_kind"), None))
        if grade is None:
            assert row["evaluation_completed"] is False
        else:
            assert (row["reward"], row["evaluation_completed"], "_ng_failure_class" in row) == (grade, True, False)
        return
    assert row[FailureReportRow.FAILURE_ID] == event["event_id"]
    persisted = store.failures()[0]
    assert persisted[FailureReportRow.FAILURE_ID] == event["event_id"]
    assert decision.evidence[0].failure_id == event["event_id"]
    assert (decision.evidence[0].attempts, decision.evidence[0].max_attempts) == (1, 3)
    assert row["_ng_failure_class"] == "infrastructure_error"
    assert _policy_evidence(row) == (HARNESS_TERMINATION_UNCONFIRMED, None)
    # A serialized response retains the execution evidence even when no output was emitted.
    assert _policy_replay_is_unsupported(row)


def _sandbox_error(error):
    from nemo_gym.core import PROVIDER_STATUS_UNAVAILABLE
    from nemo_gym.core.failure_kinds import PROVIDER_COMMAND_OUTCOME_UNKNOWN
    from nemo_gym.sandbox.providers.opensandbox.failures import opensandbox_failure

    details = {
        "lost": {"failure_kind": PROVIDER_STATUS_UNAVAILABLE},
        "credentials": {"http_status": 403},
        "protocol": {"failure_kind": PROVIDER_COMMAND_OUTCOME_UNKNOWN},
        "one_timeout": {"cause": TimeoutError()},
    }
    if error == "untyped":
        return TimeoutError("early request timeout")
    return opensandbox_failure(operation="command status", sandbox_id="test", **details[error])


@pytest.mark.parametrize("graded", [True, False])
@pytest.mark.parametrize("cleanup_fails", [True, False])
@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize(
    "agent,error",
    [(agent, "lost") for agent in ("working", "Submitted", "ServiceUnavailableError", "unknown")]
    + [("working", error) for error in ("credentials", "protocol", "one_timeout", "untyped")],
)
async def test_a_trial_that_lost_its_sandbox_is_graded_as_left_unless_the_run_retries_it(
    fixture, monkeypatch, tmp_path, agent, error, retry, cleanup_fails, graded
):
    """The agent's command is lost, and the verifier still grades what is in the sandbox, if it can.

    For an agent that was still working that grade is the result, unless the run asks for a retry. An agent that had
    ended (on a model-server error, say) or that may never have started leaves an infrastructure failure, and so does
    a failed request that does not show the sandbox was lost. Without a grade, only the agent that was still working
    runs again: an answer it had submitted is never replaced.
    """
    from nemo_gym.core import FailureReportRow
    from responses_api_agents.miniswe_sandboxed_agent.harness import MiniSWEHarness
    from tests.unit_tests.eval.recovery.test_recovery_saved_generation import persist_producer_result

    f = fixture
    f.server.config.retry_lost_sandbox = retry
    output = {"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": []}
    turn = {"id": "r", "object": "response", "created_at": 0, "model": "model", "output": [output], "tools": []}
    turn |= {"tool_choice": "auto", "parallel_tool_calls": False}
    trajectory = {
        "info": {} if agent == "working" else {"exit_status": agent},
        "messages": [{"role": "user", "content": "work"}, turn],
    }

    def harness(**kwargs):
        actual = MiniSWEHarness(**kwargs)
        actual.directory.mkdir(parents=True, exist_ok=True)
        actual.setup = AsyncMock()
        actual.close = AsyncMock(side_effect=TimeoutError("cleanup timed out after 70s") if cleanup_fails else None)
        actual.sandbox.upload = AsyncMock()
        actual.sandbox.download = AsyncMock()
        actual._download_artifact = AsyncMock(
            return_value=trajectory, side_effect=OSError("no trajectory") if agent == "unknown" else None
        )
        actual.sandbox.exec = AsyncMock(side_effect=_sandbox_error(error))
        return actual

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    if not graded:
        f.grade.side_effect = RuntimeError("the sandbox is gone")
    row = (await f.agent.run(f.request, f.body)).model_dump(mode="json")
    decision, store, _ = await persist_producer_result(tmp_path / "persisted", monkeypatch, row)

    assert row["evaluation_completed"] is (graded and not (retry and row.get("sandbox_lost_mid_run") is True))
    assert row["reward"] == (0.75 if graded else 0.0) and row["termination"]["reason"] == "infrastructure_error"
    operations = {event["operation"] for event in row[FailureReportRow.EVENTS].values()}
    assert "harness.run" in operations, "the lost sandbox stays on the row"
    if agent != "working" or error != "lost":
        assert "sandbox_lost_mid_run" not in row and row["_ng_failure_class"] == "infrastructure_error"
        assert row[FailureReportRow.FAILURE_ID] in row[FailureReportRow.EVENTS]
        # Only an ungraded agent that left no trajectory has no answer to keep.
        no_answer = agent == "unknown" and not graded
        assert decision.action.value == ("resubmit" if no_answer else "stop") and len(store.failures()) == 1
        assert "scored" not in decision.counts and store.selected("success") == []
        return
    assert row["sandbox_lost_mid_run"] is True
    if retry:
        assert row["evaluation_completed"] is False and row["response"]["status"] == "failed"
        assert "failed while the agent was working" in row["failure_reason"]
        assert decision.action.value == "resubmit" and len(store.pending()) == 1
        assert store.failures()[0]["_ng_attempt_index"] == 0, "each failed attempt is saved with its number"
        return
    if not graded:
        assert decision.action.value == "resubmit" and len(store.pending()) == 1
        return
    assert row["evaluation_completed"] is True and row["mask_sample"] is False
    assert row["infrastructure_error"] is None and "_ng_failure_class" not in row
    assert FailureReportRow.FAILURE_ID not in row
    assert (decision.action.value, store.pending(), store.failures()) == ("noop", [], [])


@pytest.mark.parametrize("graded", [True, False])
@pytest.mark.parametrize("cleanup_fails", [True, False])
@pytest.mark.parametrize(
    "exit_status,http_status,action",
    [
        ("InternalServerError", 500, "resubmit"),
        ("BadGatewayError", 502, "resubmit"),
        ("ServiceUnavailableError", 503, "resubmit"),
        ("BadRequestError", None, "stop"),
        ("Submitted", None, "noop"),
    ],
)
async def test_a_trial_that_the_model_server_cut_off_runs_again(
    fixture, monkeypatch, tmp_path, exit_status, http_status, action, cleanup_fails, graded
):
    """The verifier grades what the agent left when a 5xx reply ended it, but that is not the agent's result.

    A request the model server refused, an answer the agent submitted and a run whose processes may still be alive
    are handled as before.
    """
    from nemo_gym.core import MODEL_REQUEST_ERROR, FailureReportRow
    from responses_api_agents.miniswe_sandboxed_agent.harness import MiniSWEHarness
    from tests.unit_tests.eval.recovery.test_recovery_saved_generation import persist_producer_result

    f = fixture
    output = {"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": []}
    turn = {"id": "r", "object": "response", "created_at": 0, "model": "model", "output": [output], "tools": []}
    turn |= {"tool_choice": "auto", "parallel_tool_calls": False}
    trajectory = {
        "info": {"exit_status": exit_status},
        "messages": [{"role": "user", "content": "work"}, turn],
    }

    def harness(**kwargs):
        actual = MiniSWEHarness(**kwargs)
        actual.directory.mkdir(parents=True, exist_ok=True)
        actual.setup = AsyncMock()
        actual.close = AsyncMock(side_effect=TimeoutError("cleanup timed out after 70s") if cleanup_fails else None)
        actual.sandbox.upload = AsyncMock()
        actual.sandbox.download = AsyncMock()
        actual._download_artifact = AsyncMock(return_value=trajectory)
        return_code = 0 if exit_status == "Submitted" else 1
        actual.sandbox.exec = AsyncMock(
            return_value=SimpleNamespace(return_code=return_code, stdout="", stderr="", error_type=None)
        )
        return actual

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    if not graded:
        f.grade.side_effect = RuntimeError("no grade")
    row = (await f.agent.run(f.request, f.body)).model_dump(mode="json")
    decision, store, _ = await persist_producer_result(tmp_path / "persisted", monkeypatch, row)

    if action == "resubmit" and not cleanup_fails:
        assert decision.action.value == "resubmit" and len(store.pending()) == 1
        assert store.selected("success") == [] and len(store.failures()) == 1
        assert row["failure_kind"] == MODEL_REQUEST_ERROR and row["evaluation_completed"] is False
        assert row[FailureReportRow.EVENTS][row[FailureReportRow.FAILURE_ID]]["http_status"] == http_status
        assert row["failure_reason"].startswith("The model server failed while the agent was working")
        return
    assert row.get("failure_kind") != MODEL_REQUEST_ERROR and row["evaluation_completed"] is graded
    assert store.pending() == []
    if cleanup_fails:
        assert row["failure_kind"] == "harness_termination_unconfirmed" and decision.action.value == "stop"
    elif graded:
        assert decision.action.value == action
        assert len(store.selected("success")) == (action == "noop")


@pytest.mark.parametrize(
    "exit_status,used,context_window,parsed,action",
    [
        ("InternalServerError", 1000, 1000, True, "noop"),
        ("ServiceUnavailableError", 900, 1000, True, "resubmit"),
        ("InternalServerError", 1000, None, True, "resubmit"),
        ("InternalServerError", None, 1000, True, "resubmit"),
        ("InternalServerError", 1000, 1000, False, "resubmit"),
    ],
    ids=[
        "window_used_up",
        "cut_off_by_a_server_cap",
        "window_not_configured",
        "no_token_counts",
        "answer_not_replayed",
    ],
)
async def test_a_server_error_after_a_used_up_context_window_is_graded(
    fixture, monkeypatch, tmp_path, exit_status, used, context_window, parsed, action
):
    """The model that used up its context window gets no second attempt. Any other server error gives one."""
    from responses_api_agents.miniswe_sandboxed_agent.harness import MiniSWEHarness
    from tests.unit_tests.eval.recovery.test_recovery_saved_generation import persist_producer_result

    f = fixture
    output = {"type": "message", "id": "m", "role": "assistant", "status": "completed", "content": []}
    turn = {"id": "r", "object": "response", "created_at": 0, "model": "model", "output": [output], "tools": []}
    turn |= {"tool_choice": "auto", "parallel_tool_calls": False}
    last = turn | {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
    if used is not None:
        last["usage"] = {"input_tokens": 400, "output_tokens": used - 400, "total_tokens": used}
        last["usage"] |= {
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    if not parsed:
        last = {"role": "user", "content": "format error", "extra": {"response": last}}
    trajectory = {
        "info": {"exit_status": exit_status},
        "messages": [{"role": "user", "content": "work"}, turn, last, {"role": "exit", "extra": {}}],
    }

    def harness(**kwargs):
        actual = MiniSWEHarness(**kwargs)
        actual.config = actual.config.model_copy(update={"context_window": context_window})
        actual.directory.mkdir(parents=True, exist_ok=True)
        actual.setup = AsyncMock()
        actual.close = AsyncMock()
        actual.sandbox.upload = AsyncMock()
        actual.sandbox.download = AsyncMock()
        actual._download_artifact = AsyncMock(return_value=trajectory)
        actual.sandbox.exec = AsyncMock(
            return_value=SimpleNamespace(return_code=1, stdout="", stderr="", error_type=None)
        )
        return actual

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    row = (await f.agent.run(f.request, f.body)).model_dump(mode="json")
    decision, store, _ = await persist_producer_result(tmp_path / "persisted", monkeypatch, row)
    assert decision.action.value == action
    assert row["evaluation_completed"] is (action == "noop")
    assert len(store.selected("success")) == (action == "noop")
    if action == "noop":
        assert row["termination"]["detail"] == "ContextWindowExceededError"
        assert row["infrastructure_error"] is None


@pytest.mark.parametrize("evicted", [True, False], ids=["storage_eviction", "container_exit_143"])
async def test_a_storage_eviction_found_by_process_cleanup_is_a_settled_zero_through_collection(
    fixture, monkeypatch, tmp_path, evicted
):
    """The cleanup failure of a real run, through /run, /verify, collection, aggregation and recovery.

    The sandbox's eviction for its own storage limit is a scored zero in the denominator, never retried. A container
    exit 143 alone is no limit evidence: it stays the agent's infrastructure failure, unscored and not settled.
    """
    import subprocess
    import sys
    from copy import deepcopy

    from nemo_gym.core import (
        HARNESS_TERMINATION_UNCONFIRMED,
        FailureBoundary,
        FailureReportRow,
        NgFailureEvent,
        report_for_current_request,
    )
    from nemo_gym.eval.recovery.evidence import COLLECT_SCRIPT, CollectedEvidence, select_managed_evidence
    from nemo_gym.eval.recovery.planner import decide_from_collected
    from nemo_gym.rollouts import (
        IncompleteEvaluationError,
        RolloutCollectionConfig,
        RolloutCollectionHelper,
        RolloutStore,
    )
    from resources_servers.terminal_bench_4.tests.test_resource_limits import (
        CONTAINER_EXIT_CLEANUP,
        STORAGE_EVICTION_CLEANUP,
    )
    from tests.unit_tests.rollouts.test_rollout_collection import FakeResponse, failing_row, install_fake_server_client

    f = fixture
    detail = STORAGE_EVICTION_CLEANUP if evicted else CONTAINER_EXIT_CLEANUP
    lost = RuntimeError(detail.removeprefix("Process cleanup failed: "))

    def harness(**kwargs):
        # What MiniSWEHarness.execute returns when self.close() raised ``lost`` after the run.
        async def execute(budget):
            failure = NgFailureEvent(
                boundary=FailureBoundary.HARNESS,
                failure_kind=HARNESS_TERMINATION_UNCONFIRMED,
                failure_reason="mini-SWE harness termination was not confirmed",
                operation="harness.terminate",
            )
            failure.__cause__ = lost
            return (
                module.empty_response(kwargs["params"], "model"),
                HarnessOutcome(reason="infrastructure_error", detail=f"Process cleanup failed: {lost}"),
                {"harness_version": "test", **FailureReportRow.fields(report_for_current_request(failure))},
            )

        return SimpleNamespace(**kwargs, setup=AsyncMock(), execute=AsyncMock(side_effect=execute))

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    f.body = f.body.model_copy(update={"client_session_id": "owner"})
    await f.server.seed_session(f.request, f.body)
    # The sandbox is gone: any further use of it reports the same loss.
    f.envs[0].quiesce_agent.side_effect = lost
    produced = (await f.agent.run(f.request, f.body)).model_dump(mode="json")
    f.grade.assert_not_awaited()

    job = tmp_path / "job"
    (job / "artifacts").mkdir(parents=True)
    source = job / "input.jsonl"
    source.write_text("".join(json.dumps(failing_row(index)) + "\n" for index in (0, 1)))
    output = job / "artifacts" / "rollouts.jsonl"
    solved = {"reward": 1.0, "response": produced["response"], "evaluation_completed": True}
    aggregated = []

    async def post(*, url_path, json, **kwargs):
        if url_path == "/aggregate_metrics":
            aggregated.append([dict(row) for row in json.verify_responses])
            metrics = await f.agent.aggregate_metrics(json)
            return FakeResponse(200, metrics.model_dump(mode="json"))
        assert url_path == "/run"
        return FakeResponse(200, deepcopy(produced if json["_ng_task_index"] == 0 else solved))

    client = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
    monkeypatch.setattr(
        "nemo_gym.rollouts.rollout_collection.get_global_config_dict", lambda: client.global_config_dict
    )
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(output),
        route_failures_to_sidecar=True,
        disable_health_check=True,
        # As `gym eval submit` sets it: the strict completion gate that blocked the real run.
        require_complete=True,
    )
    aggregate = output.with_name("rollouts_aggregate_metrics.json")
    if evicted:
        await RolloutCollectionHelper().run_from_config(config)
    else:
        with pytest.raises(IncompleteEvaluationError, match=r"1/2 samples completed") as rejected:
            await RolloutCollectionHelper().run_from_config(config)
        assert rejected.value.exit_code == 75 and "No tasks are eligible for retry" not in str(rejected.value)
    store = RolloutStore.read(output)
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(job)], capture_output=True, text=True, check=True
    )
    collected = select_managed_evidence(CollectedEvidence.model_validate_json(raw.stdout), job)
    decision = decide_from_collected(collected, max_infra_retries=3, max_walltime_s=None, live_job=False)
    evidence = {item.identity: item for item in decision.evidence}
    scored = {row["_ng_task_index"]: row for row in store.selected("success")}
    # The cleanup event the harness reported, as the agent's /run reply carries it.
    (event_id,) = produced[FailureReportRow.EVENTS]
    assert produced[FailureReportRow.EVENTS][event_id]["operation"] == "harness.terminate"
    assert produced["termination"]["detail"] == detail

    if not evicted:
        # No limit evidence: the agent's infrastructure failure, routed to the failures sidecar, unscored, retried.
        assert produced[FailureReportRow.FAILURE_ID] == event_id and produced["sandbox_resource_limit"] is None
        (failure,) = store.failures()
        assert failure["_ng_task_index"] == 0 and failure[FailureReportRow.FAILURE_ID] == event_id
        assert failure["failure_kind"] == HARNESS_TERMINATION_UNCONFIRMED and "reward" not in failure
        assert sorted(scored) == [1]
        assert (store.coverage()["complete"], store.coverage()["retryable"]) == (False, 1)
        assert (evidence[(0, 0)].state.value, evidence[(0, 0)].failure_kind) == (
            "retryable",
            HARNESS_TERMINATION_UNCONFIRMED,
        )
        assert decision.action.value == "resubmit" and decision.counts == {"retryable": 1, "scored": 1}
        # The strict gate publishes no score for the incomplete run.
        assert aggregated == [] and not aggregate.exists()
        return

    (metrics,) = json.loads(aggregate.read_text())
    (aggregated_rows,) = aggregated

    # The storage-limit death: a settled zero in the results, its cleanup event kept unselected beside the cause.
    assert FailureReportRow.FAILURE_ID not in produced and produced["failure_kind"] is None
    assert produced["sandbox_resource_limit"] == {"resource": "storage", "detail": detail}
    assert store.failures() == [] and store.pending() == []
    row = scored[0]
    assert (row["reward"], row["evaluation_completed"], row.get("_ng_failure_class")) == (0.0, True, None)
    assert FailureReportRow.FAILURE_ID not in row and list(row[FailureReportRow.EVENTS]) == [event_id]
    assert (store.coverage()["complete"], store.coverage()["successful"]) == (True, 2)
    assert (evidence[(0, 0)].state.value, evidence[(0, 0)].failure_id) == ("scored", None)
    assert decision.action.value == "noop" and decision.counts == {"scored": 2}
    # Both tasks are in the denominator: (0.0 + 1.0) / 2.
    assert sorted((row["_ng_task_index"], row["reward"]) for row in aggregated_rows) == [(0, 0.0), (1, 1.0)]
    assert metrics["key_metrics"]["mean/reward"] == 0.5


@pytest.mark.parametrize("typed", [False, True])
async def test_actual_harness_exec_cause_survives_legacy_verify(fixture, monkeypatch, typed):
    from nemo_gym.core import PROVIDER_UNAVAILABLE, FailureReportRow, NgFailureEvent
    from responses_api_agents.miniswe_sandboxed_agent.harness import MiniSWEHarness

    f = fixture
    failure = OSError("provider command status unavailable")
    if typed:
        reported = NgFailureEvent(
            boundary="harness",
            failure_kind=PROVIDER_UNAVAILABLE,
            failure_reason="provider command status unavailable",
            operation="command.status",
            operation_id="execution-1",
        )
        reported.__cause__ = failure
        failure = reported
    executions = []

    def harness(**kwargs):
        actual = MiniSWEHarness(**kwargs)
        actual.directory.mkdir(parents=True, exist_ok=True)
        actual.setup = AsyncMock()
        actual.close = AsyncMock()
        actual.sandbox.upload = AsyncMock()
        actual.sandbox.download = AsyncMock(side_effect=FileNotFoundError("no saved native trajectory"))

        async def execute(*args, **kwargs):
            executions.append(1)
            raise failure

        actual.sandbox.exec = AsyncMock(side_effect=execute)
        return actual

    monkeypatch.setattr(module, "MiniSWEHarness", harness)
    result = await f.agent.run(f.request, f.body)
    row = result.model_dump(mode="json")
    report = FailureReportRow.report(row)
    selected = report.events[report.failure_id]
    assert row["_ng_failure_class"] == "infrastructure_error"
    assert row["failure_kind"] == "agent_route_failed"
    assert selected.operation == "harness.run" and selected.stage == "agent"
    assert selected.failure_kind == "agent_route_failed"
    if typed:
        cause = report.events[selected.cause_id]
        assert cause.event_id == failure.event_id
        assert cause.operation_id == "execution-1"
        assert cause.failure_kind == PROVIDER_UNAVAILABLE
        assert cause.foreign_error.exception_type.endswith("OSError")
    else:
        assert selected.cause_id is None
        assert selected.foreign_error.exception_type.endswith("OSError")
    assert executions == [1]
    # Grading may complete, but it must not erase the selected execution failure.
    assert row["reward"] == 0.75
    assert f.agent._runs


async def test_a_resumed_rollout_that_was_already_graded_is_answered_without_a_second_episode(fixture):
    """A segment ended after TB4 graded a rollout and before the run saved it. The resumed run sends the rollout again
    as its next attempt, from a new client session. The agent forwards the Gym identity, and TB4 answers from its
    record: no second model loop and no second verification."""
    f = fixture
    gym = {"_ng_run_id": "c" * 32, "_ng_task_index": 3, "_ng_rollout_index": 0}
    first = TerminalBench4RunRequest.model_validate(f.body.model_dump() | gym | {"_ng_attempt_index": 0})
    graded = await f.agent.run(f.request, first)
    assert graded.evaluation_completed and graded.reward == 0.75

    resumed = TerminalBench4RunRequest.model_validate(
        f.body.model_dump() | gym | {"_ng_attempt_index": 1, "rollout_id": "rollout-resumed"}
    )
    replayed = await f.agent.run(SimpleNamespace(session={SESSION_ID_KEY: "next-segment"}, cookies={}), resumed)

    assert f.grade.await_count == 1 and len(f.harnesses) == 1
    assert replayed.reward == 0.75 and replayed.evaluation_completed
    assert replayed.model_dump()["replayed_from"]["attempt_index"] == 0
