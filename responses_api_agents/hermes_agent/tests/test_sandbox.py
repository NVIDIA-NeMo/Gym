# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlparse

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nemo_gym.agents import (
    CLEANUP_PHASE_COUNT,
    STOP_REQUEST_FILE,
    AgentCloseSessionRequest,
    AgentOutcomePolicyConfig,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    OutcomeAction,
    SandboxSession,
    agent_outcome_policy,
    parse_cleanup_receipt,
)
from nemo_gym.agents.base_responses_api_agent import _AgentSessionRecord
from nemo_gym.client import ServerClient
from nemo_gym.core import EpisodeId, NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming, TaskId
from nemo_gym.sandbox import SandboxPythonRuntime
from nemo_gym.trajectory import AgentEpisode, AgentObservationBundle
from responses_api_agents.hermes_agent import sandbox as hermes_sandbox
from responses_api_agents.hermes_agent.app import (
    AGENT_TIMEOUT_METADATA_KEY,
    HermesAgent,
    HermesAgentConfig,
    HermesAgentRunRequest,
)
from responses_api_agents.hermes_agent.sandbox import HarnessProcessInfo, HermesSandboxSession, parse_runtime_info


@pytest.fixture
def agent(monkeypatch):
    result = HermesAgent(
        config=HermesAgentConfig(
            host="127.0.0.1",
            port=8080,
            name="hermes",
            entrypoint="app.py",
            resources_server={"type": "resources_servers", "name": "resources"},
            model_server={"type": "responses_api_models", "name": "model"},
            enabled_toolsets=["terminal"],
            max_tokens=500,
            temperature=0.7,
        ),
        server_client=MagicMock(spec=ServerClient, global_config_dict={}),
    )

    def resolve_model_base_url(*args, trained=True, agent_instance=None):
        # As in a run that carries sampling values: a role the framework does not train gets null.
        prefix = f"/ng-agent-instance/{agent_instance}" if agent_instance else ""
        return f"http://model:8000/ng-rollout/episode-a1{prefix}{'' if trained else '/ng-sampling/null'}/v1"

    monkeypatch.setattr(HermesAgent, "resolve_model_base_url", resolve_model_base_url)
    return result


@pytest.fixture
def state():
    sandbox = AsyncMock()
    sandbox.exec.return_value = SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None)
    return HermesSandboxSession(
        request=AgentSeedSessionRequest(
            agent_session_id="session",
            episode_id=EpisodeId(rollout_id="episode", attempt=1),
            task_id=TaskId(taskset="test", task_id="task"),
            sandbox_access={
                "connection": {
                    "kind": "direct",
                    "provider_config_ref": "provider",
                    "descriptor": {"sandbox_id": "task-box"},
                },
                "workdir": "/app",
            },
        ),
        session=SandboxSession(
            sandbox=sandbox, workdir="/app", session_dir="/tmp/nemo-gym-hermes-sessions/session", harness="Hermes"
        ),
    )


@pytest.mark.parametrize("gzip_enabled", [False, True])
async def test_gzip_helper_is_uploaded_only_when_enabled(state, gzip_enabled):
    await state.stage_activation({"gzip_requests_enabled": gzip_enabled})

    uploaded = {call.args[0].name for call in state.session.sandbox.upload.await_args_list}
    assert ("request_gzip.py" in uploaded) is gzip_enabled


def mock_json_download(sandbox, **kwargs):
    """Supply files through the real text utility's sandbox download boundary."""
    download = AsyncMock(**kwargs)

    async def write_download(path, destination):
        Path(destination).write_text(json.dumps(await download(sandbox, path)), encoding="utf-8")

    sandbox.download = AsyncMock(side_effect=write_download)
    return download


def request(state):
    return SimpleNamespace(
        session={"agent_session_id": "session"}, path_params={"rollout_id": state.request.episode_id.capture_key}
    )


def episode(agent):
    body = NeMoGymResponseCreateParamsNonStreaming(input="task")
    return AgentEpisode(
        response=agent._response_from_result(
            body=body,
            result={"completed": True, "messages": [{"role": "assistant", "content": "done"}]},
            model_name="model",
        ),
        observations=AgentObservationBundle(source="hermes"),
    )


async def test_unbound_compatibility_run_fails_before_calling_resources(agent):
    agent.config.resources_server = None
    agent.server_client.post = AsyncMock()
    with pytest.raises(HTTPException, match="/run requires resources_server") as error:
        await agent.run(
            SimpleNamespace(session={}, cookies={}),
            HermesAgentRunRequest(responses_create_params={"input": "task"}),
        )
    assert error.value.status_code == 422
    agent.server_client.post.assert_not_awaited()


def test_gzip_rejects_local_execution_before_calling_resources(agent):
    agent.config.gzip_requests_enabled = True
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/responses", json={"input": "task"})
        assert response.status_code == 422
        assert (
            response.json()["detail"]
            == "Hermes requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
        )

        run = client.post("/run", json={"responses_create_params": {"input": "task"}})
        assert run.status_code == 422
        assert (
            run.json()["detail"]
            == "Hermes requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
        )
    agent.server_client.post.assert_not_called()


async def test_unbound_direct_responses_remains_available(agent):
    agent.config.resources_server = None
    result = episode(agent)
    agent._create_response = AsyncMock(return_value=result.response)
    response = await agent.responses(
        SimpleNamespace(session={}, path_params={}), NeMoGymResponseCreateParamsNonStreaming(input="task")
    )
    assert response == result.response
    agent._create_response.assert_awaited_once()


@pytest.mark.parametrize("bind_resources", [True, False])
def test_http_close_retry_and_stale_activation_never_fall_back(agent, state, bind_resources):
    if not bind_resources:
        agent.config.resources_server = None
    agent._initialize_agent_session_state = AsyncMock(return_value=state)
    agent._run_sandbox_episode = AsyncMock(return_value=episode(agent))
    agent._create_response = AsyncMock(side_effect=AssertionError("host fallback"))
    agent._create_episode = AsyncMock(side_effect=AssertionError("host fallback"))
    with TestClient(agent.setup_webserver()) as client:
        seed = client.post("/v1/agent_sessions", json=state.request.model_dump(mode="json"))
        assert seed.status_code == 200
        assert state.task is None
        assert not state.session.launch_started and state.session.cleanup is None
        assert client.post("/v1/agent_sessions", json=state.request.model_dump(mode="json")).status_code == 200
        path = f"/ng-rollout/{state.request.episode_id.capture_key}/v1/responses"
        activation = client.post(path, json={"input": "task"})
        assert activation.status_code == 200
        assert state.task is not None
        assert state.task.done()
        replay = client.post(path, json={"input": "task"})
        assert replay.status_code == 200
        assert replay.json() == activation.json()
        assert client.post(path, json={"input": "different task"}).status_code == 409
        close = {
            "agent_session_id": seed.json()["agent_session_id"],
            "episode_id": state.request.episode_id.model_dump(),
        }
        first = client.post("/v1/agent_sessions/close", json=close)
        retry = client.post("/v1/agent_sessions/close", json=close)
        assert first.status_code == retry.status_code == 200
        assert agent._session_records["session"].closing
        assert first.json() == retry.json()
        assert client.post(path, json={"input": "task"}).status_code == 409
        assert client.post("/run", json={"responses_create_params": {"input": "task"}}).status_code == 409
        wrong = dict(close, episode_id={"rollout_id": "other"})
        assert client.post("/v1/agent_sessions/close", json=wrong).status_code == 409
    assert agent._run_sandbox_episode.await_count == 1
    state.session.sandbox.disconnect.assert_awaited_once()
    state.session.sandbox.stop.assert_not_awaited()


async def test_invalid_activation_keeps_session_ready(agent: HermesAgent, state: HermesSandboxSession) -> None:
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    agent._run_sandbox_episode = AsyncMock(return_value=episode(agent))
    with pytest.raises(HTTPException) as error:
        await agent.responses(request(state), NeMoGymResponseCreateParamsNonStreaming(input="task", top_p=0.9))
    assert error.value.status_code == 422
    assert state.task is None
    agent._run_sandbox_episode.assert_not_awaited()

    await agent.responses(request(state), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    assert state.task is not None
    agent._run_sandbox_episode.assert_awaited_once()


async def test_close_cancels_activation_and_its_replay(agent, state):
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def activate(**kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    agent._run_sandbox_episode = AsyncMock(side_effect=activate)
    body = NeMoGymResponseCreateParamsNonStreaming(input="task")
    running = asyncio.create_task(agent.responses(request(state), body))
    await asyncio.wait_for(started.wait(), 5)
    assert state.task is not None
    with pytest.raises(HTTPException) as error:
        await agent.responses(request(state), body.model_copy(update={"temperature": 0.2}))
    assert error.value.status_code == 409
    replay = asyncio.create_task(agent.responses(request(state), body))
    await asyncio.sleep(0)
    close = AgentCloseSessionRequest(agent_session_id="session", episode_id=state.request.episode_id)
    first, second = await asyncio.gather(
        agent.close_agent_session(request(state), close), agent.close_agent_session(request(state), close)
    )
    assert first == second
    assert stopped.is_set()
    assert agent._session_records["session"].closing
    with pytest.raises(asyncio.CancelledError):
        await running
    with pytest.raises(asyncio.CancelledError):
        await replay
    agent._run_sandbox_episode.assert_awaited_once()
    state.session.sandbox.disconnect.assert_awaited_once()


async def test_activation_replay_survives_disconnected_waiter(agent, state):
    started = asyncio.Event()
    finish = asyncio.Event()
    expected = episode(agent)

    async def activate(**kwargs):
        started.set()
        await finish.wait()
        return expected

    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    agent._run_sandbox_episode = AsyncMock(side_effect=activate)
    body = NeMoGymResponseCreateParamsNonStreaming(input="task")
    original = asyncio.create_task(agent.responses(request(state), body))
    await asyncio.wait_for(started.wait(), 5)
    replay = asyncio.create_task(agent.responses(request(state), body.model_copy(deep=True)))
    await asyncio.sleep(0)
    try:
        assert not replay.done()
        original.cancel()
        with pytest.raises(asyncio.CancelledError):
            await original
        assert not state.task.done()
        assert not state.task.cancelling()
        # The request retained for comparison must not alias the caller's mutable model.
        body.input = "changed after dispatch"
        with pytest.raises(HTTPException) as error:
            await agent.responses(request(state), body)
        assert error.value.status_code == 409
        finish.set()
        assert await asyncio.wait_for(replay, 5) == expected.response
        assert await agent.responses(request(state), NeMoGymResponseCreateParamsNonStreaming(input="task")) == (
            expected.response
        )
        agent._run_sandbox_episode.assert_awaited_once()
        assert state.observations == expected.observations
    finally:
        finish.set()
        await asyncio.gather(original, replay, return_exceptions=True)
        await agent.close_agent_session(
            request(state), AgentCloseSessionRequest(agent_session_id="session", episode_id=state.request.episode_id)
        )


@pytest.mark.parametrize(
    "error_message,outcome,retryable",
    [
        *[
            (
                f"{prefix}{status} controlled model failure",
                {"failure_kind": "model_request_error", "status_code": status},
                status in {429, 500},
            )
            for status in (400, 401, 422, 429, 500)
            for prefix in ("HTTP ", "Error code: ")
        ],
        ("Request timed out.", {"failure_kind": "model_transport_error"}, True),
        ("Request timed out: upstream read", {"failure_kind": "model_transport_error"}, True),
        ("Connection error: reset by peer", {"failure_kind": "model_transport_error"}, True),
        ("All connection attempts failed: refused", {"failure_kind": "model_transport_error"}, True),
        ("Provider said Connection error", {"failure_kind": "unknown"}, True),
    ],
)
def test_provider_failure_is_reported_and_replays_without_rerunning(agent, state, error_message, outcome, retryable):
    agent._initialize_agent_session_state = AsyncMock(return_value=state)
    state.upload_json = AsyncMock()
    mock_json_download(
        state.session.sandbox,
        side_effect=[
            {"cleanup_confirmed": True, "error": None},
            {
                "result": {"failed": True, "error": error_message, "messages": []},
                "runtime": {"hostname": "sandbox", "pid": 123},
            },
        ],
    )
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/v1/agent_sessions", json=state.request.model_dump(mode="json")).status_code == 200
        path = f"/ng-rollout/{state.request.episode_id.capture_key}/v1/responses"
        for _ in range(2):
            response = client.post(path, json={"input": "task"})
            assert response.status_code == 200
            assert response.json()["status"] == "failed"
            assert json.loads(response.json()["metadata"]["ng_agent_outcome"]) == outcome
            assert response.json()["error"]["message"] == error_message
            policy = agent_outcome_policy(NeMoGymResponse.model_validate(response.json()))
            assert (policy == OutcomeAction.RETRY) is retryable
            assert (policy == OutcomeAction.VERIFY) is (outcome.get("status_code") in {400, 422})
        state.upload_json.assert_awaited_once()
        assert state.session.cleanup is not None and state.session.cleanup["cleanup_confirmed"] is True
        close = client.post(
            "/v1/agent_sessions/close",
            json={"agent_session_id": "session", "episode_id": state.request.episode_id.model_dump()},
        )
        assert close.status_code == 200
    state.session.sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("runner_started", [False, True], ids=["not-launched", "cleanup-confirmed"])
async def test_close_failure_keeps_session_for_retry(
    agent: HermesAgent, state: HermesSandboxSession, runner_started: bool
) -> None:
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    if runner_started:
        state.session.launch_started = True
        download_json = mock_json_download(
            state.session.sandbox, return_value={"cleanup_confirmed": True, "error": None}
        )
    state.session.sandbox.exec.side_effect = [
        SimpleNamespace(return_code=1, error_type=None),
        SimpleNamespace(return_code=0, error_type=None),
    ]
    close = AgentCloseSessionRequest(agent_session_id="session", episode_id=state.request.episode_id)
    with pytest.raises(RuntimeError, match="session files"):
        await agent.close_agent_session(request(state), close)
    assert agent._session_records["session"].state is state
    assert agent._session_records["session"].closing
    assert (state.session.cleanup is not None) == runner_started
    state.session.sandbox.disconnect.assert_not_awaited()
    with pytest.raises(HTTPException):
        await agent.responses(request(state), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    await agent.close_agent_session(request(state), close)
    state.session.sandbox.disconnect.assert_awaited_once()
    if runner_started:
        download_json.assert_awaited_once()


@pytest.mark.parametrize("receipt", [None, {"cleanup_confirmed": False, "error": "cleanup failed"}])
@pytest.mark.parametrize("launch_started,cleanup", [(False, None), (True, None), (True, {"cleanup_confirmed": True})])
async def test_owned_close_falls_back_to_stop_when_exec_unavailable(agent, state, receipt, launch_started, cleanup):
    state.session.owns_sandbox = True
    state.session.launch_started = launch_started
    state.session.cleanup = cleanup
    state.observations = AgentObservationBundle(source="hermes")
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    download_json = mock_json_download(state.session.sandbox, return_value=receipt)
    if receipt is None:
        download_json.side_effect = FileNotFoundError("missing cleanup receipt")
    state.session.sandbox.exec.side_effect = AssertionError("Owned close must not depend on sandbox exec")
    close = AgentCloseSessionRequest(agent_session_id="session", episode_id=state.request.episode_id)

    response = await agent.close_agent_session(request(state), close)
    assert response.agent_observations == state.observations
    assert state.session.sandbox_stopped
    assert agent._session_records["session"].state is None
    assert await agent.close_agent_session(request(state), close) == response
    state.session.sandbox.stop.assert_awaited_once()
    state.session.sandbox.disconnect.assert_not_awaited()
    if launch_started and cleanup is None:
        state.session.sandbox.exec.assert_awaited_once()
        assert download_json.await_count >= 1
    else:
        state.session.sandbox.exec.assert_awaited_once()
        assert "mv /tmp/nemo-gym-hermes-sessions/session" in state.session.sandbox.exec.await_args.args[0]
        download_json.assert_not_awaited()


@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError, asyncio.CancelledError])
async def test_owned_stop_failure_keeps_close_retryable(agent, state, failure):
    state.session.owns_sandbox = True
    state.session.launch_started = True
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    state.session.sandbox.stop.side_effect = [failure("stop failed"), None]
    download_json = mock_json_download(state.session.sandbox, side_effect=FileNotFoundError("missing cleanup receipt"))
    close = AgentCloseSessionRequest(agent_session_id="session", episode_id=state.request.episode_id)

    with pytest.raises(failure):
        await agent.close_agent_session(request(state), close)
    assert agent._session_records["session"].state is state
    assert agent._session_records["session"].closing
    assert state.session.launch_started and state.session.cleanup is None and not state.session.sandbox_stopped
    assert "session" not in agent._fenced_session_records
    response = await agent.close_agent_session(request(state), close)
    assert await agent.close_agent_session(request(state), close) == response
    assert state.session.sandbox.stop.await_count == 2
    assert state.session.sandbox_stopped
    state.session.sandbox.disconnect.assert_not_awaited()
    assert state.session.sandbox.exec.await_count == 2
    assert download_json.await_count == 4


async def test_owned_stop_precedes_waiting_for_cancelled_activation(agent, state):
    state.session.owns_sandbox = True
    state.session.launch_started = True
    agent.config.session_close_timeout_seconds = 0.1
    started, stopped = asyncio.Event(), asyncio.Event()

    async def activation():
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            # Model an activation whose cleanup cannot finish until the container stops.
            await stopped.wait()
            raise

    state.session.sandbox.stop.side_effect = lambda **_: stopped.set()
    download_json = mock_json_download(state.session.sandbox, side_effect=FileNotFoundError("missing cleanup receipt"))
    state.task = asyncio.create_task(activation())
    await started.wait()
    try:
        await agent._close_agent_session_state(state)
        assert state.task.cancelled()
        assert state.session.sandbox_stopped
        state.session.sandbox.stop.assert_awaited_once()
        state.session.sandbox.exec.assert_awaited_once()
        assert download_json.await_count == 2
    finally:
        stopped.set()
        if not state.task.done():
            state.task.cancel()
        await asyncio.gather(state.task, return_exceptions=True)


@pytest.mark.parametrize("failure", [TimeoutError, asyncio.CancelledError])
async def test_unavailable_remote_fence_still_blocks_close(agent, state, failure):
    # Losing contact with the sandbox is not proof that its pending launch is fenced.
    state.session.sandbox.exec.side_effect = [failure("launch status unavailable"), SimpleNamespace(return_code=0)]
    mock_json_download(state.session.sandbox, side_effect=FileNotFoundError("missing cleanup receipt"))
    state.upload_json = AsyncMock()
    with pytest.raises(failure):
        await agent._run_sandbox_episode(
            body=NeMoGymResponseCreateParamsNonStreaming(input="task"),
            agent_session_id="session",
            state=state,
        )
    assert state.session.launch_started and state.session.cleanup is None and not state.session.sandbox_stopped
    state.session.sandbox.exec.side_effect = None
    with pytest.raises(RuntimeError, match="launch outcome is unknown"):
        await agent._close_agent_session_state(state)
    state.session.sandbox.disconnect.assert_not_awaited()


@pytest.fixture
def local_runner(agent, state, monkeypatch, tmp_path):
    """Execute the actual launch/close shell commands and exchange files, without a remote provider."""
    directory = tmp_path / "session"
    directory.mkdir()
    state.session.session_dir = str(directory)
    state.session.workdir = str(tmp_path)
    # This fixture runs real subprocesses; keep deadline behavior tests on their own short budgets.
    agent.config.session_close_timeout_seconds = 15
    monkeypatch.setattr(hermes_sandbox, "_SANDBOX_PYTHON", sys.executable)
    monkeypatch.setattr(
        hermes_sandbox, "_SANDBOX_RUNNER", str(Path(hermes_sandbox.__file__).with_name("sandbox_runner.py"))
    )
    state.session.sandbox.upload.side_effect = shutil.copyfile
    state.session.sandbox.download.side_effect = shutil.copyfile

    async def execute(command, **kwargs):
        process = await asyncio.create_subprocess_exec(
            "sh",
            "-c",
            command,
            cwd=kwargs.get("cwd"),
            start_new_session=True,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=30)
            return SimpleNamespace(
                return_code=process.returncode,
                stdout=stdout.decode(errors="replace"),
                stderr=stderr.decode(errors="replace"),
                error_type=None,
            )
        finally:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()

    state.session.sandbox.exec.side_effect = execute
    return execute


@pytest.mark.parametrize("failure", ["cancel", "failed-before-spawn"])
async def test_close_fences_a_launch_that_never_reached_the_shell(agent, state, local_runner, failure):
    waiting = asyncio.Event()
    semaphore = asyncio.Semaphore(0)
    commands = []

    async def queued_exec(command, **kwargs):
        if " && exec " in command:
            commands.append(command)
            waiting.set()
            if failure == "cancel":
                await semaphore.acquire()
            raise OSError("provider failed before spawning the shell")
        return await local_runner(command, **kwargs)

    state.session.sandbox.exec.side_effect = queued_exec
    state.task = asyncio.create_task(
        agent._run_sandbox_episode(
            body=NeMoGymResponseCreateParamsNonStreaming(input="task"), agent_session_id="session", state=state
        )
    )
    await asyncio.wait_for(waiting.wait(), timeout=2)
    if failure == "cancel":
        state.task.cancel()
    with pytest.raises(asyncio.CancelledError if failure == "cancel" else OSError):
        await state.task
    assert state.session.cleanup is not None and state.session.cleanup["cleanup_confirmed"] is True
    directory = Path(state.session.session_dir)
    assert (directory / "launch.claim").readlink() == Path("stop")
    assert json.loads((directory / "cleanup.json").read_text())["cleanup_confirmed"] is True

    # A delayed delivery cannot launch, before or after close removes the session directory.
    assert (await local_runner(commands[0])).return_code == 0
    assert not (directory / "supervisor.pid").exists()
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    close = AgentCloseSessionRequest(agent_session_id="session", episode_id=state.request.episode_id)
    first = await agent.close_agent_session(request(state), close)
    assert await agent.close_agent_session(request(state), close) == first
    state.session.sandbox.disconnect.assert_awaited_once()
    assert not directory.exists()
    assert (await local_runner(commands[0])).return_code == 0
    assert not directory.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="The process supervisor requires Linux")
@pytest.mark.parametrize("owned", [False, True])
async def test_close_preserves_interrupted_observations_before_release(
    agent, state, local_runner, monkeypatch, tmp_path, owned
):
    ready = tmp_path / "worker-ready"
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import json,os,pathlib,signal,sys,time\n"
        "def interrupted(*args):\n"
        "    output = {'result': {'completed': False, 'interrupted': True, 'stop_reason': 'cancelled', "
        "'messages': [{'role': 'assistant', 'content': 'partial answer'}]}, "
        "'observations': {'invocations': [{'invocation_id': 'root', 'status': 'incomplete', "
        "'model_response_ids': ['partial-completion']}]}, "
        "'runtime': {'hostname': 'sandbox', 'pid': os.getpid()}}\n"
        "    pathlib.Path(sys.argv[2]).write_text(json.dumps(output))\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, interrupted)\n"
        f"pathlib.Path({str(ready)!r}).touch()\n"
        "while True: time.sleep(0.01)\n"
    )
    monkeypatch.setattr(hermes_sandbox, "_SANDBOX_RUNNER", str(worker))
    state.session.owns_sandbox = owned
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    running = asyncio.create_task(
        agent.responses(request(state), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    )
    try:
        async with asyncio.timeout(5):
            while not ready.exists():
                await asyncio.sleep(0.01)
        close = AgentCloseSessionRequest(agent_session_id="session", episode_id=state.request.episode_id)
        result = await agent.close_agent_session(request(state), close)
        assert result.agent_observations.gaps == []
        invocation = result.agent_observations.records[0]
        assert invocation.status == "incomplete"
        assert invocation.model_calls[0].response_id == "partial-completion"
        assert state.session.artifacts["result"]["messages"][0]["content"] == "partial answer"
        assert state.session.cleanup["cleanup_confirmed"] is True
        assert await agent.close_agent_session(request(state), close) == result
        if owned:
            state.session.sandbox.stop.assert_awaited_once()
        else:
            assert not Path(state.session.session_dir).exists()
            state.session.sandbox.disconnect.assert_awaited_once()
    finally:
        await state.close(2)
        await asyncio.gather(running, return_exceptions=True)


async def test_close_can_recover_a_stop_claim_with_no_receipt(agent, state, local_runner):
    directory = Path(state.session.session_dir)
    # The first close won the claim but was interrupted before publishing its receipt.
    (directory / "launch.claim").symlink_to("stop")
    state.session.launch_started = True
    await state.session.stop_harness(timeout=agent.config.session_close_timeout_seconds)
    assert state.session.cleanup is not None and state.session.cleanup["cleanup_confirmed"] is True
    assert json.loads((directory / "cleanup.json").read_text())["cleanup_confirmed"] is True


@pytest.mark.parametrize("confirmed", [True, False])
async def test_receipt_download_failure_never_signals_a_reused_pid(agent, state, local_runner, tmp_path, confirmed):
    directory = Path(state.session.session_dir)
    signaled = tmp_path / "unrelated-process-signaled"
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, lambda *_: pathlib.Path(sys.argv[1]).touch()); "
        "print('ready', flush=True); time.sleep(30)",
        str(signaled),
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        assert await child.stdout.readline() == b"ready\n"
        (directory / "supervisor.pid").write_text(str(child.pid))
        (directory / "launch.claim").symlink_to("launch")
        (directory / "cleanup.json").write_text(json.dumps({"cleanup_confirmed": confirmed, "error": None}))
        original_download = state.session.sandbox.download
        attempts = 0

        async def transient_download(*args):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise OSError("transient download failure")
            return await original_download(*args)

        state.session.sandbox.download = AsyncMock(side_effect=transient_download)
        state.session.launch_started = True
        if confirmed:
            await state.session.stop_harness(timeout=agent.config.session_close_timeout_seconds)
        else:
            with pytest.raises(RuntimeError, match="termination was not confirmed"):
                await state.session.stop_harness(timeout=agent.config.session_close_timeout_seconds)
        await asyncio.sleep(0.05)
        assert not signaled.exists()
        assert child.returncode is None
    finally:
        child.kill()
        await child.wait()


@pytest.mark.parametrize(
    "field", ["sandbox_runner_timeout_seconds", "sandbox_install_timeout_seconds", "session_close_timeout_seconds"]
)
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_session_deadlines_are_finite_and_positive(agent, field, value):
    with pytest.raises(ValidationError, match=field):
        HermesAgentConfig.model_validate(agent.config.model_dump() | {field: value})


async def test_borrowed_close_confirms_cleanup_before_cancelling_provider_exec(agent, state):
    entered, confirmed = asyncio.Event(), asyncio.Event()

    async def execute():
        entered.set()
        try:
            await asyncio.Future()
        finally:
            assert confirmed.is_set(), "Provider exec was cancelled before remote cleanup"

    async def terminate(*, timeout):
        assert not state.task.cancelling()
        state.session.cleanup = {"cleanup_confirmed": True, "error": None, "return_code": None, "timed_out": False}
        confirmed.set()

    state.session.stop_harness = AsyncMock(side_effect=terminate)
    state.task = asyncio.create_task(execute())
    await entered.wait()
    try:
        await agent._close_agent_session_state(state)
        assert state.task.cancelled()
        state.session.sandbox.disconnect.assert_awaited_once()
    finally:
        confirmed.set()
        state.task.cancel()
        await asyncio.gather(state.task, return_exceptions=True)


async def test_close_retires_the_launch_path_before_removing_its_fence(
    agent, state, local_runner, monkeypatch, tmp_path
):
    directory = Path(state.session.session_dir)
    retired = Path(f"{state.session.session_dir}.closed")
    state.session.launch_started = True
    commands = tmp_path / "bin"
    commands.mkdir()
    remove = commands / "rm"
    remove.write_text("#!/bin/sh\nexit 1\n")
    remove.chmod(0o755)
    with monkeypatch.context() as patch:
        patch.setenv("PATH", f"{commands}{os.pathsep}{os.environ['PATH']}")
        with pytest.raises(RuntimeError, match="Could not remove Hermes session files"):
            await agent._close_agent_session_state(state)
    assert not directory.exists()
    assert (retired / "launch.claim").readlink() == Path("stop")
    state.session.sandbox.disconnect.assert_not_awaited()
    # Retry completes removal using the stable retired path, without reopening the launch path.
    await agent._close_agent_session_state(state)
    assert not retired.exists()
    state.session.sandbox.disconnect.assert_awaited_once()


async def test_launch_claim_without_pid_is_not_proof_of_cleanup(agent, state, local_runner):
    directory = Path(state.session.session_dir)
    (directory / "launch.claim").symlink_to("launch")
    state.session.launch_started = True
    with pytest.raises(RuntimeError, match="launch outcome is unknown"):
        await agent._close_agent_session_state(state)
    assert state.session.launch_started and state.session.cleanup is None and not state.session.sandbox_stopped
    assert not (directory / "cleanup.json").exists()
    state.session.sandbox.disconnect.assert_not_awaited()


async def test_stop_before_launch_closes_without_starting_a_worker(agent, state, local_runner, tmp_path):
    directory = Path(state.session.session_dir)
    (directory / STOP_REQUEST_FILE).touch()
    state.task = asyncio.create_task(
        agent._run_sandbox_episode(
            body=NeMoGymResponseCreateParamsNonStreaming(input="task"), agent_session_id="session", state=state
        )
    )
    try:
        with pytest.raises(RuntimeError, match="exited without output"):
            await state.task
        assert state.session.cleanup is not None and state.session.cleanup["cleanup_confirmed"] is True
        # The stop request fenced the launch, and the receipt says so.
        assert json.loads((directory / "cleanup.json").read_text()) == {
            "cleanup_confirmed": True,
            "error": None,
            "return_code": None,
            "timed_out": False,
            "stopped": True,
        }
        await agent._close_agent_session_state(state)
        state.session.sandbox.disconnect.assert_awaited_once()
    finally:
        if not state.task.done():
            state.task.cancel()
        await asyncio.gather(state.task, return_exceptions=True)


async def test_seed_import_check_ignores_task_hermes_home(tmp_path):
    private_home, task_home = tmp_path / "runtime-home", tmp_path / "task-home"
    private_home.mkdir()
    task_home.mkdir()
    from responses_api_agents.hermes_agent.runtime import host_python

    code = (
        hermes_sandbox._HERMES_RUNTIME.import_check
        + "; import json, run_agent; print(json.dumps(str(run_agent._hermes_home)))"
    )
    process = await asyncio.create_subprocess_exec(
        str(host_python()),
        "-I",
        "-c",
        code,
        cwd=task_home,
        env={**os.environ, "HOME": str(private_home), "HERMES_HOME": str(task_home / ".hermes")},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=30)
    assert process.returncode == 0, stderr.decode(errors="replace")
    assert json.loads(stdout.splitlines()[-1]) == str(private_home / ".hermes")
    assert not list(task_home.iterdir())


async def test_the_runner_ignores_task_python_settings_but_preserves_them_for_tools(state, tmp_path, monkeypatch):
    harness, task = tmp_path / "harness", tmp_path / "task"
    harness.mkdir()
    task.mkdir()
    (harness / "sibling.py").write_text("VALUE = 'trusted'\n")
    # These modules must not be imported by the harness, even when PYTHONPATH includes the task.
    (task / "json.py").write_text("raise RuntimeError('task json imported')\n")
    (task / "task_only.py").write_text("VALUE = 'task'\n")
    runner = harness / "runner.py"
    runner.write_text(
        "import importlib.util, json, subprocess, sibling\n"
        "assert sibling.VALUE == 'trusted'\n"
        "assert importlib.util.find_spec('task_only') is None\n"
        "print(json.dumps(subprocess.check_output(['python'], text=True).splitlines()))\n"
    )
    task_python = task / "python"
    task_python.write_text(
        '#!/bin/sh\nprintf "%s\\n" "task-python" "$HOME" "$PATH" "$VIRTUAL_ENV" '
        '"$PYTHONPATH" "$PYTHONHOME" "$PYTHONUSERBASE"\npwd\n'
    )
    task_python.chmod(0o755)
    task_env = {
        "HOME": str(task / "home"),
        "PATH": f"{task}:{os.environ['PATH']}",
        "VIRTUAL_ENV": str(task / "venv"),
        "PYTHONPATH": str(task),
        "PYTHONHOME": str(task / "not-a-python-install"),
        "PYTHONUSERBASE": str(task / "user-site"),
    }
    monkeypatch.setattr(hermes_sandbox, "_SANDBOX_PYTHON", sys.executable)
    monkeypatch.setattr(hermes_sandbox, "_SANDBOX_RUNNER", str(runner))
    state.upload_json = AsyncMock()
    command = await state.stage_activation({})
    process = await asyncio.create_subprocess_exec(
        *command.argv,
        cwd=task,
        env={**os.environ, **task_env},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=10)
    assert process.returncode == 0, stderr.decode(errors="replace")
    assert json.loads(stdout) == ["task-python", *task_env.values(), str(task)]


def test_cleanup_and_runtime_are_independent():
    cleanup = {"return_code": 0, "timed_out": False, "cleanup_confirmed": True, "error": None}
    assert parse_cleanup_receipt(cleanup) == cleanup
    runtime = HarnessProcessInfo.model_validate({"hostname": "sandbox", "pid": 123})
    assert runtime.hostname == "sandbox" and runtime.pid == 123
    assert runtime.python is None
    with pytest.raises(ValueError, match="termination was not confirmed"):
        parse_cleanup_receipt(runtime.model_dump())
    with pytest.raises(ValidationError):
        HarnessProcessInfo.model_validate(cleanup)


@pytest.mark.parametrize("invalid", [{"pid": "123"}, {"hostname": 123}, {"python": 123}, {"return_code": 0}])
def test_runtime_info_keeps_strict_validation(invalid):
    with pytest.raises(ValidationError):
        HarnessProcessInfo.model_validate({"hostname": "sandbox", "pid": 123, **invalid})


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {},
        {"hostname": "sandbox", "pid": "123"},
        {"hostname": "sandbox", "pid": 123, "python": {"secret": "do not log"}},
    ],
)
def test_malformed_runtime_info_is_optional_and_logs_without_payload(payload, caplog):
    assert parse_runtime_info(payload) is None
    assert "runtime metadata" in caplog.text
    assert "do not log" not in caplog.text


def test_hermes_runtime_uses_the_same_schema():
    payload = {"hostname": "sandbox", "pid": 123, "python": "/opt/hermes/bin/python"}
    assert HarnessProcessInfo.model_validate(payload).model_dump() == payload
    assert parse_runtime_info(payload).model_dump() == payload
    for field in ("hostname", "pid"):
        with pytest.raises(ValidationError):
            HarnessProcessInfo.model_validate({key: value for key, value in payload.items() if key != field})


@pytest.mark.parametrize("runtime", [None, {}, {"hostname": "sandbox", "pid": "123"}])
async def test_invalid_runtime_preserves_response_and_cleanup(agent, state, runtime):
    state.upload_json = AsyncMock()
    mock_json_download(
        state.session.sandbox,
        side_effect=[
            {"cleanup_confirmed": True, "error": None},
            {
                "result": {
                    "completed": True,
                    "messages": [{"role": "user", "content": "task"}, {"role": "assistant", "content": "done"}],
                },
                "observations": {"invocations": [{"invocation_id": "root", "model_response_ids": ["completion"]}]},
                "runtime": runtime,
            },
        ],
    )
    result = await agent._run_sandbox_episode(
        body=NeMoGymResponseCreateParamsNonStreaming(input="task"), agent_session_id="session", state=state
    )
    assert result.response.status == "completed"
    assert result.response.output[-1].content[0].text == "done"
    assert result.response.metadata["harness_execution"] == "sandbox"
    assert not {"harness_hostname", "harness_pid", "harness_python"}.intersection(result.response.metadata)
    assert result.observations.records[0].model_calls[0].response_id == "completion"
    assert [gap.code for gap in result.observations.gaps] == ["runtime_info_unavailable"]
    assert state.session.cleanup is not None and state.session.cleanup["cleanup_confirmed"] is True
    close = await agent._close_agent_session_state(state)
    assert close.agent_observations == result.observations
    state.session.sandbox.disconnect.assert_awaited_once()
    state.session.sandbox.stop.assert_not_awaited()


async def test_close_preserves_runtime_gap_after_runner_error(agent, state):
    state.upload_json = AsyncMock()
    mock_json_download(
        state.session.sandbox,
        side_effect=[
            {"cleanup_confirmed": True, "error": None},
            {
                "error": "runner failed",
                "observations": {"invocations": [{"invocation_id": "root", "model_response_ids": ["completion"]}]},
                "runtime": {"hostname": "sandbox", "pid": "invalid"},
            },
        ],
    )
    with pytest.raises(RuntimeError, match="Hermes sandbox runner failed: runner failed"):
        await agent._run_sandbox_episode(
            body=NeMoGymResponseCreateParamsNonStreaming(input="task"), agent_session_id="session", state=state
        )
    close = await agent._close_agent_session_state(state)
    assert close.agent_observations.records[0].model_calls[0].response_id == "completion"
    assert [gap.code for gap in close.agent_observations.gaps] == ["runtime_info_unavailable"]
    state.session.sandbox.disconnect.assert_awaited_once()


async def test_invalid_cleanup_diagnostics_do_not_block_close(agent, state):
    state.session.launch_started = True
    mock_json_download(
        state.session.sandbox,
        return_value={"cleanup_confirmed": True, "error": None, "timed_out": False, "return_code": "0"},
    )
    await agent._close_agent_session_state(state)
    assert state.session.cleanup == {
        "cleanup_confirmed": True,
        "error": None,
        "timed_out": False,
        "return_code": None,
    }
    state.session.sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("receipt", [{}, {"cleanup_confirmed": False}, {"cleanup_confirmed": "true"}])
async def test_runner_exit_without_cleanup_receipt_blocks_close(agent, state, receipt):
    state.session.launch_started = True
    download_json = mock_json_download(state.session.sandbox, return_value=receipt)
    with pytest.raises(RuntimeError, match="termination was not confirmed"):
        await agent._close_agent_session_state(state)
    assert state.session.launch_started and state.session.cleanup is None and not state.session.sandbox_stopped
    state.session.sandbox.disconnect.assert_not_awaited()
    download_json.return_value = {"cleanup_confirmed": True, "error": None}
    await agent._close_agent_session_state(state)
    assert state.session.cleanup is not None and state.session.cleanup["cleanup_confirmed"] is True
    state.session.sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("overrides", [{}, {"temperature": 0.0}])
async def test_session_prompt_and_limits_reach_runner(agent, state, overrides, tmp_path, monkeypatch):
    state.session.session_dir = str(tmp_path)
    monkeypatch.setattr(hermes_sandbox, "_SANDBOX_PYTHON", sys.executable)
    state.session.sandbox.upload.side_effect = shutil.copyfile
    agent.server_client.global_config_dict = {
        "model": {"responses_api_models": {"vllm_model": {"chat_template_kwargs": {"enable_thinking": False}}}}
    }
    agent.config.system_prompt = "Configured instruction"
    state.upload_json = AsyncMock()
    mock_json_download(
        state.session.sandbox,
        side_effect=[
            {"cleanup_confirmed": True, "error": None},
            {
                "result": {"completed": True, "messages": [{"role": "assistant", "content": "done"}]},
                "runtime": {"hostname": "sandbox", "pid": 123},
            },
        ],
    )
    body = NeMoGymResponseCreateParamsNonStreaming(
        input="Fix the bug", instructions="Request instruction", **overrides
    )
    await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)
    launch_command = state.session.sandbox.exec.await_args_list[0].args[0]
    launch_args = shlex.split(launch_command)
    assert any(arg.endswith("/process_supervisor.sh") for arg in launch_args)
    assert float(launch_args[launch_args.index("--timeout") + 1]) == agent.config.sandbox_runner_timeout_seconds
    cleanup_timeout = float(launch_args[launch_args.index("--cleanup-timeout") + 1])
    assert cleanup_timeout * CLEANUP_PHASE_COUNT == pytest.approx(agent.config.session_close_timeout_seconds)
    assert state.session.sandbox.exec.await_args_list[0].kwargs["timeout_s"] == pytest.approx(
        agent.config.sandbox_runner_timeout_seconds + agent.config.session_close_timeout_seconds + 30
    )
    # Execute the real launch prefix: cleanup must receive the shell's PID, not a literal "$".
    launch_prefix, separator, _ = launch_command.partition(" && exec ")
    assert separator
    process = await asyncio.create_subprocess_exec("sh", "-c", launch_prefix)
    assert await process.wait() == 0
    assert int((tmp_path / "supervisor.pid").read_text()) == process.pid
    payload = state.upload_json.await_args.args[1]
    assert payload["stop_request_path"] == state.session.stop_request_path
    assert payload["user_message"] == "Fix the bug"
    assert payload["history"] == []
    assert payload["system_message"] == "Configured instruction\n\nRequest instruction"
    assert payload["max_tokens"] == 500
    assert payload["temperature"] == overrides.get("temperature", 0.7)
    assert body.input == "Fix the bug"  # Do not mutate the caller's request.


@pytest.mark.parametrize("output_available", [True, False])
@pytest.mark.parametrize("hermes_error", [None, "Model generated invalid tool call"])
async def test_exec_reads_final_output_after_confirmed_cleanup(agent, state, output_available, hermes_error):
    state.upload_json = AsyncMock()
    state.session.read_output_log = AsyncMock(return_value="runner stderr")
    events = []

    async def execute(command, **kwargs):
        events.append("exec")
        return SimpleNamespace(stdout="runner stderr", stderr="", return_code=0, error_type=None)

    state.session.sandbox.exec.side_effect = execute

    async def download(sandbox, path):
        if path.endswith("/cleanup.json"):
            events.append("cleanup")
            return {"cleanup_confirmed": True, "error": None}
        assert path.endswith("/output.json")
        events.append("output")
        if not output_available:
            raise FileNotFoundError(path)
        return {
            "result": {
                "completed": hermes_error is None,
                "error": hermes_error,
                "messages": [
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "Patch done"},
                ],
            },
            "observations": {
                "invocations": [
                    {
                        "invocation_id": "root",
                        "status": "failed" if hermes_error else "completed",
                        "model_response_ids": ["completion"],
                    }
                ]
            },
            "runtime": {"hostname": "sandbox", "pid": 123},
        }

    mock_json_download(state.session.sandbox, side_effect=download)
    activation = agent._run_sandbox_episode(
        body=NeMoGymResponseCreateParamsNonStreaming(input="task"), agent_session_id="session", state=state
    )
    if output_available:
        result = await activation
        assert result.response.status == ("failed" if hermes_error else "completed")
        assert result.response.output[-1].content[0].text == "Patch done"
        assert result.observations.records[0].model_calls[0].response_id == "completion"
        assert result.observations.records[0].model_calls[0].model_ref == agent.config.model_server
    else:
        with pytest.raises(RuntimeError, match="runner exited without output: runner stderr"):
            await activation
    assert events[:3] == ["exec", "cleanup", "output"]
    assert state.session.cleanup is not None and state.session.cleanup["cleanup_confirmed"] is True
    agent.server_client.post.assert_not_called()
    payload = state.upload_json.await_args.args[1]
    instance = agent.session_agent_instance("hermes", payload["agent_session_id"])
    prefix = f"http://model:8000/ng-rollout/episode-a1/ng-agent-instance/{instance}"
    assert payload["model_base_url"] == f"{prefix}/v1"
    # Compression is a side call no training framework trains, so it keeps its own sampling.
    assert payload["compression_model_base_url"] == f"{prefix}/ng-sampling/null/v1"


@pytest.mark.parametrize(
    "override",
    [
        {"top_p": 0.8},
        {"top_p": 1.0},
        {"max_output_tokens": 32},
        {"model": "different-model"},
        {"store": True},
        {"store": False},
        {"service_tier": "priority"},
        {"include": ["reasoning.encrypted_content"]},
        {"user": "user-id"},
        {"metadata": {"extra_body": '{"seed": 1}'}},
        {"metadata": {"chat_template_kwargs": '{"enable_thinking": true}'}},
        {"metadata": {AGENT_TIMEOUT_METADATA_KEY: "900.0", "extra_body": '{"seed": 1}'}},
        {"prompt_cache_key": "cache"},
        {"reasoning": {"effort": "low"}},
        {"previous_response_id": "previous"},
        {"tool_choice": "none"},
        {"parallel_tool_calls": False},
        {"background": True},
        {
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "https://example.com/x.png", "detail": "auto"}],
                }
            ]
        },
        {"input": [{"type": "function_call_output", "call_id": "call", "output": "result"}]},
    ],
)
@pytest.mark.parametrize("sandbox", [False, True])
async def test_unsupported_requests_are_rejected(agent, state, override, sandbox):
    body = NeMoGymResponseCreateParamsNonStreaming.model_validate({"input": "task"} | override)
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    agent._run_sandbox_episode = AsyncMock(side_effect=AssertionError("Must validate before execution"))
    agent._create_response = AsyncMock(side_effect=AssertionError("Must validate before execution"))
    with pytest.raises(HTTPException) as error:
        await agent.responses(request(state) if sandbox else SimpleNamespace(session={}), body)
    assert error.value.status_code == 422
    assert state.task is None
    agent._run_sandbox_episode.assert_not_awaited()
    agent._create_response.assert_not_awaited()


@pytest.mark.parametrize("temperature", [None, 0.0, 0.2])
async def test_host_and_sandbox_prepare_the_same_request(agent, state, monkeypatch, temperature):
    validations = []
    validate = HermesAgent._validate_request

    def count_validation(self, body):
        validations.append(body)
        return validate(self, body)

    monkeypatch.setattr(HermesAgent, "_validate_request", count_validation)
    agent.config.system_prompt = "Configured instruction"
    body = NeMoGymResponseCreateParamsNonStreaming(
        model="model",
        instructions="Request instruction",
        temperature=temperature,
        input=[
            {"role": "system", "content": "Input system instruction"},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Follow-up"},
        ],
    )
    original = body.model_dump()
    result = {"completed": True, "messages": [{"role": "assistant", "content": "done"}]}
    host_worker = AsyncMock(return_value=({"result": result}, False))
    monkeypatch.setattr(HermesAgent, "_run_host_worker", host_worker)
    await agent.responses(SimpleNamespace(session={}), body)
    host = host_worker.await_args.args[0]
    user_message, system_message, history = host["user_message"], host["system_message"], host["history"]

    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    state.upload_json = AsyncMock()
    mock_json_download(
        state.session.sandbox,
        side_effect=[
            {"cleanup_confirmed": True, "error": None},
            {"result": result, "runtime": {"hostname": "sandbox", "pid": 123}},
        ],
    )
    await agent.responses(request(state), body)
    payload = state.upload_json.await_args.args[1]
    assert payload["user_message"] == user_message == "Follow-up"
    assert (
        payload["history"]
        == history
        == [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
        ]
    )
    assert (
        payload["system_message"]
        == system_message
        == ("Configured instruction\n\nRequest instruction\n\nInput system instruction")
    )
    assert payload["temperature"] == host["temperature"] == (temperature if temperature is not None else 0.7)
    assert payload["max_tokens"] == host["max_tokens"] == 500
    assert body.model_dump() == original
    assert len(validations) == 2  # Exactly once per incoming request, not again in the runner.


@pytest.mark.parametrize("sandbox", [False, True])
async def test_task_timeout_metadata_is_accepted_on_both_paths(agent, state, sandbox):
    """Task rows carry the agent budget as request metadata; it must reach the activation, not a 422."""
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    agent._run_sandbox_episode = AsyncMock(return_value=episode(agent))
    agent._create_response = AsyncMock(return_value=episode(agent).response)

    response = await agent.responses(request(state) if sandbox else SimpleNamespace(session={}), body)

    assert response.status == "completed"
    executed = agent._run_sandbox_episode if sandbox else agent._create_response
    executed.assert_awaited_once()
    validated = executed.await_args.kwargs["body"] if sandbox else executed.await_args.args[0]
    assert validated.metadata == {AGENT_TIMEOUT_METADATA_KEY: "900.0"}


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("900.0", 900.0),
        ("900", 900.0),
        (None, 21600.0),
        ("99999", 21600.0),  # The server ceiling still caps a generous task budget.
        ("not-a-number", 21600.0),
        ("0", 21600.0),
        ("-5", 21600.0),
        ("inf", 21600.0),
    ],
)
def test_agent_timeout_is_the_task_budget_capped_by_the_ceiling(agent, raw, expected):
    metadata = None if raw is None else {AGENT_TIMEOUT_METADATA_KEY: raw}
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata=metadata)
    assert agent.config.sandbox_runner_timeout_seconds == 21600
    assert agent._agent_timeout_sec(body) == expected


@pytest.mark.parametrize("gzip_enabled", [False, True])
async def test_agent_passes_gzip_flag_to_sandbox_runner(agent, state, gzip_enabled):
    agent.config.gzip_requests_enabled = gzip_enabled
    state.execute = AsyncMock(
        return_value={"result": {"completed": True, "messages": [{"role": "assistant", "content": "done"}]}}
    )

    await agent._run_sandbox_episode(
        body=NeMoGymResponseCreateParamsNonStreaming(input="task"),
        agent_session_id="session",
        state=state,
    )

    state.execute.assert_awaited_once()
    (payload,) = state.execute.await_args.args
    assert payload["gzip_requests_enabled"] is gzip_enabled


@pytest.mark.parametrize("budget", [None, "900.0"])
async def test_task_timeout_bounds_the_sandbox_activation(agent, state, budget):
    metadata = None if budget is None else {AGENT_TIMEOUT_METADATA_KEY: budget}
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata=metadata)
    state.execute = AsyncMock(
        return_value={"result": {"completed": True, "messages": [{"role": "assistant", "content": "done"}]}}
    )

    result = await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)

    expected = float(agent.config.sandbox_runner_timeout_seconds) if budget is None else 900.0
    assert state.execute.await_args.kwargs["timeout"] == expected
    assert result.response.status == "completed"
    assert result.response.metadata[AGENT_TIMEOUT_METADATA_KEY] == str(expected)
    assert "hermes_error_type" not in result.response.metadata


async def test_task_timeout_reaches_the_sandbox_supervisor(agent, state, tmp_path, monkeypatch):
    """The in-sandbox supervisor enforces the deadline, so it must be launched with the task's budget."""
    state.session.session_dir = str(tmp_path)
    monkeypatch.setattr(hermes_sandbox, "_SANDBOX_PYTHON", sys.executable)
    state.session.sandbox.upload.side_effect = shutil.copyfile
    state.upload_json = AsyncMock()
    mock_json_download(
        state.session.sandbox,
        side_effect=[
            {"cleanup_confirmed": True, "error": None},
            {"result": {"completed": True, "messages": [{"role": "assistant", "content": "done"}]}},
        ],
    )
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})

    await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)

    launch_args = shlex.split(state.session.sandbox.exec.await_args_list[0].args[0])
    assert float(launch_args[launch_args.index("--timeout") + 1]) == 900.0
    assert (
        state.session.sandbox.exec.await_args_list[0].kwargs["timeout_s"] < agent.config.sandbox_runner_timeout_seconds
    )


@pytest.mark.parametrize(
    "ending",
    [
        {"partial": True, "error": "Context length exceeded: max compression attempts (3) reached."},
        # Hermes 0.23.2 marks an exhausted context `failed`; its `failure_reason` keeps it a model limit.
        {
            "failed": True,
            "failure_reason": "context_overflow",
            "failure_retryable": False,
            "compression_exhausted": True,
            "error": "This conversation has grown too long for policy_model to read, and Hermes couldn't shrink it",
        },
    ],
)
@pytest.mark.parametrize("captured", [False, True])
async def test_context_limit_keeps_partial_work_verifiable(agent, state, captured, ending):
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "Partial answer"}]
    output = {"result": {"completed": False, **ending, "messages": messages}}
    if captured:
        output["observations"] = {"invocations": [{"invocation_id": "root", "status": "failed", "messages": messages}]}
    state.execute = AsyncMock(return_value=output)

    episode = await agent._run_sandbox_episode(
        body=NeMoGymResponseCreateParamsNonStreaming(input="task"), agent_session_id="session", state=state
    )

    assert episode.response.status == "incomplete"
    assert episode.response.error is None
    assert episode.response.output[-1].content[0].text == "Partial answer"
    assert json.loads(episode.response.metadata["ng_agent_outcome"])["failure_kind"] == "model_context_limit"
    assert agent_outcome_policy(episode.response) == OutcomeAction.VERIFY
    root = episode.observations.records[0]
    assert root.status == "incomplete"
    assert root.stop_reason == "context_limit"


@pytest.mark.parametrize(
    "error",
    [
        "Response truncated due to output length limit",
        "Response remained truncated after 3 continuation attempts",
        "Response remained truncated after 4 continuation attempts",
        "Model used all output tokens on reasoning with none left for the response. "
        "Try lowering reasoning effort or increasing max_tokens.",
    ],
)
async def test_output_limit_keeps_partial_work_and_reports_model_output_limit(agent, state, error):
    """An exhausted output budget reaches the session response as `model_output_limit`, with its partial work graded."""
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "Partial answer"}]
    state.execute = AsyncMock(
        return_value={"result": {"completed": False, "partial": True, "error": error, "messages": messages}}
    )

    episode = await agent._run_sandbox_episode(
        body=NeMoGymResponseCreateParamsNonStreaming(input="task"), agent_session_id="session", state=state
    )

    assert episode.response.status == "failed"
    assert episode.response.output[-1].content[0].text == "Partial answer"
    assert json.loads(episode.response.metadata["ng_agent_outcome"]) == {"failure_kind": "model_output_limit"}
    assert agent_outcome_policy(episode.response) == OutcomeAction.VERIFY


async def test_runner_stopped_at_the_deadline_is_a_partial_response(agent, state):
    """The runner's interrupted transcript is graded as an incomplete response that records the timeout."""
    state.execute = AsyncMock(
        return_value={
            "result": {
                "completed": False,
                "interrupted": True,
                "stop_reason": "wall_time",
                "messages": [{"role": "user", "content": "task"}, {"role": "assistant", "content": "Still working"}],
            }
        }
    )
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})

    result = await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)

    assert result.response.status == "incomplete"
    assert result.response.error is None
    assert result.response.output[-1].content[0].text == "Still working"
    assert result.response.metadata["interrupted"] == "true"
    assert result.response.metadata["stop_reason"] == "wall_time"
    assert result.response.metadata["hermes_error_type"] == "TimeoutError"
    assert result.response.metadata[AGENT_TIMEOUT_METADATA_KEY] == "900.0"
    # The incomplete response names the limit that ended the run, and stays graded.
    assert json.loads(result.response.metadata["ng_agent_outcome"]) == {"failure_kind": "agent_timeout"}
    assert agent_outcome_policy(result.response) == OutcomeAction.VERIFY


_CAPTURED_TRANSCRIPT = {
    "result": {
        "completed": True,
        "messages": [{"role": "user", "content": "task"}, {"role": "assistant", "content": "Half done"}],
    }
}


async def test_supervisor_overrun_with_a_captured_transcript_is_a_partial_response(agent, state, monkeypatch):
    """Even when the supervisor itself misses the deadline, a captured transcript is graded, not a 500,
    once the wall clock shows the agent budget was really used up."""
    state.execute = AsyncMock(side_effect=TimeoutError("Hermes sandbox supervisor exceeded its execution deadline"))
    state.session.artifacts = _CAPTURED_TRANSCRIPT
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})
    clock = iter([0.0, 901.0])
    monkeypatch.setattr("responses_api_agents.hermes_agent.app.monotonic", lambda: next(clock))

    result = await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)

    assert result.response.status == "incomplete"
    assert result.response.error is None
    assert result.response.metadata["interrupted"] == "true"
    assert result.response.metadata["stop_reason"] == "wall_time"
    assert result.response.metadata["hermes_error_type"] == "TimeoutError"
    assistant = [item for item in result.response.output if getattr(item, "role", None) == "assistant"]
    assert [item.content[0].text for item in assistant] == ["Half done"]


async def test_early_provider_timeout_with_a_transcript_stays_a_failure(agent, state, monkeypatch):
    """A provider TimeoutError long before the agent deadline is a transport failure, even with a saved
    transcript: nothing says the agent ran out of time, so it is not a gradable wall_time outcome."""
    state.execute = AsyncMock(side_effect=TimeoutError("Hermes sandbox supervisor exceeded its execution deadline"))
    state.session.artifacts = _CAPTURED_TRANSCRIPT
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})
    clock = iter([0.0, 12.0])
    monkeypatch.setattr("responses_api_agents.hermes_agent.app.monotonic", lambda: next(clock))

    with pytest.raises(TimeoutError, match="exceeded its execution deadline"):
        await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)


async def test_runner_recorded_deadline_is_deadline_evidence(agent, state, monkeypatch):
    """The supervisor stopped Hermes at the deadline and the runner wrote a wall_time transcript; the
    provider's own timeout then fired early. The runner's record is enough evidence."""
    state.execute = AsyncMock(side_effect=TimeoutError("deadline"))
    state.session.artifacts = {
        "result": {
            **_CAPTURED_TRANSCRIPT["result"],
            "completed": False,
            "interrupted": True,
            "stop_reason": "wall_time",
        }
    }
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})
    clock = iter([0.0, 3.0])
    monkeypatch.setattr("responses_api_agents.hermes_agent.app.monotonic", lambda: next(clock))

    result = await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)

    assert result.response.metadata["stop_reason"] == "wall_time"
    assert result.response.metadata["hermes_error_type"] == "TimeoutError"


@pytest.mark.parametrize(
    "error",
    ["First response truncated due to output length limit", "Error code: 500 - upstream unavailable"],
    ids=["cut-off-reply", "provider-error"],
)
async def test_a_deadline_that_races_an_error_is_incomplete_and_graded_by_default(agent, state, error):
    """The runner stopped Hermes at the deadline while its last model call was failing. The run is incomplete
    with ``agent_timeout``, like a deadline with no error, so the default policy grades the work it kept."""
    state.execute = AsyncMock(
        return_value={
            "result": {
                **_CAPTURED_TRANSCRIPT["result"],
                "completed": False,
                "interrupted": True,
                "failed": True,
                "partial": True,
                "stop_reason": "wall_time",
                "error": error,
            }
        }
    )
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})

    response = (await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)).response

    assert (response.status, response.error) == ("incomplete", None)
    assert response.metadata["stop_reason"] == "wall_time"
    assert response.metadata["hermes_error"] == error
    assert json.loads(response.metadata["ng_agent_outcome"]) == {"failure_kind": "agent_timeout"}
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY


async def test_cleanup_cancellation_after_an_early_provider_timeout_stays_a_failure(agent, state, monkeypatch):
    """An early provider TimeoutError triggers cleanup: close publishes stop.request and the runner records an
    interrupted transcript with stop_reason "cancelled". That is a consequence of the failure, not evidence
    that the agent deadline passed, so the failure stands."""
    state.execute = AsyncMock(side_effect=TimeoutError("Hermes sandbox supervisor exceeded its execution deadline"))
    state.session.artifacts = {
        "result": {
            **_CAPTURED_TRANSCRIPT["result"],
            "completed": False,
            "interrupted": True,
            "stop_reason": "cancelled",
        }
    }
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})
    clock = iter([0.0, 1.0])
    monkeypatch.setattr("responses_api_agents.hermes_agent.app.monotonic", lambda: next(clock))

    with pytest.raises(TimeoutError, match="exceeded its execution deadline"):
        await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)


@pytest.mark.parametrize("artifacts", [None, {"result": "garbled"}])
async def test_supervisor_overrun_without_a_transcript_stays_a_failure(agent, state, artifacts):
    """An overrun that left no gradable output is an infrastructure failure, not an empty score."""
    state.execute = AsyncMock(side_effect=TimeoutError("Hermes sandbox supervisor exceeded its execution deadline"))
    state.session.artifacts = artifacts
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})

    with pytest.raises(TimeoutError, match="exceeded its execution deadline"):
        await agent._run_sandbox_episode(body=body, agent_session_id="session", state=state)


async def test_timed_out_activation_is_served_not_raised(agent, state, monkeypatch):
    """The HTTP route returns the partial response; the environment server must not see a failure."""
    state.execute = AsyncMock(side_effect=TimeoutError("deadline"))
    state.session.artifacts = _CAPTURED_TRANSCRIPT
    clock = iter([0.0, 901.0])
    monkeypatch.setattr("responses_api_agents.hermes_agent.app.monotonic", lambda: next(clock))
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", metadata={AGENT_TIMEOUT_METADATA_KEY: "900.0"})

    response = await agent.responses(request(state), body)

    assert response.status == "incomplete"
    assert response.metadata["hermes_error_type"] == "TimeoutError"
    assert state.observations is not None


def test_future_schema_controls_are_rejected_unless_left_at_default(agent):
    class ExtendedRequest(NeMoGymResponseCreateParamsNonStreaming):
        future_control: str | None = None

    body = ExtendedRequest(input="task", stream=False, background=False)
    assert agent._validate_request(body).input[0].content == "task"
    with pytest.raises(HTTPException, match="future_control"):
        agent._validate_request(body.model_copy(update={"future_control": "enabled"}))


def test_text_history_and_system_message_are_preserved(agent):
    body = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {"role": "system", "content": "System instruction"},
            {"role": "user", "content": [{"type": "input_text", "text": "First question"}]},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Follow-up"},
        ]
    )
    assert agent._validate_request(body).input == body.input


async def test_required_resources_tools_are_rejected_before_connect(agent, state):
    from nemo_gym.server_runtime import DirectHTTPToolAccess

    state.request.tool_accesses = [DirectHTTPToolAccess(name="required", required=True, base_url="http://tools")]
    with pytest.raises(HTTPException, match="only MCP tool grants"):
        await agent.seed_agent_session(SimpleNamespace(session={}), state.request)


async def test_seed_binds_full_payload_and_is_serialized(agent, state):
    agent._initialize_agent_session_state = AsyncMock(return_value=state)
    requests = [SimpleNamespace(session={}), SimpleNamespace(session={})]
    result = await asyncio.gather(*(agent.seed_agent_session(req, state.request) for req in requests))
    assert [item.agent_session_id for item in result] == [state.request.agent_session_id] * 2
    agent._initialize_agent_session_state.assert_awaited_once()
    changed = state.request.model_copy(deep=True)
    changed.sandbox_access.workdir = "/other"
    with pytest.raises(HTTPException, match="another seed"):
        await agent.seed_agent_session(requests[1], changed)
    close = AgentCloseSessionRequest(agent_session_id="session", episode_id=state.request.episode_id)
    result = await agent.close_agent_session(SimpleNamespace(session={}), close)
    assert await agent.close_agent_session(SimpleNamespace(session={}), close) == result
    assert all(record.state is None for record in agent._session_records.values())
    state.session.sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("marker", [None, "", 0, [], {}])
async def test_malformed_cookie_cannot_fall_back_or_seed(agent, state, marker):
    malformed = SimpleNamespace(session={"agent_session_id": marker})
    agent._create_response = AsyncMock(side_effect=AssertionError("host fallback"))
    with pytest.raises(HTTPException, match="Invalid agent"):
        await agent.responses(malformed, NeMoGymResponseCreateParamsNonStreaming(input="task"))
    with pytest.raises(HTTPException, match="Invalid agent"):
        await agent.seed_agent_session(malformed, state.request)
    with pytest.raises(HTTPException, match="Invalid agent"):
        await agent.close_agent_session(
            malformed, AgentCloseSessionRequest(agent_session_id="session", episode_id=state.request.episode_id)
        )
    with pytest.raises(HTTPException, match="Invalid agent"):
        await agent.run(malformed, HermesAgentRunRequest(responses_create_params={"input": "task"}))


@pytest.mark.parametrize("owns_sandbox", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_failed_setup_retains_handle_until_cleanup_confirmed(
    agent, state, monkeypatch, owns_sandbox, cleanup_fails
):
    import responses_api_agents.hermes_agent.app as module

    body = state.request.model_copy(deep=True)
    if owns_sandbox:
        body.sandbox_access = None
        agent.config.sandbox_provider = "runtime"
        agent.config.sandbox_config = {"workdir": "/fallback"}
    sandbox = state.session.sandbox
    factory = MagicMock(return_value=sandbox)
    factory.connect = AsyncMock(return_value=sandbox)
    monkeypatch.setattr(module, "AsyncSandbox", factory)
    monkeypatch.setattr(module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(module, "resolve_provider_config", lambda *args: {})
    monkeypatch.setattr(module, "create_provider", lambda config: AsyncMock())
    monkeypatch.setattr(SandboxPythonRuntime, "install", AsyncMock(side_effect=RuntimeError("installer failed")))
    ok = SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None)
    failed = SimpleNamespace(return_code=1, stdout="", stderr="")
    # Prepare paths, detect a missing runtime, fail installation, then remove session files.
    sandbox.exec.side_effect = [ok, failed, ok]
    cleanup = sandbox.stop if owns_sandbox else sandbox.disconnect
    if cleanup_fails:
        cleanup.side_effect = RuntimeError("cleanup unavailable")
    with pytest.raises(RuntimeError, match="installer failed"):
        await agent.seed_agent_session(SimpleNamespace(session={}), body)
    if cleanup_fails:
        assert agent._session_records["session"].closing
        with pytest.raises(HTTPException, match="closing"):
            await agent.seed_agent_session(SimpleNamespace(session={}), body)
    else:
        assert all(record.state is None for record in agent._session_records.values())
    sandbox.exec.side_effect = None
    cleanup.side_effect = None
    receipt = await agent.close_agent_session(
        SimpleNamespace(session={}),
        AgentCloseSessionRequest(agent_session_id="session", episode_id=body.episode_id),
    )
    assert receipt.agent_session_id == "session"
    assert all(record.state is None for record in agent._session_records.values())
    if owns_sandbox:
        sandbox.disconnect.assert_not_awaited()
    else:
        sandbox.stop.assert_not_awaited()


async def test_seed_refuses_sandbox_glibc_hermes_cannot_run(agent, state, monkeypatch):
    import responses_api_agents.hermes_agent.app as module

    sandbox = state.session.sandbox
    factory = MagicMock(return_value=sandbox)
    factory.connect = AsyncMock(return_value=sandbox)
    monkeypatch.setattr(module, "AsyncSandbox", factory)
    monkeypatch.setattr(module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(module, "resolve_provider_config", lambda *args: {})
    monkeypatch.setattr(module, "create_provider", lambda config: AsyncMock())
    unsupported = hermes_sandbox.HermesPlatformUnsupportedError("Hermes requires glibc 2.28 or newer")
    monkeypatch.setattr(SandboxPythonRuntime, "install", AsyncMock(side_effect=unsupported))
    ok = SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None)
    failed = SimpleNamespace(return_code=1, stdout="", stderr="")
    # Prepare paths, detect a missing runtime, fail installation, then remove session files.
    sandbox.exec.side_effect = [ok, failed, ok]

    # Every rerun gets a sandbox from the same image, so the seed is a final 422, not a retried 500.
    with pytest.raises(AgentSeedRejectedError, match=r"glibc 2\.28") as refused:
        await agent.seed_agent_session(SimpleNamespace(session={}), state.request)
    assert refused.value.status_code == 422
    sandbox.disconnect.assert_awaited_once()
    assert all(record.state is None for record in agent._session_records.values())


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/ng-rollout/native-a1/v1", "http://[::1]:8000/v1"])
async def test_seed_refuses_loopback_model_url_on_remote_provider(agent, state, monkeypatch, url):
    import responses_api_agents.hermes_agent.app as module

    monkeypatch.setattr(HermesAgent, "resolve_model_base_url", lambda *args: url)
    monkeypatch.setattr(module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(module, "resolve_provider_config", lambda *args: {"opensandbox": {}})
    provider = AsyncMock()
    create_provider = MagicMock(return_value=provider)
    monkeypatch.setattr(module, "create_provider", create_provider)
    factory = MagicMock(return_value=state.session.sandbox)
    factory.connect = AsyncMock(return_value=state.session.sandbox)
    monkeypatch.setattr(module, "AsyncSandbox", factory)

    # The same URL fails every attempt, so the seed is refused with a final 422 rather than a retried 500.
    with pytest.raises(AgentSeedRejectedError, match=r"\+\+use_absolute_ip=true") as refused:
        await agent.seed_agent_session(SimpleNamespace(session={}), state.request)
    assert refused.value.status_code == 422

    # Refused before the sandbox was connected or anything uploaded, so there is nothing to clean up.
    create_provider.assert_not_called()
    factory.connect.assert_not_awaited()
    state.session.sandbox.upload.assert_not_awaited()
    state.session.sandbox.exec.assert_not_awaited()
    assert all(record.state is None for record in agent._session_records.values())


def _owned_seed_with_search_grant(state) -> AgentSeedSessionRequest:
    body = state.request.model_copy(deep=True)
    body.sandbox_access = None
    body.tool_accesses = [
        {
            "kind": "mcp",
            "name": "episode_search_tools",
            "required": False,
            "connection": {"url": "http://resources.example:7000/mcp", "headers": {"x-session": "token"}},
        }
    ]
    return AgentSeedSessionRequest.model_validate(body.model_dump(mode="json"))


def _owned_seed_with_several_grants(state, *, required: bool = True) -> AgentSeedSessionRequest:
    """A required and an optional MCP grant on different hosts, plus an optional direct HTTP grant Hermes skips."""
    body = _owned_seed_with_search_grant(state).model_dump(mode="json")
    body["tool_accesses"] = [
        {
            "kind": "mcp",
            "name": "episode_search_tools",
            "required": required,
            "connection": {"url": "http://resources.example:7000/mcp", "headers": {"x-session": "token"}},
        },
        {
            "kind": "mcp",
            "name": "episode_docs",
            "required": False,
            "connection": {"url": "http://docs.example:9000/mcp", "headers": {"x-session": "token"}},
        },
        {"kind": "direct_http", "name": "direct", "base_url": "http://direct.example", "required": False},
    ]
    return AgentSeedSessionRequest.model_validate(body)


@pytest.mark.parametrize(
    ("network_access", "required", "allowed"),
    [
        ("inherit", True, None),
        # A required grant under model_only is refused (see the refusal test), so this case grants optional ones.
        ("model_only", False, ["model"]),
        ("model_and_tools", True, ["config.example", "docs.example", "model", "resources.example"]),
    ],
)
async def test_owned_sandbox_egress_allows_only_model_and_granted_tool_hosts(
    agent, state, monkeypatch, network_access, required, allowed
):
    import responses_api_agents.hermes_agent.app as module

    # A grant declared in the agent's configuration counts as well as the episode's.
    agent.config = HermesAgentConfig.model_validate(
        {
            **agent.config.model_dump(),
            "tool_accesses": [
                {
                    "kind": "mcp",
                    "name": "configured_tools",
                    "required": False,
                    "connection": {"url": "http://config.example:8100/mcp", "headers": {"x-session": "token"}},
                }
            ],
        }
    )
    agent.config.sandbox_provider = "runtime"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    agent.config.network_access = network_access
    sandbox = state.session.sandbox
    monkeypatch.setattr(module, "AsyncSandbox", MagicMock(return_value=sandbox))
    monkeypatch.setattr(module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(module, "resolve_provider_config", lambda *args: {"opensandbox": {}})
    monkeypatch.setattr(
        module, "create_provider", lambda config: SimpleNamespace(name="opensandbox", aclose=AsyncMock())
    )

    body = _owned_seed_with_several_grants(state, required=required)
    await agent.seed_agent_session(SimpleNamespace(session={}), body)

    policy = sandbox.start.await_args.args[0].provider_options.get("network_policy")
    if allowed is None:
        assert policy is None
    else:
        assert policy == {"defaultAction": "deny", "egress": [{"action": "allow", "target": host} for host in allowed]}
        # The runner's payload calls the Model Server at the URL whose host the policy allows.
        payload_url = agent.resolve_model_base_url(agent.config.model_server.name, body.episode_id.capture_key)
        assert urlparse(payload_url).hostname in allowed


@pytest.mark.parametrize("network_access", ["model_only", "model_and_tools"])
def test_network_access_with_borrowed_sandbox_is_rejected_before_connecting(agent, state, monkeypatch, network_access):
    import responses_api_agents.hermes_agent.app as module

    agent.config.network_access = network_access
    factory = MagicMock(return_value=state.session.sandbox)
    factory.connect = AsyncMock(return_value=state.session.sandbox)
    monkeypatch.setattr(module, "AsyncSandbox", factory)
    monkeypatch.setattr(module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(module, "resolve_provider_config", lambda *args: {"opensandbox": {}})
    create_provider = MagicMock()
    monkeypatch.setattr(module, "create_provider", create_provider)

    with TestClient(agent.setup_webserver()) as client:
        rejected = client.post("/v1/agent_sessions", json=state.request.model_dump(mode="json"))

    assert rejected.status_code == 422, rejected.text
    assert "borrowed" in rejected.json()["detail"]
    create_provider.assert_not_called()
    factory.connect.assert_not_awaited()


@pytest.mark.parametrize(
    ("provider", "provider_options", "required", "reason"),
    [
        ("opensandbox", {"network_policy": {}}, False, "not both"),
        ("docker", {}, False, "requires the OpenSandbox network-policy provider"),
        # model_only blocks a required grant's host, so the session would fail only after the sandbox exists.
        ("opensandbox", {}, True, "model_and_tools"),
    ],
    ids=["explicit_policy", "provider_without_policies", "required_grant"],
)
def test_unenforceable_network_access_is_a_terminal_seed_refusal(
    agent, state, monkeypatch, provider, provider_options, required, reason
):
    import responses_api_agents.hermes_agent.app as module

    agent.config.sandbox_provider = "runtime"
    agent.config.sandbox_config = {
        "image": "test-image",
        "workdir": "/workspace",
        "provider_options": provider_options,
    }
    agent.config.network_access = "model_only"
    factory = MagicMock(return_value=state.session.sandbox)
    monkeypatch.setattr(module, "AsyncSandbox", factory)
    monkeypatch.setattr(module, "get_global_config_dict", lambda: {})
    # A non-host-network provider keeps the model URL check from refusing first.
    monkeypatch.setattr(module, "resolve_provider_config", lambda *args: {"opensandbox": {}})
    created = SimpleNamespace(name=provider, aclose=AsyncMock())
    monkeypatch.setattr(module, "create_provider", lambda config: created)
    body = _owned_seed_with_several_grants(state, required=required)

    with TestClient(agent.setup_webserver()) as client:
        refused = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))

    # A configuration another attempt cannot fix: HTTP 422 fails the episode once instead of a retried 500.
    assert refused.status_code == 422, refused.text
    assert reason in refused.json()["detail"]
    factory.assert_not_called()
    created.aclose.assert_awaited_once()
    assert body.agent_session_id not in agent._session_records


async def test_seed_allows_loopback_model_url_on_local_docker(agent, state, monkeypatch, caplog):
    import responses_api_agents.hermes_agent.app as module

    monkeypatch.setattr(HermesAgent, "resolve_model_base_url", lambda *args: "http://127.0.0.1:8000/v1")
    monkeypatch.setattr(module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(module, "resolve_provider_config", lambda *args: {"docker": {}})
    monkeypatch.setattr(module, "create_provider", lambda config: AsyncMock())
    factory = MagicMock(return_value=state.session.sandbox)
    factory.connect = AsyncMock(return_value=state.session.sandbox)
    monkeypatch.setattr(module, "AsyncSandbox", factory)

    with caplog.at_level("WARNING", logger="nemo_gym.agents.base_responses_api_agent"):
        result = await agent.seed_agent_session(SimpleNamespace(session={}), state.request)

    assert result.agent_session_id == state.request.agent_session_id
    assert sum("use_absolute_ip" in record.getMessage() for record in caplog.records) == 1
    factory.connect.assert_awaited_once()
    assert state.session.sandbox.upload.await_count >= 3


@pytest.mark.parametrize(
    "result,expected_kind",
    [
        ({"stop_reason": "max_iterations"}, "agent_limit"),
        ({"stop_reason": "wall_time"}, "agent_timeout"),
        ({"failed": True, "error": "First response truncated due to output length limit"}, "model_output_limit"),
        ({"partial": True, "error": "Response truncated due to output length limit"}, "model_output_limit"),
        (
            {"partial": True, "error": "Response remained truncated after 3 continuation attempts"},
            "model_output_limit",
        ),
        (
            {"partial": True, "error": "Response remained truncated after 4 continuation attempts"},
            "model_output_limit",
        ),
        (
            {"partial": True, "error": "Prompt used 4080 of 4096 context tokens; no room to answer"},
            "model_context_limit",
        ),
        (
            {
                "partial": True,
                "error": (
                    "Model used all output tokens on reasoning with none left for the response. "
                    "Try lowering reasoning effort or increasing max_tokens."
                ),
            },
            "model_output_limit",
        ),
        ({"partial": True, "error": "Request payload too large (413). Cannot compress further."}, "agent_limit"),
        (
            {"partial": True, "error": "Request payload too large: max compression attempts (3) reached."},
            "agent_limit",
        ),
        (
            {"partial": True, "error": "Context length exceeded (200,000 tokens). Cannot compress further."},
            "model_context_limit",
        ),
        (
            {"partial": True, "error": "Context length exceeded: max compression attempts (3) reached."},
            "model_context_limit",
        ),
        # The deadline arrived while the run was ending on a cut-off reply: the time limit comes first.
        (
            {
                "failed": True,
                "partial": True,
                "stop_reason": "wall_time",
                "error": "First response truncated due to output length limit",
            },
            "agent_timeout",
        ),
        ({"partial": True, "error": "Model generated invalid tool call: nonexistent"}, "agent_invalid_output"),
        # Hermes 0.23.2 endings, identified by their `failure_reason` rather than their chat wording.
        (
            {
                "failed": True,
                "failure_reason": "context_overflow",
                "compression_exhausted": True,
                "error": "This conversation has grown too long for policy_model to read, and Hermes couldn't shrink it",
            },
            "model_context_limit",
        ),
        (
            {
                "failed": True,
                "failure_reason": "context_overflow",
                "compaction_disabled": True,
                "error": "This conversation is too long for policy_model and automatic shrinking is turned off",
            },
            "model_context_limit",
        ),
        (
            {
                "partial": True,
                "failure_reason": "truncated",
                "error": "The model's reply was cut off before it finished (it hit its output length limit)",
            },
            "model_output_limit",
        ),
        (
            {
                "failed": True,
                "failure_reason": "truncated",
                "error": "The model's reply was cut off before it finished (it hit its output length limit)",
            },
            "model_output_limit",
        ),
    ],
)
def test_limit_and_invalid_output_keep_distinct_policy_routes(agent, result, expected_kind):
    outcome = agent.classify_outcome(result)
    assert outcome.failure_kind == expected_kind
    response = NeMoGymResponse(
        id="response",
        created_at=0,
        model="model",
        object="response",
        output=[],
        tool_choice="auto",
        tools=[],
        parallel_tool_calls=True,
        status="failed",
    )
    reported = agent.report_outcome(response, result)
    assert json.loads(reported.metadata["ng_agent_outcome"])["failure_kind"] == expected_kind
    # Distinct overrides expose misclassification that the default verify policy hides.
    actions = {
        "agent_limit": OutcomeAction.RETRY,
        "agent_timeout": OutcomeAction.FAIL,
        "model_output_limit": OutcomeAction.RETRY,
        "agent_invalid_output": OutcomeAction.FAIL,
        "model_context_limit": OutcomeAction.VERIFY,
    }
    policy = AgentOutcomePolicyConfig(by_failure_kind=actions)
    assert agent_outcome_policy(reported, config=policy) == actions[expected_kind]
    # A failed run that the step limit or the output-token limit ended is graded by default. A run the time limit
    # ended is never failed: test_a_deadline_that_races_an_error_is_incomplete_and_graded_by_default.
    if expected_kind in {"agent_limit", "model_output_limit"}:
        assert agent_outcome_policy(reported) == OutcomeAction.VERIFY


@pytest.mark.parametrize(
    "result",
    [
        {
            "failed": True,
            "failure_reason": "context_overflow",
            "compression_exhausted": True,
            "turn_exit_reason": "context_compression_timeout",
            "error": "Context compression timed out before it could shrink the conversation",
        },
        {
            "failed": True,
            "failure_reason": "context_overflow",
            "error": "The requested output length exceeds the provider's output cap for this model",
        },
    ],
)
def test_compression_timeout_and_output_cap_are_not_context_limits(agent, result):
    """Hermes also stamps these with `context_overflow`; a slow compression call or a rejected cap is not the model's."""
    assert agent.classify_outcome(result).failure_kind == "unknown"
    response = agent._response_from_result(
        body=NeMoGymResponseCreateParamsNonStreaming(input="task"),
        result=result | {"messages": []},
        model_name="model",
        retain_provider_failure=True,
    )
    assert response.metadata["provider_failed"] == "true"


@pytest.mark.parametrize("status", [400, 413])
def test_http_status_alone_does_not_establish_context_overflow(agent, status):
    outcome = agent.classify_outcome({"failed": True, "error": f"Error code: {status}"})
    assert (outcome.failure_kind, outcome.status_code) == (
        "model_request_error",
        status,
    )


_IMAGE_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l9sAAAAASUVORK5CYII="
)


@pytest.mark.parametrize("sandbox", [False, True])
async def test_images_reach_host_and_sandbox_without_dropping_history(agent, state, monkeypatch, sandbox):
    content = [
        {"type": "input_text", "text": "before"},
        {"type": "input_image", "image_url": _IMAGE_URI, "detail": "high"},
        {"type": "input_text", "text": "between"},
        {"type": "input_image", "image_url": _IMAGE_URI.replace("image/png", "image/jpeg"), "detail": "low"},
    ]
    body = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {"role": "system", "content": "instruction"},
            {"role": "user", "content": content},
            {"role": "assistant", "content": "prior answer"},
            {"role": "user", "content": content},
        ],
    )
    original = body.model_dump()
    result = {"completed": True, "messages": [{"role": "assistant", "content": "done"}]}
    if sandbox:
        agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
        state.execute = AsyncMock(return_value={"result": result})
        await agent.responses(request(state), body)
        payload = state.execute.await_args.args[0]
        latest, history = payload["user_message"], payload["history"]
        await agent.responses(request(state), body)
        state.execute.assert_awaited_once()
        with pytest.raises(HTTPException) as error:
            await agent.responses(request(state), body.model_copy(update={"instructions": "different"}))
        assert error.value.status_code == 409
    else:
        host_worker = AsyncMock(return_value=({"result": result}, False))
        monkeypatch.setattr(HermesAgent, "_run_host_worker", host_worker)
        await agent.responses(SimpleNamespace(session={}), body)
        host = host_worker.await_args.args[0]
        latest, history = host["user_message"], host["history"]
    expected = [
        {"type": "text", "text": "before"},
        {"type": "image_url", "image_url": {"url": _IMAGE_URI, "detail": "high"}},
        {"type": "text", "text": "between"},
        {"type": "image_url", "image_url": {"url": _IMAGE_URI, "detail": "low"}},
    ]
    assert latest == expected
    assert history == [{"role": "user", "content": expected}, {"role": "assistant", "content": "prior answer"}]
    assert body.model_dump() == original


@pytest.mark.parametrize("sandbox", [False, True])
@pytest.mark.parametrize(
    ("role", "image", "message"),
    [
        ("user", {"image_url": "https://example.com/image.png"}, "base64 data URI"),
        ("user", {"image_url": "data:image/png;base64,%%%"}, "invalid base64"),
        ("user", {"image_url": "data:image/png;base64,é"}, "invalid base64"),
        ("user", {"image_url": "data:image/png;base64,aGVsbG8="}, "no data of a supported media type"),
        ("user", {"image_url": "data:image/svg+xml;base64,PHN2Zy8+"}, "Unsupported media type"),
        ("user", {"file_id": "file-image"}, "base64 data URI"),
        ("system", {"image_url": _IMAGE_URI}, "only in user messages"),
        ("assistant", {"image_url": _IMAGE_URI}, "only in user messages"),
    ],
)
async def test_invalid_images_fail_before_execution(agent, state, role, image, message, sandbox):
    items = [{"role": role, "content": [{"type": "input_image", "detail": "auto", **image}]}]
    if role != "user":
        items.append({"role": "user", "content": "question"})
    body = NeMoGymResponseCreateParamsNonStreaming(input=items)
    agent._session_records["session"] = _AgentSessionRecord(state=state, episode_id=state.request.episode_id)
    agent._run_sandbox_episode = AsyncMock(side_effect=AssertionError("Must reject before execution"))
    agent._create_response = AsyncMock(side_effect=AssertionError("Must reject before execution"))
    with pytest.raises(HTTPException, match=message) as error:
        await agent.responses(request(state) if sandbox else SimpleNamespace(session={}), body)
    assert error.value.status_code == 422
    assert state.task is None
    agent._run_sandbox_episode.assert_not_awaited()
    agent._create_response.assert_not_awaited()

    result = episode(agent)
    agent._run_sandbox_episode = AsyncMock(return_value=result)
    agent._create_response = AsyncMock(return_value=result.response)
    recovered = await agent.responses(
        request(state) if sandbox else SimpleNamespace(session={}),
        NeMoGymResponseCreateParamsNonStreaming(input="text recovery"),
    )
    assert recovered.status == "completed"
    (agent._run_sandbox_episode if sandbox else agent._create_response).assert_awaited_once()


@pytest.mark.parametrize("minor", [17, 27, None])
async def test_hermes_explains_unsupported_glibc_before_downloading_wheels(tmp_path, minor):
    from nemo_gym.sandbox import SandboxPlatform

    with pytest.raises(hermes_sandbox.HermesPlatformUnsupportedError, match=r"Hermes requires glibc 2\.28 or newer"):
        await hermes_sandbox._HERMES_RUNTIME._build_site_packages(
            SandboxPlatform("x86_64", "gnu", minor), tmp_path / "bundle"
        )
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize(("reported", "supported"), [("glibc 2.17", False), ("", False), ("glibc 2.28", True)])
def test_portable_runtime_refuses_an_image_whose_glibc_cannot_load_it(monkeypatch, reported, supported):
    from responses_api_agents.hermes_agent import runtime

    monkeypatch.setattr(runtime.os, "confstr", lambda name: reported)
    if supported:
        runtime._require_supported_glibc()
    else:
        with pytest.raises(RuntimeError, match=r"Hermes requires glibc 2\.28 or newer"):
            runtime._require_supported_glibc()


def hold_task_context(sandbox, context: str, *, copy_code: int = 0) -> None:
    """Make ``sandbox`` hold ``context`` as ``/tmp/.nemo-gym/task.json``, and answer the copy of the task's skills
    with exit code ``copy_code``; every other command succeeds."""

    async def run(command, **kwargs):
        if "task.json" in command:
            return SimpleNamespace(error_type=None, return_code=0, stdout=context, stderr="")
        if " cp -RL -- " in command:
            return SimpleNamespace(error_type=None, return_code=copy_code, stdout="", stderr="cp: not allowed")
        return SimpleNamespace(error_type=None, return_code=0, stdout="", stderr="")

    sandbox.exec.side_effect = run


async def seed_task_sandbox(agent, state, monkeypatch, context: str, *, copy_code: int = 0):
    """Seed a session on a borrowed task sandbox whose ``task.json`` is ``context``; return its state and commands."""
    import responses_api_agents.hermes_agent.app as module

    sandbox = state.session.sandbox
    factory = MagicMock(return_value=sandbox)
    factory.connect = AsyncMock(return_value=sandbox)
    monkeypatch.setattr(module, "AsyncSandbox", factory)
    monkeypatch.setattr(module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(module, "resolve_provider_config", lambda *args: {})
    monkeypatch.setattr(module, "create_provider", lambda config: AsyncMock())
    monkeypatch.setattr(HermesSandboxSession, "install_runtime", AsyncMock())
    hold_task_context(sandbox, context, copy_code=copy_code)
    await agent.seed_agent_session(SimpleNamespace(session={}), state.request)
    seeded = agent._session_records["session"].state
    return seeded, [call.args[0] for call in sandbox.exec.await_args_list]


async def test_a_task_that_declares_skills_gets_them_in_hermes_home(agent, state, monkeypatch):
    seeded, commands = await seed_task_sandbox(
        agent, state, monkeypatch, json.dumps({"mcp_servers": [], "skills_dir": "/workspace/skills"})
    )
    assert seeded.task_skills == "/workspace/skills"
    # The runner sets HERMES_HOME to this folder of the session directory, so Hermes finds the skills it holds.
    assert seeded.hermes_home == f"{seeded.session.session_dir}/hermes-home"
    (copy,) = [command for command in commands if " cp -RL -- " in command]
    skills = f"{seeded.hermes_home}/skills"
    assert f"mkdir -p -- {skills} && " in copy
    assert f"cp -RL -- /workspace/skills/. {skills}/;" in copy


@pytest.mark.parametrize("context", ["", json.dumps({"mcp_servers": [{"name": "search"}], "skills_dir": None})])
async def test_a_task_without_skills_copies_nothing(agent, state, monkeypatch, context):
    seeded, commands = await seed_task_sandbox(agent, state, monkeypatch, context)
    assert seeded.task_skills is None
    assert not any(" cp -RL -- " in command for command in commands)


async def test_skills_that_cannot_be_staged_refuse_the_seed_and_release_the_sandbox(agent, state, monkeypatch):
    with pytest.raises(AgentSeedRejectedError, match="Could not stage the task's skills_dir '/workspace/skills'"):
        await seed_task_sandbox(
            agent, state, monkeypatch, json.dumps({"skills_dir": "/workspace/skills"}), copy_code=2
        )
    state.session.sandbox.disconnect.assert_awaited_once()
    assert all(record.state is None for record in agent._session_records.values())


@pytest.mark.parametrize(
    ("enabled", "disabled", "skills", "expected_enabled", "expected_disabled"),
    [
        # A Harbor run keeps `terminal` only; a task that declares skills adds the skills toolset.
        (["terminal"], None, "/workspace/skills", ["terminal", "skills"], None),
        (["terminal", "skills"], None, "/workspace/skills", ["terminal", "skills"], None),
        (None, ["skills", "web"], "/workspace/skills", None, ["web"]),
        # Every other task keeps the configured toolsets.
        (["terminal"], None, None, ["terminal"], None),
        (None, ["skills", "web"], None, None, ["skills", "web"]),
    ],
)
async def test_only_a_task_that_declares_skills_gets_the_skills_toolset(
    agent, state, enabled, disabled, skills, expected_enabled, expected_disabled
):
    agent.config.enabled_toolsets = enabled
    agent.config.disabled_toolsets = disabled
    state.task_skills = skills
    state.execute = AsyncMock(
        return_value={"result": {"completed": True, "messages": [{"role": "assistant", "content": "done"}]}}
    )
    await agent._run_sandbox_episode(
        body=NeMoGymResponseCreateParamsNonStreaming(input="task"), agent_session_id="session", state=state
    )
    payload = state.execute.await_args.args[0]
    assert payload["enabled_toolsets"] == expected_enabled
    assert payload["disabled_toolsets"] == expected_disabled
    # The shared configuration is unchanged for the next task.
    assert agent.config.enabled_toolsets == enabled and agent.config.disabled_toolsets == disabled


def test_hermes_lists_and_loads_a_skill_staged_in_its_home(tmp_path):
    """Hermes itself, given the runner's HERMES_HOME, lists the staged skill in its system prompt and loads it."""
    skill = tmp_path / hermes_sandbox.HERMES_HOME_FOLDER / "skills" / "demo" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: demo\ndescription: Demo skill.\n---\n\nThe magic word is pineapple.\n")
    script = (
        "import json\n"
        "from agent.prompt_builder import build_skills_system_prompt\n"
        "from tools.skills_tool import skill_view\n"
        "print(json.dumps({'prompt': build_skills_system_prompt({'skills_list', 'skill_view'}, {'skills'}),"
        " 'view': json.loads(skill_view('demo'))}))\n"
    )
    env = {**os.environ, "HERMES_HOME": str(tmp_path / hermes_sandbox.HERMES_HOME_FOLDER), "HOME": str(tmp_path)}
    # The pinned Hermes runs in its own host environment, not the Agent Server's.
    from responses_api_agents.hermes_agent.runtime import host_python

    result = json.loads(
        subprocess.run([str(host_python()), "-c", script], env=env, capture_output=True, text=True, check=True).stdout
    )
    assert "<available_skills>" in result["prompt"] and "demo: Demo skill." in result["prompt"]
    assert result["view"]["success"] is True and "The magic word is pineapple." in result["view"]["content"]


def test_the_harness_declares_that_it_stages_task_skills(agent):
    assert agent.supports_task_skills() is True
    assert asyncio.run(agent.agent_session_capabilities()).supports_task_skills is True
    assert agent.supports_task_tool_context() is False
