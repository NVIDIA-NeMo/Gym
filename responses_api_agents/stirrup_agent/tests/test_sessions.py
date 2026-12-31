# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent sessions in a borrowed sandbox, run on the local sandbox provider in a temporary directory."""

import asyncio
import json
import os
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.testclient import TestClient
from mcp.server import MCPServer
from starlette.middleware.base import RequestResponseEndpoint

from nemo_gym.agents import (
    ROLLOUT_STOP_METADATA_KEY,
    AgentCloseSessionRequest,
    AgentSeedSessionRequest,
    ModelSidecarConfig,
    SandboxSession,
    agent_tools,
    raises_agent_failure,
)
from nemo_gym.agents.utils.model_sidecar import ModelSidecar, ModelSidecarError
from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.sandbox import (
    AsyncSandbox,
    DirectSandboxConnection,
    SandboxAccess,
    SandboxExecResult,
    SandboxPlatform,
    SandboxPythonRuntime,
    SandboxSpec,
    python_runtime,
)
from nemo_gym.server_runtime import (
    DirectHTTPToolAccess,
    MCPSSEConnection,
    MCPStdioConnection,
    MCPStreamableHTTPConnection,
    MCPToolAccess,
)
from nemo_gym.trajectory import transcript_to_atif
from responses_api_agents.stirrup_agent import app, sandbox
from responses_api_agents.stirrup_agent.app import StirrupAgentWrapper, StirrupAgentWrapperConfig
from responses_api_agents.stirrup_agent.tests.fakes import _TOOLS, _call, _ModelServer, _Resources, _resources_app


_EPISODE = EpisodeId(rollout_id="rollout", attempt=0)
_TOOL_ACCESS = DirectHTTPToolAccess.model_validate(
    {
        "name": "gdpval.direct_http",
        "required": True,
        "base_url": "http://resources:8000",
        "cookies": {"session": "seeded"},
    }
)


def _sandbox_access(workdir: str = "/root") -> SandboxAccess:
    return SandboxAccess(
        connection=DirectSandboxConnection(provider_config_ref="sandbox", descriptor={"id": "box"}), workdir=workdir
    )


@pytest.fixture
def agent() -> StirrupAgentWrapper:
    config = StirrupAgentWrapperConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="stirrup_agent",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        finish_tool_names=["finish", "abandon_task_finish"],
    )
    return StirrupAgentWrapper(config=config, server_client=MagicMock(spec=ServerClient))


@pytest.fixture
def client(agent) -> TestClient:
    return TestClient(agent.setup_webserver())


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """The borrowed sandbox's working directory; the host's Stirrup install stands in for the sandbox runtime."""
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(app, "get_global_config_dict", lambda: {"sandbox": {"local": {}}})

    # The local provider cannot be reattached, so connecting starts one in the working directory.
    async def connect(descriptor, *, provider):
        box = AsyncSandbox(provider)
        await box.start(SandboxSpec(workdir=str(root)))
        box._connected = True
        return box

    monkeypatch.setattr(AsyncSandbox, "connect", connect)
    monkeypatch.setattr(SandboxPythonRuntime, "is_installed", AsyncMock(return_value=True))
    monkeypatch.setattr(sandbox, "SANDBOX_PYTHON", sys.executable)
    monkeypatch.setattr(sandbox, "_PACKAGE_DIR", str(tmp_path / "harness/responses_api_agents/stirrup_agent"))
    return root


def _seed(client: TestClient, **grants):
    body = AgentSeedSessionRequest(
        agent_session_id="agent-session", episode_id=_EPISODE, task_id=TaskId(taskset="gdpval", task_id="t"), **grants
    )
    return client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))


def _close(client: TestClient):
    body = AgentCloseSessionRequest(agent_session_id="agent-session", episode_id=_EPISODE)
    return client.post("/v1/agent_sessions/close", json=body.model_dump(mode="json"))


async def test_runner_ignores_task_python_settings_but_preserves_them_for_tools(tmp_path, monkeypatch):
    harness, task = tmp_path / "harness", tmp_path / "task"
    harness.mkdir()
    task.mkdir()
    (harness / "sibling.py").write_text("VALUE = 'trusted'\n")
    (task / "json.py").write_text("raise RuntimeError('task json imported')\n")
    (task / "task_only.py").write_text("VALUE = 'task'\n")
    (harness / "sandbox_runner.py").write_text(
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

    async def execute(_session, *, stage_activation, **_kwargs):
        command = await stage_activation()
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
        return {"resources_cookies": {}}

    monkeypatch.setattr(sandbox, "SANDBOX_PYTHON", sys.executable)
    monkeypatch.setattr(sandbox, "_PACKAGE_DIR", str(harness))
    monkeypatch.setattr(SandboxSession, "execute", execute)
    state = sandbox.StirrupSessionState(
        request=AgentSeedSessionRequest(
            agent_session_id="session", episode_id=_EPISODE, task_id=TaskId(taskset="test", task_id="task")
        ),
        session=SandboxSession(
            sandbox=AsyncMock(), session_dir=str(tmp_path / "session"), workdir=str(task), harness="stirrup"
        ),
        tool_access=None,
        resources_cookies={},
    )
    await state.execute({}, timeout=10, close_timeout=10)


def test_an_episode_runs_stirrup_in_the_borrowed_sandbox(agent, client, root, monkeypatch):
    calls: list = []
    resources = _Resources(_resources_app(calls))
    model = _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "echo draft > report.txt"})),
            _call("web_search", json.dumps({"query": "gdp"})),
            _call("finish", json.dumps({"reason": "done", "paths": ["report.txt"]})),
        ]
    )
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    tool_access = _TOOL_ACCESS.model_copy(update={"base_url": resources.base_url})
    try:
        seeded = _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[tool_access])
        response = client.post(
            f"/ng-rollout/{_EPISODE.capture_key}/v1/responses",
            json={"input": [{"role": "user", "content": "Write the report."}], "model": "policy", "tools": _TOOLS},
        )
        closed = _close(client)
    finally:
        model.close()
        resources.close()

    assert seeded.status_code == 200
    assert response.status_code == 200, response.text
    output = response.json()["output"]
    assert [item["content"] for item in output if item.get("role") == "user"] == ["Write the report."]
    assert [item["name"] for item in output if item["type"] == "function_call"] == [
        "code_exec",
        "web_search",
        "finish",
    ]
    assert (root / "report.txt").read_text() == "draft\n"
    assert [name for name, *_ in calls] == ["web_search", "finish"]
    assert closed.status_code == 200
    assert closed.json()["resources_cookies"] == {"session": "after-search"}
    assert sorted(p.name for p in root.iterdir()) == ["report.txt"]
    usage = response.json()["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (30, 15, 45)
    bundle = closed.json()["agent_observations"]
    assert bundle["gaps"] == []
    invocation, *tools = bundle["records"]
    assert invocation["status"] == "completed"
    assert [ref["response_id"] for ref in invocation["model_calls"]] == ["chatcmpl-1", "chatcmpl-2", "chatcmpl-3"]
    assert {ref["model_ref"]["name"] for ref in invocation["model_calls"]} == {"policy_model"}
    assert [item["call_id"] for item in invocation["conversation"] if item["type"] == "function_call_output"] == [
        tool["tool_call_id"] for tool in tools
    ]


def test_an_agent_that_runs_out_of_wall_time_answers_with_its_partial_run_as_incomplete(
    agent, client, root, monkeypatch
):
    resources = _Resources(_resources_app([]))
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "echo draft > report.txt"})), None])
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    agent.config.sandbox_runner_timeout_seconds = 4
    tool_access = _TOOL_ACCESS.model_copy(update={"base_url": resources.base_url})
    try:
        _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[tool_access])
        response = client.post(
            f"/ng-rollout/{_EPISODE.capture_key}/v1/responses",
            json={"input": [{"role": "user", "content": "Write the report."}], "model": "policy", "tools": _TOOLS},
        )
        closed = _close(client)
    finally:
        model.close()
        resources.close()

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["status"], body["metadata"]["stop_reason"]) == ("incomplete", "wall_time")
    assert [item["type"] for item in body["output"]].count("function_call") == 1
    assert (root / "report.txt").read_text() == "draft\n"
    invocation = next(r for r in closed.json()["agent_observations"]["records"] if "model_calls" in r)
    assert invocation["status"] == "incomplete"


def test_a_run_stopped_once_its_task_has_ended_answers_as_completed_and_ends_with_its_last_call(
    agent, root, monkeypatch
):
    """POST /rollouts/{rollout_id}/stop with completed (the environment server's stop once the task has ended) ends
    the runner while its last call waits for an answer, as the call that ended the task waits until the run is over.
    The run answers as completed, marked as stopped and not as a timeout, and ends with that call."""
    resources = _Resources(_resources_app([]))
    model = _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "echo draft > report.txt"})),
            _call("code_exec", json.dumps({"cmd": "touch started && sleep 30"})),
            None,
        ]
    )
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    tool_access = _TOOL_ACCESS.model_copy(update={"base_url": resources.base_url})
    responses = []
    try:
        # One event loop for the activation and the stop, as in a server.
        with TestClient(agent.setup_webserver()) as client:
            _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[tool_access])
            activation = threading.Thread(
                target=lambda: responses.append(
                    client.post(
                        f"/ng-rollout/{_EPISODE.capture_key}/v1/responses",
                        json={
                            "input": [{"role": "user", "content": "Write the report."}],
                            "model": "policy",
                            "tools": _TOOLS,
                        },
                    )
                )
            )
            activation.start()
            deadline = time.monotonic() + 60
            while not (root / "started").exists():
                assert time.monotonic() < deadline, "the second tool call never started"
                time.sleep(0.05)
            stop = client.post(
                f"/rollouts/{_EPISODE.capture_key}/stop", json={"reason": "task_ended", "completed": True}
            )
            activation.join(120)
            closed = _close(client)
    finally:
        model.close()
        resources.close()

    assert stop.status_code == 200, stop.text
    assert stop.json()["stopped"]
    (response,) = responses
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["status"], body["incomplete_details"]) == ("completed", None)
    assert json.loads(body["metadata"][ROLLOUT_STOP_METADATA_KEY]) == {"reason": "task_ended", "completed": True}
    assert "stop_reason" not in body["metadata"]
    calls = [item for item in body["output"] if item["type"] == "function_call"]
    assert len(calls) == 2
    assert "sleep 30" in calls[-1]["arguments"]
    assert body["output"][-1]["type"] == "function_call"
    assert (root / "report.txt").read_text() == "draft\n"
    assert closed.status_code == 200, closed.text
    # The close says the run completed, as its response does (report_completed_rollout_stop).
    (invocation,) = [r for r in closed.json()["agent_observations"]["records"] if r["kind"] == "agent_invocation"]
    assert invocation["status"] == "completed"


@pytest.mark.parametrize("completed", [True, False])
@pytest.mark.parametrize("stopped_while", ["seeding", "seeded"])
def test_a_stop_before_the_runner_starts_answers_without_a_model_call(
    agent, root, monkeypatch, stopped_while, completed
):
    """A rollout stop accepted while the session seeds, or after the seed and before the activation, keeps the runner
    from starting: the supervisor launches nothing. The activation answers with no turns, the stop's marker and the
    status the stop asked for, and the session closes with the seed's cookies."""
    resources = _Resources(_resources_app([]))
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "touch ran"}))])
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    tool_access = _TOOL_ACCESS.model_copy(update={"base_url": resources.base_url})
    stops = []
    try:
        # One event loop for the seed, the activation and the stop, as in a server.
        with TestClient(agent.setup_webserver()) as client:

            def stop() -> None:
                stops.append(
                    client.post(
                        f"/rollouts/{_EPISODE.capture_key}/stop", json={"reason": "task_ended", "completed": completed}
                    )
                )

            if stopped_while == "seeding":
                install = sandbox.StirrupSessionState.install_runtime

                async def install_after_a_stop(self, *, timeout):
                    await asyncio.to_thread(stop)
                    await install(self, timeout=timeout)

                monkeypatch.setattr(sandbox.StirrupSessionState, "install_runtime", install_after_a_stop)
            seeded = _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[tool_access])
            if stopped_while == "seeded":
                stop()
            response = client.post(
                f"/ng-rollout/{_EPISODE.capture_key}/v1/responses",
                json={"input": [{"role": "user", "content": "Write the report."}], "model": "policy", "tools": _TOOLS},
            )
            closed = _close(client)
    finally:
        model.close()
        resources.close()

    assert seeded.status_code == 200, seeded.text
    (stopped,) = stops
    assert stopped.status_code == 200, stopped.text
    assert stopped.json()["stopped"]
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == ("completed" if completed else "incomplete")
    marker = {"reason": "task_ended", **({"completed": True} if completed else {})}
    assert json.loads(body["metadata"][ROLLOUT_STOP_METADATA_KEY]) == marker
    assert "stop_reason" not in body["metadata"]
    assert body["output"] == []
    assert model.requests == []
    assert not (root / "ran").exists()
    assert closed.status_code == 200, closed.text
    assert closed.json()["resources_cookies"] == {"session": "seeded"}
    (invocation,) = [r for r in closed.json()["agent_observations"]["records"] if r["kind"] == "agent_invocation"]
    assert invocation["status"] == ("completed" if completed else "incomplete")


def test_a_run_stopped_before_it_starts_answers_as_an_empty_stopped_run(agent, root, monkeypatch):
    """A rollout stop that arrives after the seed and before the run ends the runner before launch."""
    resources = _Resources(_resources_app([]))
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "echo draft"}))])
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    tool_access = _TOOL_ACCESS.model_copy(update={"base_url": resources.base_url})
    try:
        with TestClient(agent.setup_webserver()) as client:
            _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[tool_access])
            stop = client.post(
                f"/rollouts/{_EPISODE.capture_key}/stop", json={"reason": "task_ended", "completed": True}
            )
            response = client.post(
                f"/ng-rollout/{_EPISODE.capture_key}/v1/responses",
                json={"input": [{"role": "user", "content": "Write the report."}], "model": "policy", "tools": _TOOLS},
            )
            closed = _close(client)
    finally:
        model.close()
        resources.close()

    assert stop.json()["stopped"]
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["status"], body["output"]) == ("completed", [])
    assert json.loads(body["metadata"][ROLLOUT_STOP_METADATA_KEY]) == {"reason": "task_ended", "completed": True}
    assert model.requests == []
    assert closed.status_code == 200, closed.text
    assert closed.json()["agent_observations"]["gaps"] == []


@pytest.mark.parametrize("ended_by", ["stop", "deadline"])
def test_a_runner_ended_during_its_start_is_a_stopped_run_only_when_a_stop_ended_it(
    agent, root, tmp_path, monkeypatch, ended_by
):
    """The supervisor can end the runner during its start, before the runner handles SIGTERM, so it writes no report.
    A rollout stop that ended it answers as an empty stopped run. A deadline with no stop stays a failure."""
    # The request names no tools, so no finish tool either.
    agent.config.finish_tool_names = None
    started = tmp_path / "runner-started"
    fake_python = tmp_path / "python"
    # Only the runner is replaced, by a start that never ends; the supervisor runs on the real interpreter.
    fake_python.write_text(
        "#!/bin/sh\n"
        '[ "$1" = -c ] && exit 0\n'
        f"case \"$1 $2 $3\" in '-E -s '*sandbox_runner.py) touch {started}; exec sleep 60;; esac\n"
        f'exec {sys.executable} "$@"\n'
    )
    fake_python.chmod(0o755)
    monkeypatch.setattr(sandbox, "SANDBOX_PYTHON", str(fake_python))
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: "http://policy.invalid/v1")
    if ended_by == "deadline":
        agent.config.sandbox_runner_timeout_seconds = 2
    responses, errors = [], []

    def activate(client: TestClient) -> None:
        try:
            responses.append(_respond(client))
        except Exception as error:
            errors.append(error)

    with TestClient(agent.setup_webserver()) as client:
        _seed(client, sandbox_access=_sandbox_access(str(root)))
        activation = threading.Thread(target=activate, args=(client,))
        activation.start()
        deadline = time.monotonic() + 60
        while not started.exists():
            assert time.monotonic() < deadline and not errors and not responses, f"the runner never started: {errors}"
            time.sleep(0.05)
        if ended_by == "stop":
            stop = client.post(f"/rollouts/{_EPISODE.capture_key}/stop", json={"reason": "budget"})
            assert stop.json()["stopped"], stop.text
        activation.join(120)
        closed = _close(client)

    assert closed.status_code == 200, closed.text
    if ended_by == "deadline":
        # The agent route failure, raised from the runner's missing report
        (error,) = errors
        assert "Stirrup sandbox runner exited without output" in str(error.__cause__)
        return
    assert errors == []
    (response,) = responses
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["status"], body["output"]) == ("incomplete", [])
    assert json.loads(body["metadata"][ROLLOUT_STOP_METADATA_KEY]) == {"reason": "budget"}
    assert "stop_reason" not in body["metadata"]


def test_a_failed_episode_still_closes_with_its_evidence(agent, client, root, monkeypatch):
    resources = _Resources(_resources_app([]))
    model = _ModelServer([_call("fetch_web_page", json.dumps({"url": "x"}))])
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    tool_access = _TOOL_ACCESS.model_copy(update={"base_url": resources.base_url})
    try:
        _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[tool_access])
        with raises_agent_failure(RuntimeError, match="500"):
            client.post(
                f"/ng-rollout/{_EPISODE.capture_key}/v1/responses",
                json={"input": "Write the report.", "model": "policy", "tools": _TOOLS},
            )
        closed = _close(client)
    finally:
        model.close()
        resources.close()

    bundle = closed.json()["agent_observations"]
    (invocation,) = bundle["records"]
    assert invocation["status"] == "failed"
    assert [ref["response_id"] for ref in invocation["model_calls"]] == ["chatcmpl-1"]
    assert invocation["conversation"] == []
    assert bundle["gaps"] == []


@pytest.mark.parametrize(
    ("model_url", "sidecar", "reachable"),
    [
        ("http://127.0.0.1:8000", False, False),
        ("http://10.0.0.5:8000", False, True),
        ("http://127.0.0.1:8000", True, True),
    ],
    ids=["loopback", "routable", "loopback with a model sidecar"],
)
def test_a_remote_sandbox_needs_a_model_server_address_it_can_reach(
    agent, client, monkeypatch, model_url, sidecar, reachable
):
    if sidecar:
        agent.config.model_sidecar = ModelSidecarConfig(
            image="test/gym:sidecar", upstream_base_url="https://inference.invalid/v1"
        )

    class Remote:
        name = "opensandbox"
        aclose = AsyncMock()

    class Connected(Exception):
        pass

    monkeypatch.setattr(app, "get_global_config_dict", lambda: {"sandbox": {"opensandbox": {}}})
    monkeypatch.setattr(app, "create_provider", lambda _: Remote())
    monkeypatch.setattr(agent_tools, "get_server_url", lambda _: model_url)
    monkeypatch.setattr(AsyncSandbox, "connect", AsyncMock(side_effect=Connected))

    with raises_agent_failure(Connected if reachable else ValueError):
        _seed(client, sandbox_access=_sandbox_access(), tool_accesses=[_TOOL_ACCESS])


def test_a_session_without_a_sandbox_or_a_provider_is_rejected(client):
    response = _seed(client, tool_accesses=[_TOOL_ACCESS])

    assert response.status_code == 422
    assert "requires sandbox_access or a configured sandbox_provider" in response.json()["detail"]


def test_a_session_with_two_direct_tool_accesses_is_rejected(client):
    second = _TOOL_ACCESS.model_copy(update={"name": "other.direct_http"})
    response = _seed(client, sandbox_access=_sandbox_access(), tool_accesses=[_TOOL_ACCESS, second])

    assert response.status_code == 422
    assert "at most one direct HTTP tool access" in response.json()["detail"]


def test_an_episode_without_tools_needs_no_tool_access(agent, client, root, monkeypatch):
    agent.config.finish_tool_names = None
    model = _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "echo done > report.txt"})),
            _call("finish", json.dumps({"reason": "done", "paths": ["report.txt"]})),
        ]
    )
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    try:
        seeded = _seed(client, sandbox_access=_sandbox_access(str(root)))
        response = client.post(
            f"/ng-rollout/{_EPISODE.capture_key}/v1/responses", json={"input": "Write the report.", "model": "policy"}
        )
        _close(client)
    finally:
        model.close()

    assert seeded.status_code == 200
    assert response.status_code == 200, response.text
    assert [item["name"] for item in response.json()["output"] if item["type"] == "function_call"] == [
        "code_exec",
        "finish",
    ]
    assert (root / "report.txt").read_text() == "done\n"


def test_without_a_lent_sandbox_or_tools_the_agent_starts_its_own_sandbox(agent, root, monkeypatch):
    agent.config.sandbox_provider = "sandbox"
    agent.config.sandbox_config = {"workdir": str(root)}
    agent.config.finish_tool_names = None
    client = TestClient(agent.setup_webserver())
    model = _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "echo done > report.txt"})),
            _call("finish", json.dumps({"reason": "done", "paths": ["report.txt"]})),
        ]
    )
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    try:
        seeded = _seed(client)
        response = client.post(
            f"/ng-rollout/{_EPISODE.capture_key}/v1/responses", json={"input": "Write the report.", "model": "policy"}
        )
        closed = _close(client)
    finally:
        model.close()

    assert seeded.status_code == 200
    assert response.status_code == 200, response.text
    assert [item["name"] for item in response.json()["output"] if item["type"] == "function_call"] == [
        "code_exec",
        "finish",
    ]
    (invocation,) = closed.json()["agent_observations"]["records"][:1]
    assert invocation["status"] == "completed"


def test_request_tools_without_a_tool_access_are_rejected(client, root):
    _seed(client, sandbox_access=_sandbox_access(str(root)))

    response = client.post(
        f"/ng-rollout/{_EPISODE.capture_key}/v1/responses",
        json={"input": "Write the report.", "model": "policy", "tools": _TOOLS},
    )

    assert response.status_code == 422
    assert "grants no tool access" in response.json()["detail"]


@pytest.mark.parametrize(
    ("request_body", "detail"),
    [
        (
            {"input": "Write the report.", "model": "policy", "tools": [t for t in _TOOLS if t["name"] != "finish"]},
            "Finish tools ['finish'] are not among the request's tools",
        ),
        (
            {
                "input": [
                    {"role": "user", "content": "Write the report."},
                    {"role": "assistant", "content": "Working on it."},
                ],
                "model": "policy",
                "tools": _TOOLS,
            },
            "Multi-turn input with assistant messages is not supported",
        ),
        (
            {"input": [{"role": "system", "content": "Be brief."}], "model": "policy", "tools": _TOOLS},
            "Stirrup requires a user message",
        ),
    ],
    ids=["a finish tool is missing", "multi-turn input", "no user message"],
)
def test_a_request_that_can_never_run_is_a_422_before_the_runner_starts(
    client, root, monkeypatch, request_body, detail
):
    started = []

    async def execute(*_args, **_kwargs):
        started.append(True)

    monkeypatch.setattr(sandbox.StirrupSessionState, "execute", execute)
    _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[_TOOL_ACCESS])

    response = client.post(f"/ng-rollout/{_EPISODE.capture_key}/v1/responses", json=request_body)

    assert response.status_code == 422
    assert detail in response.json()["detail"]
    assert started == [], "nothing runs in the sandbox for a request that cannot succeed"


def test_a_session_requiring_mcp_tools_is_rejected_when_mcp_is_disabled(client: TestClient) -> None:
    mcp = MCPToolAccess(
        name="gdpval.mcp",
        required=True,
        connection=MCPStreamableHTTPConnection.model_validate({"url": "http://resources:8000/mcp"}),
    )

    response = _seed(client, sandbox_access=_sandbox_access(), tool_accesses=[_TOOL_ACCESS, mcp])

    assert response.status_code == 422
    assert "Stirrup does not support required MCP tool access: gdpval.mcp" in response.json()["detail"]


def test_a_required_grant_over_stdio_or_sse_is_rejected_and_an_optional_one_left_out(
    agent: StirrupAgentWrapper, client: TestClient, root: Path
) -> None:
    """The runner's MCP client connects by URL over streamable HTTP, so it could neither start nor reach these."""
    agent.config.mcp_tools = True
    stdio = MCPStdioConnection(command="python3", args=["/opt/magic/server.py"])
    sse = MCPSSEConnection.model_validate({"url": "http://memory:9000/sse"})

    def grants(required: bool) -> list[MCPToolAccess]:
        return [
            MCPToolAccess(name="magic", required=required, connection=stdio),
            MCPToolAccess(name="memory", required=required, connection=sse),
        ]

    response = _seed(client, sandbox_access=_sandbox_access(), tool_accesses=[_TOOL_ACCESS, *grants(True)])

    assert response.status_code == 422
    assert "required grants it cannot use: magic (stdio), memory (sse)" in response.json()["detail"]

    response = _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[_TOOL_ACCESS, *grants(False)])

    assert response.status_code == 200, response.text
    assert agent._require_agent_session("agent-session").mcp_accesses == []


_MCP_TOKEN = "test-filesystem-credential"
type _Filesystem = tuple[MCPToolAccess, list[str], list[str]]


@contextmanager
def _serve_filesystem(*, delay_delete: Callable[[str], Awaitable[None]] | None = None) -> Iterator[_Filesystem]:
    """Serve one authenticated, stateful MCP tool and record its calls and session closure."""
    calls, terminated = [], []
    server = MCPServer("filesystem")

    @server.tool(structured_output=False)
    def list_files(path: str) -> str:
        """List the files in a directory."""
        calls.append(path)
        return "quarterly.csv"

    web = FastAPI(lifespan=lambda _: server.session_manager.run())
    web.mount("/", server.streamable_http_app())

    @web.middleware("http")
    async def authenticate(request: Request, call_next: RequestResponseEndpoint) -> Response:
        token = request.headers.get("authorization")
        if token != f"Bearer {_MCP_TOKEN}":
            return Response(f"Invalid credential: {token}", status_code=403)
        if request.method == "DELETE" and delay_delete is not None:
            await delay_delete(request.headers["mcp-session-id"])
        response = await call_next(request)
        if request.method == "DELETE" and 200 <= response.status_code < 300:
            terminated.append(request.headers["mcp-session-id"])
        return response

    with closing(_Resources(web)) as resources:
        connection = MCPStreamableHTTPConnection.model_validate(
            {"url": f"{resources.base_url}/mcp", "headers": {"Authorization": f"Bearer {_MCP_TOKEN}"}}
        )
        yield MCPToolAccess(name="filesystem", required=True, connection=connection), calls, terminated


@pytest.fixture
def filesystem() -> Iterator[_Filesystem]:
    with _serve_filesystem() as server:
        yield server


@pytest.fixture
def mcp_model(supervised_mcp_model: _ModelServer, monkeypatch: pytest.MonkeyPatch) -> _ModelServer:
    # The Linux supervisor reads /proc. These sessions only run a foreground Python runner, so on
    # other hosts the local provider can launch the staged command directly and wait for its exit.
    if not Path("/proc/uptime").exists():

        async def execute(session, *, stage_activation, collect, **kwargs):
            command = await stage_activation()
            result = await session.sandbox.exec(command.argv, cwd=session.workdir, timeout_s=60)
            assert result.error_type is None and result.return_code == 0, result.stderr
            session.artifacts = await collect()
            return session.artifacts

        monkeypatch.setattr(SandboxSession, "execute", execute)
    return supervised_mcp_model


@pytest.fixture
def supervised_mcp_model(agent: StirrupAgentWrapper, monkeypatch: pytest.MonkeyPatch) -> Iterator[_ModelServer]:
    agent.config.mcp_tools = True
    agent.config.finish_tool_names = None
    agent.config.finish_reason_as_answer = True
    agent.config.code_exec = False
    replies: list[dict | int | None] = [
        _call("filesystem_list_files", json.dumps({"path": "/filesystem"})),
        _call("finish", json.dumps({"reason": "The report is ready.", "paths": []})),
    ]
    with closing(_ModelServer(replies)) as model:
        monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
        yield model


@pytest.mark.parametrize("borrowed", [True, False], ids=["borrowed", "owned"])
def test_mcp_tool_reaches_the_model_and_finish_reaches_harbor(
    agent: StirrupAgentWrapper,
    client: TestClient,
    root: Path,
    filesystem: _Filesystem,
    mcp_model: _ModelServer,
    borrowed: bool,
) -> None:
    grant, calls, terminated = filesystem
    if not borrowed:
        agent.config.sandbox_provider = "sandbox"
        agent.config.sandbox_config = {"workdir": str(root)}
    access = _sandbox_access(str(root)) if borrowed else None
    # Two grants can expose identically named tools and must keep independent sessions.
    pdfs = grant.model_copy(update={"name": "pdfs"})
    seeded = _seed(client, sandbox_access=access, tool_accesses=[grant, pdfs])
    assert seeded.status_code == 200, seeded.text
    try:
        response = _respond(client)
    finally:
        closed = _close(client)

    assert response.status_code == 200, response.text
    assert closed.status_code == 200, closed.text
    assert calls == ["/filesystem"]
    assert len(set(terminated)) == 2
    first, second = mcp_model.requests
    tools = {tool["function"]["name"]: tool["function"] for tool in first["tools"]}
    assert set(tools) == {"filesystem_list_files", "pdfs_list_files", "finish"}
    assert tools["filesystem_list_files"]["parameters"]["required"] == ["path"]
    result = second["messages"][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "call-filesystem_list_files"
    assert result["content"] == [{"type": "text", "text": "quarterly.csv"}]
    assert _MCP_TOKEN not in json.dumps(mcp_model.requests) + response.text + closed.text
    assert closed.json()["agent_observations"]["gaps"] == []
    body = response.json()
    assert body["status"] == "completed"
    trajectory = transcript_to_atif(
        "Write the report.", body["output"], session_id="session", agent_name="stirrup_agent", agent_version="1"
    )
    assert [call.function_name for step in trajectory.steps for call in step.tool_calls or []] == [
        "filesystem_list_files",
        "finish",
    ]
    last = trajectory.steps[-1]
    assert (last.source, last.message) == ("agent", "The report is ready.")


def test_stop_during_slow_mcp_disconnect_preserves_the_completed_report(
    agent: StirrupAgentWrapper, root: Path, supervised_mcp_model: _ModelServer
) -> None:
    first_delete: Future[tuple[float, str]] = Future()
    disconnecting: set[str] = set()
    release = threading.Event()

    async def delay_delete(session_id: str) -> None:
        disconnecting.add(session_id)
        # Snapshot the report before the server handles the first DELETE or the supervisor sends SIGTERM.
        if not first_delete.done():
            first_delete.set_result((time.monotonic(), output.read_text() if output.exists() else ""))
        await asyncio.to_thread(release.wait, 30)

    with (
        _serve_filesystem(delay_delete=delay_delete) as (grant, calls, _),
        TestClient(agent.setup_webserver()) as client,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        grants = [grant.model_copy(update={"name": name}) for name in ("filesystem", "pdfs", "docs", "sheets")]
        seeded = _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=grants)
        assert seeded.status_code == 200, seeded.text
        state = agent._require_agent_session("agent-session")
        assert isinstance(state, sandbox.StirrupSessionState)
        output = Path(state.session.session_dir) / "output.json"
        activation = pool.submit(_respond, client)
        try:
            started, before_stop = first_delete.result(timeout=60)
            stop = client.post(f"/rollouts/{_EPISODE.capture_key}/stop", json={"reason": "budget"})
            assert stop.status_code == 200 and stop.json()["stopped"], stop.text
            assert before_stop, "The runner started disconnecting before it saved the report"
            response = activation.result(timeout=5)
            assert time.monotonic() - started < 5
            assert len(disconnecting) == 4
            assert state.session.expired
            assert state.session.cleanup and state.session.cleanup["return_code"] == 0
            assert json.loads(before_stop) == state.session.artifacts
        finally:
            release.set()
            closed = _close(client)

    assert calls == ["/filesystem"] and len(supervised_mcp_model.requests) == 2
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed" and ROLLOUT_STOP_METADATA_KEY not in body["metadata"]
    finish, result, answer = body["output"][-3:]
    assert finish["name"] == "finish" and finish["call_id"] == result["call_id"]
    assert result["type"] == "function_call_output"
    assert answer["role"] == "assistant" and answer["content"][0]["text"] == "The report is ready."
    assert closed.status_code == 200, closed.text
    assert closed.json()["agent_observations"]["records"][0]["status"] == "completed"


@pytest.mark.parametrize("required", [True, False], ids=["required", "optional"])
def test_an_unavailable_mcp_server_fails_before_inference_or_reports_a_gap(
    client: TestClient, root: Path, filesystem: _Filesystem, mcp_model: _ModelServer, required: bool
) -> None:
    grant, calls, terminated = filesystem
    unavailable = grant.model_copy(deep=True, update={"name": "pdfs", "required": required})
    unavailable.connection.headers = {"Authorization": f"Bearer {_MCP_TOKEN}-expired"}
    seeded = _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[grant, unavailable])
    assert seeded.status_code == 200, seeded.text
    try:
        if required:
            with raises_agent_failure(RuntimeError, match="pdfs") as failure:
                _respond(client)
            assert _MCP_TOKEN not in str(failure.value)
            assert mcp_model.requests == []
            assert calls == []
        else:
            response = _respond(client)
            assert response.status_code == 200, response.text
            assert calls == ["/filesystem"]
            offered = {tool["function"]["name"] for tool in mcp_model.requests[0]["tools"]}
            assert offered == {"finish", "filesystem_list_files"}
            assert _MCP_TOKEN not in response.text + json.dumps(mcp_model.requests)
    finally:
        closed = _close(client)
    assert closed.status_code == 200, closed.text
    assert len(terminated) == 1
    assert _MCP_TOKEN not in closed.text
    if not required:
        (gap,) = closed.json()["agent_observations"]["gaps"]
        assert gap["code"] == "mcp_server_skipped" and "pdfs" in gap["detail"]


def test_a_required_mcp_tool_cannot_replace_a_direct_http_tool(
    client: TestClient, root: Path, filesystem: _Filesystem, mcp_model: _ModelServer
) -> None:
    grant, calls, terminated = filesystem
    direct = _TOOL_ACCESS.model_copy(update={"base_url": grant.connection.url})
    seeded = _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[direct, grant])
    assert seeded.status_code == 200, seeded.text
    tool = {"name": "filesystem_list_files", "type": "function", "parameters": {"type": "object"}, "strict": None}
    try:
        with raises_agent_failure(RuntimeError, match="filesystem"):
            _respond(client, {"input": "List files.", "model": "policy", "tools": [tool]})
    finally:
        closed = _close(client)
    assert closed.status_code == 200, closed.text
    assert len(terminated) == 1
    assert calls == mcp_model.requests == []


async def test_a_missing_runtime_is_installed_with_the_seed_timeout(monkeypatch):
    install = AsyncMock()
    monkeypatch.setattr(SandboxPythonRuntime, "is_installed", AsyncMock(return_value=False))
    monkeypatch.setattr(SandboxPythonRuntime, "install", install)
    fake_sandbox = MagicMock(exec=AsyncMock(return_value=_ok()), upload=AsyncMock())
    state = SimpleNamespace(session=SimpleNamespace(sandbox=fake_sandbox, session_dir="/tmp/session"))

    await sandbox.StirrupSessionState.install_runtime(state, timeout=60)

    install.assert_awaited_once_with(fake_sandbox, timeout_s=60)
    assert sandbox.RUNTIME.requirements == (sandbox.STIRRUP_REQUIREMENT, "mcp==2.3.0", "httpx-aiohttp[httpx2]==0.2.0")
    # The runtime resolves with the overrides this server's own environment is installed with.
    assert sandbox.RUNTIME.overrides == ("pillow==12.3.0",)
    assert sandbox.SANDBOX_PYTHON == f"{sandbox.RUNTIME_DIR}/python/bin/python3"
    # Seeding never runs in, or writes to, the task's working directory.
    assert [call.kwargs["cwd"] for call in fake_sandbox.exec.await_args_list] == ["/"]


def _respond(client: TestClient, body: dict | None = None, rollout: str = _EPISODE.capture_key):
    body = body or {"input": "Write the report.", "model": "policy"}
    return client.post(f"/ng-rollout/{rollout}/v1/responses", json=body)


def _finishing_model() -> _ModelServer:
    return _ModelServer(
        [
            _call("code_exec", json.dumps({"cmd": "echo done > report.txt"})),
            _call("finish", json.dumps({"reason": "done", "paths": ["report.txt"]})),
        ]
    )


def test_responses_outside_an_agent_session_are_refused(client):
    response = client.post("/v1/responses", json={"input": "x", "model": "policy"})

    assert response.status_code == 409
    assert "runs only in agent sessions" in response.json()["detail"]


def test_responses_on_another_rollouts_route_are_refused(client, root):
    _seed(client, sandbox_access=_sandbox_access(str(root)))

    response = _respond(client, rollout="another-rollout")

    assert response.status_code == 409
    assert "does not match the rollout route" in response.json()["detail"]


def test_a_non_required_mcp_access_is_accepted(client, root):
    mcp = MCPToolAccess(
        name="gdpval.mcp", required=False, connection=MCPStreamableHTTPConnection(url="http://resources:8000/mcp")
    )

    response = _seed(client, sandbox_access=_sandbox_access(str(root)), tool_accesses=[_TOOL_ACCESS, mcp])

    assert response.status_code == 200


async def test_a_sandbox_connection_other_than_direct_is_rejected(agent):
    sandbox_access = SandboxAccess.model_construct(connection=SimpleNamespace(kind="server"), workdir="/root")
    body = AgentSeedSessionRequest.model_construct(sandbox_access=sandbox_access)

    with pytest.raises(HTTPException) as error:
        await agent._seed_agent_session_state(body)

    assert (error.value.status_code, error.value.detail) == (422, "Stirrup supports only direct sandbox connections")


def test_an_activation_is_answered_once_and_a_retry_gets_the_same_response(agent, client, root, monkeypatch):
    agent.config.finish_tool_names = None
    model = _finishing_model()
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    try:
        _seed(client, sandbox_access=_sandbox_access(str(root)))
        first = _respond(client)
        retry = _respond(client)
        different = _respond(client, {"input": "Write something else.", "model": "policy"})
        _close(client)
    finally:
        model.close()

    assert first.status_code == 200, first.text
    assert retry.json() == first.json()
    assert len(model.requests) == 2
    assert different.status_code == 409
    assert "one activation" in different.json()["detail"]


def test_a_run_that_never_finishes_within_its_turns_answers_incomplete(agent, client, root, monkeypatch):
    agent.config.finish_tool_names = None
    agent.config.agent_max_turns = 2
    model = _ModelServer([_call("code_exec", json.dumps({"cmd": "true"}))] * 2)
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: model.base_url)
    try:
        _seed(client, sandbox_access=_sandbox_access(str(root)))
        response = _respond(client)
        closed = _close(client)
    finally:
        model.close()

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "incomplete"
    assert response.json()["metadata"]["stop_reason"] == "max_turns"
    assert closed.json()["agent_observations"]["records"][0]["status"] == "incomplete"


@pytest.mark.parametrize("output", ["", "{not json"])
def test_a_runner_that_leaves_no_valid_output_fails_the_activation(agent, client, root, tmp_path, monkeypatch, output):
    agent.config.finish_tool_names = None
    fake_python = tmp_path / "python"
    # Only the runner is replaced; the supervisor that launches it runs on the real interpreter.
    fake_python.write_text(
        "#!/bin/sh\n"
        '[ "$1" = -c ] && exit 0\n'
        # The runner ignores task Python settings and user site-packages.
        f"case \"$1 $2 $3\" in '-E -s '*sandbox_runner.py) printf '%s' '{output}' > \"$5\"; exit 0;; esac\n"
        f'exec {sys.executable} "$@"\n'
    )
    fake_python.chmod(0o755)
    monkeypatch.setattr(sandbox, "SANDBOX_PYTHON", str(fake_python))
    monkeypatch.setattr(StirrupAgentWrapper, "resolve_model_base_url", lambda *_: "http://policy.invalid/v1")
    _seed(client, sandbox_access=_sandbox_access(str(root)))

    with raises_agent_failure(RuntimeError, match="Stirrup sandbox runner exited without output"):
        _respond(client)


class _FakeSandbox:
    """A borrowed sandbox that records its commands and answers each with ``answer(command)``."""

    provider_name = "local"

    def __init__(self, answer):
        self.answer = answer
        self.commands: list[str] = []
        self.disconnected = False

    async def exec(self, command, *, cwd=None, timeout_s=None):
        self.commands.append(command)
        return self.answer(command)

    async def upload(self, local_path, remote_path):
        pass

    async def disconnect(self, **_):
        self.disconnected = True


def _ok(stdout="", stderr="", return_code=0):
    return SandboxExecResult(stdout=stdout, stderr=stderr, return_code=return_code)


@pytest.fixture
def borrow(monkeypatch):
    """Lend ``_FakeSandbox(answer)`` to the next seed; the provider it is lent through records being closed."""
    provider = SimpleNamespace(name="local", closed=False)

    async def aclose():
        provider.closed = True

    provider.aclose = aclose
    monkeypatch.setattr(app, "get_global_config_dict", lambda: {"sandbox": {"local": {}}})
    monkeypatch.setattr(app, "create_provider", lambda _: provider)

    def lend(answer):
        box = _FakeSandbox(answer)

        async def connect(descriptor, *, provider):
            return box

        monkeypatch.setattr(AsyncSandbox, "connect", connect)
        return box, provider

    return lend


def test_a_session_whose_sandbox_cannot_be_prepared_is_released_and_fails_the_seed(client, borrow):
    box, _ = borrow(
        lambda command: _ok(stderr="read-only file system", return_code=1) if "mkdir" in command else _ok()
    )

    with raises_agent_failure(RuntimeError, match="read-only file system"):
        _seed(client, sandbox_access=_sandbox_access())

    assert box.disconnected


def test_a_failed_runtime_install_fails_the_seed_and_releases_the_sandbox(client, borrow, monkeypatch, tmp_path):
    archive = tmp_path / "archive.tar.gz"
    archive.write_bytes(b"")
    monkeypatch.setattr(
        python_runtime, "probe_sandbox_platform", AsyncMock(return_value=SandboxPlatform("x86_64", "gnu"))
    )
    monkeypatch.setattr(python_runtime, "_python_archive", AsyncMock(return_value=archive))
    monkeypatch.setattr(SandboxPythonRuntime, "_site_packages_archive", AsyncMock(return_value=archive))

    def answer(command):
        if "install_python_runtime.sh" in command:
            return _ok(stderr="ModuleNotFoundError: No module named 'moviepy'", return_code=1)
        if "import stirrup" in command:
            return _ok(return_code=1)
        return _ok()

    box, _ = borrow(answer)

    with raises_agent_failure(RuntimeError, match="No module named 'moviepy'"):
        _seed(client, sandbox_access=_sandbox_access())

    assert box.disconnected


def test_a_seed_whose_cleanup_also_fails_keeps_the_session_for_a_close_retry(client, borrow):
    cleaning_up = {"fails": True}

    def answer(command):
        if "mkdir" in command:
            return _ok(stderr="read-only file system", return_code=1)
        if ".closed" in command and cleaning_up["fails"]:
            return _ok(return_code=1)
        return _ok()

    box, _ = borrow(answer)

    with raises_agent_failure(RuntimeError, match="read-only file system"):
        _seed(client, sandbox_access=_sandbox_access())
    assert not box.disconnected

    cleaning_up["fails"] = False
    closed = _close(client)

    assert closed.status_code == 200
    assert box.disconnected


def test_a_sandbox_that_cannot_be_reached_closes_the_provider(client, borrow, monkeypatch):
    _, provider = borrow(lambda command: _ok())

    async def unreachable(descriptor, *, provider):
        raise ConnectionError("sandbox is gone")

    monkeypatch.setattr(AsyncSandbox, "connect", unreachable)

    with raises_agent_failure(ConnectionError):
        _seed(client, sandbox_access=_sandbox_access())

    assert provider.closed


def test_legacy_run_route_is_not_supported(client):
    response = client.post("/run", json={"responses_create_params": {"input": []}})

    assert response.status_code == 422
    assert "StirrupAgentWrapper does not implement /run" in response.json()["detail"]


def test_a_model_sidecar_serves_the_runners_model_calls_and_stops_before_the_sandbox_is_released(
    agent, client, root, monkeypatch
):
    agent.config.finish_tool_names = None
    agent.config.model_sidecar = ModelSidecarConfig(
        image="test/gym:sidecar", upstream_base_url="https://inference.invalid/v1"
    )
    model = _finishing_model()
    events = []
    sidecar = ModelSidecar(
        model.base_url.removesuffix("/v1"),
        19000,
        _EPISODE.capture_key,
        AsyncMock(side_effect=lambda: events.append("shutdown")),
    )
    start = AsyncMock(return_value=sidecar)
    monkeypatch.setattr(app, "start_model_sidecar", start)
    # The host's model address does not answer, so only calls through the sidecar reach the model.
    monkeypatch.setattr(
        StirrupAgentWrapper,
        "resolve_model_base_url",
        lambda *_: f"http://policy.invalid/ng-rollout/{_EPISODE.capture_key}/v1",
    )
    disconnect = AsyncSandbox.disconnect

    async def record_disconnect(self, **kwargs):
        events.append("disconnect")
        await disconnect(self, **kwargs)

    monkeypatch.setattr(AsyncSandbox, "disconnect", record_disconnect)
    try:
        seeded = _seed(client, sandbox_access=_sandbox_access(str(root)))
        response = _respond(client)
        closed = _close(client)
    finally:
        model.close()

    assert seeded.status_code == 200
    assert start.await_args.kwargs["rollout_id"] == _EPISODE.capture_key
    assert response.status_code == 200, response.text
    assert len(model.requests) == 2
    assert closed.status_code == 200, closed.text
    assert events == ["shutdown", "disconnect"]


def test_a_sandbox_the_agent_starts_declares_the_model_sidecar(agent, monkeypatch):
    agent.config.sandbox_provider = "sandbox"
    agent.config.sandbox_config = {"sidecars": [{"name": "grader", "image": "test/grader"}]}
    agent.config.model_sidecar = ModelSidecarConfig(
        image="test/gym:sidecar", upstream_base_url="https://inference.invalid/v1"
    )
    specs = []

    class Started(Exception):
        pass

    async def start(self, spec):
        specs.append(spec)
        raise Started

    monkeypatch.setattr(app, "get_global_config_dict", lambda: {"sandbox": {"local": {}}})
    monkeypatch.setattr(AsyncSandbox, "start", start)

    with raises_agent_failure(Started):
        _seed(TestClient(agent.setup_webserver()))

    (spec,) = specs
    assert [(sidecar.name, sidecar.image, sidecar.ports) for sidecar in spec.sidecars] == [
        ("grader", "test/grader", ()),
        ("gym-model", "test/gym:sidecar", (19001,)),
    ]


def test_a_model_sidecar_refuses_a_run_that_captures_training_tokens(agent, client):
    agent.config.model_sidecar = ModelSidecarConfig(
        image="test/gym:sidecar", upstream_base_url="https://inference.invalid/v1"
    )
    agent.server_client.global_config_dict = {"token_id_capture": {"enabled": True, "all_agents": True}}

    response = _seed(client, sandbox_access=_sandbox_access())

    assert response.status_code == 422
    assert "cannot export training-token capture" in response.json()["detail"]


def test_a_failed_sidecar_shutdown_is_reported_once_and_the_close_releases_the_sandbox(
    agent, client, borrow, monkeypatch
):
    agent.config.model_sidecar = ModelSidecarConfig(
        image="test/gym:sidecar", upstream_base_url="https://inference.invalid/v1"
    )
    box, _ = borrow(lambda command: _ok())
    monkeypatch.setattr(sandbox.StirrupSessionState, "install_runtime", AsyncMock())
    stop = AsyncMock(side_effect=ModelSidecarError("Model sidecar shutdown failed (1)"))
    sidecar = ModelSidecar("http://gym-model:19001", 19000, _EPISODE.capture_key, stop)
    monkeypatch.setattr(app, "start_model_sidecar", AsyncMock(return_value=sidecar))
    assert _seed(client, sandbox_access=_sandbox_access()).status_code == 200

    closed = _close(client).json()

    # The lost stop is an observation gap, and Stirrup's close reports no harness termination receipt.
    assert closed.get("cleanup_confirmed") is None
    gaps = [(gap["code"], gap["detail"]) for gap in closed["agent_observations"]["gaps"]]
    assert gaps.count(("model_sidecar_shutdown_failed", "ModelSidecarError: Model sidecar shutdown failed (1)")) == 1
    # The stop runs once and the close is final.
    assert stop.await_count == 1
    assert box.disconnected


class _UnreadyModelSidecar:
    """A model sidecar whose server never reports ready, and whose stop request arrives or is lost."""

    def __init__(self, *, delivered: bool) -> None:
        self.delivered = delivered
        self.stop_requests = 0
        self.stopped = asyncio.Event()

    def url(self, port: int) -> str:
        return f"http://gym-model:{port}"

    async def upload(self, local_path, remote_path) -> None:
        pass

    async def exec(self, *argv: str, timeout_s: float, on_stdout=None) -> SimpleNamespace:
        if on_stdout is not None:
            # The model server, silent until a stop reaches it.
            await self.stopped.wait()
        elif "stop" in argv[2]:
            self.stop_requests += 1
            if not self.delivered:
                return SimpleNamespace(stdout=None, stderr="stop request lost", return_code=-1, error_type="sandbox")
            self.stopped.set()
        return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)


@pytest.mark.parametrize("delivered", [False, True], ids=["stop-lost", "stop-delivered"])
def test_a_sidecar_that_never_gets_ready_is_stopped_once_by_the_failed_seed(
    agent, client, borrow, monkeypatch, delivered
):
    agent.config.model_sidecar = ModelSidecarConfig(
        image="test/gym:sidecar", upstream_base_url="https://inference.invalid/v1", start_timeout_s=0.5
    )
    box, _ = borrow(lambda command: _ok())
    sidecar = _UnreadyModelSidecar(delivered=delivered)
    box.sidecar = lambda name: sidecar
    box.disconnect = AsyncMock()
    monkeypatch.setattr(sandbox.StirrupSessionState, "install_runtime", AsyncMock())
    model = {"responses_api_models": {"vllm_model": {"model": "served-model"}}}
    monkeypatch.setattr(app, "get_global_config_dict", lambda: {"sandbox": {"local": {}}, "policy_model": model})

    with raises_agent_failure(TimeoutError):
        _seed(client, sandbox_access=_sandbox_access())
    closed = _close(client).json()

    # The failed start's stop is the sidecar's one shutdown, and the close releases the sandbox once.
    assert sidecar.stop_requests == 1
    box.disconnect.assert_awaited_once()
    # Delivered or lost, the stop leaves nothing to report beyond the seed's own error.
    assert closed.get("cleanup_confirmed") is None and closed.get("agent_observations") is None
