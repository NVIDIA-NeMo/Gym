# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simple Agent's sandbox mode: the same turn loop, run in the sandbox its environment lends."""

import asyncio
import importlib.metadata
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from aiohttp import web
from omegaconf import OmegaConf
from packaging.requirements import Requirement
from pydantic import ValidationError

from nemo_gym.agents import AgentSeedRejectedError, AgentSeedSessionRequest, check_agent_seed_rejected
from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from nemo_gym.core import (
    EpisodeId,
    FailureEvent,
    FailureHeader,
    FailureReport,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    RequestFailureLog,
    TaskId,
    failure_report_for,
)
from nemo_gym.sandbox import DirectSandboxConnection, SandboxAccess, SandboxExecResult
from nemo_gym.server_runtime import AgentContext, DirectHTTPToolAccess
from responses_api_agents.simple_agent import sandbox as sandbox_module
from responses_api_agents.simple_agent import sandbox_runner
from responses_api_agents.simple_agent.app import (
    _SANDBOX_LOOP_CONFIG,
    ModelServerRef,
    SimpleAgent,
    SimpleAgentConfig,
    SimpleAgentSessionState,
)
from responses_api_agents.simple_agent.python_tool import PythonToolConfig, PythonToolSpec


ROLLOUT = "rollout-a1"
# A sandbox has no Gym settings in its environment; neither do the runner processes these tests start.
SANDBOX_ENV = {name: value for name, value in os.environ.items() if not name.startswith(("NEMO_GYM", "PYTHON"))}
MODEL_PATH = f"/ng-rollout/{ROLLOUT}/v1/responses"


def _reply(text: str) -> dict[str, Any]:
    return NeMoGymResponse(
        id="resp-1",
        created_at=0,
        model="policy",
        object="response",
        output=[
            {
                "type": "message",
                "role": "assistant",
                "id": "msg-1",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        tool_choice="auto",
        parallel_tool_calls=True,
        tools=[],
        usage={
            "input_tokens": 7,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 3,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 10,
        },
    ).model_dump(mode="json")


@asynccontextmanager
async def _model_server(
    replies: list[tuple[Any, ...]], *, record_headers: bool = False
) -> AsyncIterator[tuple[int, list[Any]]]:
    """A model server on loopback that answers each request with the next reply, ``(status, body)`` or
    ``(status, body, headers)``, and records what it was sent."""
    seen: list[tuple[str, dict[str, Any], Any]] = []

    async def respond(request: web.Request) -> web.Response:
        headers_seen = request.headers.copy() if record_headers else request.headers.get("x-session-id")
        seen.append((request.path, await request.json(), headers_seen))
        status, body, *headers = replies[min(len(seen), len(replies)) - 1]
        return web.json_response(body, status=status, headers=headers[0] if headers else None)

    app = web.Application()
    app.router.add_post("/{tail:.*}", respond)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield site._server.sockets[0].getsockname()[1], seen
    finally:
        await runner.cleanup()


def _config(**overrides: Any) -> SimpleAgentConfig:
    return SimpleAgentConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="app.py",
        name="simple",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        max_model_retries=0,
        **overrides,
    )


def _client(port: int) -> ServerClient:
    return ServerClient(
        head_server_config=BaseServerConfig(host="127.0.0.1", port=port),
        global_config_dict=OmegaConf.create(
            {"policy_model": {"responses_api_models": {"model": {"host": "127.0.0.1", "port": port}}}}
        ),
    )


def _seed(**fields: Any) -> AgentSeedSessionRequest:
    return AgentSeedSessionRequest(
        agent_session_id="agent-session",
        episode_id=EpisodeId(rollout_id="rollout", attempt=1),
        task_id=TaskId(taskset="example", task_id="0"),
        **fields,
    )


ACCESS = SandboxAccess(
    connection=DirectSandboxConnection(provider_config_ref="attempt_sandboxes", descriptor={"id": "sb-1"}),
    workdir="/workspace",
)


class _LoopInProcess:
    """Stands in for the sandbox: hands the staged payload, as JSON, to the runner the sandbox would run."""

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    async def run(self, payload: dict[str, Any], *, timeout: float, close_timeout: float) -> dict[str, Any]:
        staged = json.loads(json.dumps(payload))
        self.payloads.append(staged)
        return json.loads(json.dumps(await sandbox_runner.run_loop(staged)))


def _loop_arguments() -> dict[str, Any]:
    return {
        "model_url_path": MODEL_PATH,
        "resources_server_cookies": None,
        "tool_access": None,
        "resources_prefix": "",
        "in_session": True,
        "execute_tools": True,
        "invocation_id": "root",
        "rollout_id": ROLLOUT,
        "collect_trajectory": True,
        "activation": None,
    }


@pytest.mark.parametrize(
    "replies",
    [
        pytest.param([(200, _reply("The answer is B."))], id="answer"),
        # A rejected model call ends the session's turn with a failed response, in the sandbox as in process.
        pytest.param([(400, {"error": "context too long"})], id="model_rejects"),
    ],
)
async def test_the_sandboxed_loop_returns_what_the_in_process_loop_returns(replies: list) -> None:
    metadata = {
        "baseline_response": "Reference answer",
        "baseline_model": "reference-model",
        "baseline_dataset_file": "references.jsonl",
        "baseline_row_index": "1",
        "task": "quiz",
    }
    body = NeMoGymResponseCreateParamsNonStreaming(input="Which option?", temperature=0.2, metadata=metadata)
    async with _model_server(replies) as (port, seen):
        in_process = SimpleAgent(config=_config(), server_client=_client(port))
        expected = await in_process._create_session_episode(
            SimpleAgentSessionState(request=_seed(), tool_access=None, resources_cookies=None),
            body,
            **_loop_arguments(),
        )
        in_process_calls = list(seen)
        seen.clear()

        sandboxed = SimpleAgent(config=_config(), server_client=_client(port))
        loop = _LoopInProcess()
        state = SimpleAgentSessionState(
            request=_seed(sandbox_access=ACCESS),
            tool_access=None,
            resources_cookies=None,
            sandbox_loop=loop,
            model_server_endpoint=("127.0.0.1", port),
        )
        actual = await sandboxed._create_session_episode(state, body, **_loop_arguments())

    # The same model requests, on the same rollout path, with the same session header.
    assert seen == in_process_calls
    assert [path for path, _, _ in seen] == [MODEL_PATH]
    response, trajectory, _, _ = actual
    expected_response, expected_trajectory, _, _ = expected
    # The same output items, status, usage and error.
    for field in ("output", "status", "usage", "error", "incomplete_details"):
        assert getattr(response, field) == getattr(expected_response, field), field
    assert [turn.model_dump(mode="json")["answer"] for turn in trajectory.turns] == [
        turn.model_dump(mode="json")["answer"] for turn in expected_trajectory.turns
    ]
    assert [call.response_id for call in trajectory.model_calls] == [
        call.response_id for call in expected_trajectory.model_calls
    ]
    # The sandbox runs the loop in process there, with the agent's own settings.
    (payload,) = loop.payloads
    assert payload["config"]["model_server"] == {"type": "responses_api_models", "name": "policy_model"}
    # Only the settings the loop reads are staged in the sandbox, with their defaults but no unset ones.
    assert set(payload["config"]) == _SANDBOX_LOOP_CONFIG - {"resources_server", "max_steps"}
    assert payload["config"]["max_model_retries"] == 0
    assert payload["model_server"] == {"host": "127.0.0.1", "port": port}
    assert payload["body"] == {"input": "Which option?", "temperature": 0.2, "metadata": {"task": "quiz"}}
    assert body.metadata == metadata
    assert "activation" not in payload["loop"]


async def test_the_runner_sends_the_tool_grant_and_returns_updated_cookies(monkeypatch) -> None:
    call = {
        "type": "function_call",
        "name": "lookup",
        "call_id": "call-1",
        "id": "fc-1",
        "arguments": '{"q":"x"}',
    }
    replies = [
        (200, _reply("") | {"output": [call]}),
        (200, {"answer": "found"}, {"Set-Cookie": "updated=1"}),
        (200, _reply("done")),
    ]
    traceparent = "00-00000000000000000000000000000001-0000000000000002-01"
    monkeypatch.setattr("responses_api_agents.simple_agent.app.is_trace_exporter_active", lambda: True)
    monkeypatch.setattr(
        "responses_api_agents.simple_agent.app.inject_trace_context", lambda h: h.update(traceparent=traceparent)
    )
    monkeypatch.setattr(
        "responses_api_agents.simple_agent.app.maybe_get_global_config_dict",
        lambda: {"global_aiohttp_sock_connect_timeout_seconds": 3, "unrelated": "private"},
    )
    async with _model_server(replies, record_headers=True) as (port, seen):
        agent = SimpleAgent(config=_config(), server_client=_client(port))
        loop = _LoopInProcess()
        grant = DirectHTTPToolAccess(
            name="lookup",
            required=True,
            base_url=f"http://127.0.0.1:{port}/tools",
            cookies={"session": "granted"},
            headers={"x-tool-grant": "allowed"},
        )
        state = SimpleAgentSessionState(
            request=_seed(sandbox_access=ACCESS, tool_accesses=[grant]),
            sandbox_loop=loop,
            model_server_endpoint=("127.0.0.1", port),
            tool_access=grant,
            resources_cookies=grant.cookies,
        )
        arguments = _loop_arguments() | {"tool_access": grant, "resources_server_cookies": grant.cookies}
        response, _, _, cookies = await agent._create_session_episode(
            state, NeMoGymResponseCreateParamsNonStreaming(input="look it up"), **arguments
        )
    assert [path for path, _, _ in seen] == [MODEL_PATH, "/tools/lookup", MODEL_PATH]
    assert all(headers["traceparent"] == traceparent for _, _, headers in seen)
    _, arguments, headers = seen[1]
    assert arguments == {"q": "x"}
    assert headers["Cookie"] == "session=granted"
    assert headers["x-tool-grant"] == "allowed"
    assert cookies == {"session": "granted", "updated": "1"}
    assert response.output[-1].content[0].text == "done"
    assert loop.payloads[0]["http_client"]["global_aiohttp_sock_connect_timeout_seconds"] == 3
    assert "unrelated" not in loop.payloads[0]["http_client"]


class _OneStepConfig(SimpleAgentConfig):
    max_steps: int | None = 1


class _OneStepAgent(SimpleAgent):
    runs_loop_in_lent_sandbox = True
    config: _OneStepConfig


async def test_a_subclass_config_default_reaches_the_sandboxed_loop() -> None:
    # The runner validates the staged settings as SimpleAgentConfig, so an unset field the subclass gives another
    # default must be staged with it, or the loop in the sandbox would run without a step limit.
    config = _OneStepConfig.model_validate(_config().model_dump(exclude_unset=True))
    agent = _OneStepAgent(config=config, server_client=_client(1))
    loop = _LoopInProcess()
    state = SimpleAgentSessionState(
        request=_seed(sandbox_access=ACCESS),
        tool_access=None,
        resources_cookies=None,
        sandbox_loop=loop,
        model_server_endpoint=("127.0.0.1", 1),
    )

    async def run(payload: dict[str, Any], *, timeout: float, close_timeout: float) -> dict[str, Any]:
        loop.payloads.append(payload)
        return {
            "response": _reply("done"),
            "trajectory": None,
            "model_server_cookies": {},
            "resources_server_cookies": None,
        }

    loop.run = run  # type: ignore[method-assign]
    await agent._create_session_episode(
        state, NeMoGymResponseCreateParamsNonStreaming(input="hi"), **_loop_arguments()
    )

    (payload,) = loop.payloads
    assert payload["config"]["max_steps"] == 1
    assert SimpleAgentConfig.model_validate(payload["config"]).max_steps == 1
    assert agent._new_session_state(_seed(sandbox_access=ACCESS)).request.sandbox_access == ACCESS


async def test_the_runner_unpacked_from_the_harness_archive_runs_the_loop(tmp_path: Path) -> None:
    """The archive holds everything the loop imports: the runner runs from it alone, as in the sandbox."""
    sandbox_module._harness_bytes.cache_clear()
    content = sandbox_module._harness_bytes()
    with tarfile.open(fileobj=io.BytesIO(content)) as members:
        names = set(members.getnames())
        members.extractall(tmp_path, filter="data")
    assert {
        "nemo_gym/__init__.py",
        "nemo_gym/server_runtime/sandbox_borrow.py",
        "responses_api_agents/simple_agent/app.py",
        "responses_api_agents/simple_agent/sandbox_runner.py",
        "responses_api_agents/simple_agent/python_tool.py",
        "responses_api_agents/simple_agent/python_tool_client.py",
        "responses_api_agents/simple_agent/python_tool_worker.py",
    } <= names
    # The same sources give the same archive.
    sandbox_module._harness_bytes.cache_clear()
    assert sandbox_module._harness_bytes() == content

    runner = tmp_path / "responses_api_agents/simple_agent/sandbox_runner.py"
    async with _model_server([(200, _reply("42"))]) as (port, seen):
        payload = {
            "config": _config().model_dump(mode="json", exclude_unset=True),
            "model_server": {"host": "127.0.0.1", "port": port},
            "body": {"input": "What is 6 * 7?"},
            "loop": {key: value for key, value in _loop_arguments().items() if key != "activation"},
        }
        (tmp_path / "input.json").write_text(json.dumps(payload))
        # -E -s as in the sandbox; from / so nothing but the archive provides nemo_gym and the agent. The model
        # server runs on this event loop, so the runner is awaited, not waited for.
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-E",
            "-s",
            str(runner),
            str(tmp_path / "input.json"),
            str(tmp_path / "output.json"),
            cwd="/",
            env=SANDBOX_ENV,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=120)
        assert process.returncode == 0, stderr.decode(errors="replace")

    output = json.loads((tmp_path / "output.json").read_text())
    assert output["response"]["output"][0]["content"][0]["text"] == "42"
    # The input, which holds the grants' cookies, is gone once the runner read it.
    assert not (tmp_path / "input.json").exists()
    assert [path for path, _, _ in seen] == [MODEL_PATH]
    check = subprocess.run(
        [
            sys.executable,
            "-E",
            "-s",
            "-c",
            f"import sys; sys.argv = ['x']; sys.path.insert(0, {str(tmp_path)!r}); import nemo_gym; print(nemo_gym.__file__)",
        ],
        cwd="/",
        env=SANDBOX_ENV,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert check.stdout.strip().startswith(str(tmp_path)), check.stdout


async def test_the_runner_reports_the_failures_its_loop_recovered_from(tmp_path: Path) -> None:
    """A failure the model server recovered from and forwarded with its reply is observed in the sandbox as it is in
    process, and comes back with the output."""
    sandbox_module._harness_bytes.cache_clear()
    with tarfile.open(fileobj=io.BytesIO(sandbox_module._harness_bytes())) as members:
        members.extractall(tmp_path, filter="data")
    runner = tmp_path / "responses_api_agents/simple_agent/sandbox_runner.py"
    recovered = FailureEvent(boundary="model", failure_kind="model_request_error", http_status=503)
    forwarded = FailureHeader.encode(FailureReport(events={recovered.event_id: recovered}))
    async with _model_server([(200, _reply("42"), forwarded)]) as (port, seen):
        payload = {
            "config": _config().model_dump(mode="json", exclude_none=True),
            "model_server": {"host": "127.0.0.1", "port": port},
            "body": {"input": "What is 6 * 7?"},
            "loop": {key: value for key, value in _loop_arguments().items() if key != "activation"},
        }
        (tmp_path / "input.json").write_text(json.dumps(payload))
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-E",
            "-s",
            str(runner),
            str(tmp_path / "input.json"),
            str(tmp_path / "output.json"),
            cwd="/",
            env=SANDBOX_ENV,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=120)
        assert process.returncode == 0, stderr.decode(errors="replace")

    assert len(seen) == 1
    output = json.loads((tmp_path / "output.json").read_text())
    assert output["response"]["output"][0]["content"][0]["text"] == "42"
    assert list(FailureReport.model_validate(output["failure_log"]).events) == [recovered.event_id]


async def test_the_failures_the_sandboxed_loop_observed_join_the_agents_request(monkeypatch) -> None:
    loop = sandbox_module.SandboxLoop.borrowed(_FakeSandbox(), workdir="/workspace")
    event = FailureEvent(boundary="model", failure_kind="model_request_error", http_status=503)
    saved = FailureReport(events={event.event_id: event}).model_dump(mode="json")

    async def execute(*, stage_activation, collect, timeout: float, close_timeout: float) -> dict[str, Any]:
        return {"response": {"answer": 1}, "failure_log": saved}

    monkeypatch.setattr(loop.session, "execute", execute)
    with RequestFailureLog.capture() as log:
        output = await loop.run({}, timeout=10, close_timeout=5)

    assert output == {"response": {"answer": 1}}
    assert list(log.report.events) == [event.event_id]


def test_the_runner_reports_what_the_loop_raised(tmp_path: Path) -> None:
    payload = {
        "config": _config().model_dump(mode="json", exclude_unset=True),
        "model_server": {"host": "127.0.0.1", "port": 9},
        "body": {"input": "hi"},
        # An argument the loop does not take fails it before any model call.
        "loop": {"model_url_path": MODEL_PATH, "in_session": True, "unsupported_loop_argument": 1},
    }
    (tmp_path / "input.json").write_text(json.dumps(payload))

    status = sandbox_runner.main(["runner", str(tmp_path / "input.json"), str(tmp_path / "output.json")])

    output = json.loads((tmp_path / "output.json").read_text())
    assert status == 1
    assert output["error_type"] == "TypeError"
    assert "unsupported_loop_argument" in output["error"]


def test_the_runtime_holds_every_distribution_the_loop_imports() -> None:
    """Importing the runner loads only the runtime's requirements and their dependencies, never numpy or pandas."""
    probe = (
        "import json, sys\n"
        # The sandbox uses Gym's no-op instrumentation even when the test host has optional nemo-lens installed.
        "sys.modules['nemo.lens'] = None\n"
        "import responses_api_agents.simple_agent.sandbox_runner\n"
        "import responses_api_agents.simple_agent.app\n"
        "print(json.dumps(sorted({m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)})))\n"
    )
    loaded = json.loads(
        subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, timeout=120).stdout
    )
    owners: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        for file in distribution.files or []:
            owners[str(Path(file.locate()).resolve())] = distribution.metadata["Name"].lower().replace("_", "-")
    imported = {owners[path] for path in (str(Path(f).resolve()) for f in loaded) if path in owners} - {"nemo-gym"}

    assert not imported & {"numpy", "pandas", "scipy", "pyarrow"}
    covered: set[str] = set()
    pending = [Requirement(line).name.lower() for line in sandbox_module.RUNTIME_REQUIREMENTS]
    while pending:
        name = pending.pop()
        if name in covered:
            continue
        covered.add(name)
        try:
            requirements = importlib.metadata.requires(name) or []
        except importlib.metadata.PackageNotFoundError:
            continue
        for line in requirements:
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name.lower().replace("_", "-"))
    assert imported <= covered, sorted(imported - covered)


async def test_the_seed_decides_where_the_loop_runs(installed_runtime, monkeypatch) -> None:
    """A seed that lends a sandbox runs the loop in it; one that lends none runs it in process. No agent setting
    chooses: the environment that lends the sandbox does."""
    agent = SimpleAgent(config=_config(), server_client=_client(1))
    sandbox = _FakeSandbox()
    borrowed: list[SandboxAccess] = []

    async def borrow(access: SandboxAccess) -> _FakeSandbox:
        borrowed.append(access)
        return sandbox

    monkeypatch.setattr("responses_api_agents.simple_agent.app.borrow", borrow)
    monkeypatch.setattr(
        "responses_api_agents.simple_agent.app.sandbox_server_url",
        lambda name, require_reachable: "http://10.0.0.5:8000",
    )

    in_process = await agent._seed_agent_session_state(_seed())
    assert in_process.sandbox_loop is None
    assert borrowed == []

    lent = await agent._seed_agent_session_state(_seed(sandbox_access=ACCESS))
    assert borrowed == [ACCESS]
    assert lent.sandbox_loop is not None
    assert lent.model_server_endpoint == ("10.0.0.5", 8000)
    # The loop's runtime was installed in the borrowed sandbox and its runner checked there.
    assert sandbox.commands[-1].endswith(f"{lent.sandbox_loop.runner_path} --check")


async def test_a_missing_provider_sdk_rejects_the_seed(monkeypatch) -> None:
    async def missing_sdk(access: SandboxAccess) -> None:
        raise ModuleNotFoundError("SDK unavailable")

    monkeypatch.setattr("responses_api_agents.simple_agent.app.borrow", missing_sdk)
    monkeypatch.setattr(
        "responses_api_agents.simple_agent.app.sandbox_server_url",
        lambda name, require_reachable: "http://10.0.0.5:8000",
    )
    agent = SimpleAgent(config=_config(), server_client=_client(1))
    with pytest.raises(AgentSeedRejectedError, match="cannot borrow the lent sandbox: SDK unavailable"):
        await agent._seed_agent_session_state(_seed(sandbox_access=ACCESS))


async def test_an_agent_whose_model_server_the_sandbox_cannot_reach_is_refused(monkeypatch) -> None:
    agent = SimpleAgent(config=_config(), server_client=_client(1))
    monkeypatch.setattr(
        "responses_api_agents.simple_agent.app.sandbox_server_url",
        lambda name, require_reachable: (_ for _ in ()).throw(ValueError("loopback address 127.0.0.1")),
    )

    with pytest.raises(Exception, match="cannot reach its model server"):
        await agent._seed_agent_session_state(_seed(sandbox_access=ACCESS))


async def test_a_session_lent_a_sandbox_never_runs_its_loop_in_process() -> None:
    agent = SimpleAgent(config=_config(), server_client=MagicMock(spec=ServerClient))
    # As a restore would rebuild it: lent a sandbox, but with no loop in it.
    state = SimpleAgentSessionState(request=_seed(sandbox_access=ACCESS), tool_access=None, resources_cookies=None)

    with pytest.raises(RuntimeError, match="only in that sandbox"):
        await agent._create_session_episode(
            state, NeMoGymResponseCreateParamsNonStreaming(input="hi"), **_loop_arguments()
        )
    # A loop in a borrowed sandbox is never checkpointed: its episode starts over after a crash.
    assert agent._seed_must_restart(_seed(sandbox_access=ACCESS)) is True


def test_a_model_servers_http_error_comes_back_from_the_sandbox_as_it_was_raised() -> None:
    from aiohttp import ClientResponseError, RequestInfo
    from multidict import CIMultiDict, CIMultiDictProxy
    from yarl import URL

    url = URL(f"http://10.0.0.5:8000{MODEL_PATH}")
    selected = FailureEvent(
        boundary="model",
        failure_kind="model_request_error",
        failure_reason="Model response body read failed",
        operation="model_request",
        http_status=200,
    )
    earlier = FailureEvent(boundary="model", failure_kind="model_request_error", http_status=503)
    report = FailureReport(
        failure_id=selected.event_id, events={selected.event_id: selected, earlier.event_id: earlier}
    )
    raised = ClientResponseError(
        RequestInfo(url, "POST", CIMultiDictProxy(CIMultiDict()), url),
        (),
        status=502,
        message="Bad Gateway",
        headers=CIMultiDictProxy(CIMultiDict(FailureHeader.encode(report) | {"x-other": "1"})),
    )
    raised.response_content = b'{"detail": "upstream"}'
    try:
        raise raised
    except ClientResponseError as error:
        output = json.loads(json.dumps(sandbox_runner.error_output(error)))

    with RequestFailureLog.capture() as log:
        again = sandbox_module.loop_error(output)

    assert isinstance(again, ClientResponseError)
    assert (again.status, again.message, again.request_info.method) == (502, "Bad Gateway", "POST")
    assert FailureHeader.decode(again.headers) == report
    assert again.headers["x-other"] == "1"
    assert failure_report_for(again).failure_id == selected.event_id
    assert log.reply_report(again) == report
    assert again.response_content == b'{"detail": "upstream"}'
    assert isinstance(
        sandbox_module.loop_error({"error": "ValueError: bad", "error_type": "ValueError"}), RuntimeError
    )


class _ClosingLoop:
    def __init__(self) -> None:
        self.closed = 0

    async def close(self, *, timeout: float) -> None:
        self.closed += 1


async def test_retiring_a_session_lent_a_sandbox_stops_its_loop_and_releases_the_sandbox() -> None:
    agent = SimpleAgent(config=_config(), server_client=_client(1))
    loop = _ClosingLoop()
    state = SimpleAgentSessionState(
        request=_seed(sandbox_access=ACCESS),
        tool_access=None,
        resources_cookies=None,
        sandbox_loop=loop,
        model_server_endpoint=("10.0.0.5", 8000),
    )
    agent._install_restored_session("agent-session", state)

    await agent.retire_agent_session("agent-session")

    assert loop.closed == 1
    assert "agent-session" not in agent._session_records


async def test_an_agent_refuses_a_tool_grant_the_sandbox_cannot_reach(monkeypatch) -> None:
    agent = SimpleAgent(config=_config(), server_client=_client(1))
    monkeypatch.setattr(
        "responses_api_agents.simple_agent.app.sandbox_server_url", lambda name, require_reachable: "http://10.0.0.5:1"
    )
    grant = {"name": "mcqa.direct_http", "kind": "direct_http", "required": True, "base_url": "http://127.0.0.1:9"}

    with pytest.raises(Exception, match="cannot reach its tool grant"):
        await agent._seed_agent_session_state(_seed(sandbox_access=ACCESS, tool_accesses=[grant]))


def test_a_subclass_that_changes_the_agent_loop_refuses_a_lent_sandbox() -> None:
    class _OwnLoop(_OneStepAgent):
        async def responses(self, request, response, body):  # noqa: ANN001, ANN202
            raise AssertionError("not reached")

    config = _OneStepConfig.model_validate(_config().model_dump(exclude_unset=True))
    agent = _OwnLoop(config=config, server_client=_client(1))

    detail = check_agent_seed_rejected(agent.setup_webserver(), _seed(sandbox_access=ACCESS))

    assert "has not declared" in detail


class _FakeSandbox:
    """A borrowed sandbox that records commands and keeps uploaded files in memory; a command naming ``fail`` fails."""

    def __init__(self, *, fail: str | None = None) -> None:
        self.commands: list[str] = []
        self.files: dict[str, bytes] = {}
        self.fail = fail

    async def exec(self, command: str, **kwargs: Any) -> SandboxExecResult:
        self.commands.append(command)
        failed = self.fail is not None and self.fail in command
        return SandboxExecResult(stdout="", stderr="no such module" if failed else "", return_code=1 if failed else 0)

    async def upload(self, source: Path, target: str) -> None:
        self.files[target] = Path(source).read_bytes()

    async def download(self, source: str, destination: Path) -> None:
        Path(destination).write_bytes(self.files[source])


@pytest.fixture
def installed_runtime(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The runtime counts as installed unless a test says otherwise; installs are recorded by their timeout."""
    installs: list[float] = []

    async def install(runtime: Any, sandbox: Any, *, timeout_s: float) -> None:
        installs.append(timeout_s)

    # The runtime is a frozen dataclass, so its class's methods are replaced.
    runtime_class = type(sandbox_module.RUNTIME)
    monkeypatch.setattr(runtime_class, "is_installed", lambda runtime, sandbox: _resolved(True))
    monkeypatch.setattr(runtime_class, "install", install)
    return installs


async def _resolved(value: Any) -> Any:
    return value


async def test_install_unpacks_this_servers_sources_in_the_session_and_checks_the_runner(
    installed_runtime,
) -> None:
    sandbox = _FakeSandbox()
    loop = sandbox_module.SandboxLoop.borrowed(sandbox, workdir="/workspace")

    await loop.install(timeout=900)

    assert installed_runtime == []
    archive = f"{loop.session.session_dir}/harness.tar.gz"
    assert sandbox.files[archive] == sandbox_module._harness_bytes()
    harness = f"{loop.session.root_dir}/harness"
    assert any(f"tar -xzf {archive} -C {harness}" in command for command in sandbox.commands)
    assert sandbox.commands[-1].endswith(f"{loop.runner_path} --check")


async def test_install_builds_a_missing_runtime_and_fails_the_seed_when_the_runner_cannot_import(
    installed_runtime, monkeypatch
) -> None:
    monkeypatch.setattr(type(sandbox_module.RUNTIME), "is_installed", lambda runtime, sandbox: _resolved(False))
    sandbox = _FakeSandbox(fail="--check")
    loop = sandbox_module.SandboxLoop.borrowed(sandbox, workdir="/workspace")

    with pytest.raises(RuntimeError, match="could not import the agent loop in the sandbox: no such module"):
        await loop.install(timeout=123)

    assert installed_runtime == [123]


async def test_each_activation_stages_its_own_input_and_returns_what_the_runner_wrote(monkeypatch) -> None:
    sandbox = _FakeSandbox()
    loop = sandbox_module.SandboxLoop.borrowed(sandbox, workdir="/workspace")
    rearmed: list[str] = []
    commands: list[list[str]] = []

    async def begin_activation(*, session_dir: str, timeout: float) -> None:
        rearmed.append(session_dir)
        loop.session.session_dir = session_dir

    async def execute(*, stage_activation, collect, timeout: float, close_timeout: float) -> dict[str, Any]:
        command = await stage_activation()
        commands.append(command.argv)
        # The runner writes its output where the command says.
        sandbox.files[command.argv[-1]] = json.dumps({"response": {"answer": len(commands)}}).encode()
        return await collect()

    monkeypatch.setattr(loop.session, "begin_activation", begin_activation)
    monkeypatch.setattr(loop.session, "execute", execute)
    root = loop.session.session_dir

    first = await loop.run({"body": 1}, timeout=10, close_timeout=5)
    second = await loop.run({"body": 2}, timeout=10, close_timeout=5)

    assert (first, second) == ({"response": {"answer": 1}}, {"response": {"answer": 2}})
    assert rearmed == [f"{root}/activation-2"]
    assert commands[1] == [
        sandbox_module.RUNTIME.python,
        "-E",
        "-s",
        loop.runner_path,
        f"{root}/activation-2/input.json",
        f"{root}/activation-2/output.json",
    ]
    assert json.loads(sandbox.files[f"{root}/activation-2/input.json"]) == {"body": 2}
    # Each activation's directory is made before its input is uploaded there.
    assert f"mkdir -p {root}/activation-2" in sandbox.commands


async def test_overlapping_activations_collect_each_result_before_rearming(monkeypatch) -> None:
    loop = sandbox_module.SandboxLoop.borrowed(_FakeSandbox(), workdir="/workspace")
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    second_started = asyncio.Event()
    order: list[str] = []

    async def execute(*, stage_activation, collect, timeout: float, close_timeout: float) -> dict:
        current = loop.activations
        if current == 1:
            first_started.set()
            await release_first.wait()
        order.append(f"collect {current}")
        return {"answer": current}

    async def rearm(**kwargs: Any) -> None:
        order.append("rearm")

    async def run_second() -> dict:
        second_started.set()
        return await loop.run({}, timeout=5, close_timeout=1)

    monkeypatch.setattr(loop.session, "execute", execute)
    monkeypatch.setattr(loop.session, "begin_activation", rearm)
    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        first = group.create_task(loop.run({}, timeout=5, close_timeout=1))
        await first_started.wait()
        second = group.create_task(run_second())
        await second_started.wait()
        release_first.set()
    assert (first.result(), second.result()) == ({"answer": 1}, {"answer": 2})
    assert order == ["collect 1", "rearm", "collect 2"]


async def test_an_activation_raises_what_the_loop_raised_or_its_missing_output(monkeypatch) -> None:
    from aiohttp import ClientResponseError

    sandbox = _FakeSandbox()
    loop = sandbox_module.SandboxLoop.borrowed(sandbox, workdir="/workspace")
    written: dict[str, Any] | None = None

    async def execute(*, stage_activation, collect, timeout: float, close_timeout: float) -> dict[str, Any]:
        command = await stage_activation()
        if written is not None:
            sandbox.files[command.argv[-1]] = json.dumps(written).encode()
        return await collect()

    monkeypatch.setattr(loop.session, "execute", execute)
    logs = "startup logs: " + "x" * 4000 + "Traceback: killed"
    monkeypatch.setattr(loop.session, "read_output_log", lambda: _resolved(logs))
    monkeypatch.setattr(loop.session, "begin_activation", lambda **kwargs: _resolved(None))

    with pytest.raises(RuntimeError, match="exited without output: ") as missing:
        await loop.run({}, timeout=10, close_timeout=5)
    log_tail = str(missing.value).split("exited without output: ", 1)[1]
    assert len(log_tail) == 4000
    assert log_tail.endswith("Traceback: killed")

    loop.session.cleanup = {"timed_out": True, "cleanup_confirmed": True, "return_code": 143, "error": None}
    with pytest.raises(TimeoutError, match=r"^Simple Agent loop exceeded its 3 s runner timeout$"):
        await loop.run({}, timeout=3, close_timeout=5)
    loop.session.cleanup = None

    written = {
        "error": "ClientResponseError: 503",
        "error_type": "ClientResponseError",
        "http_error": {
            "url": "http://10.0.0.5:8000/v1/responses",
            "method": "POST",
            "status": 503,
            "message": "Service Unavailable",
            "headers": [],
            "content": None,
        },
    }
    with pytest.raises(ClientResponseError) as raised:
        await loop.run({}, timeout=10, close_timeout=5)
    assert raised.value.status == 503


async def test_close_releases_the_borrowed_sandbox_through_its_session(monkeypatch) -> None:
    loop = sandbox_module.SandboxLoop.borrowed(_FakeSandbox(), workdir="/workspace")
    closed: list[float] = []

    async def close(*, timeout: float) -> None:
        closed.append(timeout)

    monkeypatch.setattr(loop.session, "close", close)

    await loop.close(timeout=7)

    assert closed == [7]
    assert loop.session.owns_sandbox is False


def test_the_model_servers_address_must_name_a_host_and_a_port() -> None:
    assert sandbox_module.model_server_endpoint("http://10.0.0.5:8000") == ("10.0.0.5", 8000)
    with pytest.raises(ValueError, match="names no host and port"):
        sandbox_module.model_server_endpoint("http://10.0.0.5")


# Tools: a task opts into them by name, and only the sandboxed loop runs them.

PYTHON_TOOL = PythonToolConfig(
    type="python",
    timeout_seconds=5,
    requirements=["numpy==2.5.5"],
    preload={"np": "numpy"},
    builtins=["print", "__import__"],
)
OPTS_INTO_PYTHON = AgentContext(values={"tools": ["execute_python"]})
EXECUTE_PYTHON = {
    "type": "function",
    "name": "execute_python",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    "strict": False,
}


def _offering_python(text: str) -> NeMoGymResponseCreateParamsNonStreaming:
    return NeMoGymResponseCreateParamsNonStreaming(input=text, tools=[EXECUTE_PYTHON])


def _function_call(code: str) -> dict[str, Any]:
    reply = _reply("")
    reply["output"] = [
        {
            "type": "function_call",
            "id": "fc-1",
            "call_id": "call-1",
            "name": "execute_python",
            "arguments": json.dumps({"code": code}),
            "status": "completed",
        }
    ]
    return reply


@pytest.mark.parametrize("tool", [{"preload": {"m": "math"}}, {"type": "javascript", "preload": {"m": "math"}}])
def test_a_tool_whose_type_is_missing_or_unknown_is_refused(tool: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="type"):
        _config(tools={"execute_python": tool})
    # The same tool with the one kind there is loads.
    assert _config(tools={"execute_python": {**tool, "type": "python"}}).tools["execute_python"].type == "python"


def test_a_task_that_opts_into_a_python_tool_needs_a_lent_sandbox() -> None:
    agent = SimpleAgent(config=_config(tools={"execute_python": PYTHON_TOOL}), server_client=_client(1))

    detail = check_agent_seed_rejected(agent.setup_webserver(), _seed(agent_context=OPTS_INTO_PYTHON))

    assert "run only in a sandbox the environment lends" in detail and "lends none" in detail


def test_a_task_that_opts_into_an_undefined_python_tool_is_refused() -> None:
    agent = SimpleAgent(config=_config(), server_client=_client(1))

    detail = check_agent_seed_rejected(
        agent.setup_webserver(), _seed(sandbox_access=ACCESS, agent_context=OPTS_INTO_PYTHON)
    )

    assert "['execute_python']" in detail and "does not define" in detail


def test_a_task_that_opts_into_no_python_tool_gets_none() -> None:
    agent = SimpleAgent(config=_config(tools={"execute_python": PYTHON_TOOL}), server_client=_client(1))

    assert agent._new_session_state(_seed()).tools == {}
    assert agent._new_session_state(_seed(agent_context=AgentContext(values={"tools": []}))).tools == {}


async def test_a_sandboxed_seed_installs_the_tools_the_task_opted_into_and_stages_them_for_the_loop(
    installed_runtime, monkeypatch
) -> None:
    sandbox = _FakeSandbox()
    installs: list[str] = []

    async def is_installed(runtime: Any, sandbox: Any) -> bool:
        # The loop's runtime is there; the tool's own runtime is not, so the seed installs it.
        return runtime.harness == "simple_agent"

    async def install(runtime: Any, sandbox: Any, *, timeout_s: float) -> None:
        installs.append(runtime.harness)

    monkeypatch.setattr(type(sandbox_module.RUNTIME), "is_installed", is_installed)
    monkeypatch.setattr(type(sandbox_module.RUNTIME), "install", install)
    monkeypatch.setattr(
        "responses_api_agents.simple_agent.app.sandbox_server_url",
        lambda name, require_reachable: "http://10.0.0.5:8000",
    )
    monkeypatch.setattr("responses_api_agents.simple_agent.app.borrow", lambda access: _resolved(sandbox))
    agent = SimpleAgent(
        config=_config(tools={"execute_python": PYTHON_TOOL, "unused": PythonToolConfig(type="python")}),
        server_client=_client(1),
    )

    state = await agent._seed_agent_session_state(_seed(sandbox_access=ACCESS, agent_context=OPTS_INTO_PYTHON))

    assert installs == ["simple_agent_python_tool"]
    runtime = sandbox_module.python_tool_runtime(PYTHON_TOOL)
    assert runtime.requirements == ("numpy==2.5.5",) and runtime.pins == ()
    (spec,) = state.python_tool_specs.values()
    assert spec == PythonToolSpec(
        config=PYTHON_TOOL,
        python=runtime.python,
        worker=f"{state.sandbox_loop.session.root_dir}/harness/responses_api_agents/simple_agent/python_tool_worker.py",
        workdir="/workspace",
    )
    # The seed fails, not the first call, when the runtime cannot import the preloaded modules.
    assert shlex.split(sandbox.commands[-1]) == [runtime.python, "-I", "-c", sandbox_module._import_check(PYTHON_TOOL)]

    loop = _LoopInProcess()
    state.sandbox_loop = loop

    async def record(payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        loop.payloads.append(payload)
        return {
            "response": NeMoGymResponse.model_validate(_reply("done")).model_dump(mode="json"),
            "trajectory": None,
            "model_server_cookies": {},
            "resources_server_cookies": None,
        }

    loop.run = record
    await agent._create_session_episode(state, _offering_python("hi"), **_loop_arguments())
    (payload,) = loop.payloads
    assert payload["python_tools"] == {"execute_python": spec.model_dump(mode="json")}


@pytest.mark.parametrize("warm", [True, False])
async def test_a_tool_whose_runtime_lacks_a_preloaded_module_refuses_the_seed_for_good(
    installed_runtime, monkeypatch, warm
) -> None:
    assert sandbox_module.python_tool_runtime(PYTHON_TOOL).import_check == "import sys"
    sandbox = _FakeSandbox()
    monkeypatch.setattr(type(sandbox_module.RUNTIME), "is_installed", lambda runtime, sandbox: _resolved(warm))

    async def check(command: str, **kwargs: Any) -> SandboxExecResult:
        result = subprocess.run([sys.executable, *shlex.split(command)[1:]], capture_output=True, text=True)
        return SandboxExecResult(stdout=result.stdout, stderr=result.stderr, return_code=result.returncode)

    monkeypatch.setattr(sandbox, "exec", check)
    loop = sandbox_module.SandboxLoop.borrowed(sandbox, workdir="/workspace")
    tool = PYTHON_TOOL.model_copy(update={"preload": {"missing": "missing_simple_agent_preload_for_test"}})

    with pytest.raises(
        AgentSeedRejectedError, match="'execute_python' cannot import its preloaded modules.*No module named"
    ):
        await loop.install_python_tools({"execute_python": tool}, timeout=60)
    assert installed_runtime == ([] if warm else [60])


@pytest.mark.parametrize(("return_code", "error_type"), [(None, "timeout"), (137, None), (1, None)])
async def test_a_sandbox_that_cannot_run_the_import_check_fails_the_seed_for_a_retry(
    installed_runtime, monkeypatch, return_code, error_type
) -> None:
    sandbox = _FakeSandbox()
    loop = sandbox_module.SandboxLoop.borrowed(sandbox, workdir="/workspace")

    async def timed_out(command: str, **kwargs: Any) -> SandboxExecResult:
        return SandboxExecResult(stdout="", stderr="", return_code=return_code, error_type=error_type)

    monkeypatch.setattr(sandbox, "exec", timed_out)
    with pytest.raises(RuntimeError, match="could not import the preloaded modules") as raised:
        await loop.install_python_tools({"execute_python": PYTHON_TOOL}, timeout=60)
    assert not isinstance(raised.value, AgentSeedRejectedError)


async def test_a_seed_whose_python_tool_install_fails_releases_the_borrowed_sandbox(monkeypatch) -> None:
    closed: list[float] = []

    async def install(self: Any, *, timeout: float) -> None:
        return None

    async def install_python_tools(self: Any, tools: Any, *, timeout: float) -> None:
        raise RuntimeError("upload failed")

    async def close(self: Any, *, timeout: float) -> None:
        closed.append(timeout)

    monkeypatch.setattr(sandbox_module.SandboxLoop, "install", install)
    monkeypatch.setattr(sandbox_module.SandboxLoop, "install_python_tools", install_python_tools)
    monkeypatch.setattr(sandbox_module.SandboxLoop, "close", close)
    monkeypatch.setattr(
        "responses_api_agents.simple_agent.app.sandbox_server_url",
        lambda name, require_reachable: "http://10.0.0.5:8000",
    )
    monkeypatch.setattr("responses_api_agents.simple_agent.app.borrow", lambda access: _resolved(_FakeSandbox()))
    agent = SimpleAgent(config=_config(tools={"execute_python": PYTHON_TOOL}), server_client=_client(1))

    with pytest.raises(RuntimeError, match="upload failed"):
        await agent._seed_agent_session_state(_seed(sandbox_access=ACCESS, agent_context=OPTS_INTO_PYTHON))

    assert closed == [agent.config.session_close_timeout_seconds]


async def test_a_tool_without_requirements_runs_on_the_loops_runtime(installed_runtime) -> None:
    sandbox = _FakeSandbox()
    loop = sandbox_module.SandboxLoop.borrowed(sandbox, workdir="/workspace")

    specs = await loop.install_python_tools(
        {"calc": PythonToolConfig(type="python", preload={"m": "math"})}, timeout=60
    )

    assert specs["calc"].python == sandbox_module.RUNTIME.python
    assert len(sandbox.commands) == 1 and "import math" in shlex.split(sandbox.commands[0])[-1]


async def test_the_sandboxed_loop_runs_the_python_tool_beside_itself(tmp_path: Path) -> None:
    """The model calls execute_python; the runner answers from a real worker, never from a Resources Server."""
    worker = Path(sandbox_module.__file__).with_name("python_tool_worker.py")
    spec = PythonToolSpec(
        config=PythonToolConfig(type="python", preload={"m": "math"}),
        python=sys.executable,
        worker=str(worker),
        workdir=str(tmp_path),
    )
    replies = [
        (200, _function_call("x = m.factorial(5)\nprint(x)")),
        (200, _function_call("x + 1")),
        (200, _reply("\\boxed{121}")),
    ]
    async with _model_server(replies) as (port, seen):
        agent = SimpleAgent(config=_config(), server_client=_client(port))
        loop = _LoopInProcess()
        state = SimpleAgentSessionState(
            request=_seed(sandbox_access=ACCESS, agent_context=OPTS_INTO_PYTHON),
            tool_access=None,
            resources_cookies=None,
            sandbox_loop=loop,
            model_server_endpoint=("127.0.0.1", port),
            tools={"execute_python": spec.config},
            python_tool_specs={"execute_python": spec},
        )
        response, trajectory, _, _ = await agent._create_session_episode(
            state, _offering_python("What is 5! + 1?"), **_loop_arguments()
        )

    outputs = [json.loads(item.output) for item in response.output if item.type == "function_call_output"]
    assert outputs == [
        {"success": True, "stdout": "120\n", "stderr": "", "error_message": None, "result": None},
        # The worker kept x between the two calls.
        {"success": True, "stdout": "", "stderr": "", "error_message": None, "result": "121"},
    ]
    # Only the model server was called, and it saw each tool output before its next reply.
    assert [path for path, _, _ in seen] == [MODEL_PATH] * 3
    assert seen[1][1]["input"][-1]["output"] == response.output[1].output
    assert [call.status for call in trajectory.tool_calls] == ["completed", "completed"]


async def test_a_python_tool_session_answers_a_call_to_an_unknown_tool_as_resources_did(tmp_path: Path) -> None:
    """The model calls a tool name it was never offered: it sees a 404's reply, as before, and the turn goes on."""
    worker = Path(sandbox_module.__file__).with_name("python_tool_worker.py")
    spec = PythonToolSpec(
        config=PythonToolConfig(type="python"), python=sys.executable, worker=str(worker), workdir=str(tmp_path)
    )
    other = _function_call("print(1)")
    other["output"][0]["name"] = "stateful_python_code_exec"
    async with _model_server([(200, other), (200, _reply("\\boxed{1}"))]) as (port, seen):
        agent = SimpleAgent(config=_config(), server_client=_client(port))
        state = SimpleAgentSessionState(
            request=_seed(sandbox_access=ACCESS, agent_context=OPTS_INTO_PYTHON),
            tool_access=None,
            resources_cookies=None,
            sandbox_loop=_LoopInProcess(),
            model_server_endpoint=("127.0.0.1", port),
            tools={"execute_python": spec.config},
            python_tool_specs={"execute_python": spec},
        )
        response, trajectory, _, _ = await agent._create_session_episode(
            state, _offering_python("1?"), **_loop_arguments()
        )

    assert response.output[1].output == '{"detail":"Not Found"}'
    assert response.output[-1].content[0].text == "\\boxed{1}"
    assert len(seen) == 2
    (call,) = trajectory.tool_calls
    assert (call.tool_name, call.status, call.error_type) == ("stateful_python_code_exec", "failed", "unknown_tool")


@pytest.mark.parametrize(
    ("opted_in", "offered", "grant", "refusal"),
    [
        # A train row from before the opt-in: the request offers execute_python, the task does not opt in.
        pytest.param([], [EXECUTE_PYTHON], False, "does not opt into them", id="offered-not-opted-in"),
        pytest.param(["execute_python"], [], False, "does not offer them to the model", id="opted-in-not-offered"),
        # A tool grant may serve the name, as a Resources Server did before.
        pytest.param([], [EXECUTE_PYTHON], True, None, id="offered-and-granted"),
        pytest.param(["execute_python"], [EXECUTE_PYTHON], False, None, id="offered-and-opted-in"),
    ],
)
async def test_a_request_whose_tools_disagree_with_the_tasks_opt_in_is_refused_before_the_loop(
    opted_in: list[str], offered: list[dict[str, Any]], grant: bool, refusal: str | None
) -> None:
    from fastapi import HTTPException

    defined = {"execute_python": PYTHON_TOOL}
    body = NeMoGymResponseCreateParamsNonStreaming(input="1?", tools=offered)
    if refusal is None:
        sandbox_module.check_tools_offered(
            body, opted_in={name: PYTHON_TOOL for name in opted_in}, defined=defined, granted=grant
        )
        return
    agent = SimpleAgent(config=_config(tools=defined), server_client=_client(1))
    state = SimpleAgentSessionState(
        request=_seed(),
        tool_access=object() if grant else None,
        resources_cookies=None,
        tools={name: PYTHON_TOOL for name in opted_in},
    )
    with pytest.raises(HTTPException) as raised:
        await agent._create_session_episode(state, body, **_loop_arguments())
    assert raised.value.status_code == 422 and refusal in raised.value.detail


async def test_python_tool_state_cannot_be_split_across_caller_driven_steps(monkeypatch) -> None:
    from fastapi import HTTPException, Response

    from responses_api_agents.simple_agent.app import AGENT_ACTIVATION_HEADER, AGENT_EPISODE_STEP_LIMIT_HEADER

    agent = SimpleAgent(config=_config(), server_client=_client(1))
    state = SimpleAgentSessionState(
        request=_seed(), tool_access=None, resources_cookies=None, tools={"execute_python": PYTHON_TOOL}
    )
    monkeypatch.setattr(SimpleAgent, "_agent_session_id_from_request", lambda *args: "session")
    monkeypatch.setattr(SimpleAgent, "_require_agent_session", lambda *args: state)
    request = MagicMock(headers={AGENT_ACTIVATION_HEADER: "1", AGENT_EPISODE_STEP_LIMIT_HEADER: "3"})
    with pytest.raises(HTTPException, match="Unset max_episode_steps") as rejected:
        await agent.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input="1?"))
    assert rejected.value.status_code == 422


def test_a_request_outside_a_session_that_offers_a_python_tool_is_refused() -> None:
    from fastapi.testclient import TestClient

    agent = SimpleAgent(config=_config(tools={"execute_python": PYTHON_TOOL}), server_client=_client(1))
    body = _offering_python("1?").model_dump(mode="json", exclude_none=True)

    # Without a session the call would go to the Resources Server, which does not serve the tool.
    response = TestClient(agent.setup_webserver()).post("/v1/responses", json=body)

    assert response.status_code == 422
    assert (
        "['execute_python']" in response.json()["detail"] and "only in an agent session" in response.json()["detail"]
    )


def test_a_request_outside_a_session_may_offer_tools_that_are_not_the_agents_tools() -> None:
    other = {**EXECUTE_PYTHON, "name": "get_weather"}
    body = NeMoGymResponseCreateParamsNonStreaming(input="1?", tools=[other])

    sandbox_module.refuse_tools_without_session(body, defined={"execute_python": PYTHON_TOOL})


def test_the_runner_reconstructs_the_model_servers_ipv6_address() -> None:
    url = "http://[fd00::2]:8000"
    host, port = sandbox_module.model_server_endpoint(url)
    client = _client(port)
    client.global_config_dict.policy_model.responses_api_models.model.host = host
    assert client._resolve_base_url("policy_model") == url
