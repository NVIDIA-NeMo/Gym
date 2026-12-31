# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Session boundary, sandbox ownership, credentials and verifier projection."""

import json
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from pydantic import AnyHttpUrl, ValidationError

from nemo_gym.agents import AgentSeedSessionRequest, SandboxSession, check_agent_seed_rejected
from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.sandbox import AsyncSandbox, DirectSandboxConnection, SandboxAccess, SandboxExecResult
from nemo_gym.server_runtime import (
    DirectHTTPToolAccess,
    MCPSSEConnection,
    MCPStdioConnection,
    MCPStreamableHTTPConnection,
    MCPToolAccess,
)
from nemo_gym.trajectory import transcript_to_atif
from responses_api_agents.react_toolbelt_agent import app
from responses_api_agents.react_toolbelt_agent.app import ReactToolbeltAgent, ReactToolbeltAgentConfig, Sampling


_EPISODE = EpisodeId(rollout_id="apex", attempt=1)
_ROUTE = f"/ng-rollout/{_EPISODE.capture_key}/v1/responses"
_ACCESS = SandboxAccess(
    connection=DirectSandboxConnection(provider_config_ref="sandbox", descriptor={"id": "borrowed"}),
    workdir="/filesystem",
)
_GRANT = MCPToolAccess(
    name="filesystem",
    required=True,
    connection=MCPStreamableHTTPConnection(
        url=AnyHttpUrl("http://localhost:5001/mcp"), headers={"X-App": "session-token"}
    ),
)
# Grants over the transports the runner's client lacks: it connects to each server by its URL over streamable HTTP.
_STDIO_GRANT = MCPToolAccess(
    name="magic", required=True, connection=MCPStdioConnection(command="python3", args=["/opt/magic/server.py"])
)
_SSE_GRANT = MCPToolAccess(
    name="memory", required=True, connection=MCPSSEConnection(url=AnyHttpUrl("http://memory:9000/sse"))
)
_CLOSE = {"agent_session_id": "session", "episode_id": _EPISODE.model_dump(mode="json")}


def _seed(**changes: Any) -> dict[str, Any]:
    kwargs = {"tool_accesses": [_GRANT], "sandbox_access": _ACCESS, **changes}
    return AgentSeedSessionRequest(
        episode_id=_EPISODE,
        agent_session_id="session",
        task_id=TaskId(taskset="apex_agents_pro", task_id="task"),
        **kwargs,
    ).model_dump(mode="json")


@pytest.fixture
def agent() -> ReactToolbeltAgent:
    return ReactToolbeltAgent(
        config=ReactToolbeltAgentConfig(
            host="localhost",
            port=8888,
            name="react_toolbelt_agent",
            entrypoint="app.py",
            model_server=ModelServerRef(name="policy_model", type="responses_api_models"),
        ),
        server_client=MagicMock(spec=ServerClient),
    )


@pytest.fixture
def sandbox(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    sandbox = AsyncMock(spec=AsyncSandbox)
    sandbox.exec.return_value = SandboxExecResult("", "", 0)
    monkeypatch.setattr(app, "get_global_config_dict", lambda: {"sandbox": {"local": {}}})
    monkeypatch.setattr(AsyncSandbox, "connect", AsyncMock(return_value=sandbox))
    monkeypatch.setattr(app, "install_runtime", AsyncMock(return_value="Pinned prompt. "))
    return sandbox


@pytest.fixture
def client(agent: ReactToolbeltAgent, sandbox: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    def url(self: ReactToolbeltAgent, name: str, key: str) -> str:
        assert name == "policy_model" and key == _EPISODE.capture_key
        return f"http://gym/ng-rollout/{key}/v1"

    monkeypatch.setattr(ReactToolbeltAgent, "resolve_model_base_url", url)
    with TestClient(agent.setup_webserver()) as client:
        yield client


def _report(**changes: Any) -> dict[str, Any]:
    return {
        "session_id": "session",
        "steps": [
            {"step_id": 1, "source": "system", "message": "Pinned prompt. "},
            {"step_id": 2, "source": "user", "message": "Check."},
            {
                "step_id": 3,
                "source": "agent",
                "message": "Done",
                "reasoning_content": "checked",
                "tool_calls": [{"tool_call_id": "f", "function_name": "final_answer", "arguments": {"answer": "42"}}],
                "observation": {"results": [{"source_call_id": "f", "content": "42"}]},
            },
            {"step_id": 4, "source": "agent", "message": "42"},
        ],
        "extra": {
            "time_elapsed": 6,
            "status": "completed",
            "calls": [
                {"id": "policy", "usage": {"prompt_tokens": 32, "completion_tokens": 3, "total_tokens": 35}},
                {"id": "summary", "usage": {"prompt_tokens": 25, "completion_tokens": 4, "total_tokens": 29}},
            ],
            "compactions": [
                {"trigger": "overflow", "summary": "prior step", "tokens_before": 1200, "tokens_after": 200}
            ],
            **changes,
        },
    }


def test_borrow_stage_once_verify_and_disconnect(
    client: TestClient, sandbox: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    files: dict[str, str] = {}

    async def upload(path: Path, remote: str) -> None:
        assert remote.startswith("/tmp/nemo-gym-react-toolbelt-sessions/")
        files[Path(remote).name] = Path(path).read_text()

    async def download(remote: str, path: Path) -> None:
        assert remote.endswith("/trajectory.json")
        path.write_text(json.dumps(_report()))

    sandbox.upload.side_effect = upload
    sandbox.download.side_effect = download
    launches = []

    async def execute(session, *, stage_activation, collect, timeout, close_timeout):
        assert timeout == 60 and not session.owns_sandbox and session.workdir == "/filesystem"
        command = await stage_activation()
        launches.append(command.argv)
        session.artifacts = await collect()
        return session.artifacts

    monkeypatch.setattr(SandboxSession, "execute", execute)
    monkeypatch.setenv("APEX_JUDGE_API_KEY", "verifier-only")
    monkeypatch.setenv("POLICY_API_KEY", "model-only")
    seed = _seed(agent_timeout_sec=60)
    assert client.post("/v1/agent_sessions", json=seed).status_code == 200
    assert client.post("/v1/agent_sessions", json=seed).status_code == 200
    assert client.post("/ng-rollout/wrong/v1/responses", json={"input": "Check."}).status_code == 409
    request = {"input": [{"role": "user", "content": "Check."}], "metadata": {"agent_timeout_sec": "100"}}
    first = client.post(_ROUTE, json=request)
    assert first.status_code == 200, first.text
    assert client.post(_ROUTE, json=request).json() == first.json()
    assert client.post(_ROUTE, json={"input": "Other"}).status_code == 409
    closed = client.post("/v1/agent_sessions/close", json=_CLOSE)
    assert closed.status_code == 200, closed.text
    assert client.post("/v1/agent_sessions/close", json=_CLOSE).json() == closed.json()
    assert client.post(_ROUTE, json=request).status_code == 409
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()
    assert len(launches) == 1
    assert launches[0][2:4] == [app.RUNTIME.python, "-I"]
    assert "FAKETIME_SKIP_CMDS" in launches[0][1]
    assert "session-token" not in str(launches)
    assert "model-only" not in str(files) and "verifier-only" not in str(files)
    assert json.loads(files["grants.json"])[0]["connection"] == _GRANT.connection.model_dump(mode="json")
    payload = json.loads(files["input.json"])
    assert payload["base_url"] == f"http://gym/ng-rollout/{_EPISODE.capture_key}/v1"
    assert payload["model"] == "policy-model"
    assert payload["system_prompt"] == "Pinned prompt. "
    assert payload["instruction"] == "Check."
    assert payload["agent_config"] == {
        "max_steps": 1000,
        "wall_clock_timeout_sec": 60,
        "context_window_tokens": 262144,
    }
    assert payload["orchestrator_extra_args"] == Sampling().model_dump()
    result = first.json()
    assert result["usage"]["total_tokens"] == 64
    trajectory = transcript_to_atif(
        request["input"],
        result["output"],
        session_id="session",
        agent_name="react_toolbelt",
        agent_version="pin",
    )
    assert trajectory.steps[-1].message == "42"
    assert trajectory.steps[1].reasoning_content == "checked"
    assert trajectory.steps[-2].observation and trajectory.steps[-2].observation.results[0].content == "42"
    assert sum(step.source == "user" for step in trajectory.steps) == 1
    invocation, tool, compaction = closed.json()["agent_observations"]["records"]
    assert invocation["conversation"][0]["content"] == "Pinned prompt. "
    assert [call["response_id"] for call in invocation["model_calls"]] == ["policy", "summary"]
    assert tool["tool_name"] == "final_answer"
    assert compaction["trigger"] == "overflow" and compaction["tokens_after"] == 200


@pytest.mark.parametrize(
    "changes",
    [
        {"sandbox_access": None},
        {"sandbox_access": _ACCESS.model_copy(update={"env": {"LITELLM_PROXY_API_KEY": "ignored-value"}})},
        {"tool_accesses": []},
        {"tool_accesses": [_GRANT, _GRANT.model_copy(update={"name": "filesystem_extra"})]},
        {
            "tool_accesses": [
                _GRANT,
                DirectHTTPToolAccess(name="shell", base_url=AnyHttpUrl("http://host"), required=True),
            ]
        },
        {"tool_accesses": [_GRANT, _STDIO_GRANT]},
        {"tool_accesses": [_GRANT, _SSE_GRANT]},
        # Optional grants over those transports are left out, which leaves this session without a server.
        {"tool_accesses": [_STDIO_GRANT.model_copy(update={"required": False})]},
    ],
)
def test_rejects_unusable_seed_before_install(agent: ReactToolbeltAgent, sandbox: AsyncMock, changes: dict) -> None:
    detail = check_agent_seed_rejected(
        agent.setup_webserver(), AgentSeedSessionRequest.model_validate(_seed(**changes))
    )
    assert "ignored-value" not in detail
    sandbox.upload.assert_not_awaited()


def test_a_required_grant_over_stdio_or_sse_is_named_and_an_optional_one_left_out(
    agent: ReactToolbeltAgent, client: TestClient
) -> None:
    refused = client.post("/v1/agent_sessions", json=_seed(tool_accesses=[_GRANT, _STDIO_GRANT, _SSE_GRANT]))
    assert refused.status_code == 422
    assert "required grants it cannot use: magic (stdio), memory (sse)" in refused.json()["detail"]

    optional = [grant.model_copy(update={"required": False}) for grant in (_STDIO_GRANT, _SSE_GRANT)]
    seeded = client.post("/v1/agent_sessions", json=_seed(tool_accesses=[_GRANT, *optional]))
    assert seeded.status_code == 200, seeded.text
    assert agent._require_agent_session("session").grants == [_GRANT]


@pytest.mark.parametrize(
    "request_body",
    [
        {"input": "Check.", "instructions": "Override prompt"},
        {"input": "Check.", "tools": [{"type": "function", "name": "shell", "parameters": {}, "strict": False}]},
        {"input": [{"role": "user", "content": "1"}, {"role": "user", "content": "2"}]},
    ],
)
def test_rejects_non_harbor_inputs(client: TestClient, request_body: dict) -> None:
    assert client.post(_ROUTE, json=request_body).status_code == 409
    assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200
    assert client.post(_ROUTE, json=request_body).status_code == 422
    assert client.post("/v1/agent_sessions/close", json=_CLOSE).json()["agent_observations"]["gaps"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tool_choice", "none"),
        ("tool_choice", "required"),
        ("tool_choice", {"type": "function", "name": "shell"}),
        ("parallel_tool_calls", False),
        ("max_tool_calls", 1),
        ("reasoning", {"effort": "low"}),
        ("reasoning", {"effort": "none"}),
        ("reasoning", {"summary": "auto"}),
        ("metadata", {"chat_template_kwargs": '{"reasoning_effort":"low"}'}),
        ("text", {"format": {"type": "json_object"}}),
        ("previous_response_id", "resp"),
        ("conversation", "conv"),
        ("prompt", {"id": "pmpt"}),
        ("truncation", "auto"),
        ("background", True),
        ("store", True),
        ("include", ["reasoning.encrypted_content"]),
        ("top_logprobs", 2),
    ],
)
def test_unsupported_controls_do_not_consume_the_activation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    execute = AsyncMock(return_value=_report())
    monkeypatch.setattr(app.ToolbeltSession, "execute", execute)
    assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200
    rejected = client.post(_ROUTE, json={"input": "Check.", field: value})
    assert rejected.status_code == 422, rejected.text
    assert field in rejected.json()["detail"]
    execute.assert_not_awaited()

    assert client.post(_ROUTE, json={"input": "Check."}).status_code == 200
    execute.assert_awaited_once()


@pytest.mark.parametrize("max_effort", [False, True], ids=["default", "max"])
def test_explicit_defaults_and_supported_overrides_reach_the_runner(
    agent: ReactToolbeltAgent, client: TestClient, monkeypatch: pytest.MonkeyPatch, max_effort: bool
) -> None:
    if max_effort:
        agent.config.orchestrator_extra_args = Sampling(max_tokens=262144, reasoning_effort="max")
    execute = AsyncMock(return_value=_report())
    monkeypatch.setattr(app.ToolbeltSession, "execute", execute)
    assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200
    request = {
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Check."}]}],
        "metadata": {"agent_timeout_sec": "45", "label": "smoke"},
        "tools": [],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "reasoning": {"effort": None},
        "text": {"format": {"type": "text"}},
        "background": False,
        "stream": False,
        "model": "test-model",
        "max_output_tokens": 1024,
        "temperature": 0.0,
        "top_p": 0.8,
    }
    response = client.post(_ROUTE, json=request)
    assert response.status_code == 200, response.text
    (activation,) = execute.await_args_list
    payload = activation.args[0]
    assert payload["instruction"] == "Check."
    assert payload["agent_config"]["wall_clock_timeout_sec"] == 45
    assert payload["model"] == "test-model"
    assert payload["orchestrator_extra_args"] == {
        "max_tokens": 1024,
        "reasoning_effort": "max" if max_effort else "high",
        "temperature": 0.0,
        "top_p": 0.8,
    }


@pytest.mark.parametrize(
    "values",
    [
        {"max_steps": 0},
        {"context_window_tokens": -1},
        {"wall_clock_timeout_sec": 0},
        {"orchestrator_extra_args": {"api_base": "https://outside"}},
        {"orchestrator_extra_args": {"tools": ["bash"]}},
        {"orchestrator_extra_args": {"top_p": 2}},
        {"orchestrator_extra_args": {"reasoning_effort": "unsupported"}},
    ],
)
def test_invalid_limits_and_routing_bypasses(agent: ReactToolbeltAgent, values: dict) -> None:
    with pytest.raises(ValidationError):
        ReactToolbeltAgentConfig.model_validate(agent.config.model_dump() | values)


async def test_install_failure_releases_only_the_connection(
    agent: ReactToolbeltAgent, sandbox: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "install_runtime", AsyncMock(side_effect=RuntimeError("install failed")))
    with pytest.raises(RuntimeError, match="install failed"):
        await agent._seed_agent_session_state(AgentSeedSessionRequest.model_validate(_seed()))
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize(
    ("extra", "status", "kind"),
    [
        ({"status": "failed", "fault": {"budget": "steps"}}, "incomplete", "agent_limit"),
        ({"status": "error", "fault": {"budget": "wall_clock"}}, "incomplete", "agent_timeout"),
        ({"status": "error", "model_error_status": 503}, "failed", "model_request_error"),
        ({"status": "failed", "missing_servers": ["filesystem"]}, "failed", "unknown"),
    ],
)
def test_failure_routing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, extra: dict, status: str, kind: str
) -> None:
    monkeypatch.setattr(app.ToolbeltSession, "execute", AsyncMock(return_value=_report(**extra)))
    assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200
    result = client.post(_ROUTE, json={"input": "Check."}).json()
    assert result["status"] == status
    assert json.loads(result["metadata"]["ng_agent_outcome"])["failure_kind"] == kind


def test_partial_usage_is_unknown_and_missing_evidence_is_reported(agent: ReactToolbeltAgent) -> None:
    report = _report(calls=[*_report()["extra"]["calls"], {"id": "other", "usage": None}])
    assert app.response_from_report(report, model="policy", timeout=60).usage is None
    bundle = app.observations(report, agent.config.model_server)
    assert [gap.detail for gap in bundle.gaps] == ["Missing policy response usage"]


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "invalid-json"])
async def test_unreadable_report_keeps_the_runner_traceback(
    agent: ReactToolbeltAgent, sandbox: AsyncMock, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    log = "earlier output" + "." * 4000 + "\nTraceback (most recent call last):\nRuntimeError: export failed"

    async def download(remote: str, path: Path) -> None:
        if remote.endswith("/trajectory.json"):
            if missing:
                raise FileNotFoundError(remote)
            path.write_text("{")
        else:
            assert remote.endswith("/output.log")
            path.write_text(log)

    async def execute(session: SandboxSession, *, collect: Callable[[], Awaitable[dict]], **kwargs: object) -> dict:
        return await collect()

    sandbox.download.side_effect = download
    monkeypatch.setattr(SandboxSession, "execute", execute)
    state = await agent._seed_agent_session_state(AgentSeedSessionRequest.model_validate(_seed()))
    try:
        with pytest.raises(RuntimeError, match="without a readable ATIF report") as caught:
            await state.execute({}, timeout=60, close_timeout=5)
        assert str(caught.value).endswith(log[-4000:])
        assert "earlier output" not in str(caught.value)
        assert isinstance(caught.value.__cause__, FileNotFoundError if missing else json.JSONDecodeError)
    finally:
        await state.close(5)


@pytest.mark.parametrize("completed", [False, True])
def test_stop_before_launch_has_no_timeout_failure(
    client: TestClient, sandbox: AsyncMock, monkeypatch: pytest.MonkeyPatch, completed: bool
) -> None:
    async def stopped(session, *, stage_activation, collect, timeout, close_timeout):
        session.cleanup = {"timed_out": True, "return_code": None, "error": None, "cleanup_confirmed": True}
        session.artifacts = await collect()
        return session.artifacts

    monkeypatch.setattr(SandboxSession, "execute", stopped)
    assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200
    stop = {"reason": "task_ended", "completed": completed}
    assert client.post(f"/rollouts/{_EPISODE.capture_key}/stop", json=stop).json()["stopped"]
    result = client.post(_ROUTE, json={"input": "Check."}).json()
    assert result["status"] == ("completed" if completed else "incomplete")
    assert not result["output"] and result["usage"] is None
    assert "stop_reason" not in result["metadata"] and "ng_agent_outcome" not in result["metadata"]
    assert json.loads(result["metadata"]["ng_rollout_stop"]) == (stop if completed else {"reason": "task_ended"})
    close = client.post("/v1/agent_sessions/close", json=_CLOSE).json()
    assert close["agent_observations"]["records"][0]["status"] == result["status"]
    sandbox.download.assert_not_awaited()
    sandbox.disconnect.assert_awaited_once()


def test_deadline_with_a_partial_report_keeps_the_trajectory(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def timeout(state: app.ToolbeltSession, *args: Any, **kwargs: Any) -> None:
        report = _report(status="cancelled")
        report["steps"] = report["steps"][:2] + [{"step_id": 3, "source": "agent", "message": "Checking"}]
        state.session.artifacts = report
        raise TimeoutError

    monkeypatch.setattr(app.ToolbeltSession, "execute", timeout)
    assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200
    result = client.post(_ROUTE, json={"input": "Check."}).json()
    assert result["status"] == "incomplete" and result["metadata"]["stop_reason"] == "wall_time"
    assert result["output"][-1]["content"][0]["text"] == "Checking"
    assert json.loads(result["metadata"]["ng_agent_outcome"])["failure_kind"] == "agent_timeout"


def test_unreadable_observations_do_not_block_close(client: TestClient, agent: ReactToolbeltAgent) -> None:
    assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200
    state = agent._require_agent_session("session")
    assert isinstance(state, app.ToolbeltSession)
    state.session.artifacts = {"steps": [{"unexpected": "private"}]}
    closed = client.post("/v1/agent_sessions/close", json=_CLOSE)
    assert closed.status_code == 200 and "private" not in closed.text
    assert closed.json()["agent_observations"]["gaps"][0]["code"] == "observation_capture_failed"
