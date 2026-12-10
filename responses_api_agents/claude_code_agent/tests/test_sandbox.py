# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
import json
import subprocess
import tarfile
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nemo_gym.agents import (
    AGENT_SESSION_COOKIE_KEY,
    ROLLOUT_STOP_METADATA_KEY,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionState,
    SandboxSession,
)
from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.claude_code_agent import app
from responses_api_agents.claude_code_agent import sandbox as adapter


def seed(*, borrowed=True, workdir="/app"):
    return AgentSeedSessionRequest(
        agent_session_id="session",
        episode_id={"rollout_id": "rollout"},
        task_id={"taskset": "fixture", "task_id": "task"},
        sandbox_access={
            "connection": {"provider_config_ref": "sandbox", "descriptor": {"id": "borrowed"}},
            "workdir": workdir,
        }
        if borrowed
        else None,
    )


def agent(**kwargs):
    return app.ClaudeCodeAgent(
        config=app.ClaudeCodeAgentConfig(
            name="claude", host="127.0.0.1", port=8080, entrypoint="app.py", claude_code_version="2.1.108", **kwargs
        ),
        server_client=MagicMock(spec=ServerClient, global_config_dict={"sandbox": {"local": {}}}),
    )


def result(stdout="", *, code=0):
    return SimpleNamespace(stdout=stdout, stderr="diagnostic" if code else "", return_code=code, error_type=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("borrowed", [True, False])
async def test_seed_installs_inside_sandbox_and_preserves_ownership(monkeypatch, borrowed):
    remote = SimpleNamespace(exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock())
    constructor = MagicMock(return_value=remote)
    constructor.connect = AsyncMock(return_value=remote)
    monkeypatch.setattr(app, "AsyncSandbox", constructor)
    provider = SimpleNamespace(name="local", aclose=AsyncMock())
    monkeypatch.setattr(app, "create_provider", lambda config: provider)
    install = AsyncMock()
    monkeypatch.setattr(app, "install_sandbox_runtime", install)
    instance = agent(sandbox_provider="sandbox", sandbox_config={"workdir": "/app"})
    state = await instance._seed_agent_session_state(seed(borrowed=borrowed))
    commands = [call.args[0] for call in remote.exec.await_args_list]
    assert install.await_args.args == (remote,)
    assert install.await_args.kwargs["version"] == "2.1.108"
    assert install.await_args.kwargs["runtime"] == state.runtime
    assert state.runtime == "/tmp/nemo-gym-claude-runtime-2.1.108"
    assert state.runtime not in state.session.session_dir
    assert len(remote.upload.await_args_list) == 2
    assert state.session.owns_sandbox is not borrowed
    assert remote.start.await_count == (0 if borrowed else 1)
    if borrowed:
        constructor.connect.assert_awaited_once_with({"id": "borrowed"}, provider=provider)
        assert not any(command.startswith("mkdir -p -- /app") for command in commands)


@pytest.mark.asyncio
@pytest.mark.parametrize("network_access", ["inherit", "model_only"])
async def test_owned_sandbox_egress_allows_only_the_model_endpoint(monkeypatch, network_access):
    remote = SimpleNamespace(exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock())
    monkeypatch.setattr(app, "AsyncSandbox", MagicMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: SimpleNamespace(name="opensandbox", aclose=AsyncMock()))
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    instance = agent(
        sandbox_provider="sandbox",
        sandbox_config={"workdir": "/app"},
        anthropic_base_url="http://model.example:9000",
        network_access=network_access,
    )
    await instance._seed_agent_session_state(seed(borrowed=False))
    policy = remote.start.await_args.args[0].provider_options.get("network_policy")
    if network_access == "inherit":
        assert policy is None
    else:
        assert policy == {"defaultAction": "deny", "egress": [{"action": "allow", "target": "model.example"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "allowed"),
    [
        # Neither a Gym model server nor a direct URL: the CLI calls Anthropic's own API.
        ({"anthropic_api_key": "sk-test"}, "api.anthropic.com"),  # pragma: allowlist secret
        ({"anthropic_base_url": "https://direct.example/anthropic"}, "direct.example"),
        # A Gym model server wins over a direct URL, as it does for the CLI's own calls.
        (
            {
                "model_server": {"type": "responses_api_models", "name": "policy_model"},
                "anthropic_base_url": "https://direct.example/anthropic",
            },
            "gym-model.example",
        ),
    ],
)
async def test_model_only_allows_the_endpoint_the_cli_calls(monkeypatch, settings, allowed):
    remote = SimpleNamespace(exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock())
    monkeypatch.setattr(app, "AsyncSandbox", MagicMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: SimpleNamespace(name="opensandbox", aclose=AsyncMock()))
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    instance = agent(
        sandbox_provider="sandbox", sandbox_config={"workdir": "/app"}, network_access="model_only", **settings
    )
    instance.server_client.global_config_dict["policy_model"] = {"responses_api_models": {"vllm_model": {}}}
    instance.server_client._build_server_base_url = MagicMock(return_value="http://gym-model.example:8000")
    await instance._seed_agent_session_state(seed(borrowed=False))
    policy = remote.start.await_args.args[0].provider_options["network_policy"]
    assert policy == {"defaultAction": "deny", "egress": [{"action": "allow", "target": allowed}]}
    if "anthropic_api_key" in settings:
        # The fallback applies only to the allowlist: the CLI still gets no ANTHROPIC_BASE_URL.
        assert instance._resolve_call_base_url("rollout") == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "allowed"),
    [
        ("https://Direct.Example/anthropic", "direct.example"),
        ("https://user:secret@direct.example/anthropic", "direct.example"),  # pragma: allowlist secret
        ("http://[2001:db8::1]:9000/anthropic", "2001:db8::1"),
    ],
    ids=["uppercase", "userinfo", "ipv6_literal"],
)
async def test_model_only_allows_the_host_however_the_url_writes_it(monkeypatch, base_url, allowed):
    remote = SimpleNamespace(exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock())
    monkeypatch.setattr(app, "AsyncSandbox", MagicMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: SimpleNamespace(name="opensandbox", aclose=AsyncMock()))
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    instance = agent(
        sandbox_provider="sandbox",
        sandbox_config={"workdir": "/app"},
        network_access="model_only",
        anthropic_base_url=base_url,
    )
    await instance._seed_agent_session_state(seed(borrowed=False))
    policy = remote.start.await_args.args[0].provider_options["network_policy"]
    assert policy == {"defaultAction": "deny", "egress": [{"action": "allow", "target": allowed}]}


@pytest.mark.asyncio
async def test_inherit_keeps_a_loopback_model_endpoint_working(monkeypatch):
    # A local Gym model server must keep working by default: inherit adds no policy and refuses nothing.
    remote = SimpleNamespace(exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock())
    monkeypatch.setattr(app, "AsyncSandbox", MagicMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: SimpleNamespace(name="local", aclose=AsyncMock()))
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    instance = agent(
        sandbox_provider="sandbox", sandbox_config={"workdir": "/app"}, anthropic_base_url="http://127.0.0.1:8000"
    )
    await instance._seed_agent_session_state(seed(borrowed=False))
    assert "network_policy" not in (remote.start.await_args.args[0].provider_options or {})


def test_an_unknown_network_access_value_is_refused_at_load():
    with pytest.raises(ValidationError):
        app.ClaudeCodeAgentConfig(
            name="claude", host="127.0.0.1", port=8080, entrypoint="app.py", network_access="open"
        )


@pytest.mark.parametrize(
    ("provider_name", "provider_options", "reason"),
    [
        ("opensandbox", {"network_policy": {}}, "not both"),
        ("docker", {}, "requires the OpenSandbox network-policy provider"),
    ],
)
def test_unenforceable_network_access_is_a_terminal_seed_refusal(monkeypatch, provider_name, provider_options, reason):
    constructor = MagicMock()
    monkeypatch.setattr(app, "AsyncSandbox", constructor)
    provider = SimpleNamespace(name=provider_name, aclose=AsyncMock())
    monkeypatch.setattr(app, "create_provider", lambda config: provider)
    instance = agent(
        sandbox_provider="sandbox",
        sandbox_config={"workdir": "/app", "provider_options": provider_options},
        anthropic_base_url="http://model.example:9000",
        network_access="model_only",
    )
    body = seed(borrowed=False)
    with TestClient(instance.setup_webserver()) as client:
        refused = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
    # A configuration another attempt cannot fix: HTTP 422 fails the episode once instead of a retried 500.
    assert refused.status_code == 422, refused.text
    assert reason in refused.json()["detail"]
    constructor.assert_not_called()
    provider.aclose.assert_awaited_once()
    assert body.agent_session_id not in instance._session_records


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("borrowed", "network_access", "message"),
    [(True, "model_only", "not a borrowed one"), (False, "model_and_tools", "no tool grants")],
)
async def test_unusable_network_access_is_rejected_before_connecting(monkeypatch, borrowed, network_access, message):
    constructor = MagicMock()
    constructor.connect = AsyncMock()
    monkeypatch.setattr(app, "AsyncSandbox", constructor)
    create_provider = MagicMock()
    monkeypatch.setattr(app, "create_provider", create_provider)
    instance = agent(sandbox_provider="sandbox", sandbox_config={"workdir": "/app"}, network_access=network_access)
    with pytest.raises(AgentSeedRejectedError, match=message):
        await instance._seed_agent_session_state(seed(borrowed=borrowed))
    create_provider.assert_not_called()
    constructor.assert_not_called()
    constructor.connect.assert_not_awaited()


def test_setup_without_bash_names_it(tmp_path):
    # A non-root image without bash must fail at setup with a message, not with a bare 127 later.
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "id").write_text("#!/bin/sh\necho 1000\n")
    (bindir / "id").chmod(0o755)
    result = subprocess.run(
        ["/bin/sh", "-c", app._BASH_BOOTSTRAP], env={"PATH": str(bindir)}, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 1
    assert "require bash" in result.stderr


@pytest.mark.asyncio
@pytest.mark.parametrize("workdir", ["/", "/tmp", "relative", "/app/../tmp", "/tmp/nemo-gym-claude-runtime-2.1.108"])
async def test_bad_workdir_rejected_before_connect(monkeypatch, workdir):
    connector = AsyncMock()
    monkeypatch.setattr(app.AsyncSandbox, "connect", connector)
    with pytest.raises(HTTPException, match="separate from runtime/session storage"):
        await agent()._seed_agent_session_state(seed(workdir=workdir))
    connector.assert_not_awaited()


@pytest.mark.asyncio
async def test_seed_passes_trusted_binary_checksum_to_installer(monkeypatch):
    remote = SimpleNamespace(exec=AsyncMock(return_value=result()), upload=AsyncMock())
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: object())
    checksum = "a" * 64
    state = await agent(
        sandbox_executable_path="/opt/claude", sandbox_executable_sha256=checksum
    )._seed_agent_session_state(seed())
    command = remote.exec.await_args.args[0]
    assert "--source /opt/claude" in command
    assert "--sha256 " + checksum in command
    assert "--runtime " + state.runtime in command


@pytest.mark.asyncio
async def test_preinstalled_binary_requires_checksum():
    with pytest.raises(HTTPException, match="sandbox_executable_sha256"):
        await agent(sandbox_executable_path="/usr/bin/claude")._seed_agent_session_state(seed())


@pytest.mark.asyncio
async def test_failed_seed_releases_and_failed_release_retains_state(monkeypatch):
    remote = SimpleNamespace(exec=AsyncMock(return_value=result(code=1)), upload=AsyncMock())
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: object())
    close = AsyncMock()
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "close", close)
    with pytest.raises(RuntimeError, match="diagnostic"):
        await agent()._seed_agent_session_state(seed())
    close.assert_awaited_once()
    close.side_effect = RuntimeError("release failed")
    with pytest.raises(app.AgentSessionSetupError) as error:
        await agent()._seed_agent_session_state(seed())
    assert error.value.state.request == seed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timed_out,code,status", [(False, 0, "completed"), (False, 7, "failed"), (True, -15, "incomplete")]
)
async def test_native_events_outcome_and_shared_command_options(monkeypatch, timed_out, code, status):
    instance = agent(anthropic_base_url="https://model.example", max_turns=4, thinking="adaptive")
    raw = "\n".join(
        map(
            json.dumps,
            [
                {"type": "assistant", "message": {"id": "served", "content": [{"type": "text", "text": "partial"}]}},
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                },
            ],
        )
    )
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            expired=False,
            session_dir="/tmp/session",
            root_dir="/tmp/session",
            workdir="/app",
            cleanup={"timed_out": timed_out, "return_code": code, "cleanup_confirmed": True},
            artifacts=None,
        ),
    )
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(raw))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    body = NeMoGymResponseCreateParamsNonStreaming(
        input=[{"role": "system", "content": "System"}, {"role": "user", "content": "Question"}]
    )
    response = await instance._sandbox_response(state, body, prompt="Question", system="System")
    payload = execute.await_args.args[0]
    assert payload["command"] == [
        "/runtime/claude",
        *instance._build_command(instance.config.model, "Question", "System")[1:],
    ]
    assert payload["env"]["ANTHROPIC_BASE_URL"] == "https://model.example"
    assert "HOME" not in payload["env"]
    # A backgrounded command would keep the CLI, and so the run, alive after the final answer.
    assert payload["env"]["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"
    assert response.output[0].content[0].text == "partial"
    assert response.status == status
    assert response.usage.total_tokens == 12
    assert response.metadata is None  # no adapter-specific runtime policy fields
    assert "model_call_ownership_unavailable" in [gap.code for gap in state.observations.gaps]


def stopped_session(*, stopped: bool, sandbox=None, return_code: int | None = -15) -> SandboxSession:
    """A session whose run ended at its time limit; ``stopped`` makes that end a rollout stop's expiry. A
    ``return_code`` of None is the supervisor's receipt for a stop that kept the harness from launching."""
    session = SandboxSession(
        sandbox=sandbox or SimpleNamespace(), session_dir="/tmp/session", workdir="/app", harness="Claude Code"
    )
    session._expire_requested = stopped
    session.expire_reason = "budget" if stopped else None
    session.cleanup = {"cleanup_confirmed": True, "return_code": return_code, "timed_out": True, "error": None}
    return session


async def graded_through_collection(monkeypatch, state):
    """The agent's response when the session's run ends as its receipt says: the real artifact collection, without
    a harness launch."""

    async def execute(self, payload, *, timeout, close_timeout):
        return await self.collect_artifacts()

    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    body = NeMoGymResponseCreateParamsNonStreaming(input="Question")
    return await agent()._sandbox_response(state, body, prompt="Question", system=None)


@pytest.mark.asyncio
async def test_rollout_stop_before_launch_collects_nothing_and_is_graded_as_a_stop(monkeypatch):
    unreachable = AsyncMock(side_effect=ConnectionError("sandbox unreachable"))
    sandbox = SimpleNamespace(exec=unreachable, download=unreachable)
    session = stopped_session(stopped=True, sandbox=sandbox, return_code=None)
    state = adapter.ClaudeCodeSandboxSession(request=seed(), runtime="/runtime", session=session)
    assert session.expired_before_launch
    assert await state.collect_artifacts() == adapter.ClaudeCodeArtifacts("")
    unreachable.assert_not_awaited()

    response = await graded_through_collection(monkeypatch, state)
    assert response.status == "incomplete" and response.error is None
    assert json.loads(response.metadata[ROLLOUT_STOP_METADATA_KEY]) == {"reason": "budget"}
    assert "ng_agent_outcome" not in response.metadata


@pytest.mark.asyncio
async def test_rollout_stop_before_claude_code_opened_its_events_keeps_an_empty_transcript(monkeypatch):
    commands = []

    async def exec_(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(return_code=0, error_type=None, stdout="absent\n", stderr="")

    async def download(source, destination):
        raise FileNotFoundError(source)

    # The stop ended the runner after launch, before it redirected Claude Code's stdout to events.jsonl.
    session = stopped_session(stopped=True, sandbox=SimpleNamespace(exec=exec_, download=download), return_code=143)
    state = adapter.ClaudeCodeSandboxSession(request=seed(), runtime="/runtime", session=session)
    assert not session.expired_before_launch
    assert await state.collect_artifacts() == adapter.ClaudeCodeArtifacts("")
    assert "/tmp/session/events.jsonl" in commands[-1]

    response = await graded_through_collection(monkeypatch, state)
    assert response.status == "incomplete" and response.error is None
    assert json.loads(response.metadata[ROLLOUT_STOP_METADATA_KEY]) == {"reason": "budget"}

    # Without the stop, missing events are still a failure.
    session._expire_requested = False
    with pytest.raises(RuntimeError, match="no events"):
        await state.collect_artifacts()


def test_rollout_stop_reaches_the_sandbox_session_running_claude_code():
    instance = agent()
    session = stopped_session(stopped=False)
    state = adapter.ClaudeCodeSandboxSession(request=seed(), runtime="/runtime", session=session)
    assert instance._rollout_sandbox_session(state) is session
    assert instance._rollout_sandbox_session(AgentSessionState(request=seed())) is None


@pytest.mark.asyncio
async def test_rollout_stop_of_an_unknown_rollout_is_not_found_rather_than_unsupported():
    with pytest.raises(HTTPException) as error:
        await agent().stop_rollout("unknown")
    assert error.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", [True, False])
async def test_a_run_a_rollout_stop_ended_is_marked_and_a_plain_timeout_is_not(monkeypatch, stopped):
    instance = agent()
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(), runtime="/runtime", session=stopped_session(stopped=stopped)
    )
    events = json.dumps(
        {"type": "assistant", "message": {"id": "served", "content": [{"type": "text", "text": "partial"}]}}
    )
    monkeypatch.setattr(
        adapter.ClaudeCodeSandboxSession, "execute", AsyncMock(return_value=adapter.ClaudeCodeArtifacts(events))
    )
    body = NeMoGymResponseCreateParamsNonStreaming(input="Question")
    response = await instance._sandbox_response(state, body, prompt="Question", system=None)
    # Either way the run is verified as a timeout; only the stop carries the marker, and neither a failure kind.
    assert response.status == "incomplete" and response.error is None
    assert response.output[0].content[0].text == "partial"
    metadata = response.metadata or {}
    if stopped:
        assert json.loads(metadata[ROLLOUT_STOP_METADATA_KEY]) == {"reason": "budget"}
    else:
        assert ROLLOUT_STOP_METADATA_KEY not in metadata
    assert "ng_agent_outcome" not in metadata


@pytest.mark.asyncio
async def test_artifact_capture_reads_separate_stdout_and_process_info(monkeypatch):
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            expired=False,
            expired_before_launch=False,
            session_dir="/tmp/session",
            root_dir="/tmp/session",
            sandbox=SimpleNamespace(exec=AsyncMock(return_value=result(code=1))),
            read_output_log=AsyncMock(return_value='{"type":"result","subtype":"error_fake"}'),
        ),
    )
    read = AsyncMock(
        side_effect=lambda name: {
            "events.jsonl": '{"type":"result","subtype":"success"}\n',
            "stderr.log": "x" * 20000,
            "runtime.json": '{"hostname":"worker","pid":123}',
        }[name]
    )
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "read_text", read)
    artifacts = await state.collect_artifacts()
    assert artifacts.events == '{"type":"result","subtype":"success"}\n'
    assert state.runtime_info.pid == 123
    assert len(state.stderr) == 16000
    state.session.read_output_log.assert_not_awaited()


@pytest.mark.asyncio
async def test_close_returns_gap_without_activation_and_honors_cleanup_error():
    instance = agent()
    session = SimpleNamespace(
        close=AsyncMock(side_effect=RuntimeError("unconfirmed")), artifacts=None, cleanup_confirmed=True
    )
    state = adapter.ClaudeCodeSandboxSession(request=seed(), runtime="/runtime", session=session)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        await instance._close_agent_session_state(state)
    session.close.side_effect = None
    response = await instance._close_agent_session_state(state)
    assert response.agent_observations.gaps[0].code == "agent_activation_interrupted"


@pytest.mark.asyncio
async def test_close_bounds_a_stubborn_activation():
    started = asyncio.Event()
    release = asyncio.Event()

    async def activation():
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await release.wait()

    task = asyncio.create_task(activation())
    await started.wait()
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(), runtime="/runtime", session=SimpleNamespace(close=AsyncMock(), artifacts=None), task=task
    )
    try:
        with pytest.raises(TimeoutError):
            await state.close(0.01)
        assert task.cancelling()
    finally:
        release.set()
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize("parser_name", ["parse_stream_json", "parse_artifact_observations"])
async def test_close_joins_captured_observations_during_parsing(monkeypatch, parser_name):
    entered = threading.Event()
    release = threading.Event()
    original = getattr(app, parser_name)

    def paused_parser(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5)
        return original(*args, **kwargs)

    monkeypatch.setattr(app, parser_name, paused_parser)
    native = json.dumps(
        {
            "type": "assistant",
            "sessionId": "captured",
            "uuid": "answer",
            "timestamp": "2026-10-20T10:00:00Z",
            "message": {"role": "assistant", "id": "served", "content": [{"type": "text", "text": "Answer"}]},
        }
    ).encode()
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        info = tarfile.TarInfo("projects/work/captured.jsonl")
        info.size = len(native)
        archive.addfile(info, io.BytesIO(native))
    artifacts = adapter.ClaudeCodeArtifacts(
        '{"type":"result","subtype":"success","is_error":false}', archive_bytes.getvalue()
    )
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            session_dir="/tmp/session",
            root_dir="/tmp/session",
            workdir="/app",
            artifacts=artifacts,
            cleanup={"timed_out": False, "return_code": 0, "cleanup_confirmed": True},
            close=AsyncMock(),
            cleanup_confirmed=True,
        ),
    )
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", AsyncMock(return_value=artifacts))
    instance = agent()
    body = NeMoGymResponseCreateParamsNonStreaming(input="Question")
    state.task = asyncio.create_task(instance._sandbox_response(state, body, prompt="Question", system=None))
    close = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        close = asyncio.create_task(instance._close_agent_session_state(state))
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(close), timeout=0.02)
        assert not state.task.cancelling()
        release.set()
        receipt = await asyncio.wait_for(close, timeout=5)
        assert any(record.kind == "agent_invocation" for record in receipt.agent_observations.records)
        assert any(record.kind == "sandbox" for record in receipt.agent_observations.records)
        assert "agent_activation_interrupted" not in [gap.code for gap in receipt.agent_observations.gaps]
    finally:
        release.set()
        await asyncio.gather(state.task, *([close] if close else []), return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata,expected",
    [
        (None, 300),
        ({}, 300),
        ({"agent_timeout_sec": "12.5"}, 12.5),
        ({"agent_timeout_sec": "900"}, 300),
        ({"agent_timeout_sec": "0"}, 300),
        ({"agent_timeout_sec": "NaN"}, 300),
        ({"agent_timeout_sec": "bad"}, 300),
    ],
)
async def test_sandbox_honors_task_timeout_and_server_ceiling(monkeypatch, metadata, expected):
    instance = agent(timeout=300)
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            expired=False, session_dir="/tmp/session", root_dir="/tmp/session", workdir="/app", cleanup=None
        ),
    )
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(""))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    body = NeMoGymResponseCreateParamsNonStreaming(input="Question", metadata=metadata)
    instance._validate_sandbox_request(body)
    await instance._sandbox_response(state, body, prompt="Question", system=None)
    assert execute.await_args.kwargs["timeout"] == expected


@pytest.mark.parametrize("metadata", [{"other": "value"}, {"agent_timeout_sec": "10", "other": "value"}])
def test_sandbox_rejects_unsupported_metadata(metadata):
    with pytest.raises(HTTPException) as error:
        agent()._validate_sandbox_request(NeMoGymResponseCreateParamsNonStreaming(input="Question", metadata=metadata))
    assert error.value.status_code == 422


def request(session_id="session", rollout="rollout"):
    return Request(
        {"type": "http", "session": {AGENT_SESSION_COOKIE_KEY: session_id}, "path_params": {"rollout_id": rollout}}
    )


@pytest.mark.asyncio
async def test_retry_shares_execution_and_rejects_changed_body(monkeypatch):
    instance = agent()
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(), runtime="/runtime", session=SimpleNamespace(closing=False)
    )
    async with instance._locked_agent_session("session") as record:
        record.state = state
    response = MagicMock()
    response.model_copy.return_value = response
    execute = AsyncMock(return_value=response)
    monkeypatch.setattr(app.ClaudeCodeAgent, "_sandbox_response", execute)
    body = NeMoGymResponseCreateParamsNonStreaming(input="Question")
    assert await instance.responses(request(), body) is response
    assert await instance.responses(request(), body) is response
    assert execute.await_count == 1
    with pytest.raises(HTTPException) as error:
        await instance.responses(request(), NeMoGymResponseCreateParamsNonStreaming(input="Changed"))
    assert error.value.status_code == 409
    with pytest.raises(HTTPException) as error:
        await instance.responses(request(rollout="wrong"), body)
    assert error.value.status_code == 409
    assert execute.await_count == 1


@pytest.mark.asyncio
async def test_invalid_session_cannot_fall_back_to_local(monkeypatch):
    instance = agent()
    local = AsyncMock()
    monkeypatch.setattr(app.ClaudeCodeAgent, "_create_response", local)
    with pytest.raises(HTTPException) as error:
        await instance.responses(request("unknown"), NeMoGymResponseCreateParamsNonStreaming(input="Question"))
    assert error.value.status_code == 409
    local.assert_not_awaited()


@pytest.mark.parametrize(
    "input,expected",
    [
        ("Question", ("Question", "Configured")),
        ([{"role": "user", "content": "old"}, {"role": "user", "content": "new"}], ("new", "Configured")),
        (
            [{"role": "developer", "content": "Ignored"}, {"role": "user", "content": "Question"}],
            ("Question", "Configured"),
        ),
        (
            [{"role": "system", "content": "System"}, {"role": "user", "content": "Question"}],
            ("Question", "Configured\n\nSystem"),
        ),
    ],
)
def test_local_prompt_conversion_preserves_existing_contract(input, expected):
    instance = agent(system_prompt="Configured")
    body = NeMoGymResponseCreateParamsNonStreaming(input=input, instructions="Legacy ignores request instructions")
    assert instance._conversation_input(body) == expected


@pytest.mark.asyncio
async def test_empty_sandbox_output_uses_local_padding(monkeypatch):
    instance = agent()
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            expired=False,
            session_dir="/tmp/session",
            root_dir="/tmp/session",
            workdir="/app",
            artifacts=None,
            cleanup={"timed_out": False, "return_code": 0},
        ),
    )
    monkeypatch.setattr(
        adapter.ClaudeCodeSandboxSession, "execute", AsyncMock(return_value=adapter.ClaudeCodeArtifacts(""))
    )
    body = NeMoGymResponseCreateParamsNonStreaming(input="Question")
    response = await instance._sandbox_response(state, body, prompt="Question", system=None)
    assert response.output[0].content[0].text == ""
    assert response.output[0].role == "assistant"
    assert response.status == "incomplete"


@pytest.mark.asyncio
@pytest.mark.parametrize("model_server", [None, {"type": "responses_api_models", "name": "policy"}])
async def test_sandbox_only_receives_direct_credentials_without_gym_model_server(monkeypatch, model_server):
    credential = "direct-provider-credential"
    instance = agent(model_server=model_server, anthropic_api_key=credential, anthropic_base_url="http://direct")
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            expired=False, session_dir="/tmp/session", root_dir="/tmp/session", workdir="/app", cleanup=None
        ),
    )
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(""))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    monkeypatch.setattr(app.ClaudeCodeAgent, "_resolve_call_base_url", lambda *_: "http://model-server")
    await instance._sandbox_response(
        state, NeMoGymResponseCreateParamsNonStreaming(input="Question"), prompt="Question", system=None
    )
    payload = execute.await_args.args[0]
    expected = "gym" if model_server else credential
    assert payload["env"]["ANTHROPIC_API_KEY"] == expected
    assert payload["env"]["ANTHROPIC_AUTH_TOKEN"] == expected
    if model_server:
        assert credential not in json.dumps(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("timed_out,expected", [(False, "cancelled"), (True, "timeout")])
async def test_cancelled_activation_reports_sandbox_outcome(monkeypatch, timed_out, expected):
    instance = agent()
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            session_dir="/tmp/session",
            root_dir="/tmp/session",
            workdir="/app",
            artifacts=adapter.ClaudeCodeArtifacts(""),
            cleanup={"timed_out": timed_out, "return_code": 143},
        ),
    )
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", AsyncMock(side_effect=asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await instance._sandbox_response(
            state, NeMoGymResponseCreateParamsNonStreaming(input="Question"), prompt="Question", system=None
        )
    record = next(record for record in state.observations.records if record.kind == "sandbox")
    assert record.outcome == expected
    assert record.exit_code == 143


@pytest.mark.asyncio
async def test_skills_are_staged_before_launch_and_disable_bare(monkeypatch, tmp_path):
    skill = tmp_path / "skills" / "example"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: example\n---\nUse the helper.\n")
    (skill / "helper.sh").write_text("echo helper\n")
    files = {}

    async def upload(source, target):
        files[target] = source.read_bytes()

    remote = SimpleNamespace(upload=upload)
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(session_dir="/tmp/session", root_dir="/tmp/session", sandbox=remote),
    )
    payload = {
        "command": ["/runtime/claude"],
        "cwd": "/app",
        "env": {},
        "settings": {},
        "mcp_config": None,
        "skills_path": str(tmp_path / "skills"),
    }
    staged = AsyncMock()
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "upload_json", staged)
    command = await state.stage_activation(payload)
    assert files["/tmp/session/config/skills/example/helper.sh"] == b"echo helper\n"
    assert "SKILL.md" in " ".join(files)
    assert command.argv == ["bash", "/tmp/session/harness_runner.sh", "/tmp/session/params.sh"]
    assert "/runtime/claude" in files["/tmp/session/params.sh"].decode()
    runner_payload = staged.await_args.args[1]
    assert "skills_path" not in runner_payload
    instance = agent()
    instance.server_client.global_config_dict["skills"] = {"path": str(tmp_path / "skills")}
    assert instance._configured_skills_path() == str(tmp_path / "skills")
    assert "--bare" not in instance._build_command("model", "prompt", skills_active=True)


@pytest.mark.asyncio
async def test_host_install_is_lazy_shared_and_retryable(monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def install(version):
        entered.set()
        release.wait(timeout=5)

    installer = MagicMock(side_effect=install)
    monkeypatch.setattr(app, "ensure_claude_code", installer)
    instance = agent()
    installer.assert_not_called()
    waiters = [asyncio.create_task(instance._ensure_local_runtime()) for _ in range(2)]
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        waiters[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiters[0]
        assert not instance._local_setup_task.cancelled()
    finally:
        release.set()
        await asyncio.gather(*waiters, return_exceptions=True)
    assert installer.call_count == 1
    instance = agent()
    installer.side_effect = RuntimeError("install failed")
    with pytest.raises(RuntimeError, match="install failed"):
        await instance._ensure_local_runtime()
    installer.side_effect = None
    await instance._ensure_local_runtime()
    assert installer.call_count == 3


@pytest.mark.parametrize(
    "input",
    [
        [],
        [{"role": "assistant", "content": "Earlier answer"}],
        [{"role": "user", "content": "Earlier"}, {"role": "user", "content": "Latest"}],
        [{"role": "developer", "content": "Instructions"}, {"role": "user", "content": "Question"}],
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
            {"role": "user", "content": "Follow-up"},
        ],
    ],
)
def test_sandbox_rejects_history_instead_of_dropping_it(input):
    with pytest.raises(HTTPException) as error:
        agent()._validate_sandbox_request(NeMoGymResponseCreateParamsNonStreaming(input=input))
    assert error.value.status_code == 422


def test_sandbox_rejects_request_instructions_that_local_mode_ignores():
    with pytest.raises(HTTPException, match="instructions"):
        agent()._validate_sandbox_request(
            NeMoGymResponseCreateParamsNonStreaming(input="Question", instructions="Use me")
        )


@pytest.mark.parametrize(
    "input",
    [
        "Question",
        [{"role": "user", "content": "Question"}],
        [{"role": "system", "content": "Instructions"}, {"role": "user", "content": "Question"}],
    ],
)
def test_sandbox_accepts_one_text_turn_with_optional_system_message(input):
    agent()._validate_sandbox_request(NeMoGymResponseCreateParamsNonStreaming(input=input))


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [True, False])
async def test_close_distinguishes_borrowed_release_from_confirmed_termination(confirmed):
    from nemo_gym.agents import SandboxSession, harness_termination_failure

    remote = SimpleNamespace(exec=AsyncMock(return_value=result()), disconnect=AsyncMock())
    session = SandboxSession(sandbox=remote, session_dir="/tmp/session", workdir="/app", harness="Claude Code")
    session.launch_started = True
    receipt = {
        "cleanup_confirmed": confirmed,
        "timed_out": False,
        "return_code": 0,
        "error": None if confirmed else "process survived",
    }
    if confirmed:
        session.cleanup = receipt
    else:
        session.termination_error = harness_termination_failure(harness="Claude Code", receipt=receipt)
    state = adapter.ClaudeCodeSandboxSession(request=seed(), runtime="/runtime", session=session)
    close = await agent()._close_agent_session_state(state)
    remote.disconnect.assert_awaited_once()
    assert close.cleanup_confirmed is confirmed
    assert close.model_dump(mode="json")["cleanup_confirmed"] is confirmed


def test_continuation_capability_and_resume_flags():
    instance = agent()
    capabilities = instance._agent_continuation_capabilities()
    assert capabilities.mode == "resume_harness_session"
    assert {"trajectory", "timing"} <= set(capabilities.observations)
    command = instance._build_command("m", "Next step", session=["--resume", "abc"])
    # The session flag precedes the end of options, so the instruction stays the prompt.
    assert command[-4:] == ["--resume", "abc", "--", "Next step"]
    assert "--resume" not in instance._build_command("m", "Only step")


@pytest.mark.asyncio
async def test_continuation_activations_resume_one_conversation_in_the_session_root(monkeypatch):
    """Activation 1 starts a Claude Code session with a fixed id; activation 2 resumes it, in a fresh activation
    directory, with the configuration and transcripts still under the session root."""
    instance = agent(anthropic_base_url="https://model.example")
    request = seed().model_copy(update={"continuation": {"mode": "resume_harness_session"}})
    begun, made = [], []

    class Session(SimpleNamespace):
        root_dir = "/tmp/session"

        async def begin_activation(self, *, session_dir, timeout):
            begun.append(session_dir)
            self.session_dir = session_dir

    session = Session(
        expired=False,
        session_dir="/tmp/session",
        workdir="/app",
        cleanup={"timed_out": False, "return_code": 0, "cleanup_confirmed": True},
        artifacts=None,
        sandbox=SimpleNamespace(exec=AsyncMock(side_effect=lambda command, **_: made.append(command) or result())),
    )
    state = adapter.ClaudeCodeSandboxSession(
        request=request, runtime="/runtime", session=session, claude_session_id="fixed-id"
    )
    events = json.dumps({"type": "result", "subtype": "success", "is_error": False, "usage": {"input_tokens": 1}})
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(events))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    for activation_id, text in ((1, "Write the statement."), (2, "Your statement was rejected; revise it.")):
        body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": text}])
        instance._validate_agent_activation(state, body)
        await instance._activate_agent_session_state(state, body, activation_id=activation_id)
    first, second = (call.args[0] for call in execute.await_args_list)
    assert first["command"][-4:] == ["--session-id", "fixed-id", "--", "Write the statement."]
    assert second["command"][-4:] == ["--resume", "fixed-id", "--", "Your statement was rejected; revise it."]
    assert first["env"]["CLAUDE_CONFIG_DIR"] == second["env"]["CLAUDE_CONFIG_DIR"] == "/tmp/session/config"
    assert begun == ["/tmp/session/activation-1", "/tmp/session/activation-2"]
    assert made == ["mkdir -p -- /tmp/session/activation-1", "mkdir -p -- /tmp/session/activation-2"]
    # A later activation cannot swap the session's system prompt.
    changed = NeMoGymResponseCreateParamsNonStreaming(
        input=[{"role": "system", "content": "Other"}, {"role": "user", "content": "Again."}]
    )
    with pytest.raises(HTTPException, match="system prompt"):
        instance._validate_agent_activation(state, changed)


@pytest.mark.asyncio
async def test_seed_gives_a_continuation_session_a_claude_session_id(monkeypatch):
    instance = agent(sandbox_executable_path="/bin/claude", sandbox_executable_sha256="a" * 64)
    remote = SimpleNamespace(exec=AsyncMock(return_value=result()), upload=AsyncMock())
    monkeypatch.setattr(app, "create_provider", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    one = await instance._seed_agent_session_state(seed())
    continued = await instance._seed_agent_session_state(
        seed().model_copy(update={"continuation": {"mode": "resume_harness_session"}})
    )
    assert one.claude_session_id is None and len(continued.claude_session_id) == 36


@pytest.mark.asyncio
async def test_responses_routes_a_continued_session_to_its_next_activation(monkeypatch):
    """The environment server sends each step of a continued episode to /v1/responses with the activation index;
    the session's later activations must reach the continuation path, not the single-activation one."""
    instance = agent()
    state = adapter.ClaudeCodeSandboxSession(
        request=seed().model_copy(update={"continuation": {"mode": "resume_harness_session"}}),
        runtime="/runtime",
        session=SimpleNamespace(),
        claude_session_id="fixed-id",
    )
    activated = AsyncMock(return_value="next activation")
    agent_class = type(instance)  # a pydantic model: patch the class
    monkeypatch.setattr(agent_class, "_agent_session_id_from_request", lambda self, request: "s1")
    monkeypatch.setattr(agent_class, "_require_agent_session", lambda self, session_id: state)
    monkeypatch.setattr(agent_class, "activate_agent_session", activated)
    body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Try again."}])
    request = SimpleNamespace(path_params={"rollout_id": "0-0"})
    assert await instance.responses(request, body) == "next activation"
    activated.assert_awaited_once_with(request, body)
    assert state.task is None  # the single-activation path was not taken
