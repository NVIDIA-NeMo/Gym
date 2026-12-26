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
    AGENT_OUTCOME_METADATA_KEY,
    AGENT_SESSION_COOKIE_KEY,
    AgentOutcome,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    OutcomeAction,
    agent_outcome_policy,
)
from nemo_gym.client import ServerClient
from nemo_gym.core import (
    PROVIDER_OOM_KILLED,
    FailureHeader,
    FailureReport,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.sandbox import sandbox_failure
from nemo_gym.trajectory import NG_AGENT_SANDBOX_OBSERVATION_KEY, SandboxObservation
from responses_api_agents.claude_code_agent import app
from responses_api_agents.claude_code_agent import sandbox as adapter


def seed(*, borrowed=True, workdir="/app", tool_accesses=()):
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
        tool_accesses=list(tool_accesses),
    )


def agent(**kwargs):
    kwargs.setdefault("anthropic_api_key", "test-key")  # pragma: allowlist secret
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
    remote = SimpleNamespace(
        sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock()
    )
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
    assert state.sandbox_id == "sandbox-actual"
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
    remote = SimpleNamespace(
        sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock()
    )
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
    remote = SimpleNamespace(
        sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock()
    )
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
    remote = SimpleNamespace(
        sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock()
    )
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
    remote = SimpleNamespace(
        sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock(), start=AsyncMock()
    )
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
    [(True, "model_only", "not a borrowed one"), (True, "model_and_tools", "not a borrowed one")],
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


@pytest.mark.asyncio
@pytest.mark.parametrize("borrowed", [True, False])
async def test_direct_api_without_a_key_is_rejected_before_connecting(monkeypatch, borrowed):
    # No model_server, no anthropic_base_url and no key: every episode would fail auth and still be scored.
    constructor = MagicMock()
    constructor.connect = AsyncMock()
    monkeypatch.setattr(app, "AsyncSandbox", constructor)
    create_provider = MagicMock()
    monkeypatch.setattr(app, "create_provider", create_provider)
    instance = agent(sandbox_provider="sandbox", sandbox_config={"workdir": "/app"}, anthropic_api_key="")
    with pytest.raises(AgentSeedRejectedError, match="anthropic_api_key"):
        await instance._seed_agent_session_state(seed(borrowed=borrowed))
    create_provider.assert_not_called()
    constructor.assert_not_called()
    constructor.connect.assert_not_awaited()


@pytest.mark.parametrize(
    ("env", "rejected"),
    [
        ({"HOME": "/task-home", "ANTHROPIC_BASE_URL": "http://secret.invalid"}, ["ANTHROPIC_BASE_URL"]),
        ({"CLAUDE_CODE_USE_BEDROCK": "secret"}, ["CLAUDE_CODE_USE_BEDROCK"]),
        ({"NEMO_GYM_SUPERVISOR": "secret"}, ["NEMO_GYM_SUPERVISOR"]),
        ({"HOME": "/task-home", "BAD-NAME": "secret"}, ["BAD-NAME"]),
        ({"-i": "secret"}, ["-i"]),
        ({"TASK_TOKEN": "secret\0"}, ["TASK_TOKEN"]),
    ],
    ids=["allowed_and_reserved", "claude_code", "nemo_gym", "invalid_name", "option_like_name", "nul_value"],
)
def test_invalid_sandbox_access_env_entry_is_a_terminal_seed_refusal(monkeypatch, env, rejected):
    # The sandbox would accept the runtime setup, so a seed that is not refused answers HTTP 200.
    remote = SimpleNamespace(sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock())
    constructor = MagicMock()
    constructor.connect = AsyncMock(return_value=remote)
    monkeypatch.setattr(app, "AsyncSandbox", constructor)
    create_provider = MagicMock()
    monkeypatch.setattr(app, "create_provider", create_provider)
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    instance = agent()
    body = seed()
    body.sandbox_access.env = env
    with TestClient(instance.setup_webserver()) as client:
        refused = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
    # An input another attempt cannot fix: HTTP 422 fails the episode once instead of a retried 500 at activation.
    assert refused.status_code == 422, refused.text
    # The refusal lists names only: a value can be a credential.
    detail = refused.json()["detail"]
    assert detail.endswith(f": {rejected}")
    assert "secret" not in detail
    create_provider.assert_not_called()
    constructor.connect.assert_not_awaited()
    assert body.agent_session_id not in instance._session_records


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
    remote = SimpleNamespace(sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock())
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
        sandbox_id="sandbox-actual",
        session=SimpleNamespace(
            session_dir="/tmp/session",
            workdir="/app",
            cleanup={"timed_out": timed_out, "return_code": code, "cleanup_confirmed": True},
            cleanup_receipt_missing=False,
            launch_return_code=0,
            artifacts=None,
            expired=False,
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
    # The fields that the other harness adapters state; the stubbed execution reports no runner.
    assert response.metadata == {
        "harness_execution": "sandbox",
        "claude_code_version": "2.1.108",
        "agent_timeout_sec": str(float(instance.config.timeout)),
        # Only the run its deadline stopped names a limit.
        **({AGENT_OUTCOME_METADATA_KEY: '{"failure_kind":"agent_timeout"}'} if timed_out else {}),
    }
    assert "model_call_ownership_unavailable" in [gap.code for gap in state.observations.gaps]

    assert next(r for r in state.observations.records if r.kind == "sandbox").sandbox_id == "sandbox-actual"


@pytest.mark.asyncio
async def test_artifact_capture_reads_separate_stdout_and_process_info(monkeypatch):
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            session_dir="/tmp/session",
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
            session_dir="/tmp/session",
            workdir="/app",
            cleanup=None,
            cleanup_receipt_missing=False,
            launch_return_code=None,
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
            session_dir="/tmp/session",
            workdir="/app",
            artifacts=None,
            cleanup={"timed_out": False, "return_code": 0},
            cleanup_receipt_missing=False,
            launch_return_code=0,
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
            session_dir="/tmp/session",
            workdir="/app",
            cleanup=None,
            cleanup_receipt_missing=False,
            launch_return_code=None,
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
            workdir="/app",
            artifacts=adapter.ClaudeCodeArtifacts(""),
            cleanup={"timed_out": timed_out, "return_code": 143},
            expired=False,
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


def killed_session(cleanup, *, receipt_missing=False):
    """A session whose harness ended as ``cleanup`` says; each test supplies the output of Claude Code."""
    return adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            session_dir="/tmp/session",
            workdir="/app",
            artifacts=None,
            cleanup={"cleanup_confirmed": True, "error": None, "timed_out": False, **cleanup},
            cleanup_receipt_missing=receipt_missing,
            launch_return_code=137 if receipt_missing else 0,
            expired=False,
        ),
    )


PARTIAL_REPLY = json.dumps(
    {"type": "assistant", "message": {"id": "served", "content": [{"type": "text", "text": "partial"}]}}
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cleanup,receipt_missing,status,label,detail",
    [
        # Its tools signalled the supervisor, which ignored the signals, and Claude Code died by a signal.
        (
            {"return_code": 128 + 15, "foreign_signals": 3},
            False,
            "failed",
            "agent_killed_harness",
            "the Claude Code runner or Claude Code was killed by signal 15",
        ),
        # A signal status alone does not say who sent it: 137 is also an OOM kill.
        (
            {"return_code": 128 + 9},
            False,
            "failed",
            "harness_killed",
            "the Claude Code runner or Claude Code was killed by signal 9",
        ),
        # The supervisor died too and left no receipt, so the turn ended without Claude Code's result.
        (
            {"return_code": None, "receipt_missing": True},
            True,
            "incomplete",
            "harness_killed",
            "the process supervisor exited (137) without writing its cleanup receipt",
        ),
    ],
)
async def test_a_harness_killed_while_nobody_stopped_it_is_labelled(
    monkeypatch, cleanup, receipt_missing, status, label, detail
):
    state = killed_session(cleanup, receipt_missing=receipt_missing)
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(PARTIAL_REPLY))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    response = await agent()._sandbox_response(
        state, NeMoGymResponseCreateParamsNonStreaming(input="Question"), prompt="Question", system=None
    )
    assert response.status == status
    gaps = {gap.code: gap.detail for gap in state.observations.gaps}
    assert gaps[label] == detail
    assert not ({"agent_killed_harness", "harness_killed"} - {label}) & gaps.keys()
    signals = cleanup.get("foreign_signals")
    assert gaps.get("harness_signals_ignored") == (
        f"stop signals from inside the sandbox, ignored: supervisor {signals}" if signals else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["stopped", "timed_out", "activation_failed"])
async def test_a_stopped_timed_out_or_failed_activation_is_not_labelled_a_kill(monkeypatch, case):
    # Each receipt shows a signal status and ignored stop signals, as a kill by the agent's tools would.
    cleanup = {
        "return_code": 128 + 15,
        "foreign_signals": 2,
        "timed_out": case == "timed_out",
        "stopped": case == "stopped",
    }
    state = killed_session(cleanup)
    # Close stops a running activation by cancelling it.
    failure = {"stopped": asyncio.CancelledError(), "activation_failed": RuntimeError("sandbox lost")}.get(case)
    execute = (
        AsyncMock(return_value=adapter.ClaudeCodeArtifacts(PARTIAL_REPLY))
        if failure is None
        else AsyncMock(side_effect=failure)
    )
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    body = NeMoGymResponseCreateParamsNonStreaming(input="Question")
    if failure is None:
        await agent()._sandbox_response(state, body, prompt="Question", system=None)
    else:
        with pytest.raises(type(failure)):
            await agent()._sandbox_response(state, body, prompt="Question", system=None)
    gaps = {gap.code: gap.detail for gap in state.observations.gaps}
    assert not {"agent_killed_harness", "harness_killed"} & gaps.keys()
    assert gaps["harness_signals_ignored"] == "stop signals from inside the sandbox, ignored: supervisor 2"


@pytest.mark.asyncio
async def test_a_completed_turn_is_not_labelled_a_kill(monkeypatch):
    # The supervisor died after Claude Code wrote its result: only a turn that failed or has no result is labelled.
    state = killed_session({"return_code": None, "receipt_missing": True}, receipt_missing=True)
    result = json.dumps({"type": "result", "subtype": "success", "is_error": False})
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(f"{PARTIAL_REPLY}\n{result}"))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    response = await agent()._sandbox_response(
        state, NeMoGymResponseCreateParamsNonStreaming(input="Question"), prompt="Question", system=None
    )
    assert response.status == "completed"
    assert not {"agent_killed_harness", "harness_killed"} & {gap.code for gap in state.observations.gaps}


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
        request=seed(), runtime="/runtime", session=SimpleNamespace(session_dir="/tmp/session", sandbox=remote)
    )
    payload = {
        "command": ["/runtime/claude"],
        "cwd": "/app",
        "env": {},
        "settings": {},
        "mcp_config": None,
        "required_mcp_servers": [],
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


def _task_sandbox(task_context, *, copy_code=0):
    """A borrowed task sandbox that holds ``task_context`` as ``/tmp/.nemo-gym/task.json`` and answers the copy of the
    task's skills with exit code ``copy_code``; ``commands`` records every command run in it."""
    commands = []

    async def run(command, **kwargs):
        commands.append(command)
        if "task.json" in command:
            return result(task_context)
        if " cp -RL -- " in command:
            return result(code=copy_code)
        return result()

    remote = SimpleNamespace(
        sandbox_id="sandbox-actual", exec=AsyncMock(side_effect=run), upload=AsyncMock(), start=AsyncMock()
    )
    return remote, commands


async def _seed_in(monkeypatch, remote):
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: object())
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    return await agent(anthropic_base_url="https://model.example")._seed_agent_session_state(seed())


async def _first_activation(monkeypatch, state) -> dict:
    """The payload a first activation of ``state`` hands the runner: the CLI argv, its environment and more."""
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts("", None))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    prompt = "Read the skill and reply with the magic word."
    instance = agent(anthropic_base_url="https://model.example")
    await instance._sandbox_response(
        state, NeMoGymResponseCreateParamsNonStreaming(input=prompt), prompt=prompt, system=None
    )
    return execute.await_args.args[0]


@pytest.mark.asyncio
async def test_a_task_that_declares_skills_gets_them_in_the_cli_skills_folder_and_runs_without_bare(monkeypatch):
    remote, commands = _task_sandbox(json.dumps({"mcp_servers": [], "skills_dir": "/workspace/skills"}))

    state = await _seed_in(monkeypatch, remote)

    config_dir = f"{state.session.session_dir}/config"
    assert state.task_skills == "/workspace/skills"
    (copy,) = [command for command in commands if " cp -RL -- " in command]
    assert f"mkdir -p -- {config_dir}/skills && " in copy
    assert f"cp -RL -- /workspace/skills/. {config_dir}/skills/;" in copy
    payload = await _first_activation(monkeypatch, state)
    # Claude Code finds skills in CLAUDE_CONFIG_DIR/skills, and --bare would hide them from it.
    assert payload["env"]["CLAUDE_CONFIG_DIR"] == config_dir
    assert "--bare" not in payload["command"]


@pytest.mark.asyncio
@pytest.mark.parametrize("task_context", ["", json.dumps({"mcp_servers": [{"name": "search"}], "skills_dir": None})])
async def test_a_task_without_skills_keeps_bare_and_copies_nothing(monkeypatch, task_context):
    remote, commands = _task_sandbox(task_context)

    state = await _seed_in(monkeypatch, remote)

    assert state.task_skills is None
    assert not any(" cp -RL -- " in command for command in commands)
    assert "--bare" in (await _first_activation(monkeypatch, state))["command"]


@pytest.mark.asyncio
async def test_an_owned_sandbox_reads_no_task_context(monkeypatch):
    remote, commands = _task_sandbox(json.dumps({"skills_dir": "/workspace/skills"}))
    monkeypatch.setattr(app, "AsyncSandbox", MagicMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: SimpleNamespace(name="local", aclose=AsyncMock()))
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())

    state = await agent(sandbox_provider="sandbox", sandbox_config={"workdir": "/app"})._seed_agent_session_state(
        seed(borrowed=False)
    )

    assert state.task_skills is None
    assert not any("task.json" in command for command in commands)


@pytest.mark.asyncio
async def test_skills_that_cannot_be_staged_refuse_the_seed_and_release_the_sandbox(monkeypatch):
    remote, _ = _task_sandbox(json.dumps({"skills_dir": "/workspace/skills"}), copy_code=2)
    close = AsyncMock()
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "close", close)

    with pytest.raises(AgentSeedRejectedError, match="Could not stage the task's skills_dir '/workspace/skills'"):
        await _seed_in(monkeypatch, remote)

    close.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_harness_declares_that_it_stages_task_skills():
    instance = agent()

    assert instance.supports_task_skills() is True
    assert (await instance.agent_session_capabilities()).supports_task_skills is True
    # The MCP servers stay with grants: Claude uses native tools only.
    assert instance.supports_task_tool_context() is False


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

    remote = SimpleNamespace(
        sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), disconnect=AsyncMock()
    )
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


def activate_killed_session(monkeypatch, instance):
    """Seed a session on a borrowed sandbox, run its activation, whose launch the provider answers with an OOM kill
    of the sandbox, and close it. Return the kill, the sandbox, and the replies to the activation and the close."""
    kill = sandbox_failure(
        operation="exec", failure_kind=PROVIDER_OOM_KILLED, provider="opensandbox", sandbox_id="borrowed"
    )

    async def execute(command, **kwargs):
        if "exec bash " in command and "process_supervisor.sh" in command:
            raise kill
        return result()

    remote = SimpleNamespace(
        sandbox_id="borrowed", exec=AsyncMock(side_effect=execute), upload=AsyncMock(), disconnect=AsyncMock()
    )
    constructor = MagicMock()
    constructor.connect = AsyncMock(return_value=remote)
    monkeypatch.setattr(app, "AsyncSandbox", constructor)
    monkeypatch.setattr(app, "create_provider", lambda config: SimpleNamespace(name="opensandbox", aclose=AsyncMock()))
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    webapp = instance.setup_webserver()
    instance.setup_exception_middleware(webapp)
    with TestClient(webapp) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        reply = client.post("/ng-rollout/rollout/v1/responses", json={"input": "Fix the code"})
        closed = client.post(
            "/v1/agent_sessions/close", json={"agent_session_id": "session", "episode_id": {"rollout_id": "rollout"}}
        )
        assert closed.status_code == 200, closed.text
    return kill, remote, reply, closed.json()


def test_a_sandbox_killed_at_its_memory_limit_is_a_failed_turn_of_that_kind(monkeypatch):
    """With report_agent_sandbox_oom, the turn of a sandbox that the provider reports killed at its memory limit is
    `failed` with the failure kind provider_oom_killed, which the default `agent_outcome_policy` verifies. The reply
    and the close hold the kill as the sandbox's observation, and the reply holds it as a failure event."""
    kill, remote, reply, closed = activate_killed_session(monkeypatch, agent(report_agent_sandbox_oom=True))

    assert reply.status_code == 200, reply.text
    response = NeMoGymResponse.model_validate(reply.json())
    assert (response.status, response.output, response.usage) == ("failed", [], None)
    outcome = AgentOutcome.model_validate_json(response.metadata[AGENT_OUTCOME_METADATA_KEY])
    assert outcome == AgentOutcome(failure_kind=PROVIDER_OOM_KILLED)
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    observation = SandboxObservation.model_validate_json(response.metadata[NG_AGENT_SANDBOX_OBSERVATION_KEY])
    assert observation == SandboxObservation(
        role="agent",
        provider="opensandbox",
        sandbox_id="borrowed",
        outcome="oom",
        stage="agent",
        failure_id=kill.event_id,
    )
    # The reply carries the kill as an observed failure that it does not select, in the body and in the header.
    for report in (FailureReport.model_validate(reply.json()["failure_report"]), FailureHeader.decode(reply.headers)):
        assert report.failure_id is None
        assert report.events[kill.event_id].failure_kind == PROVIDER_OOM_KILLED
    assert closed["agent_observations"]["records"] == [observation.model_dump(mode="json")]
    assert [gap["code"] for gap in closed["agent_observations"]["gaps"]] == [
        "agent_artifact_unavailable",
        "runtime_info_unavailable",
    ]
    # The dead sandbox is borrowed, so the session only disconnects from it.
    remote.disconnect.assert_awaited_once()


def test_an_unreported_kill_ends_the_turn_with_the_providers_failure(monkeypatch):
    """By default the failure of a sandbox killed at its memory limit ends the activation with that error, and the
    close holds no observation of the kill."""
    kill, remote, reply, closed = activate_killed_session(monkeypatch, agent())

    assert reply.status_code == 500 and reply.json() == repr(kill)
    # The route's own failure is the reply's failure, and the provider's failure is its cause.
    failure = FailureHeader.decode(reply.headers)
    assert failure.events[failure.failure_id].cause_id == kill.event_id
    assert closed["agent_observations"]["records"] == []
    remote.disconnect.assert_awaited_once()
