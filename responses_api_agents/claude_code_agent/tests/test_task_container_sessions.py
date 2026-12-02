# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in sandbox-session settings for running Claude Code as a harness started in the task container."""

import asyncio
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    HARNESS_RUNNER_FILE,
    HARNESS_RUNNER_SCRIPT,
    OutcomeAction,
    agent_outcome_policy,
)
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.trajectory import AgentInvocation
from responses_api_agents.claude_code_agent import app
from responses_api_agents.claude_code_agent import sandbox as adapter
from responses_api_agents.claude_code_agent.system_dependencies import system_dependencies_command
from responses_api_agents.claude_code_agent.tests.test_sandbox import agent, result, seed


RESULT = json.dumps({"type": "result", "subtype": "success", "is_error": False, "usage": {"input_tokens": 1}})


def sandbox_session(runtime_info=None):
    """A sandbox session before its activation."""
    return adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(
            session_dir="/tmp/session",
            workdir="/app",
            cleanup={"timed_out": False, "return_code": 0, "cleanup_confirmed": True},
            artifacts=None,
        ),
        runtime_info=runtime_info,
    )


async def launch(
    monkeypatch,
    instance,
    prompt="Fix the code",
    result=RESULT,
    metadata=None,
    runtime_info=None,
    *,
    state=None,
    transcripts=None,
):
    """Run one sandbox activation with a stubbed execution; return the runner input and response.

    The execution returns ``result`` as the CLI's events and ``transcripts`` as the archive of its native
    transcripts. A ``state`` from ``sandbox_session`` holds the activation's observations afterwards. Without a
    ``state``, the session is built with ``runtime_info``.
    """
    state = state or sandbox_session(runtime_info)
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(result, transcripts))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    body = NeMoGymResponseCreateParamsNonStreaming(input=prompt, metadata=metadata)
    response = await instance._sandbox_response(state, body, prompt=prompt, system=None)
    return execute.await_args.args[0], response


def transcript_archive(record):
    """The archive of native transcripts that a sandbox session collects, with a transcript of one record."""
    transcript = json.dumps(record).encode()
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        info = tarfile.TarInfo("projects/work/session.jsonl")
        info.size = len(transcript)
        archive.addfile(info, io.BytesIO(transcript))
    return archive_bytes.getvalue()


# The record that Claude Code 2.1.312 writes for the prompt into a session's transcript, with the fields that the
# observation extraction reads from it. One record of a session is the smallest transcript from which the extraction
# builds an invocation.
PROMPT_RECORD = {"type": "user", "sessionId": "session", "message": {"role": "user", "content": "Fix the code"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("on_stdin", [False, True])
async def test_instruction_reaches_the_cli_on_stdin_when_configured(monkeypatch, on_stdin):
    instance = agent(anthropic_base_url="https://model.example", instruction_on_stdin=on_stdin)
    payload, response = await launch(monkeypatch, instance, prompt="Fix the 'parser'")
    assert response.status == "completed"
    command = payload["command"]
    assert command[0] == "/runtime/claude"
    if on_stdin:
        # `claude -p` with no instruction argument reads it from stdin.
        assert "--" not in command
        assert not any("parser" in argument for argument in command)
        assert payload["prompt"] == "Fix the 'parser'"
    else:
        assert command[-2:] == ["--", "Fix the 'parser'"]
        assert "prompt" not in payload


def failed_result(**fields):
    """The result event of a turn that Claude Code ended with an error."""
    return json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": "API Error", **fields})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "outcome", "code", "action"),
    [
        (
            {"terminal_reason": "api_error", "api_error_status": 400},
            {"failure_kind": "model_request_error", "status_code": 400},
            "server_error",
            OutcomeAction.VERIFY,
        ),
        (
            {"terminal_reason": "image_error", "api_error_status": 413},
            {"failure_kind": "model_request_error", "status_code": 413},
            "server_error",
            OutcomeAction.VERIFY,
        ),
        (
            {"terminal_reason": "api_error", "api_error_status": 401},
            {"failure_kind": "model_request_error", "status_code": 401},
            "server_error",
            OutcomeAction.FAIL,
        ),
        (
            {"terminal_reason": "api_error", "api_error_status": 429},
            {"failure_kind": "model_request_error", "status_code": 429},
            "rate_limit_exceeded",
            OutcomeAction.RETRY,
        ),
        (
            {"terminal_reason": "api_error", "api_error_status": 503},
            {"failure_kind": "model_request_error", "status_code": 503},
            "server_error",
            OutcomeAction.RETRY,
        ),
        (
            {"terminal_reason": "api_error", "api_error_status": None},
            {"failure_kind": "model_transport_error"},
            "server_error",
            OutcomeAction.RETRY,
        ),
    ],
    ids=["400", "413", "401", "429", "503", "no response"],
)
async def test_failed_model_request_is_reported_with_its_cause(monkeypatch, fields, outcome, code, action):
    instance = agent(anthropic_base_url="https://model.example")
    _, response = await launch(monkeypatch, instance, result=failed_result(**fields))
    assert response.status == "failed"
    assert json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY]) == outcome
    assert (response.error.code, response.error.message) == (code, "API Error")
    assert agent_outcome_policy(response) == action


# The result event of a turn in which every reply stopped at the per-call output cap. Claude Code 2.1.312 wrote it
# after four replies with the stop reason `max_tokens`: the first one and three that answered its request to resume.
OUTPUT_LIMIT_RESULT = failed_result(
    terminal_reason="api_error",
    api_error_status=None,
    api_error="max_output_tokens",
    result=(
        "API Error: Claude's response exceeded the 32000 output token maximum. To configure this behavior, set the "
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable."
    ),
)


@pytest.mark.asyncio
async def test_turn_that_ended_at_the_output_cap_is_incomplete(monkeypatch):
    instance = agent(anthropic_base_url="https://model.example")
    state = sandbox_session()
    transcripts = transcript_archive(PROMPT_RECORD)
    _, response = await launch(monkeypatch, instance, result=OUTPUT_LIMIT_RESULT, state=state, transcripts=transcripts)
    assert response.status == "incomplete"
    assert response.incomplete_details.reason == "max_output_tokens"
    assert response.error is None and AGENT_OUTCOME_METADATA_KEY not in response.metadata
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    # Every request of that turn got a response, so the turn is no transport error.
    _, metadata = app.parse_stream_json(OUTPUT_LIMIT_RESULT)
    assert instance.classify_outcome(metadata).failure_kind == "unknown"
    # The invocation that the observation extraction builds from the transcript states the same ending.
    invocation = next(record for record in state.observations.records if isinstance(record, AgentInvocation))
    assert (invocation.status, invocation.error_type) == ("incomplete", "max_output_tokens")


@pytest.mark.asyncio
async def test_turn_that_did_not_fail_states_no_error_of_a_model_request(monkeypatch):
    """A result that ends a turn at the limit on turns can still state the status of a failed model request."""
    result = failed_result(subtype="error_max_turns", terminal_reason="max_turns", api_error_status=503)
    instance = agent(anthropic_base_url="https://model.example")
    _, response = await launch(monkeypatch, instance, result=result)
    assert response.status == "incomplete"
    assert response.error is None and AGENT_OUTCOME_METADATA_KEY not in (response.metadata or {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        failed_result(terminal_reason="completed"),
        json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True}),
    ],
    ids=["an error result", "an error during execution"],
)
async def test_turn_that_failed_otherwise_states_no_cause(monkeypatch, result):
    instance = agent(anthropic_base_url="https://model.example")
    _, response = await launch(monkeypatch, instance, result=result)
    assert response.status == "failed"
    assert AGENT_OUTCOME_METADATA_KEY not in response.metadata and response.error is None
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY


@pytest.mark.asyncio
@pytest.mark.parametrize(("requested", "enforced"), [(None, "7200.0"), ("90", "90.0"), ("86400", "7200.0")])
async def test_response_states_the_enforced_timeout_the_version_and_the_runner(monkeypatch, requested, enforced):
    instance = agent(anthropic_base_url="https://model.example", timeout=7200)
    metadata = {"agent_timeout_sec": requested} if requested else None
    runner = adapter.HarnessProcessInfo(hostname="worker", pid=7)

    _, response = await launch(monkeypatch, instance, metadata=metadata, runtime_info=runner)

    assert response.metadata == {
        "harness_execution": "sandbox",
        "harness_hostname": "worker",
        "harness_pid": "7",
        "claude_code_version": instance.config.claude_code_version,
        "agent_timeout_sec": enforced,
    }


def run_runner(tmp_path, prompt=None):
    """Stage a stub CLI through stage_activation and run it with the shared bash runner, as the sandbox does."""

    async def upload(source, target):
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    shutil.copyfile(HARNESS_RUNNER_SCRIPT, tmp_path / HARNESS_RUNNER_FILE)
    child = tmp_path / "child.py"
    child.write_text("import json,sys; print(json.dumps({'stdin': sys.stdin.read()}))")
    state = adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        session=SimpleNamespace(session_dir=str(tmp_path), sandbox=SimpleNamespace(upload=upload)),
    )
    payload = {
        "command": [sys.executable, str(child)],
        "cwd": str(tmp_path),
        "env": {},
        "settings": {},
        "mcp_config": None,
        "skills_path": None,
    }
    if prompt is not None:
        payload["prompt"] = prompt
    command = asyncio.run(state.stage_activation(payload)).argv
    completed = subprocess.run(command, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    return json.loads((tmp_path / "events.jsonl").read_text())["stdin"]


def test_runner_passes_the_prompt_on_stdin(tmp_path):
    assert run_runner(tmp_path, prompt="line one\nline two\n") == "line one\nline two\n"


def test_runner_stdin_is_empty_without_a_prompt(tmp_path):
    assert run_runner(tmp_path) == ""
    assert not (tmp_path / "prompt.txt").exists()


def test_stdin_setting_is_off_by_default():
    assert (
        app.ClaudeCodeAgentConfig(name="claude", host="h", port=1, entrypoint="app.py").instruction_on_stdin is False
    )


@pytest.mark.asyncio
async def test_effort_output_cap_and_client_env_reach_the_sandbox_launch(monkeypatch):
    instance = agent(
        anthropic_base_url="https://model.example",
        reasoning_effort="max",
        max_output_tokens=128000,
        extra_env={"API_TIMEOUT_MS": 3600000, "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "1000000"},
    )
    payload, _ = await launch(monkeypatch, instance)
    command = payload["command"]
    assert command[command.index("--effort") + 1] == "max"
    env = payload["env"]
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "128000"
    # YAML integers become strings, as the CLI's environment needs.
    assert (env["API_TIMEOUT_MS"], env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"]) == ("3600000", "1000000")
    assert env["ANTHROPIC_BASE_URL"] == "https://model.example"


@pytest.mark.asyncio
async def test_no_effort_output_cap_or_client_env_by_default(monkeypatch):
    payload, _ = await launch(monkeypatch, agent(anthropic_base_url="https://model.example"))
    assert "--effort" not in payload["command"]
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS" not in payload["env"]
    assert "API_TIMEOUT_MS" not in payload["env"]


def test_local_launch_uses_the_same_client_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "ensure_claude_code", lambda version: None)
    monkeypatch.setattr(app.Path, "home", lambda: tmp_path)
    captured = {}

    class Process:
        returncode = 0

        async def communicate(self):
            return RESULT.encode() + b"\n", b""

    async def spawn(*command, **kwargs):
        captured.update(command=list(command), env=kwargs["env"])
        return Process()

    monkeypatch.setattr(app.asyncio, "create_subprocess_exec", spawn)
    instance = agent(reasoning_effort="high", max_output_tokens=64000, extra_env={"API_TIMEOUT_MS": "60000"})
    asyncio.run(instance._run_claude_code("hello"))
    assert captured["command"][captured["command"].index("--effort") + 1] == "high"
    assert (captured["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], captured["env"]["API_TIMEOUT_MS"]) == ("64000", "60000")


@pytest.mark.parametrize(
    "name",
    [
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
        "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS",
    ],
)
def test_extra_env_cannot_replace_what_the_agent_sets(name):
    with pytest.raises(ValidationError, match=f"extra_env cannot set {name}"):
        app.ClaudeCodeAgentConfig(name="claude", host="h", port=1, entrypoint="app.py", extra_env={name: "x"})


def test_output_cap_must_be_positive():
    with pytest.raises(ValidationError):
        app.ClaudeCodeAgentConfig(name="claude", host="h", port=1, entrypoint="app.py", max_output_tokens=0)


@pytest.mark.asyncio
async def test_root_workdir_is_accepted_when_allowed(monkeypatch):
    # Task images without a WORKDIR start in "/": the runtime and session files stay under /tmp.
    remote = SimpleNamespace(sandbox_id="sandbox-actual", exec=AsyncMock(return_value=result()), upload=AsyncMock())
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: object())
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    state = await agent(allow_root_workdir=True)._seed_agent_session_state(seed(workdir="/"))
    assert state.session.workdir == "/"
    assert state.session.session_dir.startswith("/tmp/nemo-gym-claude-sessions/")
    assert "\ntest -d / && " in remote.exec.await_args_list[0].args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("workdir", ["/tmp", "/tmp/nemo-gym-claude-runtime-2.1.108", "/app/../tmp"])
async def test_root_workdir_setting_still_rejects_adapter_storage(monkeypatch, workdir):
    connector = AsyncMock()
    monkeypatch.setattr(app.AsyncSandbox, "connect", connector)
    with pytest.raises(HTTPException, match="separate from runtime/session storage"):
        await agent(allow_root_workdir=True)._seed_agent_session_state(seed(workdir=workdir))
    connector.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("exit_code", [0, 100])
async def test_harbor_dependency_step_runs_first_and_a_failed_install_fails_setup(monkeypatch, enabled, exit_code):
    script = system_dependencies_command()

    async def run(command, **kwargs):
        return result(code=exit_code) if command == script else result()

    remote = SimpleNamespace(sandbox_id="sandbox-actual", exec=AsyncMock(side_effect=run), upload=AsyncMock())
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: object())
    install = AsyncMock()
    monkeypatch.setattr(app, "install_sandbox_runtime", install)
    close = AsyncMock()
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "close", close)
    instance = agent(harbor_system_dependencies=enabled, system_dependencies_timeout_seconds=900)
    failed = enabled and exit_code != 0
    if failed:
        # As in Harbor, the task never runs without the tools the step guarantees: setup fails, the session is
        # released, and the episode is retried.
        with pytest.raises(RuntimeError, match=r"system dependency step failed \(exit=100, error=None\)"):
            await instance._seed_agent_session_state(seed())
    else:
        await instance._seed_agent_session_state(seed())
    assert close.await_count == int(failed)
    calls = remote.exec.await_args_list
    if enabled:
        # Before the session directory and the Claude Code install, with its own time limit.
        assert calls[0].args[0] == script
        assert calls[0].kwargs["timeout_s"] == 900
    else:
        assert all(call.args[0] != script for call in calls)
    assert install.await_count == int(not failed)
