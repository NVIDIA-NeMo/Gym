# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
import math
import shlex
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.agents import (
    AgentCloseSessionRequest,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    is_harness_termination_failure,
    parse_cleanup_receipt,
    raises_agent_failure,
)
from nemo_gym.client import ServerClient
from nemo_gym.core import (
    EpisodeId,
    FailureHeader,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NgFailureEvent,
    RequestFailureLog,
    TaskId,
    rebuild_failure,
)
from nemo_gym.data.tasks.harbor import load_task, materialize_task
from nemo_gym.sandbox import SandboxExecResult
from responses_api_agents.openclaw_agent import sandbox as openclaw_sandbox
from responses_api_agents.openclaw_agent.app import (
    OpenClawAgent,
    OpenClawAgentConfig,
    _runtime_matches,
    _sandbox_prepare_command,
    _unique_usage_messages,
)
from responses_api_agents.openclaw_agent.sandbox_runtime import ExecToolUnavailableError


def seed(*, session_id: str | None = None) -> AgentSeedSessionRequest:
    return AgentSeedSessionRequest(
        agent_session_id=session_id or f"openclaw-{uuid4().hex}",
        episode_id=EpisodeId(rollout_id="openclaw-smoke", attempt=2),
        task_id=TaskId(taskset="swe-pro", task_id="task"),
        sandbox_access={
            "connection": {
                "kind": "direct",
                "provider_config_ref": "sandbox",
                "descriptor": {"sandbox_id": "resources-owned"},
            },
            "workdir": "/app",
        },
    )


def events(*, stop_reason="stop") -> str:
    return "\n".join(
        json.dumps(event)
        for i, event in enumerate(
            [
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "responseId": "call-1",
                        "content": [
                            {"type": "thinking", "thinking": "Inspect the repository"},
                            {"type": "toolCall", "id": "tool-1", "name": "bash", "arguments": {"command": "pwd"}},
                        ],
                        "usage": {"input": 10, "output": 3, "cacheRead": 2},
                        "stopReason": "toolUse",
                    },
                },
                {
                    "type": "message",
                    "message": {
                        "role": "toolResult",
                        "toolCallId": "tool-1",
                        "toolName": "bash",
                        "content": [{"type": "text", "text": "/app"}],
                    },
                },
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "responseId": "call-2",
                        "content": [{"type": "text", "text": "Fixed"}],
                        "usage": {"input": 5, "output": 2},
                        "stopReason": stop_reason,
                        "errorMessage": "model error" if stop_reason == "error" else None,
                    },
                },
                {"type": "agent_end", "messages": [{"role": "assistant", "stopReason": stop_reason}]},
            ]
        )
    )


def staged(sandbox) -> dict:
    """The harness runner's PARAMS as bash reads them, with the staged prompt."""
    script = (
        'source "$1"; printf "%s\\0" "$cwd" "$stdin" "$stdout" "$stderr" "${#command[@]}" "${command[@]}" "${env[@]}"'
    )
    params = sandbox.files[f"{sandbox.directory}/params.sh"]
    with tempfile.NamedTemporaryFile("w", suffix=".sh") as file:
        file.write(params)
        file.flush()
        values = subprocess.run(
            ["bash", "-c", script, "_", file.name], capture_output=True, text=True, check=True
        ).stdout.split("\0")[:-1]
    cwd, stdin, stdout, stderr, count, rest = *values[:4], int(values[4]), values[5:]
    return {
        "prompt": sandbox.files[f"{sandbox.directory}/prompt.txt"],
        "cwd": cwd,
        "stdin": stdin,
        "stdout": stdout,
        "stderr": stderr,
        "command": rest[:count],
        "env": dict(item.split("=", 1) for item in rest[count:]),
    }


class Sandbox:
    def __init__(self):
        self.files = {}
        self.result = {
            "return_code": 0,
            "timed_out": False,
            "cleanup_confirmed": True,
            "error": None,
        }
        self.runtime_info = {"hostname": "task-container", "pid": 123}
        self.events = events()
        self.stderr = "model error"
        self.stdout = ""
        self.blocked = False
        self.started = asyncio.Event()
        self.exited = asyncio.Event()
        self.exec = AsyncMock(
            side_effect=self.run_exec,
            return_value=SimpleNamespace(error_type=None, return_code=0, stdout="", stderr=""),
        )
        self.stop = AsyncMock()
        self.disconnect = AsyncMock()
        self.launch = AsyncMock(side_effect=self.create)
        self.request_stop = AsyncMock(side_effect=self.signal)

    @property
    def pty(self):
        raise AssertionError("This provider supports exec only; no PTY API")

    async def run_exec(self, command, **kwargs):
        if command.startswith("test -f ") and command.endswith(" || echo missing"):
            path = f"{kwargs['cwd']}/{shlex.split(command)[2]}"
            return SandboxExecResult(stdout="" if path in self.files else "missing\n", stderr="", return_code=0)
        if "--receipt" in command and "process_supervisor.sh" in command:
            return await self.launch(command=command, **kwargs)
        if "stop.request" in command:
            await self.request_stop()
        return self.exec.return_value

    async def upload(self, source, destination):
        self.files[destination] = Path(source).read_text()

    async def download(self, source, destination):
        Path(destination).write_text(self.files[source])

    async def create(self, **kwargs):
        self.directory = next(path for path in self.files if path.endswith("/params.sh")).rsplit("/", 1)[0]
        assert staged(self)["cwd"] == getattr(self, "expected_workdir", "/app")
        assert kwargs["cwd"] == getattr(self, "expected_workdir", "/app")
        assert f"{self.directory}/harness_runner.sh {self.directory}/params.sh" in kwargs["command"]
        self.started.set()
        if not self.blocked:
            self.exited.set()
        await self.wait_exit()
        return SimpleNamespace(error_type=None, return_code=0, stdout="", stderr="")

    async def signal(self):
        if hasattr(self, "directory"):
            self.result["timed_out"] = True
            self.exited.set()
            await asyncio.sleep(0)

    async def wait_exit(self):
        await self.exited.wait()
        self.files[f"{self.directory}/cleanup.json"] = json.dumps(self.result)
        self.files[f"{self.directory}/runtime.json"] = json.dumps(self.runtime_info)
        self.files[f"{self.directory}/stdout.log"] = self.stdout
        self.files[f"{self.directory}/stderr.log"] = self.stderr
        config = json.loads(self.files.get(f"{self.directory}/home/.openclaw/openclaw.json", "{}"))
        plugin = f"{self.directory}/provider_plugin"
        plugins = config.get("plugins", {})
        if (
            f"{plugin}/index.mjs" in self.files
            and f"{plugin}/openclaw.plugin.json" in self.files
            and plugins.get("enabled")
            and plugin in plugins.get("load", {}).get("paths", [])
            and "nemo-gym" in plugins.get("allow", [])
        ):
            # What index.mjs writes when OpenClaw resolves the nemo provider's replay policy.
            self.files[f"{plugin}/policy.ready"] = "nemo-gym-replay-v1\n"
        session_id = self.directory.rsplit("/", 1)[-1]
        self.files[f"{self.directory}/home/.openclaw/agents/main/sessions/{session_id}.jsonl"] = self.events
        return 0


@pytest.fixture
def setup():
    sandbox = Sandbox()
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = OmegaConf.create(
        {"policy": {"responses_api_models": {"openai_model": {"host": "model.example", "port": 9000}}}}
    )
    client._build_server_base_url.return_value = "http://model.example:9000"
    config = OpenClawAgentConfig(
        name="openclaw",
        host="localhost",
        port=8001,
        entrypoint="app.py",
        num_workers=1,
        model_server={"type": "responses_api_models", "name": "policy"},
        model="test-model",
        openclaw_version="2026.6.11",
        session_close_timeout_seconds=1,
    )
    module = "responses_api_agents.openclaw_agent.app"
    with (
        patch(
            f"{module}.ensure_openclaw", side_effect=AssertionError("sandbox sessions must not install host OpenClaw")
        ),
        patch(f"{module}.resolve_provider_config"),
        patch(f"{module}.get_global_config_dict", return_value={}),
        patch(f"{module}.create_provider"),
        patch(f"{module}.AsyncSandbox.connect", AsyncMock(return_value=sandbox)),
    ):
        agent = OpenClawAgent(config=config, server_client=client)
        yield agent, sandbox


@pytest.mark.parametrize("stage", ["prepare", "install"])
@pytest.mark.parametrize("error_type", ["timeout", "sandbox"])
@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize(
    ("stdout", "stderr"),
    [("bootstrap output", "provider failed"), (None, "provider failed"), ("bootstrap output", None), (None, None)],
)
async def test_provider_error_type_blocks_setup_even_with_zero_exit(setup, stage, error_type, owned, stdout, stderr):
    agent, sandbox = setup
    request = Request({"type": "http", "session": {}})
    body = seed()
    if owned:
        agent.config.sandbox_provider = "sandbox"
        agent.config.sandbox_config = {"image": "test-image", "workdir": "/app"}
        body = body.model_copy(update={"sandbox_access": None})
        sandbox.start = AsyncMock()
    ok = SimpleNamespace(return_code=0, error_type=None, stdout="", stderr="")
    error = SandboxExecResult(return_code=0, error_type=error_type, stdout=stdout, stderr=stderr)
    sandbox.exec.side_effect = ([ok] if owned else []) + ([error, ok] if stage == "prepare" else [ok, error, ok])
    with patch("responses_api_agents.openclaw_agent.app.AsyncSandbox", return_value=sandbox) as sandbox_class:
        sandbox_class.connect = AsyncMock(return_value=sandbox)
        with pytest.raises(RuntimeError, match=f"error={error_type}") as failed:
            await agent.seed_agent_session(request, body)
    assert "exit 0" in str(failed.value)
    if stdout is not None:
        assert stdout in str(failed.value)
    if stderr is not None:
        assert stderr in str(failed.value)
    assert not request.session
    sandbox.launch.assert_not_awaited()
    if owned:
        sandbox.start.assert_awaited_once()
        sandbox.stop.assert_awaited_once()
    else:
        sandbox.disconnect.assert_awaited_once()
        sandbox.stop.assert_not_awaited()
    assert not any(record.state is not None for record in agent._session_records.values())


def close_body(session_id):
    return {"agent_session_id": session_id, "episode_id": seed().episode_id.model_dump()}


@pytest.mark.parametrize("model_timeout_seconds", [600, 1200])
@pytest.mark.parametrize("token_capture", [False, True])
def test_http_sandbox_flow_runs_openclaw_in_borrowed_sandbox(setup, model_timeout_seconds, token_capture):
    agent, sandbox = setup
    agent.config.model_timeout_seconds = model_timeout_seconds
    agent.server_client.global_config_dict["token_id_capture"] = {"enabled": token_capture, "all_agents": True}
    capture_suffix = "/training-token-capture" if token_capture else ""
    with patch.object(agent, "_run_openclaw", AsyncMock(side_effect=AssertionError("host OpenClaw must not run"))):
        with TestClient(agent.setup_webserver()) as client:
            created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
            assert created.status_code == 200, created.text
            session_id = created.json()["agent_session_id"]
            directory = agent._session_records[session_id].state.session.session_dir
            installer = f"{directory}/install_openclaw_runtime.sh"
            assert installer in sandbox.files
            assert agent.config.resources_server is None
            assert not sandbox.launch.called
            assert not any(path.startswith("/app/") for path in sandbox.files)
            install_call = sandbox.exec.await_args_list[1]
            assert install_call.args[0] == (
                f"bash {installer} /tmp/nemo-gym-openclaw-node-24.22.3-2026.6.11 2026.6.11"
            )
            assert install_call.kwargs["timeout_s"] == agent.config.sandbox_install_timeout_seconds
            for name in ("index.mjs", "openclaw.plugin.json"):
                source = Path(__file__).parents[1] / "provider_plugin" / name
                assert sandbox.files[f"{directory}/provider_plugin/{name}"] == source.read_text()
            started = monotonic()
            result = client.post(
                f"/ng-rollout/openclaw-smoke-a2{capture_suffix}/v1/responses", json={"input": "Fix the code"}
            )
            elapsed = monotonic() - started
            assert result.status_code == 200, result.text
            body = result.json()
            assert body["status"] == "completed"
            assert [item["type"] for item in body["output"]] == [
                "reasoning",
                "function_call",
                "function_call_output",
                "message",
            ]
            assert body["usage"]["total_tokens"] == 22
            assert body["usage"]["input_tokens_details"]["cached_tokens"] is None
            assert body["usage"]["output_tokens_details"]["reasoning_tokens"] is None
            assert body["metadata"]["harness_execution"] == "sandbox"
            assert "_ng_agent_observations" not in body
            payload = staged(sandbox)
            assert payload["prompt"] == "Fix the code"
            assert payload["command"][0].endswith("/node/bin/node")
            supervisor = shlex.split(sandbox.launch.await_args.kwargs["command"])
            remaining = float(supervisor[supervisor.index("--timeout") + 1])
            assert 0 < remaining <= 900
            assert remaining >= 900 - elapsed
            assert "timeout" not in payload
            assert "PATH" not in payload["env"]
            assert payload["env"]["OPENCLAW_NO_RESPAWN"] == "1"
            assert "HOME" not in payload["env"]
            assert not any(key.startswith("XDG_") for key in payload["env"])
            models = json.loads(sandbox.files[f"{sandbox.directory}/home/.openclaw/openclaw.json"])
            assert models["agents"]["defaults"]["workspace"] == "/app"
            assert models["models"]["providers"]["nemo"]["timeoutSeconds"] == model_timeout_seconds
            assert models["models"]["providers"]["nemo"]["models"][0]["compat"] == {
                "supportsUsageInStreaming": True,
                "requiresReasoningContentOnAssistantMessages": True,
            }
            assert (
                models["models"]["providers"]["nemo"]["baseUrl"]
                == f"http://model.example:9000/ng-rollout/openclaw-smoke-a2{capture_suffix}/v1"
            )
            assert models["plugins"] == {
                "enabled": True,
                "allow": ["nemo-gym"],
                "load": {"paths": [f"{directory}/provider_plugin"]},
                "entries": {
                    "nemo-gym": {"enabled": True},
                    "memory-core": {"config": {"dreaming": {"enabled": False}}},
                },
            }
            closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
            assert closed.status_code == 200, closed.text
            observations = closed.json()["agent_observations"]
            assert observations["source"] == "openclaw"
            assert "no_sandbox_runtime" not in [gap["code"] for gap in observations["gaps"]]
            # Interrupted auxiliary calls need not persist a compaction event,
            # so a plain transcript cannot establish full usage coverage either.
            assert "auxiliary_model_usage_unavailable" in [gap["code"] for gap in observations["gaps"]]
            assert len(observations["records"][0]["model_calls"]) == 2
    assert all(record.state is None for record in agent._session_records.values())
    assert agent._local_setup_task is None
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()
    agent.server_client.post.assert_not_called()


def test_sandbox_respects_explicit_reasoning_replay_setting(setup):
    agent, sandbox = setup
    agent.config.model_compat = {"requiresReasoningContentOnAssistantMessages": False}
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        config = json.loads(sandbox.files[f"{sandbox.directory}/home/.openclaw/openclaw.json"])
        model = config["models"]["providers"]["nemo"]["models"][0]
        assert model["compat"]["requiresReasoningContentOnAssistantMessages"] is False
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200, closed.text


async def test_session_preparation_creates_every_seed_upload_parent(setup, tmp_path):
    """Preparation runs as the sandbox user; a provider's upload may create a missing parent as root."""
    agent, sandbox = setup
    body = seed()
    await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    session_dir = agent._session_records[body.agent_session_id].state.session.session_dir
    uploads = [path.removeprefix(f"{session_dir}/") for path in sandbox.files if path.startswith(f"{session_dir}/")]
    assert "provider_plugin/index.mjs" in uploads
    directory = tmp_path / "sessions" / "session"
    task = tmp_path / "task"
    task.mkdir()
    prepared = subprocess.run(
        ["/bin/sh", "-c", _sandbox_prepare_command(str(task), str(directory), str(tmp_path / "runtime"))],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )
    assert prepared.returncode == 0, prepared.stderr
    assert [name for name in uploads if not (directory / name).parent.is_dir()] == []


def test_direct_run_without_resources_rejected_before_execution(setup):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/run", json={"responses_create_params": {"input": "task"}})
    assert response.status_code == 422
    assert "use EnvironmentServer /run" in response.json()["detail"]
    sandbox.exec.assert_not_awaited()
    agent.server_client.post.assert_not_called()


@pytest.mark.parametrize("option", ["no-sandbox", "required-tool", "no-model", "unpinned"])
def test_unsupported_seed_rejected_before_connection(setup, option):
    agent, sandbox = setup
    body = seed().model_dump(mode="json")
    if option == "no-sandbox":
        body["sandbox_access"] = None
    elif option == "no-model":
        agent.config.model_server = None
    elif option == "unpinned":
        agent.config.openclaw_version = "latest"
    else:
        body["tool_accesses"] = [
            {"kind": "direct_http", "name": "tools", "base_url": "http://resources", "required": True}
        ]
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=body).status_code == 422
    sandbox.exec.assert_not_awaited()


def test_several_workers_seed_sessions(setup):
    """Session routing sends a session's later requests to the worker that seeded it."""
    agent, sandbox = setup
    agent.config.num_workers = 2
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        assert created.json()["agent_session_id"] in agent._session_records


@pytest.mark.parametrize(("context_window", "max_output_tokens"), [(None, 32768), (32768, 32768)])
def test_configured_max_output_tokens_reaches_sandbox_model_entry(setup, context_window, max_output_tokens):
    agent, sandbox = setup
    agent.config.context_window = context_window
    agent.config.max_output_tokens = max_output_tokens
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        result = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        config = json.loads(sandbox.files[f"{sandbox.directory}/home/.openclaw/openclaw.json"])
        entry = config["models"]["providers"]["nemo"]["models"][0]
        assert entry["maxTokens"] == max_output_tokens
        assert entry.get("contextWindow") == context_window
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()


@pytest.mark.parametrize(
    "limits",
    [{"max_output_tokens": 0}, {"max_output_tokens": -1}, {"context_window": 1000, "max_output_tokens": 1001}],
)
def test_invalid_max_output_tokens_rejected_before_connection(setup, limits):
    agent, sandbox = setup
    for name, value in limits.items():
        setattr(agent.config, name, value)
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert response.status_code == 422
    assert "max_output_tokens" in response.json()["detail"]
    sandbox.exec.assert_not_awaited()


def test_cookie_identity_and_single_activation(setup):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        assert client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).status_code == 409
        assert client.post("/v1/responses", json={"input": "task"}).status_code == 409
        assert client.post("/ng-rollout/wrong-a2/v1/responses", json={"input": "task"}).status_code == 409
        bad = close_body(session_id)
        bad["episode_id"]["attempt"] = 99
        assert client.post("/v1/agent_sessions/close", json=bad).status_code == 409
        first = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        retry = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert first.status_code == retry.status_code == 200
        assert first.json() == retry.json()
        assert (
            client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "different"}).status_code == 409
        )
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    sandbox.launch.assert_awaited_once()


@pytest.mark.parametrize("reason", ["error", "aborted", "length"])
def test_failed_or_partial_openclaw_output_is_preserved(setup, reason):
    agent, sandbox = setup
    sandbox.events = events(stop_reason=reason)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        path = "/ng-rollout/openclaw-smoke-a2/v1/responses"
        result = client.post(path, json={"input": "task"})
        if reason in {"length", "error"}:
            assert result.status_code == 200
            assert result.json()["status"] == ("incomplete" if reason == "length" else "failed")
            if reason == "length":
                # A reply that stopped at its output-token limit names that limit on the incomplete response.
                assert json.loads(result.json()["metadata"]["ng_agent_outcome"]) == {
                    "failure_kind": "model_output_limit"
                }
            if reason == "error":
                assert json.loads(result.json()["metadata"]["ng_agent_outcome"]) == {"failure_kind": "unknown"}
            assert result.json()["output"][-1]["content"][0]["text"] == "Fixed"
        else:
            assert result.status_code == 502
            assert "model" in result.json()["detail"]
            retry = client.post(path, json={"input": "task"})
            assert retry.status_code == 502
            assert retry.json() == result.json()
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200
        invocation = closed.json()["agent_observations"]["records"][0]
        assert invocation["status"] == ("incomplete" if reason == "length" else "failed")
        assert invocation["conversation"][-1]["content"][0]["text"] == "Fixed"
    sandbox.launch.assert_awaited_once()


@pytest.mark.parametrize(
    "override",
    [
        {"temperature": 0.2},
        {"max_output_tokens": 123},
        {"top_k": 3},
        {"input": ""},
        {"top_p": 0.9},
        {"tools": [{"type": "function", "name": "foo"}]},
        {"input": [{"role": "assistant", "content": "old turn"}]},
    ],
)
def test_unsupported_request_is_not_silently_ignored(setup, override):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task", **override})
        assert result.status_code == 422, result.text
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    sandbox.launch.assert_not_awaited()


def test_rejected_request_does_not_consume_activation(setup):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).raise_for_status()
        path = "/ng-rollout/openclaw-smoke-a2/v1/responses"
        assert client.post(path, json={"input": "task", "temperature": 0.2}).status_code == 422
        sandbox.launch.assert_not_awaited()
        accepted = client.post(path, json={"input": "task"})
        assert accepted.status_code == 200, accepted.text
        assert client.post(path, json={"input": "task"}).json() == accepted.json()
    sandbox.launch.assert_awaited_once()


def test_request_allowlist_rejects_future_fields_but_accepts_defaults(setup):
    class ExtendedRequest(NeMoGymResponseCreateParamsNonStreaming):
        future_control: str | None = None

    agent, sandbox = setup
    assert agent._sandbox_input(ExtendedRequest(input="task", stream=False, background=False)) == ("task", "", [])
    with pytest.raises(HTTPException, match="future_control") as error:
        agent._sandbox_input(ExtendedRequest(input="task", future_control="unsupported"))
    assert error.value.status_code == 422
    with pytest.raises(HTTPException, match="metadata"):
        agent._sandbox_input(ExtendedRequest(input="task", metadata={"ignored": "value"}))
    sandbox.launch.assert_not_awaited()


@pytest.mark.parametrize(
    "metadata,hint",
    [
        ({"extra_body": json.dumps({"seed": 1})}, "request field metadata"),
        ({"chat_template_kwargs": json.dumps({"enable_thinking": True})}, "Gym model server"),
    ],
)
def test_metadata_rejection_preserves_activation_and_configuration_hint(setup, metadata, hint):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        path = "/ng-rollout/openclaw-smoke-a2/v1/responses"
        rejected = client.post(path, json={"input": "task", "metadata": metadata})
        assert rejected.status_code == 422
        assert hint in rejected.json()["detail"]
        sandbox.launch.assert_not_awaited()
        client.post(path, json={"input": "task"}).raise_for_status()
        sandbox.launch.assert_awaited_once()
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()


def test_no_session_keeps_existing_local_path(setup):
    agent, sandbox = setup
    with patch.object(agent, "_create_response", AsyncMock(side_effect=RuntimeError("legacy path reached"))) as legacy:
        with TestClient(agent.setup_webserver()) as client:
            with raises_agent_failure(RuntimeError, match="legacy path reached"):
                client.post("/v1/responses", json={"input": "task"})
        legacy.assert_awaited_once()
    sandbox.launch.assert_not_awaited()


@pytest.mark.parametrize("path", ["/v1/responses", "/ng-rollout/local-smoke/v1/responses"])
def test_default_config_unseeded_responses_run_local_cli(setup, path: str) -> None:
    agent, sandbox = setup
    config = OmegaConf.load(Path(__file__).parents[1] / "configs/openclaw_agent.yaml")
    config.policy_model_name = "local-model"
    agent.config = OpenClawAgentConfig.model_validate(
        OmegaConf.to_container(config.openclaw_agent.responses_api_agents.openclaw_agent, resolve=True)
        | {"host": "localhost", "port": 8001, "name": "openclaw"}
    )
    assert agent.config.resources_server is None
    assert agent.config.sandbox_provider is None
    message = NeMoGymResponseOutputMessage(
        id="msg-local",
        role="assistant",
        type="message",
        status="completed",
        content=[{"type": "output_text", "text": "local result", "annotations": []}],
    )
    with (
        patch.object(
            agent,
            "_run_openclaw",
            AsyncMock(
                return_value=(
                    [message],
                    {"input_tokens": 3, "output_tokens": 2},
                    "local-model",
                )
            ),
        ) as local,
        patch("responses_api_agents.openclaw_agent.app.create_provider") as provider,
        TestClient(agent.setup_webserver()) as client,
    ):
        response = client.post(path, json={"input": "task", "temperature": 0.7})
    assert response.status_code == 200, response.text
    assert response.json()["output"][0]["content"][0]["text"] == "local result"
    assert response.json()["usage"]["total_tokens"] == 5
    local.assert_awaited_once()
    assert local.call_args.args == ("task", "")
    assert local.call_args.kwargs["rollout_id"] == ("local-smoke" if "ng-rollout" in path else None)
    provider.assert_not_called()
    sandbox.launch.assert_not_awaited()


async def activate(agent, sandbox):
    request = Request(
        {"type": "http", "headers": [], "session": {}, "path_params": {"rollout_id": "openclaw-smoke-a2"}}
    )
    seeded = await agent.seed_agent_session(request, seed())
    task = asyncio.create_task(agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task")))
    await asyncio.wait_for(sandbox.started.wait(), 2)
    return request, seeded.agent_session_id, task


async def test_close_cancels_active_openclaw_before_detaching(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    request, session_id, task = await activate(agent, sandbox)
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    with pytest.raises(asyncio.CancelledError):
        await task
    sandbox.request_stop.assert_awaited_once()
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


async def test_disconnected_waiter_and_identical_retry_share_one_activation(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    request, session_id, waiter = await activate(agent, sandbox)
    retry = asyncio.create_task(agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task")))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    state = agent._session_records[session_id].state
    assert not state.task.done()
    sandbox.request_stop.assert_not_awaited()
    with pytest.raises(HTTPException, match="retry the same request"):
        await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="different task"))
    sandbox.exited.set()
    response = await asyncio.wait_for(retry, 2)
    original = response.model_copy(deep=True)
    response.output.clear()
    replay = await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
    assert replay == original
    sandbox.launch.assert_awaited_once()
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


@pytest.mark.parametrize("stop_reason", ["stop", "aborted"])
def test_wall_limit_returns_gradable_partial_output(setup, stop_reason):
    agent, sandbox = setup
    sandbox.result.update(timed_out=True, return_code=-15)
    sandbox.events = events(stop_reason=stop_reason)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200
        assert response.json()["status"] == "incomplete"
        assert json.loads(response.json()["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_timeout"}
        assert response.json()["output"][-1]["content"][0]["text"] == "Fixed"
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


@pytest.mark.parametrize("stop_reason", ["stop", "length", "aborted", "error"])
@pytest.mark.parametrize("failure", ["runner", "exit"])
def test_runtime_failures_cannot_become_successful_responses(setup, failure, stop_reason):
    agent, sandbox = setup
    sandbox.result.update(error="runner failed" if failure == "runner" else None, return_code=1)
    sandbox.events = events(stop_reason=stop_reason)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 502
        expected = (
            "runner failed"
            if failure == "runner"
            else "model error"
            if stop_reason == "error"
            else "aborted"
            if stop_reason == "aborted"
            else "exited 1"
        )
        assert expected in response.json()["detail"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        invocation = closed.json()["agent_observations"]["records"][0]
        assert invocation["status"] == "failed"
        assert invocation["conversation"][-1]["content"][0]["text"] == "Fixed"


@pytest.mark.parametrize("earlier_work", [True, False])
def test_a_reply_with_an_unusable_tool_call_is_graded_as_invalid_output(setup, earlier_work):
    """OpenClaw 2026.11.5 asks again, then ends the turn: each reply is recorded as an error without content."""
    from nemo_gym.agents import agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    message = "Provider returned an incomplete or malformed tool call"
    transcript = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    transcript[2]["message"].update(errorMessage=message, content=[], usage={"input": 100, "output": 20})
    sandbox.events = "\n".join(json.dumps(event) for event in (transcript if earlier_work else transcript[2:]))
    sandbox.result["return_code"] = 1
    sandbox.stdout = json.dumps(
        {
            "payloads": [{"text": "OpenClaw couldn't finish this reply.", "isError": True}],
            "meta": {"error": {"kind": "incomplete_turn", "message": message}},
        }
    )
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "failed"
        assert body["error"]["message"] == message
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_invalid_output"}
        # The default policy grades the work done so far instead of running the task again.
        assert agent_outcome_policy(NeMoGymResponse.model_validate(body)).value == "verify"
        # The CLI's diagnostic is not the model's answer.
        assert "couldn't finish" not in json.dumps(body["output"])
        assert bool(body["output"]) is earlier_work
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


def test_another_cli_error_after_an_unusable_tool_call_is_not_graded(setup):
    from nemo_gym.agents import agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    transcript = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    transcript[2]["message"].update(
        errorMessage="Provider returned an incomplete or malformed tool call",
        content=[],
        usage={"input": 100, "output": 20},
    )
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    sandbox.result["return_code"] = 1
    sandbox.stdout = json.dumps({"ok": False, "error": {"type": "cli_error", "message": "Reply operation stalled"}})
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["error"]["message"] == "Reply operation stalled"
        assert agent_outcome_policy(NeMoGymResponse.model_validate(body)).value == "retry"
        client.post("/v1/agent_sessions/close", json=close_body(session_id))


_REPLY_STALLED = json.dumps({"ok": False, "error": {"type": "cli_error", "message": "Reply operation stalled"}})


def _transcript_ending_in(stop_reason: str, content: list[dict]) -> str:
    transcript = [json.loads(line) for line in events(stop_reason=stop_reason).splitlines()]
    transcript[2]["message"]["content"] = content
    transcript[2]["message"]["usage"] = {"input": 100, "output": 1000}
    return "\n".join(json.dumps(event) for event in transcript)


_INCOMPLETE_TURN = json.dumps(
    {
        "payloads": [
            {"text": "The model reached its output token limit before generating an answer.", "isError": True}
        ],
        "meta": {"error": {"kind": "incomplete_turn", "message": "The model reached its output token limit."}},
    }
)


@pytest.mark.parametrize("stdout", [_REPLY_STALLED, _INCOMPLETE_TURN])
def test_a_reasoning_only_reply_cut_at_the_output_limit_is_graded_when_the_cli_exits_1(setup, stdout):
    """OpenClaw 2026.11.5 reports an incomplete turn or, after a long reply, "Reply operation stalled"."""
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.stdout = stdout
    sandbox.events = _transcript_ending_in("length", [{"type": "thinking", "thinking": "thinking " * 50}])
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["status"], body["error"]) == ("incomplete", None)
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "model_output_limit"}
        # The CLI's diagnostic is not the model's answer.
        assert "Reply operation stalled" not in json.dumps(body["output"])
        assert "output token limit" not in json.dumps(body["output"])
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.json()["agent_observations"]["records"][0]["status"] == "incomplete"


_SETTLEMENT_CLOSED = json.dumps(
    {
        "ok": False,
        "runId": "run-1",
        "origin": "gateway",
        "error": {
            "type": "cli_error",
            "message": "session placement turn settlement is closed | SESSION_PLACEMENT_TURN_SETTLEMENT_CLOSED",
        },
    }
)
_CHILD = "0f0e0d0c-0b0a-4908-8706-050403020100"


def _incomplete_turn_log(*turns: tuple[str, str]) -> str:
    """The CLI's log for these (session id, stop reason) turns that had no answer, in order."""
    return "".join(
        f"2026-01-01T00:00:0{index}.000+00:00 [agent/embedded] incomplete turn detected: runId=run-{index} "
        f"sessionId={session} provider=nemo/test-model stopReason={stop_reason} hasLastAssistant=yes "
        "hasCurrentAttemptAssistant=yes payloads=0 tools=1 replaySafe=no compactions=0 \u2014 surfacing error to user\n"
        for index, (session, stop_reason) in enumerate(turns)
    ) + (
        '2026-01-01T00:00:09.000+00:00 [diagnostic] lane task error: lane=main durationMs=531057 error="session '
        'placement turn settlement is closed" errorName=AbortError taskKind=turn\n'
    )


def _root_session(agent, session_id: str) -> str:
    """The name OpenClaw's log gives the root session."""
    return agent._session_records[session_id].state.session.session_dir.rsplit("/", 1)[-1]


@pytest.mark.parametrize("child_turns", [(), ((_CHILD, "stop"),)], ids=["root_only", "then_a_sub_agent"])
def test_a_cut_reply_after_a_tool_call_is_graded_when_the_gateway_reports_a_closed_settlement(setup, child_turns):
    """After a tool call OpenClaw 2026.11.5 asks once more for an answer; the watchdog cancels that request."""
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.stdout = _SETTLEMENT_CLOSED
    sandbox.events = _transcript_ending_in("length", [{"type": "thinking", "thinking": "thinking " * 50}])
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        # A sub-agent's later line in the shared log does not change what the root session's line says.
        sandbox.stderr = _incomplete_turn_log((_root_session(agent, session_id), "length"), *child_turns)
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["status"], body["error"]) == ("incomplete", None)
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "model_output_limit"}
        assert "settlement is closed" not in json.dumps(body["output"])
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.json()["agent_observations"]["records"][0]["status"] == "incomplete"


@pytest.mark.parametrize(
    ("stop_reason", "turns"),
    [
        # The CLI's log does not name a cut reply as the reason the root session's turn had no answer.
        pytest.param("length", [], id="no_log_line"),
        pytest.param("length", [("root", "stop")], id="another_reason"),
        pytest.param("length", [("root", "stop"), (_CHILD, "length")], id="only_a_sub_agent_was_cut"),
        # The last reply was not cut at the output limit.
        pytest.param("toolUse", [("root", "length")], id="last_reply_not_cut"),
    ],
)
def test_a_closed_settlement_without_a_reply_cut_at_the_output_limit_still_fails(setup, stop_reason, turns):
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.stdout = _SETTLEMENT_CLOSED
    sandbox.events = _transcript_ending_in(stop_reason, [{"type": "text", "text": "Working"}])
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        root = _root_session(agent, session_id)
        sandbox.stderr = _incomplete_turn_log(
            *((root if session == "root" else session, why) for session, why in turns)
        )
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 502
        assert "exited 1" in response.json()["detail"]
        client.post("/v1/agent_sessions/close", json=close_body(session_id))


# OpenClaw's own context check makes no model call: it records a reply that holds only this error, then summarizes.
_CONTEXT_CHECK = {
    "type": "message",
    "message": {
        "role": "assistant",
        "content": [],
        "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0},
        "stopReason": "error",
        "errorMessage": (
            "Context window exceeded: estimated input 204847 leaves only 0 output tokens within the "
            "200000-token context."
        ),
        "errorCode": "context_length_exceeded",
    },
}


@pytest.mark.parametrize(
    ("stop_reason", "context_check"),
    [
        pytest.param("toolUse", False, id="after_a_tool_call"),
        pytest.param("stop", False, id="after_an_answer"),
        # The summary that follows a full context: the watchdog's stop is the ending, not the context limit.
        pytest.param("toolUse", True, id="during_the_summary_of_a_full_context"),
    ],
)
def test_a_stall_after_a_completed_reply_is_graded_as_the_harness_limit(setup, stop_reason, context_check):
    """The session watchdog stopped the turn while a call that is not the session's own was open."""
    from nemo_gym.agents import agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.stdout = json.dumps(
        {
            "ok": False,
            "error": {"type": "cli_error", "message": "Reply operation stalled | OPENCLAW_SESSION_WATCHDOG"},
        }
    )
    sandbox.events = _transcript_ending_in(stop_reason, [{"type": "text", "text": "Working"}])
    if context_check:
        sandbox.events = "\n".join([*sandbox.events.splitlines()[:3], json.dumps(_CONTEXT_CHECK)])
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["status"], body["error"]) == ("incomplete", None)
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_limit"}
        assert agent_outcome_policy(NeMoGymResponse.model_validate(body)).value == "verify"
        # The work done before the stall is kept; the CLI's diagnostics are not the model's answer.
        assert body["output"][-1]["content"][0]["text"] == "Working"
        assert "Reply operation stalled" not in json.dumps(body["output"])
        assert "Context window exceeded" not in json.dumps(body["output"])
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.json()["agent_observations"]["records"][0]["status"] == "incomplete"


@pytest.mark.parametrize(
    ("stop_reason", "stdout", "detail"),
    [
        # A model call that never answered: the last reply is the aborted one.
        ("aborted", _REPLY_STALLED, "aborted"),
        # Another CLI error after a completed or a cut reply is not the watchdog's stop.
        ("toolUse", json.dumps({"ok": False, "error": {"type": "cli_error", "message": "worker failed"}}), "exited 1"),
        ("length", json.dumps({"ok": False, "error": {"type": "cli_error", "message": "worker failed"}}), "exited 1"),
    ],
)
def test_a_stall_on_an_aborted_reply_and_another_cli_error_still_fail(setup, stop_reason, stdout, detail):
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.stdout = stdout
    sandbox.events = _transcript_ending_in(stop_reason, [{"type": "text", "text": "Working"}])
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 502
        assert detail in response.json()["detail"]
        client.post("/v1/agent_sessions/close", json=close_body(session_id))


async def test_local_and_sandbox_prompts_include_the_same_instructions(setup):
    agent, _ = setup
    agent.config.system_prompt = "configured system"
    body = NeMoGymResponseCreateParamsNonStreaming(
        instructions="request instructions",
        input=[{"role": "system", "content": "input system"}, {"role": "user", "content": "task"}],
    )
    expected = ("task", "configured system\n\nrequest instructions\n\ninput system")
    assert agent._sandbox_input(body) == (*expected, [])
    with patch.object(agent, "_run_openclaw", AsyncMock(return_value=([], {}, "test-model"))) as run:
        await agent._create_response(body)
    assert run.await_args.args == expected


@pytest.mark.parametrize("marker", [None, "expired"])
async def test_obsolete_sandbox_cookie_never_falls_back_to_host(setup, marker):
    agent, sandbox = setup
    request = Request({"type": "http", "session": {"nemo_gym_openclaw_sandbox_session": marker}})
    with patch.object(agent, "_create_response", AsyncMock(side_effect=AssertionError("host fallback"))):
        with pytest.raises(HTTPException, match="Obsolete"):
            await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
    sandbox.exec.assert_not_awaited()


async def test_terminal_termination_failure_releases_borrowed_session(setup):
    agent, sandbox = setup
    sandbox.result["cleanup_confirmed"] = False
    request, session_id, task = await activate(agent, sandbox)
    with pytest.raises(NgFailureEvent, match="harness termination was not confirmed") as failure:
        await task
    assert is_harness_termination_failure(failure.value)
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert agent._session_records[session_id].state is None
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


async def test_disconnect_failure_retains_session_for_retry(setup):
    agent, sandbox = setup
    request, session_id, task = await activate(agent, sandbox)
    await task
    sandbox.disconnect.side_effect = [RuntimeError("provider unavailable"), None]
    with pytest.raises(RuntimeError, match="provider unavailable"):
        await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert agent._session_records[session_id].state is not None
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert agent._session_records[session_id].state is None
    sandbox.launch.assert_awaited_once()


def test_cleanup_receipt_is_required():
    with pytest.raises(ValueError):
        parse_cleanup_receipt({"return_code": 0, "error": None})


def test_instructions_and_text_parts_reach_openclaw_without_other_provider_credentials(setup):
    agent, sandbox = setup
    agent.config.system_prompt = "config instruction"
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post(
            "/ng-rollout/openclaw-smoke-a2/v1/responses",
            json={
                "instructions": "request instruction",
                "input": [
                    {"role": "system", "content": "input instruction"},
                    {"role": "user", "content": [{"type": "input_text", "text": "task"}]},
                ],
            },
        )
        assert response.status_code == 200, response.text
        payload = staged(sandbox)
        assert payload["prompt"] == "config instruction\n\nrequest instruction\n\ninput instruction\n\ntask"
        models = json.loads(sandbox.files[f"{sandbox.directory}/home/.openclaw/openclaw.json"])
        assert list(models["models"]["providers"]) == ["nemo"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        conversation = closed.json()["agent_observations"]["records"][0]["conversation"]
        assert conversation[0]["content"] == "config instruction\n\nrequest instruction\n\ninput instruction"


def test_observation_parse_failure_preserves_response(setup):
    agent, _ = setup
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        with patch(
            "responses_api_agents.openclaw_agent.app.build_openclaw_observations",
            side_effect=ValueError("bad event"),
        ):
            response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200
        assert response.json()["status"] == "completed"
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200
        assert closed.json()["agent_observations"]["gaps"][0]["code"] == "observation_capture_failed"


def test_close_retry_and_stale_activation_do_not_run_host_openclaw(setup):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"}).raise_for_status()
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        repeated = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert repeated.status_code == 200
        assert repeated.json() == closed.json()
        bad = close_body(session_id)
        bad["episode_id"]["attempt"] = 99
        assert client.post("/v1/agent_sessions/close", json=bad).status_code == 409
        with patch.object(agent, "_run_openclaw", AsyncMock(side_effect=AssertionError("host OpenClaw must not run"))):
            assert client.post("/v1/responses", json={"input": "task"}).status_code == 409
        sandbox.disconnect.assert_awaited_once()
        client.cookies.clear()
        assert client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).status_code == 200
    assert sandbox.disconnect.await_count == 2
    assert all(record.state is None for record in agent._session_records.values())


def test_http_close_retry_survives_other_session_closes(setup, monkeypatch):
    agent, sandbox = setup
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: 100.0)
    with TestClient(agent.setup_webserver()) as client:

        def seed_and_close(index):
            client.cookies.clear()
            body = seed().model_dump(mode="json")
            body["episode_id"] = {"rollout_id": f"episode-{index}"}
            created = client.post("/v1/agent_sessions", json=body)
            assert created.status_code == 200
            cookies = dict(client.cookies)
            close = {"agent_session_id": created.json()["agent_session_id"], "episode_id": body["episode_id"]}
            result = client.post("/v1/agent_sessions/close", json=close)
            assert result.status_code == 200
            return cookies, close, result.json()

        cookies, close, first = seed_and_close(0)
        for index in range(1, 66):
            seed_and_close(index)
        client.cookies.clear()
        client.cookies.update(cookies)
        retry = client.post("/v1/agent_sessions/close", json=close)
        assert retry.status_code == 200
        assert retry.json() == first
    assert sandbox.disconnect.await_count == 66


async def test_fence_expires_without_extending_on_retry(setup, monkeypatch):
    agent, sandbox = setup
    clock = [100.0]
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: clock[0])
    agent.config.session_close_retry_window_seconds = 10
    request = Request({"type": "http", "session": {}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    close = AgentCloseSessionRequest(**close_body(session_id))
    first = await agent.close_agent_session(request, close)
    clock[0] = 109.0
    assert await agent.close_agent_session(request, close) == first
    clock[0] = 110.0
    with pytest.raises(HTTPException) as error:
        await agent.close_agent_session(request, close)
    assert error.value.status_code == 409
    assert not agent._fenced_session_records
    with patch.object(agent, "_create_episode", AsyncMock(side_effect=AssertionError("host fallback"))):
        with pytest.raises(HTTPException) as error:
            await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
        assert error.value.status_code == 409
    sandbox.disconnect.assert_awaited_once()


async def test_close_retry_window_starts_after_cleanup(setup, monkeypatch):
    agent, sandbox = setup
    clock = [100.0]
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: clock[0])
    agent.config.session_close_retry_window_seconds = 10
    request = Request({"type": "http", "session": {}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id

    async def disconnect(**_):
        clock[0] = 200.0

    sandbox.disconnect.side_effect = disconnect
    close = AgentCloseSessionRequest(**close_body(session_id))
    first = await agent.close_agent_session(request, close)
    clock[0] = 209.0
    assert await agent.close_agent_session(request, close) == first
    sandbox.disconnect.assert_awaited_once()


async def test_concurrent_closes_share_the_saved_reply(setup):
    agent, sandbox = setup
    request = Request({"type": "http", "session": {}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    entered, release = asyncio.Event(), asyncio.Event()

    async def disconnect(**_):
        entered.set()
        await release.wait()

    sandbox.disconnect.side_effect = disconnect
    close = AgentCloseSessionRequest(**close_body(session_id))
    first = asyncio.create_task(agent.close_agent_session(request, close))
    await asyncio.wait_for(entered.wait(), 2)
    second = asyncio.create_task(agent.close_agent_session(request, close))
    await asyncio.sleep(0)
    release.set()
    first_result, second_result = await asyncio.wait_for(asyncio.gather(first, second), 2)
    assert first_result == second_result
    assert first_result is not second_result
    sandbox.disconnect.assert_awaited_once()


async def test_seed_prunes_expired_fences(setup, monkeypatch):
    agent, _ = setup
    clock = [100.0]
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: clock[0])
    request = Request({"type": "http", "session": {}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    clock[0] += agent.config.session_close_retry_window_seconds
    await agent.seed_agent_session(Request({"type": "http", "session": {}}), seed())
    assert not agent._fenced_session_records


@pytest.mark.parametrize("window", [0, -1, float("inf")])
def test_close_retry_window_must_be_positive_and_finite(setup, window):
    agent, _ = setup
    with pytest.raises(ValidationError):
        OpenClawAgentConfig(**(agent.config.model_dump() | {"session_close_retry_window_seconds": window}))


async def test_unknown_launch_outcome_fails_closed(setup):
    agent, sandbox = setup
    request = Request({"type": "http", "session": {}, "path_params": {"rollout_id": "openclaw-smoke-a2"}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    sandbox.launch.side_effect = TimeoutError("lost launch response")
    with pytest.raises(TimeoutError):
        await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
    with pytest.raises(RuntimeError, match="launch outcome is unknown"):
        await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert agent._session_records[session_id].state is not None
    sandbox.disconnect.assert_not_awaited()
    sandbox.stop.assert_not_awaited()


async def test_install_failure_disconnects_without_stopping_owner(setup):
    agent, sandbox = setup
    sandbox.exec.side_effect = [
        SimpleNamespace(return_code=0, error_type=None),
        SimpleNamespace(return_code=1, error_type=None, stdout="", stderr="npm failed"),
        SimpleNamespace(return_code=0, error_type=None),
    ]
    request = Request({"type": "http", "session": {}})
    with pytest.raises(RuntimeError, match="npm failed"):
        await agent.seed_agent_session(request, seed())
    assert all(record.state is None for record in agent._session_records.values())
    assert not request.session
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


async def test_image_that_cannot_load_the_exec_helper_is_refused_at_seed(setup):
    """The installer's exit 3 is deterministic for the image, so seed refuses it instead of failing retryably."""
    agent, sandbox = setup
    message = (
        "OpenClaw 2026.6.11 cannot run its exec tool in this image: its compiled process helper does not load "
        "(it needs glibc 2.33 or newer, or musl)."
    )
    sandbox.exec.side_effect = [
        SimpleNamespace(return_code=0, error_type=None),
        SimpleNamespace(return_code=3, error_type=None, stdout="", stderr=message),
        SimpleNamespace(return_code=0, error_type=None),
    ]
    request = Request({"type": "http", "session": {}})
    with RequestFailureLog.capture() as log:
        with pytest.raises(HTTPException) as raised:
            await agent.seed_agent_session(request, seed())
    assert raised.value.status_code == 422
    assert "glibc 2.33" in raised.value.detail
    # The refusal names its kind: the harness failure it is raised from travels in the reply's failure report.
    (failure,) = log.report.events.values()
    assert (failure.boundary, failure.failure_kind, failure.stage, failure.operation) == (
        "harness",
        "agent_runtime_unsupported",
        "seed",
        "openclaw.setup",
    )
    assert raised.value.__cause__.event_id == failure.event_id
    # The reply's own header selects it, whether or not a middleware adds the request's observations.
    assert FailureHeader.decode(raised.value.headers).failure_id == failure.event_id
    assert all(record.state is None for record in agent._session_records.values())
    sandbox.disconnect.assert_awaited_once()


async def test_cancelled_install_never_publishes_session_or_launches_openclaw(setup):
    agent, sandbox = setup
    sandbox.exec.side_effect = [
        SimpleNamespace(return_code=0, error_type=None),
        asyncio.CancelledError(),
        SimpleNamespace(return_code=0, error_type=None),
    ]
    request = Request({"type": "http", "session": {}})
    with pytest.raises(asyncio.CancelledError):
        await agent.seed_agent_session(request, seed())
    assert all(record.state is None for record in agent._session_records.values())
    assert not request.session
    sandbox.launch.assert_not_awaited()
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize(
    "override",
    [{"model": "different-model"}, {"store": False}, {"include": []}, {"service_tier": "priority"}],
)
def test_model_and_other_request_controls_are_explicitly_rejected(setup, override):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).raise_for_status()
        result = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task", **override})
        assert result.status_code == 422, result.text
    sandbox.launch.assert_not_awaited()


async def test_cleanup_command_provider_error_blocks_close_and_can_retry(setup):
    agent, sandbox = setup
    request, session_id, task = await activate(agent, sandbox)
    await task
    sandbox.exec.side_effect = [
        SimpleNamespace(return_code=0, error_type="timeout", stderr="cleanup timed out"),
        SimpleNamespace(return_code=0, error_type=None, stderr=""),
    ]
    with pytest.raises(RuntimeError, match="Could not remove OpenClaw session files"):
        await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    sandbox.disconnect.assert_not_awaited()
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    sandbox.disconnect.assert_awaited_once()


async def test_simultaneous_activation_is_rejected_before_launch(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    request, session_id, task = await activate(agent, sandbox)
    with pytest.raises(HTTPException) as error:
        await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="second task"))
    assert error.value.status_code == 409
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    with pytest.raises(asyncio.CancelledError):
        await task
    sandbox.launch.assert_awaited_once()


async def test_close_start_prevents_activation(setup):
    agent, sandbox = setup
    request = Request({"type": "http", "session": {}, "path_params": {"rollout_id": "openclaw-smoke-a2"}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    entered, release = asyncio.Event(), asyncio.Event()

    async def disconnect(**_):
        entered.set()
        await release.wait()

    sandbox.disconnect.side_effect = disconnect
    close = asyncio.create_task(agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id))))
    await entered.wait()
    with pytest.raises(HTTPException) as error:
        await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
    assert error.value.status_code == 409
    release.set()
    await close
    sandbox.launch.assert_not_awaited()


async def test_cancelled_activation_keeps_partial_observations_for_close(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    request, session_id, task = await activate(agent, sandbox)
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    with pytest.raises(asyncio.CancelledError):
        await task
    invocation = closed.agent_observations.records[0]
    assert invocation.status == "incomplete"
    assert invocation.conversation[-1].content[0].text == "Fixed"
    assert len(invocation.model_calls) == 2


async def test_usage_sums_cache_writes_and_failed_calls(setup):
    agent, sandbox = setup
    transcript = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    transcript[0]["message"]["usage"]["cacheWrite"] = 4
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    request, session_id, task = await activate(agent, sandbox)
    response = await task
    assert response.error.message == "model error"
    state = agent._session_records[session_id].state
    response = await agent._collect_sandbox_response(
        state, NeMoGymResponseCreateParamsNonStreaming(input="task"), prompt="task", system=""
    )
    assert response.status == "failed"
    assert response.usage.input_tokens == 21
    assert response.usage.output_tokens == 5
    assert response.usage.total_tokens == 26
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


@pytest.mark.parametrize(
    "first_cache,second_cache,expected_cache,expected_input",
    [
        (2, {}, None, 17),
        (2, {"cacheRead": None}, None, 17),
        (2, {"cacheRead": -1}, None, 17),
        (2, {"cacheRead": True}, None, 17),
        (2, {"cacheRead": "3"}, None, 17),
        (2, {"cacheRead": 3.0}, None, 17),
        (None, {"cacheRead": 2}, None, 17),
        (0, {"cacheRead": 0}, None, 15),
        (2, {"cacheRead": 0}, None, 17),
        (0, {"cacheRead": 2}, None, 17),
        (2, {"cacheRead": 3}, 5, 20),
    ],
)
def test_sandbox_usage_details_preserve_positive_counts_and_treat_defaulted_zero_as_unknown(
    setup, first_cache, second_cache, expected_cache, expected_input
):
    agent, sandbox = setup
    transcript = [json.loads(line) for line in events().splitlines()]
    transcript[0]["message"]["usage"]["cacheRead"] = first_cache
    transcript[2]["message"]["usage"].update(second_cache)
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        response.raise_for_status()
        body = response.json()
        assert body["status"] == "completed"
        assert body["output"][0]["type"] == "reasoning"
        assert body["usage"] == {
            "input_tokens": expected_input,
            "output_tokens": 5,
            "total_tokens": expected_input + 5,
            "input_tokens_details": {"cached_tokens": expected_cache, "cache_write_tokens": None},
            "output_tokens_details": {"reasoning_tokens": None},
        }
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        closed.raise_for_status()
    gaps = {gap["code"] for gap in closed.json()["agent_observations"]["gaps"]}
    assert ("cached_token_usage_unavailable" in gaps) == (expected_cache is None)
    assert "reasoning_token_usage_unavailable" in gaps


@pytest.mark.parametrize("second_usage", [None, "unavailable"])
def test_missing_call_usage_keeps_sandbox_cache_aggregate_unknown(setup, second_usage):
    agent, sandbox = setup
    transcript = [json.loads(line) for line in events().splitlines()]
    transcript[2]["message"]["usage"] = second_usage
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        response.raise_for_status()
        assert response.json()["usage"] == {
            "input_tokens": 12,
            "output_tokens": 3,
            "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": None, "cache_write_tokens": None},
            "output_tokens_details": {"reasoning_tokens": None},
        }
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        closed.raise_for_status()
    gaps = {gap["code"] for gap in closed.json()["agent_observations"]["gaps"]}
    assert {"model_call_usage_unavailable", "cached_token_usage_unavailable"} <= gaps


def test_rewritten_transcript_and_cli_mirror_count_each_model_call_once(setup):
    agent, sandbox = setup
    # Scalar usage from the real Ansible run: eight main calls, three rewritten
    # copies, then a CLI mirror of all main-call usage. Auxiliary compaction
    # calls (2505 input / 839 output) are not represented in this transcript.
    counters = [(4817, 27), (8072, 26), (10442, 27), (13697, 27), (9838, 26), (12208, 27), (15463, 27), (18718, 27)]
    transcript = [
        {
            "type": "message",
            "id": f"entry-{index}",
            "parentId": f"entry-{index - 1}" if index else None,
            "message": {
                "role": "assistant",
                "api": "openai-completions",
                "responseId": f"call-{index}",
                "content": [
                    {"type": "toolCall", "id": f"tool-{index}", "name": "read", "arguments": {"path": "/app/a"}}
                ],
                "usage": {"input": input_tokens, "output": output_tokens, "cacheRead": 0, "cacheWrite": 0},
                "stopReason": "toolUse",
            },
        }
        for index, (input_tokens, output_tokens) in enumerate(counters)
    ]
    for index in (1, 2, 3):
        rewritten = deepcopy(transcript[index])
        rewritten["id"] = f"rewritten-{index}"
        transcript.append(rewritten)
    transcript.extend(
        [
            {
                "type": "compaction",
                "tokensBefore": 22737,
                "summary": "Partial task history",
                "firstKeptEntryId": "entry-0",
            },
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "api": "openai-completions",
                    "content": [],
                    "stopReason": "error",
                    "errorMessage": "Context overflow recovery exhausted",
                    "usage": {"input": 0, "output": 0},
                },
            },
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "api": "cli",
                    "content": [{"type": "text", "text": "Context overflow recovery exhausted"}],
                    "stopReason": "stop",
                    "usage": {"input": 93255, "output": 214, "cacheRead": 0, "cacheWrite": 0},
                },
            },
        ]
    )
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "failed"
        assert response.json()["error"]["message"] == "Context overflow recovery exhausted"
        assert json.loads(response.json()["metadata"]["ng_agent_outcome"]) == {"failure_kind": "unknown"}
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
    observations = closed.json()["agent_observations"]
    invocation = observations["records"][0]
    assert invocation["status"] == "failed"
    assert len(invocation["model_calls"]) == 8
    assert sum(item["type"] == "function_call" for item in invocation["conversation"]) == 11
    assert any(record["kind"] == "context_compaction" for record in observations["records"])
    gaps = {gap["code"] for gap in observations["gaps"]}
    assert "auxiliary_model_usage_unavailable" in gaps
    assert "agent_conversation_branching_unavailable" in gaps
    assert "model_call_usage_identity_unavailable" in gaps


@pytest.mark.parametrize("conflict", ["content", "usage"])
def test_conflicting_response_id_usage_is_excluded_and_reported(setup, conflict):
    agent, sandbox = setup
    transcript = [json.loads(line) for line in events().splitlines()]
    collision = deepcopy(transcript[0])
    if conflict == "content":
        collision["message"]["content"][0]["thinking"] = "Different call, same ID and usage"
    else:
        collision["message"]["usage"]["input"] += 1
    transcript.insert(1, collision)
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["usage"]["input_tokens"] == 5
        assert body["usage"]["output_tokens"] == 2
        assert sum(item["type"] == "function_call" for item in body["output"]) == 2
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
    gaps = closed.json()["agent_observations"]["gaps"]
    assert any(gap["code"] == "model_call_usage_identity_ambiguous" and "call-1" in gap["detail"] for gap in gaps)


@pytest.mark.parametrize("missing_id", [None, "", " ", 42])
def test_missing_response_ids_do_not_deduplicate_distinct_calls(missing_id):
    message = {"role": "assistant", "content": "Repeated output", "usage": {"input": 7, "output": 3}}
    if missing_id is not None:
        message["responseId"] = missing_id
    messages = [message, deepcopy(message)]
    before = deepcopy(messages)
    selected, gaps = _unique_usage_messages(messages)
    assert selected == messages
    assert len(selected) == 2
    assert sum(message["usage"]["input"] for message in selected) == 14
    assert len(gaps) == 2
    assert {gap.code for gap in gaps} == {"model_call_usage_identity_unavailable"}
    assert messages == before


async def test_two_sessions_keep_workspaces_model_routes_and_observations_separate(setup):
    agent, first = setup
    second = Sandbox()
    second.events = second.events.replace("Fixed", "Second result")
    request1 = Request({"type": "http", "session": {}, "path_params": {"rollout_id": "openclaw-smoke-a2"}})
    request2 = Request({"type": "http", "session": {}, "path_params": {"rollout_id": "second-a2"}})
    seed2 = seed()
    seed2.episode_id = EpisodeId(rollout_id="second", attempt=2)
    with patch("responses_api_agents.openclaw_agent.app.AsyncSandbox.connect", AsyncMock(side_effect=[first, second])):
        created1 = await agent.seed_agent_session(request1, seed())
        created2 = await agent.seed_agent_session(request2, seed2)
    result1, result2 = await asyncio.gather(
        agent.responses(request1, NeMoGymResponseCreateParamsNonStreaming(input="first task")),
        agent.responses(request2, NeMoGymResponseCreateParamsNonStreaming(input="second task")),
    )
    assert result1.output[-1].content[0].text == "Fixed"
    assert result2.output[-1].content[0].text == "Second result"
    assert first.directory != second.directory
    assert created1.agent_session_id != created2.agent_session_id
    for sandbox, route in [(first, "openclaw-smoke-a2"), (second, "second-a2")]:
        config = json.loads(sandbox.files[f"{sandbox.directory}/home/.openclaw/openclaw.json"])
        provider = config["models"]["providers"]["nemo"]
        assert provider["baseUrl"].endswith(f"/ng-rollout/{route}/v1")
        assert provider["headers"]["x-session-id"] == sandbox.directory.rsplit("/", 1)[-1]
    await agent.close_agent_session(request1, AgentCloseSessionRequest(**close_body(created1.agent_session_id)))
    await agent.close_agent_session(
        request2, AgentCloseSessionRequest(agent_session_id=created2.agent_session_id, episode_id=seed2.episode_id)
    )
    first.disconnect.assert_awaited_once()
    second.disconnect.assert_awaited_once()


def test_concurrent_http_sessions_keep_signed_cookies_and_close_receipts_separate(setup):
    agent, first = setup
    second = Sandbox()
    second.events = second.events.replace("Fixed", "Second result")
    bodies = [seed(), seed()]
    bodies[1].episode_id = EpisodeId(rollout_id="second", attempt=2)

    async def overlap(sandbox, other, **kwargs):
        sandbox.started.set()
        await asyncio.wait_for(other.started.wait(), timeout=5)
        return await sandbox.create(**kwargs)

    async def launch_first(**kwargs):
        return await overlap(first, second, **kwargs)

    async def launch_second(**kwargs):
        return await overlap(second, first, **kwargs)

    first.launch.side_effect = launch_first
    second.launch.side_effect = launch_second
    with (
        patch("responses_api_agents.openclaw_agent.app.AsyncSandbox.connect", AsyncMock(side_effect=[first, second])),
        TestClient(agent.setup_webserver()) as client,
    ):
        cookies = []
        for body in bodies:
            client.cookies.clear()
            response = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
            assert response.status_code == 200, response.text
            cookies.append({"cookie": response.headers["set-cookie"].split(";", 1)[0]})
        client.cookies.clear()
        assert cookies[0] != cookies[1]
        routes = [f"/ng-rollout/{body.episode_id.capture_key}/v1/responses" for body in bodies]
        # A valid signed cookie still cannot activate another session's rollout.
        assert client.post(routes[1], headers=cookies[0], json={"input": "task"}).status_code == 409
        with ThreadPoolExecutor(max_workers=2) as pool:
            activations = [
                pool.submit(client.post, route, headers=cookie, json={"input": "task"})
                for route, cookie in zip(routes, cookies)
            ]
            responses = [future.result(timeout=10) for future in activations]
        assert all(response.status_code == 200 for response in responses), [r.text for r in responses]
        assert [r.json()["output"][-1]["content"][0]["text"] for r in responses] == ["Fixed", "Second result"]
        close = [
            AgentCloseSessionRequest(agent_session_id=b.agent_session_id, episode_id=b.episode_id) for b in bodies
        ]
        assert (
            client.post(
                "/v1/agent_sessions/close", headers=cookies[0], json=close[1].model_dump(mode="json")
            ).status_code
            == 409
        )
        for index in (0, 1):
            closed = client.post(
                "/v1/agent_sessions/close", headers=cookies[index], json=close[index].model_dump(mode="json")
            )
            assert closed.status_code == 200, closed.text
            observations = closed.json()["agent_observations"]
            assert observations["source"] == "openclaw"
            [invocation] = [r for r in observations["records"] if r["kind"] == "agent_invocation"]
            assert invocation["conversation"][-1]["content"][0]["text"] == ["Fixed", "Second result"][index]
            assert client.post(routes[index], headers=cookies[index], json={"input": "task"}).status_code == 409
            if index == 0:
                second.disconnect.assert_not_awaited()
            replay = client.post(
                "/v1/agent_sessions/close", headers=cookies[index], json=close[index].model_dump(mode="json")
            )
            assert replay.json() == closed.json()
    for sandbox in (first, second):
        sandbox.launch.assert_awaited_once()
        sandbox.disconnect.assert_awaited_once()
        sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("marker", [None, 7, "expired-session"])
async def test_invalid_or_expired_sandbox_cookie_never_uses_local_execution(setup, marker):
    agent, sandbox = setup
    request = Request(
        {
            "type": "http",
            "session": {"agent_session_id": marker},
            "path_params": {"rollout_id": "openclaw-smoke-a2"},
        }
    )
    with patch.object(agent, "_create_response", AsyncMock(side_effect=AssertionError("host fallback"))):
        with pytest.raises(HTTPException) as error:
            await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
        assert error.value.status_code == 409
    sandbox.launch.assert_not_awaited()


def test_sandbox_close_cookie_blocks_legacy_run_with_configured_resources(setup):
    from nemo_gym.config import ResourcesServerRef

    agent, sandbox = setup
    agent.config.resources_server = ResourcesServerRef(type="resources_servers", name="legacy-resources")
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200
        assert client.cookies  # Exercise the actual signed cookie returned by close.
        response = client.post("/run", json={"responses_create_params": {"input": "task"}})
        assert response.status_code == 409
    agent.server_client.post.assert_not_called()
    sandbox.launch.assert_not_awaited()


def test_zero_harness_counters_are_reported_as_missing_usage(setup):
    agent, sandbox = setup
    transcript = [json.loads(line) for line in events().splitlines()]
    for event in transcript:
        if event.get("message", {}).get("role") == "assistant":
            event["message"]["usage"] = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200
        assert response.json()["usage"]["total_tokens"] == 0
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
    gaps = closed.json()["agent_observations"]["gaps"]
    assert any(gap["code"] == "model_call_usage_unavailable" and "zero" in gap["detail"] for gap in gaps)


async def test_invalid_envelope_usage_does_not_discard_valid_transcript(setup):
    agent, sandbox = setup
    request, session_id, task = await activate(agent, sandbox)
    await task
    state = agent._session_records[session_id].state
    state.session.artifacts["stdout.log"] = json.dumps({"meta": {"agentMeta": {"usage": {"input": "not-a-number"}}}})
    response = await agent._collect_sandbox_response(
        state,
        NeMoGymResponseCreateParamsNonStreaming(input="task"),
        prompt="task",
        system="",
    )
    assert response.status == "completed"
    assert response.output[-1].content[0].text == "Fixed"
    assert response.usage.total_tokens == 22
    assert "agent_stdout_unparseable" in {gap.code for gap in state.observations.gaps}


@pytest.mark.parametrize(
    "cache,expected_cache",
    [
        ({}, None),
        ({"cacheRead": None}, None),
        ({"cacheRead": -1}, None),
        ({"cacheRead": True}, None),
        ({"cacheRead": "5"}, None),
        ({"cacheRead": "bad"}, None),
        ({"cacheRead": 3.0}, None),
        ({"cacheRead": 0}, None),
        ({"cacheRead": 5}, 5),
    ],
)
async def test_sandbox_envelope_fallback_preserves_known_and_unknown_cache_details(setup, cache, expected_cache):
    agent, sandbox = setup
    request, session_id, task = await activate(agent, sandbox)
    await task
    state = agent._session_records[session_id].state
    state.session.artifacts = {
        "stdout.log": json.dumps(
            {
                "payloads": [{"text": "Retained final output."}],
                "meta": {"agentMeta": {"usage": {"input": 10, "output": 3, **cache}}},
            }
        )
    }
    response = await agent._collect_sandbox_response(
        state,
        NeMoGymResponseCreateParamsNonStreaming(input="task"),
        prompt="task",
        system="",
    )
    assert response.output[0].content[0].text == "Retained final output."
    assert response.usage.input_tokens == 10 + (expected_cache or 0)
    assert response.usage.output_tokens == 3
    assert response.usage.input_tokens_details.cached_tokens == expected_cache
    assert response.usage.output_tokens_details.reasoning_tokens is None
    gaps = {gap.code for gap in state.observations.gaps}
    assert ("cached_token_usage_unavailable" in gaps) == (expected_cache is None)
    assert "model_call_usage_unavailable" in gaps
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


@pytest.mark.parametrize("owned_root", ["sessions", "runtime"])
@pytest.mark.parametrize("overlap", ["same", "ancestor", "descendant", "symlink", "dotdot", "root", "root_symlink"])
def test_workdir_cannot_overlap_adapter_storage(tmp_path, owned_root, overlap):
    from responses_api_agents.openclaw_agent.sandbox import _SANDBOX_PATH_CHECK

    sessions, runtime = tmp_path / "sessions", tmp_path / "runtime"
    for directory in (sessions, runtime):
        directory.mkdir()
        (directory / "repo").mkdir()
    owned = tmp_path / owned_root
    if overlap == "same":
        workdir = owned
    elif overlap == "ancestor":
        workdir = tmp_path
    elif overlap == "descendant":
        workdir = owned / "repo"
    elif overlap == "symlink":
        workdir = tmp_path / "task-alias"
        workdir.symlink_to(owned)
    elif overlap == "root":
        # Passes the seed's lexical rejection of "/", and resolves to it.
        workdir = "/."
    elif overlap == "root_symlink":
        workdir = tmp_path / "root-alias"
        workdir.symlink_to("/")
    else:
        workdir = owned / "repo" / ".."
    result = subprocess.run(
        ["sh", "-c", _SANDBOX_PATH_CHECK, "_", str(workdir), str(sessions), str(runtime)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=5,
    )
    assert result.returncode != 0
    assert "overlaps adapter-owned storage" in result.stderr


def test_adapter_storage_at_the_root_overlaps_any_workdir(tmp_path):
    from responses_api_agents.openclaw_agent.sandbox import _SANDBOX_PATH_CHECK

    (tmp_path / "task").mkdir()
    result = subprocess.run(
        ["sh", "-c", _SANDBOX_PATH_CHECK, "_", str(tmp_path / "task"), "/", str(tmp_path / "runtime")],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=5,
    )
    assert result.returncode != 0
    assert "overlaps adapter-owned storage: /" in result.stderr


def test_workdir_validation_accepts_separate_repository_and_rejects_missing(tmp_path):
    from responses_api_agents.openclaw_agent.sandbox import _SANDBOX_PATH_CHECK

    workdir = tmp_path / "task"
    command = [
        "sh",
        "-c",
        _SANDBOX_PATH_CHECK,
        "_",
        str(workdir),
        str(tmp_path / "sessions"),
        str(tmp_path / "runtime"),
    ]
    missing = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=5)
    assert missing.returncode != 0
    assert "task workdir is missing" in missing.stderr
    workdir.mkdir()
    valid = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=5)
    assert valid.returncode == 0, valid.stderr
    assert not (tmp_path / "sessions").exists()
    assert not (tmp_path / "runtime").exists()
    # A root that does not exist yet still resolves through its existing ancestors, symlinks included.
    (tmp_path / "alias").symlink_to(workdir)
    nested = subprocess.run(
        [*command[:5], str(tmp_path / "alias/new/sessions"), command[6]],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=5,
    )
    assert nested.returncode != 0
    assert f"overlaps adapter-owned storage: {workdir.resolve()}/new/sessions" in nested.stderr


async def test_path_check_failure_never_uploads_or_installs(setup):
    agent, sandbox = setup
    sandbox.exec.return_value = SimpleNamespace(
        return_code=1, error_type=None, stdout="", stderr="task workdir overlaps adapter-owned storage"
    )
    request = Request({"type": "http", "session": {}})
    with pytest.raises(RuntimeError, match="overlaps adapter-owned storage"):
        await agent.seed_agent_session(request, seed())
    assert not sandbox.files
    assert not request.session
    sandbox.exec.assert_awaited_once()
    sandbox.disconnect.assert_awaited_once()


async def test_caller_id_seed_retries_share_one_session_without_cookies(setup):
    agent, sandbox = setup
    body = seed(session_id="caller-assigned-id")
    requests = [Request({"type": "http", "session": {}}) for _ in range(2)]
    first, second = await asyncio.gather(*(agent.seed_agent_session(request, body) for request in requests))
    assert first.agent_session_id == second.agent_session_id == body.agent_session_id
    assert len(agent._session_records) == 1
    # One path check, one installation and one read of the task's context file.
    assert sandbox.exec.await_count == 3
    assert requests[0].session == requests[1].session
    await agent.close_agent_session(
        Request({"type": "http", "session": {}}),
        AgentCloseSessionRequest(agent_session_id=body.agent_session_id, episode_id=body.episode_id),
    )
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("field", ["episode", "task", "workdir"])
async def test_caller_id_rejects_changed_seed_binding(setup, field):
    agent, _ = setup
    body = seed()
    request = Request({"type": "http", "session": {}})
    await agent.seed_agent_session(request, body)
    changed = body.model_copy(deep=True)
    if field == "episode":
        changed.episode_id = changed.episode_id.model_copy(update={"attempt": changed.episode_id.attempt + 1})
    elif field == "task":
        changed.task_id = changed.task_id.model_copy(update={"task_id": "another-task"})
    else:
        changed.sandbox_access.workdir = "/another-repository"
    with pytest.raises(HTTPException, match="another seed"):
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), changed)
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(body.agent_session_id)))


async def test_close_before_seed_prevents_late_creation(setup):
    agent, sandbox = setup
    body = seed()
    request = Request({"type": "http", "session": {}})
    close = AgentCloseSessionRequest(agent_session_id=body.agent_session_id, episode_id=body.episode_id)
    first = await agent.close_agent_session(request, close)
    assert await agent.close_agent_session(Request({"type": "http", "session": {}}), close) == first
    with pytest.raises(HTTPException, match="already closed"):
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    sandbox.exec.assert_not_awaited()


async def test_close_serializes_with_inflight_seed(setup):
    agent, sandbox = setup
    body = seed()
    entered, release = asyncio.Event(), asyncio.Event()
    original = agent._seed_agent_session_state

    async def blocked_initialize(*args):
        entered.set()
        await release.wait()
        return await original(*args)

    with patch.object(agent, "_seed_agent_session_state", side_effect=blocked_initialize):
        pending = asyncio.create_task(agent.seed_agent_session(Request({"type": "http", "session": {}}), body))
        await entered.wait()
        close = asyncio.create_task(
            agent.close_agent_session(
                Request({"type": "http", "session": {}}),
                AgentCloseSessionRequest(agent_session_id=body.agent_session_id, episode_id=body.episode_id),
            )
        )
        await asyncio.sleep(0)
        assert not close.done()
        release.set()
        await asyncio.wait_for(asyncio.gather(pending, close), 2)
    assert all(record.state is None for record in agent._session_records.values())
    sandbox.disconnect.assert_awaited_once()


async def test_caller_id_never_controls_filesystem_path(setup):
    agent, _ = setup
    body = seed(session_id="../../task-repository\nunsafe")
    request = Request({"type": "http", "session": {}})
    response = await agent.seed_agent_session(request, body)
    assert response.agent_session_id == body.agent_session_id
    directory = agent._session_records[body.agent_session_id].state.session.session_dir
    assert Path(directory).parent == Path("/tmp/nemo-gym-openclaw-sessions")
    assert len(Path(directory).name) == 32
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(body.agent_session_id)))


@pytest.mark.parametrize(
    "field", ["timeout", "model_timeout_seconds", "sandbox_install_timeout_seconds", "session_close_timeout_seconds"]
)
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_deadlines_are_positive_and_finite(setup, field, value):
    agent, _ = setup
    with pytest.raises(ValidationError):
        OpenClawAgentConfig(**(agent.config.model_dump() | {field: value}))


@pytest.mark.parametrize(
    "failed,retry_override", [(False, False), (True, False), (400, False), (400, True), (500, False)]
)
async def test_independent_configs_route_prepared_rows_through_environment_run(
    setup, monkeypatch, failed, retry_override
):
    from http.cookies import SimpleCookie

    import orjson

    import nemo_gym.rollouts.rollout_collection as collection
    from environment_servers.single_agent_turn_legacy.app import (
        SingleAgentTurnLegacyEnvironmentServer,
        SingleAgentTurnLegacyEnvironmentServerConfig,
    )
    from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig

    agent, sandbox = setup
    global_config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [
                        "resources_servers/swebench_pro/configs/swebench_pro.yaml",
                        "responses_api_agents/openclaw_agent/configs/openclaw_agent.yaml",
                        "environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml",
                    ],
                    "single_agent_turn_legacy": {
                        "environment_servers": {
                            "single_agent_turn_legacy": {
                                "resources_server": {
                                    "type": "resources_servers",
                                    "name": "swebench_pro_resources_server",
                                },
                                "agent_server": {"type": "responses_api_agents", "name": "openclaw_agent"},
                            }
                        }
                    },
                    "policy_model_name": "test-model",
                    "policy_model": {"responses_api_models": {"openai_model": {"entrypoint": "app.py"}}},
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    # The benchmark's legacy allowlist predates this sandbox harness. Keep its
    # definition untouched and explicitly opt in, as the CLI smoke does.
    monkeypatch.setenv("NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING", "1")
    if failed:
        sandbox.events = events(stop_reason="error")
        if type(failed) is int:
            sandbox.events = sandbox.events.replace("model error", f"{failed} controlled model failure")
    should_verify = not failed or (failed == 400 and not retry_override)
    env_name = "single_agent_turn_legacy"
    env_config = global_config[env_name].environment_servers.single_agent_turn_legacy
    if retry_override:
        env_config.agent_outcome_policy = {"by_status_code": {400: "retry"}}
    agent_name = env_config.agent_server.name
    resources_name = env_config.resources_server.name
    agent.config = OpenClawAgentConfig(
        name=agent_name,
        **OmegaConf.to_container(global_config[agent_name].responses_api_agents.openclaw_agent, resolve=True),
    )
    assert agent.config.resources_server is None
    assert not agent.config.openclaw_config
    agent.server_client.global_config_dict = global_config
    agent.server_client._resolve_base_url.return_value = "http://resources.example:8000"
    environment = SingleAgentTurnLegacyEnvironmentServer(
        config=SingleAgentTurnLegacyEnvironmentServerConfig(name=env_name, **OmegaConf.to_container(env_config)),
        server_client=agent.server_client,
    )
    calls = []
    resources_id = None

    class Reply:
        def __init__(self, payload, *, status=200, cookies=None):
            self.status = status
            self.ok = status < 400
            self.cookies = SimpleCookie(cookies or {})
            self.headers = {}
            self.payload = payload

        async def read(self):
            return orjson.dumps(self.payload)

        def raise_for_status(self):
            assert self.ok, self.payload

    async def post(*, server_name, url_path, json, cookies=None, **kwargs):
        nonlocal resources_id
        payload = json.model_dump(mode="json") if hasattr(json, "model_dump") else json
        calls.append((server_name, url_path, payload))
        if server_name == resources_name:
            if url_path == "/seed_session":
                resources_id = payload["resources_session_id"]
                assert payload["task_data"]["instance_id"] == "smoke-instance"
                return Reply(
                    {"resources_session_id": resources_id, "sandbox_access": seed().sandbox_access.model_dump()},
                    cookies={"resources": resources_id},
                )
            assert cookies == {"resources": resources_id}
            if url_path == "/verify":
                sandbox.disconnect.assert_awaited_once()
                assert payload["response"]["status"] == ("failed" if failed else "completed")
                return Reply({"reward": 1.0, **payload})
            assert url_path == "/close_session"
            assert payload["resources_session_id"] == resources_id
            return Reply({"resources_session_id": resources_id})
        assert server_name in {env_name, agent_name}
        assert not (server_name == agent_name and url_path == "/run")
        client = environment_http if server_name == env_name else agent_http
        client.cookies.clear()
        client.cookies.update(cookies or {})
        response = await asyncio.to_thread(client.post, url_path, json=payload)
        return Reply(response.json(), status=response.status_code, cookies=dict(response.cookies))

    agent.server_client.post = AsyncMock(side_effect=post)
    monkeypatch.setattr(collection, "setup_server_client_utils", lambda *args, **kwargs: agent.server_client)
    prepared = {
        "responses_create_params": {"input": "Fix the code"},
        "instance_id": "smoke-instance",
        "task_source": resources_name,
    }
    config = collection.RolloutCollectionConfig(
        input_jsonl_fpath="unused.jsonl",
        output_jsonl_fpath="unused-rollouts.jsonl",
        environment_routing_mode="legacy",
        environment_server_name=env_name,
        num_repeats=1,
    )
    rows = collection.RolloutCollectionHelper._preprocess_raw_rows(
        [(0, orjson.dumps(prepared).decode(), prepared)], config
    )
    with (
        TestClient(agent.setup_webserver()) as agent_http,
        TestClient(environment.setup_webserver()) as environment_http,
    ):
        _, result = await next(collection.RolloutCollectionHelper().run_examples(rows))
    if not should_verify:
        assert result["_ng_failure_class"] == "environment_server_failed", result
        assert result["_ng_failure_stage"] == "agent"
        assert "reward" not in result
    else:
        assert "verification" not in result
        assert result.get("reward") == 1.0, result
        assert result["ng_agent_observations"]["source"] == "openclaw"
    expected = [
        (env_name, "/run"),
        (resources_name, "/seed_session"),
        (agent_name, "/v1/agent_sessions"),
        (agent_name, "/ng-rollout/0-0/v1/responses"),
        (agent_name, "/v1/agent_sessions/close"),
    ]
    if should_verify:
        expected.append((resources_name, "/verify"))
    expected.append((resources_name, "/close_session"))
    assert [(server_name, path) for server_name, path, _ in calls] == expected
    assert calls[2][2]["agent_session_id"] == calls[4][2]["agent_session_id"]
    assert calls[0][2]["instance_id"] == prepared["instance_id"]
    assert calls[0][2]["responses_create_params"]["input"] == prepared["responses_create_params"]["input"]
    assert all(record.state is None for record in agent._session_records.values())
    sandbox.stop.assert_not_awaited()


async def test_failed_seed_with_confirmed_cleanup_accepts_cookie_less_close(setup):
    agent, sandbox = setup
    body = seed()
    sandbox.exec.side_effect = [
        SimpleNamespace(return_code=0, error_type=None),
        SimpleNamespace(return_code=1, error_type=None, stdout="", stderr="npm unavailable"),
        SimpleNamespace(return_code=0, error_type=None),
    ]
    with pytest.raises(RuntimeError, match="npm unavailable"):
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    close = AgentCloseSessionRequest(agent_session_id=body.agent_session_id, episode_id=body.episode_id)
    result = await agent.close_agent_session(Request({"type": "http", "session": {}}), close)
    assert result.agent_session_id == body.agent_session_id
    sandbox.disconnect.assert_awaited_once()
    assert all(record.state is None for record in agent._session_records.values())


async def test_failed_seed_cleanup_retains_state_until_explicit_retry(setup):
    agent, sandbox = setup
    body = seed()
    sandbox.exec.side_effect = [
        SimpleNamespace(return_code=0, error_type=None),
        SimpleNamespace(return_code=1, error_type=None, stdout="", stderr="npm unavailable"),
        SimpleNamespace(return_code=0, error_type=None),
    ]
    sandbox.disconnect.side_effect = RuntimeError("disconnect unavailable")
    with pytest.raises(RuntimeError, match="npm unavailable"):
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    assert agent._session_records[body.agent_session_id].state.session.closing
    assert body.agent_session_id not in agent._fenced_session_records
    with pytest.raises(HTTPException, match="closing"):
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    sandbox.exec.side_effect = None
    sandbox.disconnect.side_effect = None
    close = AgentCloseSessionRequest(agent_session_id=body.agent_session_id, episode_id=body.episode_id)
    await agent.close_agent_session(Request({"type": "http", "session": {}}), close)
    assert all(record.state is None for record in agent._session_records.values())
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("marker", [None, [], {}, 7])
async def test_seed_rejects_malformed_sandbox_cookie_before_connecting(setup, marker):
    agent, sandbox = setup
    request = Request({"type": "http", "session": {"agent_session_id": marker}})
    with pytest.raises(HTTPException, match="Invalid agent session marker"):
        await agent.seed_agent_session(request, seed())
    sandbox.exec.assert_not_awaited()


async def test_stale_cookie_cannot_recreate_session_or_fence_after_the_close_retry_window(setup, monkeypatch):
    agent, sandbox = setup
    clock = [100.0]
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: clock[0])
    agent.config.session_close_retry_window_seconds = 5
    request = Request({"type": "http", "session": {}})
    body = seed()
    await agent.seed_agent_session(request, body)
    close = AgentCloseSessionRequest(agent_session_id=body.agent_session_id, episode_id=body.episode_id)
    await agent.close_agent_session(request, close)
    clock[0] = 111.0
    with pytest.raises(HTTPException, match="no longer available"):
        await agent.close_agent_session(request, close)
    with pytest.raises(HTTPException, match="no longer available"):
        await agent.seed_agent_session(request, body)
    assert not agent._fenced_session_records
    assert all(record.state is None for record in agent._session_records.values())
    assert not agent._session_records
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("owned", [False, True])
def test_sandbox_source_controls_ownership_and_sandbox_routing(setup, owned):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/agent-workspace"}
    sandbox.expected_workdir = "/agent-workspace" if owned else "/app"
    body = seed()
    if owned:
        body.sandbox_access = None
    sandbox.start = AsyncMock()
    module = "responses_api_agents.openclaw_agent.app"
    with (
        patch(f"{module}.AsyncSandbox", return_value=sandbox) as factory,
        patch(f"{module}.resolve_provider_config") as resolve,
        TestClient(agent.setup_webserver()) as client,
    ):
        factory.connect = AsyncMock(return_value=sandbox)
        created = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
        assert created.status_code == 200, created.text
        state = agent._session_records[body.agent_session_id].state
        assert state.session.owns_sandbox is owned
        assert state.session.workdir == sandbox.expected_workdir
        resolve.assert_called_once_with("agent-provider" if owned else "sandbox", {})
        workspace_calls = [call for call in sandbox.exec.await_args_list if call.args[0].startswith("mkdir -p --")]
        assert len(workspace_calls) == int(owned)
        if owned:
            assert workspace_calls[0].args[0] == "mkdir -p -- /agent-workspace"
            assert workspace_calls[0].kwargs["cwd"] == "/"
        if owned:
            factory.connect.assert_not_awaited()
            spec = sandbox.start.await_args.args[0]
            assert spec.image == "test-image"
            assert spec.workdir == "/agent-workspace"
        else:
            factory.assert_not_called()
            factory.connect.assert_awaited_once()
        response = client.post(
            f"/ng-rollout/{body.episode_id.capture_key}/v1/responses", json={"input": "Fix the code"}
        )
        assert response.status_code == 200, response.text
        close_request = {"agent_session_id": body.agent_session_id, "episode_id": body.episode_id.model_dump()}
        closed = client.post("/v1/agent_sessions/close", json=close_request)
        assert closed.status_code == 200, closed.text
        assert client.post("/v1/agent_sessions/close", json=close_request).json() == closed.json()
        if owned:
            sandbox.stop.assert_awaited_once()
            sandbox.disconnect.assert_not_awaited()
        else:
            sandbox.stop.assert_not_awaited()
            sandbox.disconnect.assert_awaited_once()
        assert (
            client.post(f"/ng-rollout/{body.episode_id.capture_key}/v1/responses", json={"input": "task"}).status_code
            == 409
        )


def owned_seed_with_search_grant() -> dict:
    body = seed().model_dump(mode="json")
    body["sandbox_access"] = None
    body["tool_accesses"] = [
        {
            "kind": "mcp",
            "name": "search",
            "required": False,
            "connection": {"url": "http://resources.example:7000/mcp", "headers": {"x-session": "token"}},
        }
    ]
    return body


def seed_owned(agent, sandbox, body: dict, *, failure_reports: bool = False):
    """Seed an agent-owned session; return the spec it started the sandbox with and the seed response.

    ``failure_reports`` adds the server's failure middleware, so the reply carries its failure report header.
    """
    sandbox.start = AsyncMock()
    module = "responses_api_agents.openclaw_agent.app"
    webserver = agent.setup_webserver()
    if failure_reports:
        agent.setup_exception_middleware(webserver)
    with (
        patch(f"{module}.AsyncSandbox", return_value=sandbox),
        patch(f"{module}.create_provider", return_value=SimpleNamespace(name="opensandbox", aclose=AsyncMock())),
        TestClient(webserver, raise_server_exceptions=False) as client,
    ):
        created = client.post("/v1/agent_sessions", json=body)
    return (sandbox.start.await_args.args[0] if sandbox.start.await_args else None), created


def owned_seed_with_several_grants(*, required: bool = True) -> dict:
    """A required and an optional MCP grant on different hosts, plus an optional direct HTTP grant OpenClaw skips."""
    body = owned_seed_with_search_grant()
    body["tool_accesses"] = [
        {
            "kind": "mcp",
            "name": "search",
            "required": required,
            "connection": {"url": "http://resources.example:7000/mcp", "headers": {"x-session": "token"}},
        },
        {
            "kind": "mcp",
            "name": "docs",
            "required": False,
            "connection": {"url": "http://docs.example:9000/mcp", "headers": {"x-session": "token"}},
        },
        {"kind": "direct_http", "name": "direct", "base_url": "http://direct.example", "required": False},
    ]
    return body


@pytest.mark.parametrize(
    ("network_access", "required", "allowed"),
    [
        ("inherit", True, None),
        # A required grant under model_only is refused (see the refusal test), so this case grants optional ones.
        ("model_only", False, ["model.example"]),
        ("model_and_tools", True, ["config.example", "docs.example", "model.example", "resources.example"]),
    ],
)
def test_owned_sandbox_egress_allows_only_model_and_granted_tool_hosts(setup, network_access, required, allowed):
    agent, sandbox = setup
    # A grant declared in the agent's configuration counts as well as the episode's.
    agent.config = OpenClawAgentConfig.model_validate(
        {
            **agent.config.model_dump(),
            "tool_accesses": [
                {
                    "kind": "mcp",
                    "name": "configured",
                    "required": False,
                    "connection": {"url": "http://config.example:8100/mcp", "headers": {"x-session": "token"}},
                }
            ],
        }
    )
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    agent.config.network_access = network_access

    spec, created = seed_owned(agent, sandbox, owned_seed_with_several_grants(required=required))

    assert created.status_code == 200, created.text
    policy = spec.provider_options.get("network_policy")
    if allowed is None:
        assert policy is None
    else:
        assert policy == {"defaultAction": "deny", "egress": [{"action": "allow", "target": host} for host in allowed]}


@pytest.mark.parametrize("network_access", ["model_only", "model_and_tools"])
def test_network_access_with_borrowed_sandbox_is_rejected_before_connecting(setup, network_access):
    agent, sandbox = setup
    agent.config.network_access = network_access
    module = "responses_api_agents.openclaw_agent.app"
    with (
        patch(f"{module}.AsyncSandbox") as factory,
        TestClient(agent.setup_webserver()) as client,
    ):
        factory.connect = AsyncMock(return_value=sandbox)
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 422
        assert "borrowed" in created.text
        factory.connect.assert_not_awaited()


@pytest.mark.parametrize(
    ("provider_name", "provider_options", "required", "reason"),
    [
        ("opensandbox", {"network_policy": {}}, False, "not both"),
        ("docker", {}, False, "requires the OpenSandbox network-policy provider"),
        # model_only blocks a required grant's host, so the session would fail only after the sandbox exists.
        ("opensandbox", {}, True, "model_and_tools"),
    ],
    ids=["explicit_policy", "provider_without_policies", "required_grant"],
)
def test_unenforceable_network_access_is_a_terminal_seed_refusal(
    setup, provider_name, provider_options, required, reason
):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {
        "image": "test-image",
        "workdir": "/workspace",
        "provider_options": provider_options,
    }
    agent.config.network_access = "model_only"
    provider = SimpleNamespace(name=provider_name, aclose=AsyncMock())
    body = owned_seed_with_several_grants(required=required)
    module = "responses_api_agents.openclaw_agent.app"
    with (
        patch(f"{module}.AsyncSandbox") as factory,
        patch(f"{module}.create_provider", return_value=provider),
        TestClient(agent.setup_webserver()) as client,
    ):
        refused = client.post("/v1/agent_sessions", json=body)
    # A configuration another attempt cannot fix: HTTP 422 fails the episode once instead of a retried 500.
    assert refused.status_code == 422, refused.text
    assert reason in refused.json()["detail"]
    factory.assert_not_called()
    provider.aclose.assert_awaited_once()
    assert body["agent_session_id"] not in agent._session_records


def _runtime_check(commands: list[str]) -> str:
    (check,) = [command for command in commands if "/openclaw.mjs --version >/dev/null" in command]
    return check


@pytest.mark.parametrize(
    ("reported", "return_code", "error_type", "outcome"),
    [
        ("2026.6.11\n24.22.3\n>=22.19.0", 0, None, "accepted"),
        ("2026.6.11\n25.0.0\n>=24.16.0 <25 || >=26.1.0", 0, None, "refused"),
        ("2026.5.1\n24.22.3\n>=22.19.0", 0, None, "refused"),
        # The check is exact: a version that only starts with the pinned one is another version.
        ("2026.6.110\n24.22.3\n>=22.19.0", 0, None, "refused"),
        # An incomplete runtime or a CLI that fails to start exits nonzero before printing the version.
        ("", 3, None, "refused"),
        # A transport failure or timeout may pass on another attempt, so it stays retryable.
        ("", None, "timeout", "retried"),
    ],
    ids=["pinned", "unsupported_engine", "other_version", "version_prefix", "failed_check", "timeout"],
)
def test_preinstalled_runtime_is_checked_instead_of_installed(setup, reported, return_code, error_type, outcome):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    agent.config.sandbox_runtime_dir = "/opt/openclaw-runtime"
    run_exec = sandbox.run_exec

    async def report_version(command, **kwargs):
        if "/opt/openclaw-runtime/openclaw/node_modules/openclaw/openclaw.mjs --version >/dev/null" in command:
            return SimpleNamespace(error_type=error_type, return_code=return_code, stdout=reported, stderr="")
        return await run_exec(command, **kwargs)

    sandbox.exec.side_effect = report_version

    _, created = seed_owned(agent, sandbox, owned_seed_with_search_grant())

    commands = [call.args[0] for call in sandbox.exec.await_args_list]
    check = _runtime_check(commands)
    assert "pkg.engines.node" in check
    # The exec tool's compiled process helper must load too; a release without it passes.
    assert "@openclaw/proc-safe/reaper" in check
    assert "HOME=/tmp/nemo-gym-openclaw-sessions/" in check
    assert "/opt/openclaw-runtime/openclaw/node_modules/openclaw/openclaw.mjs --version >/dev/null" in check
    assert not any("install_openclaw_runtime.sh" in command for command in commands)
    assert not any(path.endswith("/install_openclaw_runtime.sh") for path in sandbox.files)
    if outcome == "accepted":
        assert created.status_code == 200, created.text
    else:
        assert created.status_code == (422 if outcome == "refused" else 500), created.text
        sandbox.stop.assert_awaited_once()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_preinstalled_runtime_check_runs_under_a_real_node(setup, tmp_path):
    """Run the adapter's exact check command with a real node, to pin its quoting and output."""
    agent, sandbox = setup
    runtime = tmp_path / "runtime with space"
    (runtime / "node" / "bin").mkdir(parents=True)
    (runtime / "node" / "bin" / "node").symlink_to(shutil.which("node"))
    package = runtime / "openclaw" / "node_modules" / "openclaw"
    package.mkdir(parents=True)
    (package / "package.json").write_text(
        json.dumps({"version": agent.config.openclaw_version, "engines": {"node": ">=22.19.0"}})
    )
    (package / "openclaw.mjs").write_text("console.log('OpenClaw CLI');\n")
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    agent.config.sandbox_runtime_dir = str(runtime)
    run_exec = sandbox.run_exec
    outcome = {}

    async def run_check_locally(command, **kwargs):
        # The runtime path has a space, so the command quotes it.
        if "openclaw.mjs' --version >/dev/null" in command:
            local = command.replace("/tmp/nemo-gym-openclaw-sessions/", f"{tmp_path}/sessions/")
            done = subprocess.run(["bash", "-c", local], capture_output=True, text=True, timeout=60)
            outcome.update(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode)
            return SimpleNamespace(
                error_type=None, return_code=done.returncode, stdout=done.stdout, stderr=done.stderr
            )
        return await run_exec(command, **kwargs)

    sandbox.exec.side_effect = run_check_locally

    _, created = seed_owned(agent, sandbox, owned_seed_with_search_grant())

    node_version = tuple(
        int(part)
        for part in subprocess.check_output(["node", "-p", "process.versions.node"], text=True).strip().split(".")[:2]
    )
    if node_version >= (22, 19):
        assert outcome["stdout"].splitlines()[0] == agent.config.openclaw_version
        assert created.status_code == 200, created.text
    else:
        assert created.status_code == 422, created.text


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("supported", [True, False])
def test_preinstalled_runtime_exec_helper_check_runs_under_a_real_node(setup, tmp_path, supported):
    """A preinstalled runtime whose exec-tool helper does not load is refused like an unsupported Node."""
    agent, sandbox = setup
    runtime = tmp_path / "runtime"
    (runtime / "node" / "bin").mkdir(parents=True)
    (runtime / "node" / "bin" / "node").symlink_to(shutil.which("node"))
    package = runtime / "openclaw" / "node_modules" / "openclaw"
    package.mkdir(parents=True)
    node_major = subprocess.check_output(["node", "-p", "process.versions.node"], text=True).split(".")[0]
    (package / "package.json").write_text(
        json.dumps({"version": agent.config.openclaw_version, "engines": {"node": f">={node_major}"}})
    )
    (package / "openclaw.mjs").write_text("console.log('OpenClaw CLI');\n")
    helper = runtime / "openclaw" / "node_modules" / "@openclaw" / "proc-safe"
    helper.mkdir(parents=True)
    (helper / "package.json").write_text(
        json.dumps({"name": "@openclaw/proc-safe", "exports": {"./reaper": {"default": "./reaper.mjs"}}})
    )
    (helper / "reaper.mjs").write_text(f"export function isSupported() {{ return {str(supported).lower()}; }}\n")
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    agent.config.sandbox_runtime_dir = str(runtime)
    run_exec = sandbox.run_exec

    async def run_check_locally(command, **kwargs):
        if "openclaw.mjs --version >/dev/null" in command:
            local = command.replace("/tmp/nemo-gym-openclaw-sessions/", f"{tmp_path}/sessions/")
            done = subprocess.run(["bash", "-c", local], capture_output=True, text=True, timeout=60)
            return SimpleNamespace(
                error_type=None, return_code=done.returncode, stdout=done.stdout, stderr=done.stderr
            )
        return await run_exec(command, **kwargs)

    sandbox.exec.side_effect = run_check_locally

    _, created = seed_owned(agent, sandbox, owned_seed_with_search_grant())

    if supported:
        assert created.status_code == 200, created.text
    else:
        assert created.status_code == 422, created.text
        assert "cannot run its exec tool in this image" in created.text


def test_runtime_dir_must_be_absolute(setup):
    agent, _ = setup
    with pytest.raises(ValidationError):
        OpenClawAgentConfig.model_validate({**agent.config.model_dump(), "sandbox_runtime_dir": "opt/openclaw"})


_UPLOADED_RUNTIME = "/tmp/nemo-gym-openclaw-runtime-node-24.22.3-openclaw-2026.6.11"
_HELPER_UNAVAILABLE = (
    "OpenClaw 2026.6.11 cannot run its exec tool in this image: its compiled process helper does not load "
    "(it needs glibc 2.33 or newer, or musl)."
)


@pytest.mark.parametrize(
    ("failure", "probe", "status"),
    [
        (None, (0, "2026.6.11\n24.22.3\n>=22.19.0", ""), 200),
        # A failed host build or installation may pass on another attempt.
        (RuntimeError("npm install exited with 1"), None, 500),
        # A platform without a Node.js build fails the same way every time.
        (AgentSeedRejectedError("supports glibc sandboxes only"), None, 422),
        # The uploaded runtime is held to the check of a preinstalled one: a Node.js outside the release's range,
        # and an image whose glibc cannot load the exec tool's process helper, refuse the seed.
        (None, (0, "2026.6.11\n24.22.3\n>=26.1.0", ""), 422),
        (None, (4, "2026.6.11\n24.22.3\n>=22.19.0", _HELPER_UNAVAILABLE), 422),
        # The installer in the sandbox found that the helper does not load with the newer glibc either: the same
        # refusal, not a failed installation that another attempt might pass.
        (ExecToolUnavailableError(_HELPER_UNAVAILABLE), None, 422),
    ],
    ids=[
        "published",
        "failed",
        "unsupported_platform",
        "unsupported_engine",
        "exec_helper_unavailable",
        "exec_helper_unavailable_at_install",
    ],
)
def test_uploaded_runtime_is_published_then_checked_instead_of_installed_in_the_sandbox(setup, failure, probe, status):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    agent.config.sandbox_runtime_upload = True
    run_exec = sandbox.run_exec

    async def report_version(command, **kwargs):
        if f"{_UPLOADED_RUNTIME}/openclaw/node_modules/openclaw/openclaw.mjs --version >/dev/null" in command:
            return_code, stdout, stderr = probe
            return SimpleNamespace(error_type=None, return_code=return_code, stdout=stdout, stderr=stderr)
        return await run_exec(command, **kwargs)

    sandbox.exec.side_effect = report_version

    with patch(
        "responses_api_agents.openclaw_agent.app.upload_openclaw_runtime", AsyncMock(side_effect=failure)
    ) as upload:
        _, created = seed_owned(agent, sandbox, owned_seed_with_search_grant(), failure_reports=True)

    upload.assert_awaited_once_with(
        sandbox, runtime_dir=_UPLOADED_RUNTIME, openclaw_version="2026.6.11", timeout_s=600
    )
    commands = [call.args[0] for call in sandbox.exec.await_args_list]
    # Nothing is downloaded inside the sandbox.
    assert not any("install_openclaw_runtime.sh" in command for command in commands)
    assert not any(path.endswith("/install_openclaw_runtime.sh") for path in sandbox.files)
    assert created.status_code == status, created.text
    if failure is None:
        # The uploaded runtime passes the same check as a preinstalled one before the session uses it: the CLI,
        # the package version with its Node engine range, and the exec tool's process helper.
        check = _runtime_check(commands)
        assert (
            f"{_UPLOADED_RUNTIME}/node/bin/node {_UPLOADED_RUNTIME}/openclaw/node_modules/openclaw/openclaw.mjs"
            in check
        )
        assert "@openclaw/proc-safe/reaper" in check
    else:
        assert not any("/openclaw.mjs --version >/dev/null" in command for command in commands)
    if status != 200:
        sandbox.stop.assert_awaited_once()
    reported = FailureHeader.decode(created.headers)
    kinds = [event.failure_kind for event in reported.events.values()] if reported is not None else []
    if isinstance(failure, ExecToolUnavailableError) or (probe is not None and probe[0] == 4):
        assert "cannot run its exec tool in this image" in created.json()["detail"]
        assert kinds == ["agent_runtime_unsupported"]
        (event,) = reported.events.values()
        assert (event.boundary, event.stage, event.operation) == ("harness", "seed", "openclaw.setup")
        # The report selects that event as the cause of the 422, so the caller's client rebuilds it and an
        # environment server links its own failure to it.
        assert reported.failure_id == event.event_id
        rebuilt = rebuild_failure(reported)
        assert (rebuilt.event_id, rebuilt.failure_kind) == (event.event_id, "agent_runtime_unsupported")
    else:
        # Another refusal, such as a Node.js outside the release's range, names no harness kind.
        assert "agent_runtime_unsupported" not in kinds


def test_runtime_is_installed_inside_the_sandbox_unless_upload_is_configured(setup):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    assert agent.config.sandbox_runtime_upload is False

    with patch("responses_api_agents.openclaw_agent.app.upload_openclaw_runtime", AsyncMock()) as upload:
        _, created = seed_owned(agent, sandbox, owned_seed_with_search_grant())

    assert created.status_code == 200, created.text
    upload.assert_not_awaited()
    (install,) = [
        call.args[0] for call in sandbox.exec.await_args_list if "install_openclaw_runtime.sh" in call.args[0]
    ]
    assert install.endswith("/install_openclaw_runtime.sh /tmp/nemo-gym-openclaw-node-24.22.3-2026.6.11 2026.6.11")
    assert any(path.endswith("/install_openclaw_runtime.sh") for path in sandbox.files)


def test_runtime_upload_cannot_be_combined_with_a_preinstalled_runtime(setup):
    agent, _ = setup
    with pytest.raises(ValidationError, match="set only one of them"):
        OpenClawAgentConfig.model_validate(
            {**agent.config.model_dump(), "sandbox_runtime_upload": True, "sandbox_runtime_dir": "/opt/openclaw"}
        )


def test_owned_stop_failure_blocks_close_until_retry(setup):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    sandbox.start = AsyncMock()
    body = seed()
    body.sandbox_access = None
    with (
        patch("responses_api_agents.openclaw_agent.app.AsyncSandbox", return_value=sandbox),
        TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client,
    ):
        created = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
        assert created.status_code == 200, created.text
        state = agent._session_records[body.agent_session_id].state
        assert state.session.workdir == "/workspace"
        # An owned sandbox can be destroyed even when no runner receipt was returned.
        state.session.launch_started = True
        sandbox.stop.side_effect = [RuntimeError("provider stop failed"), None]
        close_request = {"agent_session_id": body.agent_session_id, "episode_id": body.episode_id.model_dump()}
        assert client.post("/v1/agent_sessions/close", json=close_request).status_code == 500
        assert not state.session.closed
        assert (
            client.post(f"/ng-rollout/{body.episode_id.capture_key}/v1/responses", json={"input": "task"}).status_code
            == 409
        )
        assert client.post("/v1/agent_sessions/close", json=close_request).status_code == 200
        assert sandbox.stop.await_count == 2
        sandbox.disconnect.assert_not_awaited()


@pytest.mark.parametrize("stage", ["start", "workdir", "install"])
def test_owned_setup_failure_preserves_error_and_retryable_cleanup(setup, stage):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/app"}
    sandbox.start = AsyncMock()
    body = seed()
    body.sandbox_access = None
    original = RuntimeError(f"{stage} failed")
    if stage == "start":
        sandbox.start.side_effect = original
    else:
        execute = sandbox.exec.side_effect

        async def fail_at_stage(command, **kwargs):
            if (stage == "workdir" and command.startswith("mkdir -p --")) or (
                stage == "install" and command.startswith("bash ") and "install_openclaw_runtime.sh" in command
            ):
                raise original
            return await execute(command, **kwargs)

        sandbox.exec.side_effect = fail_at_stage
    sandbox.stop.side_effect = [RuntimeError("stop failed"), None]
    with (
        patch("responses_api_agents.openclaw_agent.app.AsyncSandbox", return_value=sandbox),
        TestClient(agent.setup_webserver()) as client,
    ):
        with raises_agent_failure(RuntimeError) as error:
            client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
        assert error.value is original
        assert client.post("/v1/agent_sessions", json=body.model_dump(mode="json")).status_code == 409
        state = agent._session_records[body.agent_session_id].state
        assert state.session.closing and not state.session.closed
        response = client.post(
            "/v1/agent_sessions/close",
            json={"agent_session_id": body.agent_session_id, "episode_id": body.episode_id.model_dump()},
        )
        assert response.status_code == 200, response.text
        assert sandbox.stop.await_count == 2
        sandbox.disconnect.assert_not_awaited()


def test_borrow_connection_failure_never_creates_replacement(setup):
    agent, sandbox = setup
    agent.config.sandbox_provider = "fallback-must-not-be-used"
    module = "responses_api_agents.openclaw_agent.app"
    with (
        patch(f"{module}.AsyncSandbox") as factory,
        patch(f"{module}.create_provider", return_value=SimpleNamespace(aclose=AsyncMock())),
        TestClient(agent.setup_webserver()) as client,
    ):
        factory.connect = AsyncMock(side_effect=RuntimeError("borrow failed"))
        with raises_agent_failure(RuntimeError, match="borrow failed"):
            client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        factory.assert_not_called()
        sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("workdir", [None, "relative"])
def test_owned_workdir_is_validated_before_creation(setup, workdir):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"workdir": workdir}
    body = seed()
    body.sandbox_access = None
    with (
        patch("responses_api_agents.openclaw_agent.app.AsyncSandbox") as factory,
        TestClient(agent.setup_webserver()) as client,
    ):
        assert client.post("/v1/agent_sessions", json=body.model_dump(mode="json")).status_code == 422
        factory.assert_not_called()
        sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("invalid_runtime", [False, True])
async def test_close_retains_capture_after_provider_release(setup, tmp_path, owned, invalid_runtime):
    agent, sandbox = setup
    body = seed()
    if owned:
        body.sandbox_access = None
        agent.config.sandbox_provider = "agent-provider"
        agent.config.sandbox_config = {"image": "test-image"}
    if invalid_runtime:
        sandbox.runtime_info = {"hostname": "worker", "pid": "not-an-integer"}
        sandbox.result["return_code"] = "not-an-integer"
    sandbox.start = AsyncMock()

    request = Request({"type": "http", "session": {}, "path_params": {"rollout_id": "openclaw-smoke-a2"}})
    with patch("responses_api_agents.openclaw_agent.app.AsyncSandbox", return_value=sandbox) as factory:
        factory.connect = AsyncMock(return_value=sandbox)
        await agent.seed_agent_session(request, body)
        state = agent._session_records[body.agent_session_id].state
        directory = state.session.session_dir
        assert f"{directory}/process_supervisor.sh" not in sandbox.files
        sandbox.blocked = True
        task = asyncio.create_task(agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task")))
        await asyncio.wait_for(sandbox.started.wait(), 2)
        assert f"{directory}/process_supervisor.sh" in sandbox.files

        async def release(**_: object):
            assert state.session.cleanup["cleanup_confirmed"] is True
            assert state.session.artifacts is not None
            sandbox.files.clear()
            sandbox.download = AsyncMock(side_effect=AssertionError("output read after release"))

        sandbox.stop.side_effect = release
        sandbox.disconnect.side_effect = release
        close = AgentCloseSessionRequest(**close_body(body.agent_session_id))
        response = await agent.close_agent_session(request, close)
        with pytest.raises(asyncio.CancelledError):
            await task
        assert response.agent_observations is not None
        invocations = [record for record in response.agent_observations.records if record.kind == "agent_invocation"]
        assert any(record.conversation for record in invocations)
        assert state.session.closed
        assert await agent.close_agent_session(request, close) == response
        (sandbox.stop if owned else sandbox.disconnect).assert_awaited_once()
        (sandbox.disconnect if owned else sandbox.stop).assert_not_awaited()


@pytest.mark.parametrize("diagnostics", [{"return_code": "0"}, {"extra": 1}])
def test_optional_diagnostics_preserve_valid_terminal_result(setup, diagnostics):
    agent, sandbox = setup
    sandbox.result.update(diagnostics)
    sandbox.runtime_info = {"pid": "invalid"}
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        response.raise_for_status()
        assert response.json()["status"] == "completed"
        assert response.json()["output"][-1]["content"][0]["text"] == "Fixed"
        assert "harness_hostname" not in response.json()["metadata"]
        assert "harness_pid" not in response.json()["metadata"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        closed.raise_for_status()
        gaps = {gap["code"] for gap in closed.json()["agent_observations"]["gaps"]}
        assert "runtime_info_unavailable" in gaps
        assert ("worker_exit_code_unavailable" in gaps) == ("return_code" in diagnostics)


@pytest.mark.parametrize(
    "budget,expected", [(None, 1800), ("900.0", 900), ("12.5", 12.5), ("0.5", 0.5), ("3600", 1800), ("nan", 1800)]
)
def test_task_timeout_metadata_reaches_sandbox_supervisor(
    setup: tuple[OpenClawAgent, Sandbox], tmp_path: Path, budget: str | None, expected: float
) -> None:
    agent, sandbox = setup
    agent.config.timeout = 1800
    (tmp_path / "task.toml").write_text("[agent]\ntimeout_sec = 900.0\n")
    (tmp_path / "instruction.md").write_text("Fix the code")
    (tmp_path / "tests").mkdir()
    body = materialize_task(load_task(tmp_path), "timeout-test").task_input.responses_create_params
    if budget != "900.0":
        body.metadata = None if budget is None else {"agent_timeout_sec": budget}
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        session_id = created.json()["agent_session_id"]
        started = monotonic()
        response = client.post(
            "/ng-rollout/openclaw-smoke-a2/v1/responses", json=body.model_dump(mode="json", exclude_unset=True)
        )
        elapsed = monotonic() - started
        assert response.status_code == 200, response.text
        command = shlex.split(sandbox.launch.await_args.kwargs["command"])
        remaining = float(command[command.index("--timeout") + 1])
        assert 0 < remaining <= expected
        assert remaining >= expected - elapsed
        assert agent.config.timeout == 1800
        assert response.json()["metadata"]["agent_timeout_sec"] == str(float(expected))
        payload = staged(sandbox)
        cli = payload["command"]
        assert cli[cli.index("--timeout") + 1] == str(math.ceil(expected))
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text


def test_task_timeout_does_not_allow_other_metadata_or_consume_activation(
    setup: tuple[OpenClawAgent, Sandbox],
) -> None:
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        session_id = created.json()["agent_session_id"]
        path = "/ng-rollout/openclaw-smoke-a2/v1/responses"
        rejected = client.post(
            path, json={"input": "Fix the code", "metadata": {"agent_timeout_sec": "900.0", "ignored": "value"}}
        )
        assert rejected.status_code == 422
        assert "metadata" in rejected.json()["detail"]
        sandbox.launch.assert_not_awaited()
        accepted = client.post(path, json={"input": "Fix the code", "metadata": {"agent_timeout_sec": "900.0"}})
        assert accepted.status_code == 200, accepted.text
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text


def served_app(agent):
    """The agent's routes with the failure reply and header the agent server sends in production."""
    app = agent.setup_webserver()
    agent.setup_exception_middleware(app)
    return app


def replay_policy_failure(response):
    """The harness event of an activation refused for a missing replay-policy receipt, checked as the
    single_agent_turn Environment Server receives it: a typed, retryable agent failure."""
    from aiohttp import ClientResponseError

    from nemo_gym.core import FailureHeader, rebuild_failure
    from nemo_gym.server_runtime import dependency_failure

    assert response.status_code == 500, response.text
    report = FailureHeader.decode(response.headers)
    route = report.events[report.failure_id]
    assert (route.boundary, route.failure_kind, route.operation) == ("agent", "agent_route_failed", "agent.responses")
    cause = report.events[route.cause_id]
    assert (cause.boundary, cause.failure_kind, cause.operation, cause.stage) == (
        "harness",
        "agent_route_failed",
        "openclaw.replay_policy",
        "agent",
    )
    assert "replay policy" in cause.failure_reason
    # What raise_boundary_failure and _invoke_agent make of the reply: an episode failure caused by the typed
    # agent failure, not terminal, so the collector reruns the attempt under its cap and never grades it.
    remote = rebuild_failure(report)
    remote.http_error = ClientResponseError(
        SimpleNamespace(real_url="http://agent/ng-rollout/openclaw-smoke-a2/v1/responses"),
        (),
        status=response.status_code,
    )
    episode_failure = dependency_failure(remote, stage="agent")
    assert episode_failure.episode_terminal is False
    assert episode_failure.__cause__.__cause__.failure_kind == "agent_route_failed"
    assert episode_failure.__cause__.__cause__.operation == "openclaw.replay_policy"
    return cause


@pytest.mark.parametrize("receipt", [None, "wrong-policy"])
def test_missing_provider_policy_receipt_fails_closed_and_releases_borrowed_sandbox(setup, receipt):
    agent, sandbox = setup
    download = sandbox.download

    async def missing_policy(source, destination):
        if source.endswith("/provider_plugin/policy.ready"):
            if receipt is None:
                raise FileNotFoundError(source)
            Path(destination).write_text(receipt)
        else:
            await download(source, destination)

    sandbox.download = missing_policy
    with TestClient(served_app(agent), raise_server_exceptions=False) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        cause = replay_policy_failure(response)
        # A repeated activation replays the same harness failure.
        replayed = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert replay_policy_failure(replayed).event_id == cause.event_id
        sandbox.launch.assert_awaited_once()
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200
        observations = closed.json()["agent_observations"]
        assert "provider_replay_policy_unconfirmed" in [gap["code"] for gap in observations["gaps"]]
        assert observations["records"][0]["status"] == "failed"
        assert observations["records"][0]["conversation"][-1]["content"][0]["text"] == "Fixed"
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("activity", ["empty", "input", "empty_assistant", "tools"])
@pytest.mark.parametrize("receipt", [None, "wrong-policy"])
def test_startup_timeout_without_replay_policy_remains_incomplete(setup, activity, receipt):
    agent, sandbox = setup
    sandbox.result.update(timed_out=True, return_code=143)
    sandbox.events = {
        "empty": "",
        "input": json.dumps({"type": "session", "id": "session"})
        + "\n"
        + json.dumps({"type": "message", "message": {"role": "user", "content": "task"}}),
        "empty_assistant": json.dumps(
            {"type": "message", "message": {"role": "assistant", "content": [], "stopReason": "aborted"}}
        ),
        "tools": events(stop_reason="aborted"),
    }[activity]
    download = sandbox.download

    async def missing_policy(source, destination):
        if source.endswith("/provider_plugin/policy.ready"):
            if receipt is None:
                raise FileNotFoundError(source)
            Path(destination).write_text(receipt)
        else:
            await download(source, destination)

    sandbox.download = missing_policy
    with TestClient(served_app(agent), raise_server_exceptions=False) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        startup_timeout = receipt is None and activity in {"empty", "input"}
        if startup_timeout:
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "incomplete"
            assert response.json()["error"] is None
            assert response.json()["output"] == []
            # Startup counts toward the task budget, so the reply names the time limit that ended it.
            assert json.loads(response.json()["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_timeout"}
        else:
            replay_policy_failure(response)
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200
        observations = closed.json()["agent_observations"]
        assert "provider_replay_policy_unconfirmed" in [gap["code"] for gap in observations["gaps"]]
        assert observations["records"][0]["status"] == ("incomplete" if startup_timeout else "failed")
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


def test_startup_crash_without_receipt_keeps_the_worker_error(setup):
    agent, sandbox = setup
    sandbox.result.update(return_code=1)
    sandbox.events = ""
    sandbox.stderr = "Error: Config validation failed: plugins.load.paths"
    download = sandbox.download

    async def missing_policy(source, destination):
        if source.endswith("/provider_plugin/policy.ready"):
            raise FileNotFoundError(source)
        await download(source, destination)

    sandbox.download = missing_policy
    with TestClient(served_app(agent), raise_server_exceptions=False) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        cause = replay_policy_failure(response)
        assert "OpenClaw exited 1: Error: Config validation failed" in cause.failure_reason
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200
        assert closed.json()["agent_observations"]["records"][0]["status"] == "failed"
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("envelope", ["text", "usage"])
def test_startup_timeout_requires_no_stdout_output_or_usage(setup, envelope):
    """A timed-out run whose answer or usage reached only stdout was active, so it still needs the receipt."""
    agent, sandbox = setup
    sandbox.result.update(timed_out=True, return_code=143)
    sandbox.events = ""
    sandbox.stdout = json.dumps(
        {"payloads": [{"text": "partial answer"}]}
        if envelope == "text"
        else {"payloads": [], "meta": {"agentMeta": {"usage": {"input": 7, "output": 3}}}}
    )
    download = sandbox.download

    async def missing_policy(source, destination):
        if source.endswith("/provider_plugin/policy.ready"):
            raise FileNotFoundError(source)
        await download(source, destination)

    sandbox.download = missing_policy
    with TestClient(served_app(agent), raise_server_exceptions=False) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        replay_policy_failure(response)
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200
        assert closed.json()["agent_observations"]["records"][0]["status"] == "failed"
    sandbox.disconnect.assert_awaited_once()


async def test_interrupted_rejected_model_attempts_keep_invocation_ownership(setup) -> None:
    from nemo_gym.trajectory import ModelCallRecord, join_agent_model_calls

    agent, sandbox = setup
    failure = {
        "type": "message",
        "message": {"role": "assistant", "content": [], "stopReason": "error", "errorMessage": "429 retry"},
    }
    sandbox.events = "\n".join(json.dumps(failure) for _ in range(2))
    sandbox.blocked = True
    request, session_id, task = await activate(agent, sandbox)
    close = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    with pytest.raises(asyncio.CancelledError):
        await task
    config = json.loads(sandbox.files[f"{sandbox.directory}/home/.openclaw/openclaw.json"])
    root = close.agent_observations.records[0]
    assert config["models"]["providers"]["nemo"]["headers"] == {"x-session-id": root.invocation_id}
    assert root.model_calls == []
    captured = [
        ModelCallRecord(model_call_id=f"attempt-{i}", client_session_id=root.invocation_id, call_index=i)
        for i in range(2)
    ]
    joined = join_agent_model_calls(close.agent_observations, captured)
    assert [ref.model_call_id for ref in joined.records[0].model_calls] == ["attempt-0", "attempt-1"]
    assert "model_call_ownership_unavailable" not in [gap.code for gap in joined.gaps]
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("ending", ["failover_stderr", "error_envelope"])
@pytest.mark.parametrize("exit_code", [0, 1])
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize(
    "message,status",
    [
        ("400 controlled model failure", 400),
        ("HTTP 413: too long", 413),
        ("422 invalid request", 422),
        ("429 busy", 429),
        ("500 upstream failed", 500),
        ("provider failed with 400 attempts", None),
    ],
)
def test_terminal_model_error_retains_response_and_cause(setup, partial, message, status, exit_code, ending):
    agent, sandbox = setup
    sandbox.result["return_code"] = exit_code
    if ending == "failover_stderr":
        # 2026.6.11 throws FailoverError.
        sandbox.stderr = (
            "diagnostics\nFailoverError: LLM request failed: provider rejected the request schema or tool payload.\n"
        )
    else:
        # 2026.11.5 prints an error envelope on stdout.
        sandbox.stderr = "diagnostics\n[openclaw] For help, run `openclaw doctor`.\n"
        sandbox.stdout = json.dumps(
            {"ok": False, "error": {"type": "cli_error", "message": f"LLM request rejected: {message}"}}, indent=2
        )
    transcript = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    final = transcript[2]["message"]
    final.update(errorMessage=message, content=[], usage={"input": 0, "output": 0})
    final.pop("responseId")
    if not partial:
        transcript = [transcript[2]]
    # A synthetic CLI summary must not hide the model error or inflate usage.
    transcript.append(
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "api": "cli",
                "stopReason": "stop",
                "content": [],
                "usage": {"input": 999, "output": 999},
            },
        }
    )
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        path = "/ng-rollout/openclaw-smoke-a2/v1/responses"
        response = client.post(path, json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "failed"
        assert body["error"]["message"] == message
        expected = (
            {"failure_kind": "unknown"}
            if status is None
            else {
                "failure_kind": "model_request_error",
                "status_code": status,
            }
        )
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == expected
        assert body["usage"]["total_tokens"] == (15 if partial else 0)
        assert any(item["type"] == "function_call_output" for item in body["output"]) == partial
        assert client.post(path, json={"input": "task"}).json() == body
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
        assert closed["agent_observations"]["records"][0]["status"] == "failed"
    sandbox.launch.assert_awaited_once()


@pytest.mark.parametrize(
    "stop_reason,message,envelope_error,expected",
    [
        ("error", "Connection error.", None, {"failure_kind": "model_transport_error"}),
        ("error", "terminated", None, {"failure_kind": "model_transport_error"}),
        (
            "aborted",
            "LLM idle timeout (2s): no response from model",
            None,
            {"failure_kind": "model_transport_error"},
        ),
        (
            None,
            "Context overflow: prompt too large for the model (precheck).",
            "context_overflow",
            {"failure_kind": "model_context_limit"},
        ),
        (
            "error",
            "Context window exceeded: estimated input 130980 tokens leaves only 92 tokens for output.",
            None,
            {"failure_kind": "model_context_limit"},
        ),
        (
            "error",
            "400 maximum context length exceeded",
            "context_overflow",
            {"failure_kind": "model_context_limit"},
        ),
    ],
)
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("exit_code", [0, 1])
def test_model_transport_and_context_errors_reach_environment(
    setup, stop_reason, message, envelope_error, expected, partial, exit_code
):
    from nemo_gym.agents import AgentOutcomePolicyConfig, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    transcript = [json.loads(line) for line in events(stop_reason=stop_reason).splitlines()]
    transcript[2]["message"].update(errorMessage=message, content=[], usage={"input": 0, "output": 0})
    if stop_reason is None:
        transcript = transcript[:2] if partial else []
    elif not partial:
        transcript = [transcript[2]]
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    sandbox.result["return_code"] = exit_code
    if exit_code:
        # 2026.11.5 exits 1 after printing its result envelope with the run's error.
        kind = envelope_error or "incomplete_turn"
        sandbox.stdout = json.dumps(
            {"payloads": [{"text": "failed", "isError": True}], "meta": {"error": {"kind": kind, "message": message}}}
        )
    elif envelope_error:
        sandbox.stdout = json.dumps({"meta": {"error": {"kind": envelope_error, "message": message}}})
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        context_limit = expected["failure_kind"] == "model_context_limit"
        # A context-limit stop is a limit of the run: incomplete and without an error. A transport error is a failure.
        assert body["status"] == ("incomplete" if context_limit else "failed")
        assert body["error"] == (None if context_limit else {"code": "server_error", "message": message})
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == expected
        assert any(item["type"] == "function_call_output" for item in body["output"]) == partial
        if context_limit and not partial:
            assert body["output"] == []
        # The outcome policy routes failed responses only, so the partial work of a context-limit stop is verified
        # whatever the policy says for that kind. A transport error is retried.
        assert agent_outcome_policy(NeMoGymResponse.model_validate(body)).value == (
            "verify" if context_limit else "retry"
        )
        policy = AgentOutcomePolicyConfig(by_failure_kind={"model_context_limit": "fail"})
        assert agent_outcome_policy(NeMoGymResponse.model_validate(body), config=policy).value == (
            "verify" if context_limit else "retry"
        )
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


@pytest.mark.parametrize("top_level", [False, True])
def test_later_openclaw_error_is_not_a_context_limit(setup, top_level):
    agent, sandbox = setup
    historical_error = "Context window exceeded: estimated input 130980 tokens leaves only 92 tokens for output."
    final_error = "The later model turn returned no final answer."
    transcript = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    transcript[2]["message"].update(errorMessage=historical_error, content=[], usage={"input": 0, "output": 0})
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    sandbox.stderr = f"{historical_error}\nauto-compaction recovery attempt succeeded\n"
    error = {"kind": "incomplete_turn", "message": final_error}
    sandbox.stdout = json.dumps({"ok": False, "error": error} if top_level else {"meta": {"error": error}})
    sandbox.result["return_code"] = 1

    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "failed"
        assert body["error"]["message"] == final_error
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "unknown"}


@pytest.mark.parametrize(
    "stop_reason,message",
    [
        # The CLI's own precheck: no model call is made.
        (None, "Context overflow: prompt too large for the model (precheck)."),
        # The provider refused the prompt; the CLI's envelope types the refusal.
        ("error", "400 maximum context length exceeded"),
    ],
)
@pytest.mark.parametrize("partial", [False, True])
# 1 with FailoverError is how 2026.6.11 surfaces a provider refusal; the others show the exit code is not consulted.
@pytest.mark.parametrize("exit_code,stderr", [(0, ""), (1, "FailoverError: context"), (1, "diagnostics"), (2, "")])
def test_context_overflow_is_incomplete_and_verified(setup, stop_reason, message, partial, exit_code, stderr):
    from nemo_gym.agents import AgentOutcomePolicyConfig, OutcomeAction, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    sandbox.result["return_code"] = exit_code
    sandbox.stderr = stderr
    transcript = [json.loads(line) for line in events(stop_reason=stop_reason).splitlines()]
    transcript[2]["message"].update(errorMessage=message, content=[], usage={"input": 0, "output": 0})
    if stop_reason is None:
        transcript = transcript[:2] if partial else []
    elif not partial:
        transcript = [transcript[2]]
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    sandbox.stdout = json.dumps({"meta": {"error": {"kind": "context_overflow", "message": message}}})
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        path = "/ng-rollout/openclaw-smoke-a2/v1/responses"
        response = client.post(path, json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["status"], body["error"]) == ("incomplete", None)
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "model_context_limit"}
        # The partial work is kept for the verifier.
        assert [item["type"] for item in body["output"]] == (
            ["reasoning", "function_call", "function_call_output"] if partial else []
        )
        assert body["usage"]["total_tokens"] == (15 if partial else 0)
        typed = NeMoGymResponse.model_validate(body)
        # The outcome policy routes failed responses only: an incomplete one is verified under every action.
        assert agent_outcome_policy(typed) == OutcomeAction.VERIFY
        for action in (OutcomeAction.FAIL, OutcomeAction.RETRY, OutcomeAction.VERIFY):
            policy = AgentOutcomePolicyConfig(by_failure_kind={"model_context_limit": action})
            assert agent_outcome_policy(typed, config=policy) == OutcomeAction.VERIFY
        assert client.post(path, json={"input": "task"}).json() == body
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
        assert closed["agent_observations"]["records"][0]["status"] == "incomplete"
    sandbox.launch.assert_awaited_once()


def test_context_overflow_does_not_hide_a_failed_cleanup(setup):
    agent, sandbox = setup
    sandbox.result["error"] = "cleanup failed"
    sandbox.events = ""
    sandbox.stdout = json.dumps({"meta": {"error": {"kind": "context_overflow", "message": "Context overflow"}}})
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 502, response.text
        assert response.json()["detail"] == "cleanup failed"
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.json()["agent_observations"]["records"][0]["status"] == "failed"


@pytest.mark.parametrize(
    "failure",
    [
        "abort",
        "worker_exit",
        "worker_exit_with_error_envelope",
        "worker_exit_with_run_error",
        "cleanup",
        "untyped_envelope",
    ],
)
def test_runtime_failures_do_not_become_model_outcomes(setup, failure):
    agent, sandbox = setup
    message = "Request was aborted." if failure == "abort" else "LLM idle timeout (2s): no response from model"
    transcript = [json.loads(line) for line in events(stop_reason="aborted").splitlines()]
    transcript[2]["message"]["errorMessage"] = message
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    if failure == "worker_exit":
        sandbox.result["return_code"] = 1
        sandbox.stderr = "unexpected worker exception"
    elif failure == "worker_exit_with_error_envelope":
        # An error envelope alone does not make an exit a model failure: the transcript must end in one.
        transcript[2]["message"]["errorMessage"] = "Request was aborted."
        sandbox.events = "\n".join(json.dumps(event) for event in transcript)
        sandbox.result["return_code"] = 1
        sandbox.stdout = json.dumps({"ok": False, "error": {"type": "cli_error", "message": "worker failed"}})
    elif failure == "worker_exit_with_run_error":
        # Nor does a result envelope's error: an aborted request that is not an idle timeout is no model failure.
        transcript[2]["message"]["errorMessage"] = "Request was aborted."
        sandbox.events = "\n".join(json.dumps(event) for event in transcript)
        sandbox.result["return_code"] = 1
        sandbox.stdout = json.dumps(
            {"meta": {"error": {"kind": "incomplete_turn", "message": "Request was aborted."}}}
        )
    elif failure == "cleanup":
        sandbox.result["error"] = "cleanup failed"
    elif failure == "untyped_envelope":
        sandbox.events = ""
        sandbox.stdout = json.dumps({"meta": {"error": {"kind": "runtime_error", "message": "failed"}}})
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 502, response.text
        client.post("/v1/agent_sessions/close", json=close_body(session_id))


def test_supervisor_timeout_is_not_a_model_transport_error(setup):
    agent, sandbox = setup
    sandbox.result.update(timed_out=True, return_code=143)
    transcript = [json.loads(line) for line in events(stop_reason="aborted").splitlines()]
    transcript[2]["message"]["errorMessage"] = "LLM idle timeout (2s): no response from model"
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "incomplete"
        # The whole-run deadline is the run's time limit, whatever the last model call's abort message says.
        assert json.loads(response.json()["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_timeout"}
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


@pytest.mark.parametrize("stdout", ["", json.dumps({"meta": {"error": {"kind": "context_overflow", "message": "x"}}})])
def test_supervisor_timeout_after_a_context_window_error_is_the_time_limit(setup, stdout):
    """The whole-run deadline cut a run whose last model call failed at the context window: graded as a time limit."""
    agent, sandbox = setup
    sandbox.result.update(timed_out=True, return_code=143)
    sandbox.stdout = stdout
    transcript = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    transcript[2]["message"]["errorMessage"] = (
        "Context window exceeded: estimated input 16100 tokens leaves only 0 output tokens within the "
        "16000-token context"
        if not stdout
        else "400 maximum context length exceeded"
    )
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["status"], body["error"]) == ("incomplete", None)
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_timeout"}
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


def test_supervisor_timeout_after_another_model_error_stays_failed(setup):
    agent, sandbox = setup
    sandbox.result.update(timed_out=True, return_code=143)
    transcript = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    transcript[2]["message"]["errorMessage"] = "500 controlled model failure"
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code >= 500
        client.post("/v1/agent_sessions/close", json=close_body(session_id))


def _repeated_tool_failure(tool: str, reason: str) -> str:
    """The sentence OpenClaw 2026.11.5 writes when it ends a turn on a repeated tool failure."""
    return (
        f"OpenClaw stopped this turn: the same {tool} call failed 3 times ({reason}). "
        "Check the tool inputs or service, then use a changed request."
    )


@pytest.mark.parametrize(
    "native_result,expected",
    [
        # The stop OpenClaw decides before the tool runs: the model's call was unusable.
        (
            {
                "stopReason": "error",
                "errorCode": "openclaw_repeated_tool_error",
                "errorMessage": _repeated_tool_failure("write", "invalid arguments"),
            },
            "agent_invalid_output",
        ),
        (
            {"stopReason": "error", "errorMessage": _repeated_tool_failure("mcp.search-docs_v2", "unknown tool")},
            "agent_invalid_output",
        ),
        # A call that failed inside the tool may be the tool's failure.
        (
            {
                "stopReason": "error",
                "errorCode": "openclaw_repeated_tool_error",
                "errorMessage": _repeated_tool_failure("exec", "tool error"),
            },
            "unknown",
        ),
        # The sentence under another error code, inside other text, or on a message that is not an error.
        (
            {
                "stopReason": "error",
                "errorCode": "openclaw_repetitive_output",
                "errorMessage": _repeated_tool_failure("write", "invalid arguments"),
            },
            "unknown",
        ),
        (
            {"stopReason": "error", "errorMessage": "tool said: " + _repeated_tool_failure("write", "unknown tool")},
            "unknown",
        ),
        (
            {"stopReason": "error", "errorMessage": _repeated_tool_failure("write", "invalid arguments") + " More."},
            "unknown",
        ),
        ({"stopReason": "stop", "errorMessage": _repeated_tool_failure("write", "invalid arguments")}, "unknown"),
        # A reply whose tool call OpenClaw cannot use, rejected before any tool runs.
        (
            {"stopReason": "error", "errorMessage": "Provider returned an incomplete or malformed tool call"},
            "agent_invalid_output",
        ),
        (
            {"stopReason": "error", "errorMessage": "Provider returned an incomplete or malformed tool call."},
            "unknown",
        ),
        # A model stream that opened and delivered nothing, as OpenClaw words it for its Chat Completions and
        # Responses transports, with and without the names and the hint that follow.
        (
            {
                "stopReason": "aborted",
                "errorMessage": (
                    "completions HTTP stream opened but did not deliver a first SSE event within 1800000ms after "
                    "streaming headers (first-event timeout). provider=gym api=openai-completions model=policy "
                    "The provider may be stalled while parsing the tool payload; retry with a smaller tool surface "
                    "or enable OPENCLAW_DEBUG_MODEL_PAYLOAD=tools to inspect exposed tools."
                ),
            },
            "model_transport_error",
        ),
        (
            {
                "stopReason": "error",
                "errorMessage": (
                    "responses HTTP stream opened but did not deliver a first SSE event within 300000ms after "
                    "streaming headers (first-event timeout)."
                ),
            },
            "model_transport_error",
        ),
        (
            {
                "stopReason": "aborted",
                "errorMessage": (
                    "The tool printed: HTTP stream opened but did not deliver a first SSE event within 5ms after "
                    "streaming headers (first-event timeout)."
                ),
            },
            "unknown",
        ),
        (
            {
                "stopReason": "stop",
                "errorMessage": (
                    "completions HTTP stream opened but did not deliver a first SSE event within 5ms after "
                    "streaming headers (first-event timeout)."
                ),
            },
            "unknown",
        ),
    ],
)
def test_run_endings_openclaw_reports_in_its_last_message_name_their_cause(setup, native_result, expected):
    agent, _ = setup
    assert agent.classify_outcome(native_result).failure_kind == expected


@pytest.mark.parametrize("error_code", ["openclaw_repeated_tool_error", None])
@pytest.mark.parametrize("exit_code", [0, 1])
def test_turn_stopped_on_a_repeated_unusable_tool_call_is_returned_for_grading(setup, error_code, exit_code):
    from nemo_gym.agents import agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    message = _repeated_tool_failure("write", "invalid arguments")
    transcript = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    # OpenClaw appends the message that ends the turn after the failed calls: no model call, so no usage.
    final = transcript[2]["message"]
    final.update(errorMessage=message, content=[{"type": "text", "text": message}], usage={"input": 0, "output": 0})
    final.pop("responseId")
    if error_code:
        final["errorCode"] = error_code
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    sandbox.result["return_code"] = exit_code
    if exit_code:
        sandbox.stdout = json.dumps(
            {
                "payloads": [{"text": message, "isError": True}],
                "meta": {"error": {"kind": "incomplete_turn", "message": message}},
            }
        )
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "failed"
        assert body["error"]["message"] == message
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_invalid_output"}
        # The work before the stop is kept, and the default policy grades it instead of running the task again.
        assert any(item["type"] == "function_call_output" for item in body["output"])
        assert agent_outcome_policy(NeMoGymResponse.model_validate(body)).value == "verify"
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


def test_turn_stopped_on_a_tool_that_kept_failing_is_still_retried(setup):
    from nemo_gym.agents import agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    message = _repeated_tool_failure("exec", "tool error")
    transcript = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    transcript[2]["message"].update(errorMessage=message, errorCode="openclaw_repeated_tool_error")
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "unknown"}
        assert agent_outcome_policy(NeMoGymResponse.model_validate(body)).value == "retry"
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


def test_model_stream_that_delivers_no_first_event_reaches_environment_as_a_transport_error(setup):
    from nemo_gym.agents import agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    message = (
        "completions HTTP stream opened but did not deliver a first SSE event within 1800000ms after streaming "
        "headers (first-event timeout). provider=gym api=openai-completions model=policy The provider may be "
        "stalled while parsing the tool payload; retry with a smaller tool surface or enable "
        "OPENCLAW_DEBUG_MODEL_PAYLOAD=tools to inspect exposed tools."
    )
    transcript = [json.loads(line) for line in events(stop_reason="aborted").splitlines()]
    transcript[2]["message"].update(errorMessage=message, content=[], usage={"input": 0, "output": 0})
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    sandbox.result["return_code"] = 1
    sandbox.stdout = json.dumps(
        {"payloads": [{"text": "failed", "isError": True}], "meta": {"error": {"kind": "incomplete_turn"}}}
    )
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "failed"
        assert body["error"]["message"] == message
        assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "model_transport_error"}
        assert agent_outcome_policy(NeMoGymResponse.model_validate(body)).value == "retry"
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


# The lines OpenClaw 2026.11.5 leaves on stderr when its reply watchdog stops a run and the CLI exits 1.
_STALLED_TASK = (
    "[diagnostic] reply watchdog: sessionKey=agent:main:explicit:s1 action=warn reason=no_semantic_progress\n"
    '[diagnostic] lane task error: lane=main durationMs=1822471 error="Reply operation stalled" '
    "errorName=AbortError taskKind=turn sessionKey=agent:main:explicit:s1 runId=r1 modelFallbackCandidate=true\n"
    "[model-fallback/decision] model fallback chain stopped: reason=caller_signal_aborted candidate=gym/policy "
    "errorName=AbortError\n"
    "[openclaw] The CLI command failed.\n[openclaw] For help, run `openclaw doctor`.\n"
)


def test_run_the_reply_watchdog_stopped_stays_a_runtime_failure(setup):
    """The watchdog's stop does not say whether the model or a tool made no progress, so it reports no cause."""
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.stderr = _STALLED_TASK
    # Every tool call in the transcript has its result: even then the stop is not reported as the model's.
    sandbox.events = "\n".join(events().splitlines()[:2])
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 502, response.text
        assert "Reply operation stalled" in response.json()["detail"]
        client.post("/v1/agent_sessions/close", json=close_body(session_id))


@pytest.mark.parametrize("transcript_available", [False, True])
async def test_capture_header_owns_rejected_attempts_in_each_session(setup, transcript_available):
    from nemo_gym.trajectory import ModelCallRecord, join_agent_model_calls

    agent, sandbox = setup
    if not transcript_available:
        sandbox.events = ""
    else:
        # Do not let a stale native session header replace the configured capture owner.
        sandbox.events = json.dumps({"type": "session", "id": "other-session"}) + "\n" + events()
    states = [await agent._seed_agent_session_state(seed()) for _ in range(2)]
    owners = []
    for state in states:

        async def execute(payload, **kwargs):
            provider = payload["config"]["models"]["providers"]["nemo"]
            owner = provider["headers"]["x-session-id"]
            assert owner == payload["command"][payload["command"].index("--session-id") + 1]
            assert owner != state.request.episode_id.capture_key
            assert state.request.episode_id.capture_key in provider["baseUrl"]
            owners.append(owner)
            state.session.artifacts = {
                f"home/.openclaw/agents/main/sessions/{owner}.jsonl": sandbox.events,
                "stdout.log": "",
                "provider_plugin/policy.ready": "nemo-gym-replay-v1\n",
            }
            state.session.cleanup = sandbox.result

        with patch.object(state, "execute", execute):
            if transcript_available:
                await agent._sandbox_response(
                    state, NeMoGymResponseCreateParamsNonStreaming(input="task"), prompt="task", system=""
                )
            else:
                with pytest.raises(HTTPException, match="no terminal assistant"):
                    await agent._sandbox_response(
                        state, NeMoGymResponseCreateParamsNonStreaming(input="task"), prompt="task", system=""
                    )
        assert state.observations.records[0].invocation_id == owners[-1]
        assert "model_call_ownership_unavailable" not in {gap.code for gap in state.observations.gaps}
    assert owners[0] != owners[1]
    calls = [
        ModelCallRecord(model_call_id=f"attempt-{i}", client_session_id=owner, call_index=i, status_code=429)
        for i, owner in enumerate([owners[0], owners[0], owners[1]])
    ]
    for state, expected in zip(states, [["attempt-0", "attempt-1"], ["attempt-2"]]):
        joined = join_agent_model_calls(state.observations, calls)
        assert [call.model_call_id for call in joined.records[0].model_calls if call.model_call_id] == expected
        assert join_agent_model_calls(joined, calls).model_dump() == joined.model_dump()
        await state.close(1)


def keep_history_in_sqlite(sandbox, export):
    """Make the fake worker keep history only in SQLite, as OpenClaw 2026.11.5 does, and route the export exec."""
    wait_exit = sandbox.wait_exit

    async def without_jsonl():
        code = await wait_exit()
        session_id = sandbox.directory.rsplit("/", 1)[-1]
        del sandbox.files[f"{sandbox.directory}/home/.openclaw/agents/main/sessions/{session_id}.jsonl"]
        return code

    sandbox.wait_exit = without_jsonl
    run_exec = sandbox.run_exec

    async def exec_with_export(command, **kwargs):
        if "export_sessions.mjs" in command:
            return await export(shlex.split(command), **kwargs)
        return await run_exec(command, **kwargs)

    sandbox.exec.side_effect = exec_with_export


def test_sqlite_transcript_is_exported_when_the_jsonl_is_absent(setup):
    agent, sandbox = setup
    sandbox.download = AsyncMock(wraps=sandbox.download)
    calls = []

    async def export(argv, **kwargs):
        calls.append((argv, kwargs))
        destination, session_id = argv[4], argv[5]
        sandbox.files[f"{destination}/main/sessions/{session_id}.jsonl"] = sandbox.events
        return SimpleNamespace(error_type=None, return_code=0, stdout="", stderr="")

    keep_history_in_sqlite(sandbox, export)
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "Fix the code"})
        response.raise_for_status()
        body = response.json()
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        closed.raise_for_status()

    directory = sandbox.directory
    runtime = f"/tmp/nemo-gym-openclaw-node-24.22.3-{agent.config.openclaw_version}"
    [(argv, kwargs)] = calls
    node, script, launcher, state_dir, destination, session_id = argv
    assert node == f"{runtime}/node/bin/node"
    assert script == f"{directory}/export_sessions.mjs"
    # The exporter is staged with the activation, not written during collection.
    assert sandbox.files[script] == Path(openclaw_sandbox.__file__).with_name("export_sessions.mjs").read_text()
    assert launcher == f"{runtime}/openclaw/node_modules/openclaw/openclaw.mjs"
    assert state_dir == f"{directory}/home/.openclaw"
    downloaded = [call.args[0] for call in sandbox.download.await_args_list]
    assert f"{directory}/home/.openclaw/agents/main/sessions/{session_id}.jsonl" not in downloaded
    assert f"{destination}/main/sessions/{session_id}.jsonl" in downloaded
    assert destination.startswith(f"{directory}/transcripts-")
    assert session_id == directory.rsplit("/", 1)[-1]
    assert kwargs == {"cwd": directory, "timeout_s": 30}
    assert [item["type"] for item in body["output"]] == [
        "reasoning",
        "function_call",
        "function_call_output",
        "message",
    ]
    assert body["output"][1]["call_id"] == body["output"][2]["call_id"] == "tool-1"
    observations = closed.json()["agent_observations"]
    assert "agent_transcript_unavailable" not in {gap["code"] for gap in observations["gaps"]}
    assert len(observations["records"][0]["model_calls"]) == 2


@pytest.mark.parametrize(
    "result",
    [
        SimpleNamespace(error_type=None, return_code=1, stdout="", stderr="Cannot find module openclaw/plugin-sdk"),
        SimpleNamespace(error_type="timeout", return_code=None, stdout=None, stderr=None),
        # The script exits 0 but the selected session is not in the store.
        SimpleNamespace(error_type=None, return_code=0, stdout="", stderr=None),
    ],
    ids=["exit_1", "timeout", "session_missing"],
)
def test_failed_sqlite_export_fails_the_turn_as_a_runtime_error(setup, result, caplog):
    agent, sandbox = setup
    sandbox.stdout = json.dumps(
        {"payloads": [{"text": "Envelope answer"}], "meta": {"agentMeta": {"usage": {"input": 4, "output": 2}}}}
    )

    async def export(argv, **kwargs):
        return result

    keep_history_in_sqlite(sandbox, export)
    with caplog.at_level(logging.WARNING), TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        closed.raise_for_status()

    # Without the transcript there is no terminal assistant result: a runtime failure, never a graded answer.
    assert response.status_code == 502, response.text
    assert "OpenClaw produced no terminal assistant result" in response.text
    assert "agent_transcript_unavailable" in {gap["code"] for gap in closed.json()["agent_observations"]["gaps"]}
    assert "OpenClaw transcript unavailable for" in caplog.text
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [(7, 0, 7), (7, 5, 12), (7, None, None), (7, -1, None), (7, True, None), (7, 2.0, None)],
)
def test_sandbox_reasoning_tokens_sum_only_when_every_call_reports_them(setup, first, second, expected):
    agent, sandbox = setup
    transcript = [json.loads(line) for line in events().splitlines()]
    transcript[0]["message"]["usage"]["reasoningTokens"] = first
    if second is not None:
        transcript[2]["message"]["usage"]["reasoningTokens"] = second
    sandbox.events = "\n".join(json.dumps(event) for event in transcript)
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        response.raise_for_status()
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        closed.raise_for_status()
    assert response.json()["usage"]["output_tokens_details"]["reasoning_tokens"] == expected
    gaps = {gap["code"] for gap in closed.json()["agent_observations"]["gaps"]}
    assert ("reasoning_token_usage_unavailable" in gaps) == (expected is None)


async def test_sandbox_envelope_fallback_never_reports_reasoning_tokens(setup):
    agent, sandbox = setup
    request, session_id, task = await activate(agent, sandbox)
    await task
    state = agent._session_records[session_id].state
    state.session.artifacts = {
        "stdout.log": json.dumps(
            {
                "payloads": [{"text": "Retained final output."}],
                "meta": {"agentMeta": {"usage": {"input": 10, "output": 3, "reasoningTokens": 4}}},
            }
        )
    }
    response = await agent._collect_sandbox_response(
        state, NeMoGymResponseCreateParamsNonStreaming(input="task"), prompt="task", system=""
    )
    # The envelope total counts a call without a count as zero, so it never stands in for per-call counts.
    assert response.usage.output_tokens_details.reasoning_tokens is None
    assert "reasoning_token_usage_unavailable" in {gap.code for gap in state.observations.gaps}


@pytest.mark.parametrize("compaction_timeout_seconds", [None, 900])
def test_the_summarization_timeout_reaches_the_session_config_only_when_configured(setup, compaction_timeout_seconds):
    """The memory flush before a compaction is always off. Set, the timeout is the one setting added."""
    agent, sandbox = setup
    agent.config.compaction_timeout_seconds = compaction_timeout_seconds
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"}).raise_for_status()
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()
    config = json.loads(sandbox.files[f"{sandbox.directory}/home/.openclaw/openclaw.json"])
    defaults = config["agents"]["defaults"]

    expected = {"memoryFlush": {"enabled": False}}
    if compaction_timeout_seconds is not None:
        expected["timeoutSeconds"] = 900
    assert defaults.pop("compaction") == expected
    assert "compaction" not in json.dumps(config)
    assert set(defaults) == {"workspace", "skipBootstrap", "skills", "model", "sandbox", "memorySearch"}


@pytest.mark.parametrize(
    ("version", "relocated"),
    [("2026.6.11", False), ("2026.7.1", False), ("2026.8.1", True), ("2026.11.5", True), ("2026.11.5-1", True)],
)
def test_memory_search_setting_and_tool_search_follow_the_pinned_release(setup, version, relocated):
    agent, sandbox = setup
    agent.config.openclaw_version = version
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        response.raise_for_status()
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()
    config = json.loads(sandbox.files[f"{sandbox.directory}/home/.openclaw/openclaw.json"])
    if relocated:
        assert config["memory"] == {"search": {"enabled": False}}
        assert "memorySearch" not in config["agents"]["defaults"]
    else:
        assert config["agents"]["defaults"]["memorySearch"] == {"enabled": False}
        assert "memory" not in config
    # Every pin accepts the key; 2026.11.5 would otherwise hide MCP grant tools behind tool_search.
    assert config["tools"]["toolSearch"] is False
    # Every pin accepts these keys too: no scheduled memory turn, and no memory file written into the workspace.
    assert config["plugins"]["entries"]["memory-core"] == {"config": {"dreaming": {"enabled": False}}}
    assert config["plugins"]["entries"]["nemo-gym"] == {"enabled": True}
    assert config["agents"]["defaults"]["compaction"]["memoryFlush"] == {"enabled": False}


@pytest.mark.parametrize(
    ("report", "accepted"),
    [
        ("2026.6.11\n24.22.3\n>=22.19.0", True),
        # Each of these differs from the accepted report in one field only.
        ("2026.5.1\n24.22.3\n>=22.19.0", False),
        ("2026.6.110\n24.22.3\n>=22.19.0", False),
        ("2026.6.11\n22.18.0\n>=22.19.0", False),
        ("2026.6.11\n24.22.3\nundefined", False),
        ("2026.6.11\n24.22.3\n", False),
        ("2026.6.11\n24.22.3\n>=22.19.0\nextra", False),
        ("2026.6.11", False),
    ],
    ids=[
        "match",
        "other_version",
        "version_prefix",
        "old_node",
        "no_engine_range",
        "empty_range",
        "extra",
        "one_line",
    ],
)
def test_runtime_report_matches_version_and_engine_range(report, accepted):
    assert _runtime_matches(report, "2026.6.11") is accepted


def test_session_settings_keep_two_same_model_retries(setup):
    """Gym's model server retries upstream failures itself; 2026.11.5 would otherwise retry a rate limit 15 times."""
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"}).raise_for_status()
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()
    settings = json.loads(sandbox.files[f"{sandbox.directory}/home/.openclaw/agents/main/agent/settings.json"])
    assert settings == {"retry": {"provider": {"maxRetries": 2}}}
