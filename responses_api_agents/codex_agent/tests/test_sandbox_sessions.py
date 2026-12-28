# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import time
import tomllib
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    AGENT_TIMEOUT_METADATA_KEY,
    HARNESS_RUNNER_FILE,
    HARNESS_RUNNER_SCRIPT,
    AgentCloseSessionRequest,
    AgentOutcome,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    OutcomeAction,
    RolloutStopRequest,
    SandboxSession,
    agent_outcome_policy,
    is_harness_termination_failure,
    parse_cleanup_receipt,
    raises_agent_failure,
)
from nemo_gym.client import ServerClient
from nemo_gym.core import (
    PROVIDER_IO_TIMEOUT,
    PROVIDER_OOM_KILLED,
    PROVIDER_STATUS_UNAVAILABLE,
    EpisodeId,
    FailureHeader,
    FailureReport,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NgFailureEvent,
    TaskId,
)
from nemo_gym.data.tasks.harbor import load_task, materialize_task
from nemo_gym.sandbox import (
    MEDIA_DIRECTORY,
    SandboxStatus,
    SandboxTransferError,
    SandboxUnavailableError,
    sandbox_failure,
)
from nemo_gym.trajectory import NG_AGENT_SANDBOX_OBSERVATION_KEY, SandboxObservation
from responses_api_agents.codex_agent.app import (
    _SANDBOX_SESSION_KEY,
    MODEL_API_KEY_ENV,
    CodexAgent,
    CodexAgentConfig,
    _model_endpoint_error,
)
from responses_api_agents.codex_agent.sandbox import LAUNCHER_FILE, CodexSandboxSession


def seed() -> AgentSeedSessionRequest:
    return AgentSeedSessionRequest(
        agent_session_id="codex-test-session",
        episode_id=EpisodeId(rollout_id="codex-smoke", attempt=2),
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


@pytest.mark.parametrize("version,warn", [("0.144.4", False), ("0.145.0", True)])
def test_session_warns_about_untested_codex_version(setup, caplog, version, warn):
    agent, sandbox = setup
    agent.config.codex_version = version
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()
    assert ("error classification and transcript parsing are validated on 0.144.4" in caplog.text) == warn


def events(*, stop_reason="stop") -> str:
    items = [
        {"type": "item.completed", "item": {"id": "think-1", "type": "reasoning", "text": "Inspect the repository"}},
        {"type": "item.started", "item": {"id": "tool-1", "type": "command_execution", "command": "pwd"}},
        {
            "type": "item.completed",
            "item": {
                "id": "tool-1",
                "type": "command_execution",
                "command": "pwd",
                "aggregated_output": "/app",
                "exit_code": 0,
                "status": "completed",
            },
        },
        {"type": "item.completed", "item": {"id": "msg-1", "type": "agent_message", "text": "Fixed"}},
    ]
    if stop_reason == "stop":
        items.append(
            {"type": "turn.completed", "usage": {"input_tokens": 17, "output_tokens": 5, "cached_input_tokens": 2}}
        )
    else:
        items.append({"type": "turn.failed", "error": {"message": "model error"}})
    return "\n".join(json.dumps([float(i), event]) for i, event in enumerate(items))


class Sandbox:
    # Like OpenSandbox in background mode: a stop's upload never waits behind the running worker.
    uploads_independent_of_execs = True

    def __init__(self):
        self.files = {}
        self.result = {
            "return_code": 0,
            "timed_out": False,
            "cleanup_confirmed": True,
            "error": None,
            "hostname": "task-container",
            "pid": 123,
        }
        self.events = events()
        # False: the worker ends before it opens its transcript, so it leaves no events.jsonl.
        self.writes_events = True
        self.blocked = False
        self.started = asyncio.Event()
        self.exited = asyncio.Event()
        self.exec = AsyncMock(
            side_effect=self.execute,
            return_value=SimpleNamespace(error_type=None, return_code=0, stdout="", stderr=""),
        )
        self.stop = AsyncMock()
        self.disconnect = AsyncMock()
        self.launch = AsyncMock(side_effect=self.create)
        self.signals = []

    async def upload(self, source, destination):
        data = Path(source).read_bytes()
        try:
            self.files[destination] = data.decode()
        except UnicodeDecodeError:
            self.files[destination] = data
        if destination.endswith("/expire.request"):
            # The supervisor ends the harness as at its deadline; before launch, it never starts it.
            self.result.update(timed_out=True, return_code=-signal.SIGTERM if hasattr(self, "directory") else None)
            self.exited.set()

    async def download(self, source, destination):
        Path(destination).write_text(self.files[source])

    def publish(self):
        self.files[f"{self.directory}/cleanup.json"] = json.dumps(
            {key: value for key, value in self.result.items() if key not in ("hostname", "pid")}
        )
        self.files[f"{self.directory}/runtime.json"] = json.dumps(
            {key: self.result[key] for key in ("hostname", "pid")}
        )
        if self.writes_events:
            self.files[f"{self.directory}/events.jsonl"] = self.events

    async def execute(self, command, **kwargs):
        if command.startswith("rm -f -- "):
            for path in shlex.split(command)[3:]:
                self.files.pop(path, None)
        for source, destination in re.findall(r"mv -f -- (\S+) (\S+)", command):
            self.files[shlex.split(destination)[0]] = self.files.pop(shlex.split(source)[0])
        if "exec bash " in command and "process_supervisor.sh" in command:
            return await self.launch(command=command, **kwargs)
        if command.startswith("tail -c "):
            # preserve_failure_artifacts trims a log inside the sandbox before downloading it.
            limit, source, _, target = shlex.split(command)[2:6]
            if source not in self.files:
                return SimpleNamespace(error_type=None, return_code=1, stdout="", stderr=f"tail: {source}: missing")
            self.files[target] = self.files[source][-int(limit) :]
            return SimpleNamespace(error_type=None, return_code=0, stdout="", stderr="")
        if command.startswith("readlink ") and "launch.claim" in command:
            # stop_and_confirm_cleanup asks who won the launch claim.
            return SimpleNamespace(error_type=None, return_code=0, stdout="launch\n", stderr="")
        if "echo absent" in command:
            # The adapter checks whether a stopped worker left a transcript.
            present = any(path.endswith("/events.jsonl") for path in self.files)
            return SimpleNamespace(
                error_type=None, return_code=0, stdout="present\n" if present else "absent\n", stderr=""
            )
        if "touch " in command and "stop.request" in command:
            self.signals.append("SIGTERM")
            if hasattr(self, "directory"):
                self.result["timed_out"] = True
                self.publish()
                self.exited.set()
        return self.exec.return_value

    async def create(self, **kwargs):
        payload_path = next(path for path in self.files if path.endswith("/input.json"))
        payload = json.loads(self.files[payload_path])
        assert payload["cwd"] == getattr(self, "expected_workdir", "/app")
        assert kwargs["cwd"] == getattr(self, "expected_workdir", "/app")
        assert "/harness_runner.sh " in kwargs["command"] and "/params.sh" in kwargs["command"]
        if self.result["timed_out"] and self.result["return_code"] is None:
            self.files[f"{payload['directory']}/cleanup.json"] = json.dumps(
                {key: value for key, value in self.result.items() if key not in ("hostname", "pid")}
            )
            self.started.set()
            return self.exec.return_value
        self.directory = payload["directory"]
        self.started.set()
        if not self.blocked:
            self.exited.set()
        await self.exited.wait()
        self.publish()
        return self.exec.return_value


@pytest.fixture
def setup():
    sandbox = Sandbox()
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = OmegaConf.create(
        {"policy": {"responses_api_models": {"openai_model": {"host": "model.example", "port": 9000}}}}
    )
    client._build_server_base_url.return_value = "http://model.example:9000"
    config = CodexAgentConfig(
        name="codex",
        host="localhost",
        port=8001,
        entrypoint="app.py",
        num_workers=1,
        model_server={"type": "responses_api_models", "name": "policy"},
        model="test-model",
        codex_version="0.144.4",
        session_close_timeout_seconds=1,
    )
    module = "responses_api_agents.codex_agent.app"
    with (
        patch(f"{module}.ensure_codex", side_effect=AssertionError("agent sessions must not install host Codex")),
        patch(f"{module}.resolve_provider_config"),
        patch(f"{module}.get_global_config_dict", return_value={}),
        patch(f"{module}.create_provider"),
        patch(f"{module}.AsyncSandbox.connect", AsyncMock(return_value=sandbox)),
    ):
        agent = CodexAgent(config=config, server_client=client)
        yield agent, sandbox


def close_body(session_id):
    return {"agent_session_id": session_id, "episode_id": seed().episode_id.model_dump()}


def test_gzip_rejects_local_execution_before_calling_resources(setup):
    agent, sandbox = setup
    agent.config.gzip_requests_enabled = True
    agent.config.resources_server = {"type": "resources_servers", "name": "resources"}
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/responses", json={"input": "task"})
        assert response.status_code == 422
        assert (
            response.json()["detail"]
            == "Codex requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
        )

        run = client.post("/run", json={"responses_create_params": {"input": "task"}})
        assert run.status_code == 422
        assert (
            run.json()["detail"]
            == "Codex requires an agent session for gzip. Set gzip_requests_enabled=false to run locally."
        )
    agent.server_client.post.assert_not_called()
    sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize("gzip_enabled", [False, True])
def test_gzip_helper_is_uploaded_only_when_enabled(setup, gzip_enabled):
    agent, sandbox = setup
    agent.config.gzip_requests_enabled = gzip_enabled
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        directory = sandbox.directory
        assert (f"{directory}/request_gzip.mjs" in sandbox.files) is gzip_enabled
        payload = json.loads(sandbox.files[f"{directory}/input.json"])
        assert payload["gzip_requests_enabled"] is gzip_enabled


def test_http_agent_session_flow_runs_codex_in_borrowed_sandbox(setup):
    agent, sandbox = setup
    with patch.object(agent, "_run_codex", AsyncMock(side_effect=AssertionError("host Codex must not run"))):
        with TestClient(agent.setup_webserver()) as client:
            created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
            assert created.status_code == 200, created.text
            session_id = created.json()["agent_session_id"]
            directory = agent._session_records[session_id].state.session.session_dir
            assert f"{directory}/process_supervisor.sh" not in sandbox.files
            installer = f"{directory}/install_codex_runtime.sh"
            assert installer in sandbox.files
            staged = {
                "harness_runner.sh": HARNESS_RUNNER_SCRIPT,
                LAUNCHER_FILE: Path(__file__).parents[1] / LAUNCHER_FILE,
            }
            for name, source in staged.items():
                assert sandbox.files[f"{directory}/{name}"] == source.read_text()
            assert agent.config.resources_server is None
            assert not sandbox.launch.called
            assert not any(path.startswith("/app/") for path in sandbox.files)
            install_call = sandbox.exec.await_args_list[1]
            assert install_call.args[0] == (f"bash {installer} /tmp/nemo-gym-codex-node-22.19.0-0.144.4 0.144.4")
            assert install_call.kwargs["timeout_s"] == agent.config.sandbox_install_timeout_seconds
            result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix the code"})
            assert result.status_code == 200, result.text
            assert f"{directory}/process_supervisor.sh" in sandbox.files
            body = result.json()
            assert body["status"] == "completed"
            assert [item["type"] for item in body["output"]] == [
                "reasoning",
                "function_call",
                "function_call_output",
                "message",
            ]
            assert body["usage"]["total_tokens"] == 22
            assert body["usage"]["input_tokens_details"]["cached_tokens"] == 2
            assert body["metadata"]["harness_execution"] == "sandbox"
            assert "_ng_agent_observations" not in body
            payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
            assert payload["prompt"] == "Fix the code"
            assert payload["command"][0].endswith("/node/bin/node")
            assert "PATH" not in payload["env"]
            assert "HOME" not in payload["env"]
            assert not any(key.startswith("XDG_") for key in payload["env"])
            config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
            assert (
                config["model_providers"]["gym"]["base_url"]
                == "http://model.example:9000/ng-rollout/codex-smoke-a2/v1"
            )
            assert payload["command"][-2:] == ["--", "-"]
            closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
            assert closed.status_code == 200, closed.text
            observations = closed.json()["agent_observations"]
            assert observations["source"] == "codex"
            assert "no_sandbox_runtime" not in [gap["code"] for gap in observations["gaps"]]
            assert "model_call_join_key_unavailable" in [gap["code"] for gap in observations["gaps"]]
    assert not any(record.state is not None for record in agent._session_records.values())
    assert agent._local_setup_task is None
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()
    agent.server_client.post.assert_not_called()


@pytest.mark.parametrize("value", [None, 0, -1, True, 1.5, "3"])
def test_sandbox_usage_details_without_measured_positive_counts_are_unknown(setup, value) -> None:
    agent, sandbox = setup
    records = [json.loads(line) for line in sandbox.events.splitlines()]
    records[-1][1]["usage"].update(cached_input_tokens=value, reasoning_output_tokens=value)
    sandbox.events = "\n".join(json.dumps(record) for record in records)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        response = result.json()
        assert response["status"] == "completed"
        assert response["usage"]["total_tokens"] == 22
        assert response["usage"]["input_tokens_details"]["cached_tokens"] is None
        assert response["usage"]["output_tokens_details"]["reasoning_tokens"] is None
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
        gaps = {gap["code"] for gap in closed["agent_observations"]["gaps"]}
        assert {"cached_token_usage_unavailable", "reasoning_token_usage_unavailable"} <= gaps


@pytest.mark.parametrize("unknown_turn", [None, 0, 1])
def test_sandbox_usage_details_require_known_counts_from_every_completed_turn(setup, unknown_turn) -> None:
    agent, sandbox = setup
    records = [json.loads(line) for line in sandbox.events.splitlines()]
    records[-1][1]["usage"]["reasoning_output_tokens"] = 1
    second_usage = {"input_tokens": 7, "output_tokens": 3, "cached_input_tokens": 4, "reasoning_output_tokens": 2}
    if unknown_turn is not None:
        # Missing details at either end must not turn a subtotal into a complete measurement.
        unknown = records[-1][1]["usage"] if unknown_turn == 0 else second_usage
        unknown.pop("cached_input_tokens")
        unknown.pop("reasoning_output_tokens")
    records.append([float(len(records)), {"type": "turn.completed", "usage": second_usage}])
    sandbox.events = "\n".join(json.dumps(record) for record in records)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        response = result.json()
        assert response["status"] == "completed"
        assert response["usage"]["total_tokens"] == 32
        assert response["usage"]["input_tokens_details"]["cached_tokens"] == (6 if unknown_turn is None else None)
        assert response["usage"]["output_tokens_details"]["reasoning_tokens"] == (3 if unknown_turn is None else None)
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
        gaps = {gap["code"] for gap in closed["agent_observations"]["gaps"]}
        assert ("cached_token_usage_unavailable" in gaps) == (unknown_turn is not None)
        assert ("reasoning_token_usage_unavailable" in gaps) == (unknown_turn is not None)


def test_recovered_stream_error_keeps_success_and_available_usage_with_coverage_gap(setup) -> None:
    agent, sandbox = setup
    records = [json.loads(line) for line in sandbox.events.splitlines()]
    records.insert(
        0, [0.0, {"type": "error", "message": "Reconnecting... 1/5 (stream disconnected before completion)"}]
    )
    sandbox.events = "\n".join(json.dumps(record) for record in records)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        response = result.json()
        assert response["status"] == "completed"
        assert response["error"] is None
        assert response["usage"]["total_tokens"] == 22
        assert [item["type"] for item in response["output"]] == [
            "reasoning",
            "function_call",
            "function_call_output",
            "message",
        ]
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
        assert closed["agent_observations"]["records"][0]["status"] == "completed"
        gaps = {gap["code"]: gap for gap in closed["agent_observations"]["gaps"]}
        assert "recovered retries" in gaps["partial_model_usage_unavailable"]["detail"]


def test_sandbox_custom_model_context_budget_reaches_sandbox_config(setup) -> None:
    agent, sandbox = setup
    settings = {
        "model_context_window": 40960,
        "model_auto_compact_token_limit": 32768,
        "tool_output_token_limit": 8192,
    }
    agent.config = CodexAgentConfig(**(agent.config.model_dump() | settings))
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix multiply"})
        assert result.status_code == 200, result.text
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        assert config["model_context_window"] == 40960
        assert config["model_auto_compact_token_limit"] == 32768
        assert config["tool_output_token_limit"] == 8192
        assert config["model"] == "test-model"
        assert config["model_providers"]["gym"]["base_url"] == "http://model.example:9000/ng-rollout/codex-smoke-a2/v1"
        assert config["features"] == {"multi_agent": False, "code_mode": False}
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    assert agent.config.extra_config == {}


def test_codex_provider_retries_and_idle_timeout_reach_sandbox_config(setup) -> None:
    # extra_config is refused in sandbox sessions, so these provider settings have fields of their own.
    agent, sandbox = setup
    agent.config = CodexAgentConfig(
        **(
            agent.config.model_dump()
            | {"request_max_retries": 8, "stream_max_retries": 10, "stream_idle_timeout_ms": 90_000_000}
        )
    )
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix multiply"})
        assert result.status_code == 200, result.text
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    provider = config["model_providers"]["gym"]
    assert (provider["request_max_retries"], provider["stream_max_retries"]) == (8, 10)
    assert provider["stream_idle_timeout_ms"] == 90_000_000


def test_codex_cli_default_features_and_session_state_reach_the_sandbox_launch(setup) -> None:
    # A passthrough model server can relay every tool shape, so a sandbox launch can match a plain
    # `codex exec`: no [features] overrides and, as in every sandbox session, no --ephemeral.
    agent, sandbox = setup
    agent.config.features = {"multi_agent": None, "code_mode": None}
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix multiply"})
        assert result.status_code == 200, result.text
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    assert "features" not in config
    assert config["model_providers"]["gym"]["base_url"] == "http://model.example:9000/ng-rollout/codex-smoke-a2/v1"
    assert "--ephemeral" not in payload["command"]
    assert payload["command"][-2:] == ["--", "-"]


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({}, {}),
        (
            # The fixture's Codex 0.144.4 rejects the [agents] key, so the switch needs another version.
            {"model_catalog_json": "/opt/models/catalog.json", "agents_enabled": False, "codex_version": "0.163.0"},
            {"model_catalog_json": "/opt/models/catalog.json", "agents": {"enabled": False}},
        ),
    ],
    ids=["defaults", "set"],
)
def test_model_catalog_and_agents_table_reach_sandbox_config_only_when_set(setup, settings, expected) -> None:
    # extra_config is refused in sandbox sessions, so these keys have fields of their own.
    agent, sandbox = setup
    agent.config = CodexAgentConfig(**(agent.config.model_dump() | settings))
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix multiply"})
        assert result.status_code == 200, result.text
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    assert {key: config[key] for key in ("model_catalog_json", "agents") if key in config} == expected


def test_direct_run_without_resources_rejected_before_execution(setup):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/run", json={"responses_create_params": {"input": "task"}})
    assert response.status_code == 422
    assert "requires resources_server" in response.json()["detail"]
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
        agent.config.codex_version = "latest"
    else:
        body["tool_accesses"] = [
            {"kind": "direct_http", "name": "tools", "base_url": "http://resources", "required": True}
        ]
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=body).status_code == 422
    sandbox.exec.assert_not_awaited()


def mcp_grant(name="gdpval_resources_server", *, required=True, url="http://resources.example:7000/mcp"):
    return {
        "kind": "mcp",
        "name": name,
        "required": required,
        "connection": {"url": url, "headers": {"X-NeMo-Gym-Session-Token": f"token-{name}"}},
    }


def test_mcp_grants_reach_the_sandbox_codex_config(setup):
    agent, sandbox = setup
    agent.config = CodexAgentConfig(
        **(
            agent.config.model_dump()
            | {
                "mcp_tool_timeout_seconds": 300,
                "tool_accesses": [
                    mcp_grant("search-tools", required=False, url="http://search.example:7100/mcp"),
                    # The episode's grant of the same name replaces this one.
                    mcp_grant(url="http://stale.example:1/mcp"),
                ],
            }
        )
    )
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [
        mcp_grant(),
        # An optional direct HTTP grant stays unused rather than failing the seed.
        {"kind": "direct_http", "name": "direct.tools", "base_url": "http://resources", "required": False},
    ]
    transcript = [json.loads(line) for line in sandbox.events.splitlines()]
    mcp_call = {"id": "mcp-1", "type": "mcp_tool_call", "server": "gdpval_resources_server", "tool": "finish"}
    transcript[-2:-2] = [
        [1.5, {"type": "item.started", "item": mcp_call}],
        [1.6, {"type": "item.completed", "item": mcp_call | {"status": "completed", "arguments": {}}}],
    ]
    sandbox.events = "\n".join(json.dumps(record) for record in transcript)
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=body)
        assert created.status_code == 200, created.text
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        assert [item["name"] for item in result.json()["output"] if item["type"] == "function_call"] == [
            "exec_command",
            "finish",
        ]
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        assert config["mcp_servers"] == {
            "search-tools": {
                "url": "http://search.example:7100/mcp",
                "http_headers": {"X-NeMo-Gym-Session-Token": "token-search-tools"},
                "tool_timeout_sec": 300.0,
            },
            "gdpval_resources_server": {
                "url": "http://resources.example:7000/mcp",
                "http_headers": {"X-NeMo-Gym-Session-Token": "token-gdpval_resources_server"},
                "required": True,
                "tool_timeout_sec": 300.0,
            },
        }
        payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
        # The token reaches Codex only through its config, never the command line.
        assert "token-gdpval_resources_server" not in json.dumps(payload)
        closed = client.post("/v1/agent_sessions/close", json=close_body(body["agent_session_id"]))
        assert closed.status_code == 200, closed.text
    tools = {
        record["tool_call_id"]: record["tool_name"]
        for record in closed.json()["agent_observations"]["records"]
        if record["kind"] == "tool_call"
    }
    # Observations name an MCP call by its tool, as the response does.
    assert tools == {"tool-1": "exec_command", "mcp-1": "finish"}


@pytest.mark.parametrize(
    "grant, message",
    [
        (
            {"kind": "direct_http", "name": "resources.direct_http", "base_url": "http://r", "required": True},
            "supports only MCP tool grants; required grants it cannot use: resources.direct_http",
        ),
        (mcp_grant("resources.mcp"), "letters, digits, '-' and '_': resources.mcp"),
    ],
)
def test_unusable_required_tool_grants_are_rejected_before_connection(setup, grant, message):
    agent, sandbox = setup
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [grant]
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/agent_sessions", json=body)
    assert response.status_code == 422
    assert message in response.json()["detail"]
    sandbox.exec.assert_not_awaited()


def test_optional_mcp_grant_with_an_unusable_name_is_left_out(setup):
    agent, sandbox = setup
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [mcp_grant(), mcp_grant("search.mcp", required=False)]
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=body).json()["agent_session_id"]
        assert client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"}).status_code == 200
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
    assert list(config["mcp_servers"]) == ["gdpval_resources_server"]
    gaps = [(gap["code"], gap["detail"]) for gap in closed["agent_observations"]["gaps"]]
    assert ("mcp_server_skipped", "search.mcp: its name is not letters, digits, '-' and '_'") in gaps


@pytest.mark.parametrize("value", [0, -1, float("nan"), 601])
def test_mcp_tool_timeout_must_be_positive_and_within_the_run_timeout(setup, value):
    agent, _ = setup
    with pytest.raises(ValidationError):
        CodexAgentConfig(**(agent.config.model_dump() | {"timeout": 600, "mcp_tool_timeout_seconds": value}))
    CodexAgentConfig(**(agent.config.model_dump() | {"timeout": 600, "mcp_tool_timeout_seconds": 600}))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("started", [False, True])
def test_startup_failure_reports_the_codex_stderr_tail(setup, started, native):
    agent, sandbox = setup
    # Codex repeats a failed server's error body, up to 8 KiB, after the line's start that names the server.
    stderr = (
        "rmcp worker log line\n" * 300
        + "Error: required MCP servers failed to initialize: gdpval_resources_server: "
        + "x" * 9000
        + " (-32603)"
    )
    sandbox.result["return_code"] = 1
    thread = [{"type": "thread.started", "thread_id": "t"}]
    if started:
        thread.append({"type": "turn.started"})
    sandbox.events = "\n".join(json.dumps([float(i), event]) for i, event in enumerate(thread))
    publish = sandbox.publish

    def publish_with_stderr():
        publish()
        sandbox.files[f"{sandbox.directory}/stderr.log"] = stderr
        if native:
            # Observations then come from Codex's own transcript instead of the CLI events. Codex 0.144.4 writes
            # none before a startup failure, but the stderr tail and its gap must not depend on the path.
            sandbox.files[f"{sandbox.directory}/native_session.jsonl"] = native_transcript(
                [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}]
            )

    sandbox.publish = publish_with_stderr
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
    assert result.status_code == 502
    detail = result.json()["detail"]
    gaps = closed["agent_observations"]["gaps"]
    # Only the CLI-events path lacks the model-call join key, so this shows which path built the observations.
    assert ("model_call_join_key_unavailable" in [gap["code"] for gap in gaps]) is not native
    startup_gaps = [gap["detail"] for gap in gaps if gap["code"] == "agent_startup_failed"]
    if started:
        # A turn started, so the event stream explains the failure; stderr is not appended.
        assert "stderr:" not in detail
        assert startup_gaps == []
    else:
        assert "required MCP servers failed to initialize: gdpval_resources_server" in detail
        assert detail.endswith(" (-32603)")
        assert len(detail) < 2100, "the stderr tail is bounded"
        assert "x" * 600 not in detail, "long stderr lines are shortened"
        # Environment Servers record the observations, not the 502 body.
        assert len(startup_gaps) == 1 and startup_gaps[0] in detail


def test_startup_failure_stderr_hides_the_grant_tokens(setup):
    agent, sandbox = setup
    api_key = 'user="alice" api_key=secret-123 note=abcdef'
    sandbox.result["return_code"] = 1
    sandbox.events = json.dumps([0.0, {"type": "thread.started", "thread_id": "t"}])
    publish = sandbox.publish

    def publish_with_stderr():
        publish()
        sandbox.files[f"{sandbox.directory}/stderr.log"] = (
            "MCP error body: X-NeMo-Gym-Session-Token: token-gdpval_resources_server\n"
            # Codex cuts long error bodies, which can end a token early.
            "HTTP 401: {'x-nemo-gym-session-token': 'token-gd... (truncated 2048 bytes)\n"
            "authorization: Digest user=u nonce=s3cret\n"
            'HTTP 401: x-api-key: user="alice" api_key=secret-123 note=abc... (truncated 2048 bytes)\n'
            'retry: user="ali,user="alice" api_key=secret-123 note=abcdef\n'
            # An error body can echo the headers as JSON.
            f"HTTP 403: {json.dumps({'x-api-key': api_key})}\n"
            "Error: required MCP servers failed to initialize: gdpval_resources_server"
        )

    sandbox.publish = publish_with_stderr
    grant = mcp_grant()
    grant["connection"]["headers"]["Authorization"] = "Digest user=u nonce=s3cret"
    # Shares its start with Authorization, so redacting one must not hide the other's start.
    grant["connection"]["headers"]["Proxy-Authorization"] = "Digest user=bob nonce=beta-secret"
    grant["connection"]["headers"]["X-Api-Key"] = api_key
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [grant]
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=body).status_code == 200
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        closed = client.post("/v1/agent_sessions/close", json=close_body(body["agent_session_id"])).json()
    assert result.status_code == 502
    gap = {gap["code"]: gap["detail"] for gap in closed["agent_observations"]["gaps"]}["agent_startup_failed"]
    for text in (result.json()["detail"], gap):
        assert "token-gd" not in text
        assert "s3cret" not in text
        assert "secret-123" not in text
        assert "X-NeMo-Gym-Session-Token: [redacted]" in text
        assert "'x-nemo-gym-session-token': '[redacted] (truncated" in text
        assert "x-api-key: [redacted] (truncated" in text
        assert "retry: [redacted]\n" in text
        assert 'HTTP 403: {"x-api-key": "[redacted]"}' in text
        assert "required MCP servers failed to initialize: gdpval_resources_server" in text


def test_unreadable_startup_stderr_does_not_hold_the_activation(setup):
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.events = json.dumps([0.0, {"type": "thread.started", "thread_id": "t"}])
    download = sandbox.download

    async def hanging_stderr_download(source, destination):
        if source.endswith("/stderr.log"):
            await asyncio.sleep(10)  # Longer than the 1 s bound, but finite so a regression fails instead of hanging.
        await download(source, destination)

    sandbox.download = hanging_stderr_download
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).status_code == 200
        started = time.monotonic()
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        elapsed = time.monotonic() - started
    assert result.status_code == 502
    assert result.json()["detail"] == "Codex execution failed: Codex exited with code 1"
    # The read is bounded by session_close_timeout_seconds (1 s in this fixture).
    assert elapsed < 5


def _supervisor_left_no_receipt(sandbox):
    """Seen in a real run: Codex ran, the launch exec returned, no cleanup.json."""

    def publish():
        sandbox.files[f"{sandbox.directory}/runtime.json"] = json.dumps({"hostname": "task-container", "pid": 2})
        sandbox.files[f"{sandbox.directory}/events.jsonl"] = sandbox.events
        sandbox.files[f"{sandbox.directory}/output.log"] = "supervisor diagnostics"

    sandbox.publish = publish


def test_missing_receipt_confirmed_by_provider_completes_and_keeps_diagnostics(setup, tmp_path):
    agent, sandbox = setup
    agent.config.failure_artifacts_dir = str(tmp_path / "failures")
    _supervisor_left_no_receipt(sandbox)
    sandbox.exec_processes_terminated = AsyncMock(return_value=True)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        assert result.json()["status"] == "completed"
        state = agent._session_records[session_id].state
        assert state.session.cleanup_receipt_missing
        assert "cleanup_receipt_missing" in {gap.code for gap in state.observations.gaps}
        commands = [
            str(call.args[0] if call.args else call.kwargs.get("command")) for call in sandbox.exec.await_args_list
        ]
        assert not any("stop.request" in command and "touch " in command for command in commands)
        sandbox.launch.assert_awaited_once()
        (saved,) = (tmp_path / "failures").iterdir()
        assert (saved / "output.log").read_text() == "supervisor diagnostics"
        summary = json.loads((saved / "failure.json").read_text())
        assert summary["cleanup_receipt_missing"] is True and summary["failure"] is None
        assert "cleanup.json" in summary["unavailable"] and "events.jsonl" in summary["copied"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
    sandbox.disconnect.assert_awaited_once()


def test_failure_logs_are_trimmed_inside_the_sandbox_before_the_download(setup, tmp_path, monkeypatch):
    from responses_api_agents.codex_agent import sandbox as sandbox_module

    agent, sandbox = setup
    agent.config.failure_artifacts_dir = str(tmp_path / "failures")
    _supervisor_left_no_receipt(sandbox)
    sandbox.exec_processes_terminated = AsyncMock(return_value=True)
    monkeypatch.setattr(sandbox_module, "FAILURE_ARTIFACT_MAX_BYTES", 10)
    with TestClient(agent.setup_webserver()) as client:
        client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"}).status_code == 200
    (saved,) = (tmp_path / "failures").iterdir()
    # Only the tail crossed into the Agent Server: the sandbox trimmed "supervisor diagnostics" first.
    assert (saved / "output.log").read_text() == "iagnostics"
    commands = [
        str(call.args[0] if call.args else call.kwargs.get("command")) for call in sandbox.exec.await_args_list
    ]
    assert any(command.startswith("tail -c 10 ") and "output.log" in command for command in commands)


def test_unprovable_missing_receipt_fails_closed_and_preserves_logs(setup, tmp_path):
    agent, sandbox = setup
    agent.config.failure_artifacts_dir = str(tmp_path / "failures")
    _supervisor_left_no_receipt(sandbox)  # this provider cannot prove termination
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code >= 500
        (saved,) = (tmp_path / "failures").iterdir()
        assert (saved / "output.log").read_text() == "supervisor diagnostics"
        summary = json.loads((saved / "failure.json").read_text())
        assert "launch outcome is unknown" in summary["failure"]
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code >= 500
    sandbox.disconnect.assert_not_awaited()


def test_failure_artifacts_are_off_by_default(setup, tmp_path, monkeypatch):
    agent, sandbox = setup
    monkeypatch.chdir(tmp_path)
    _supervisor_left_no_receipt(sandbox)
    # The guard itself, not preserve_failure_artifacts' own error handling, must keep it from running.
    preserve = AsyncMock()
    monkeypatch.setattr(CodexSandboxSession, "preserve_failure_artifacts", preserve)
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"}).status_code >= 500
    preserve.assert_not_awaited()
    assert not list(tmp_path.iterdir())


def test_several_workers_seed_sessions(setup):
    """Session routing sends a session's later requests to the worker that seeded it."""
    agent, sandbox = setup
    agent.config.num_workers = 2
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        assert created.json()["agent_session_id"] in agent._session_records


def test_cookie_identity_and_single_activation(setup):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        assert client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).status_code == 200
        assert client.post("/v1/responses", json={"input": "task"}).status_code == 409
        assert client.post("/ng-rollout/wrong-a2/v1/responses", json={"input": "task"}).status_code == 409
        bad = close_body(session_id)
        bad["episode_id"]["attempt"] = 99
        assert client.post("/v1/agent_sessions/close", json=bad).status_code == 409
        first = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert first.status_code == 200
        assert client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"}).json() == first.json()
        assert client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "changed"}).status_code == 409
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    sandbox.launch.assert_awaited_once()


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
def test_unicode_line_separators_inside_events_keep_the_message(setup, separator):
    agent, sandbox = setup
    records = [json.loads(line) for line in events().split("\n")]
    message = next(event for _, event in records if event.get("item", {}).get("type") == "agent_message")
    message["item"]["text"] = f"A{separator}B \u00e9"
    # The runner copies each CLI line verbatim; Codex leaves these characters unescaped.
    sandbox.events = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records) + "[1.0, {bad\n"
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        body = result.json()
        assert body["status"] == "completed"
        texts = [part["text"] for item in body["output"] if item["type"] == "message" for part in item["content"]]
        assert texts == [f"A{separator}B \u00e9"]
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


def test_event_record_nested_too_deeply_to_parse_is_skipped(setup):
    agent, sandbox = setup
    # The runner copies any stdout line that starts with "{"; only the host parses it.
    nested = '[1.0, {"a": ' + '{"a": ' * 100_000 + "1" + "}" * 100_001 + "]\n"
    sandbox.events = nested + events()
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        assert result.json()["status"] == "completed"
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


@pytest.mark.parametrize("reason,expected", [("error", "failed"), ("aborted", "failed")])
def test_failed_or_partial_codex_output_is_preserved(setup, reason, expected):
    agent, sandbox = setup
    sandbox.events = events(stop_reason=reason)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 502
        assert "model error" in result.json()["detail"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200
        invocation = closed.json()["agent_observations"]["records"][0]
        assert invocation["status"] == expected
        assert invocation["conversation"][-1]["content"][0]["text"] == "Fixed"


@pytest.mark.parametrize(
    "case",
    [
        # Graded, as Harbor grades after any agent exit:
        "process-killed",  # Codex or its runner was killed: the receipt reports the shell status 128+9
        "failed-turn",
        "timed-out",  # an error event in a run that hit its time limit: graded as a timeout
        # Retried as before:
        "flag-off",
        "not-started",  # Codex failed before its first turn, as when a required MCP server does not connect
        "cleanup-error",
        "sandbox-stopped",
        "sandbox-unknown",
        "sandbox-silent",
        "probe-fails",
    ],
)
def test_failed_codex_run_is_graded_only_while_its_sandbox_still_runs(setup, case) -> None:
    agent, sandbox = setup
    agent.config.verify_after_agent_error = case != "flag-off"
    records = [json.loads(line) for line in events().splitlines()]
    if case == "failed-turn":
        records = [json.loads(line) for line in events(stop_reason="error").splitlines()]
    elif case == "timed-out":
        sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
        records[-1] = [9.0, {"type": "item.completed", "item": {"type": "error", "message": "tool call failed"}}]
    elif case == "not-started":
        sandbox.result["return_code"] = 1
        records = []
    else:
        # Codex died mid-turn: no turn.completed.
        sandbox.result["return_code"] = 128 + signal.SIGKILL
        records = records[:-1]
    if case != "not-started":
        records.insert(0, [-1.0, {"type": "turn.started"}])
    sandbox.events = "\n".join(json.dumps(record) for record in records)
    if case == "cleanup-error":
        sandbox.result["error"] = "cleanup: Sandbox tool processes remain alive"
    sandbox.status = AsyncMock(
        return_value={"sandbox-stopped": SandboxStatus.STOPPED, "sandbox-unknown": SandboxStatus.UNKNOWN}.get(
            case, SandboxStatus.RUNNING
        )
    )
    execute = sandbox.exec.side_effect

    async def probe_or_execute(command, **kwargs):
        if command == "true":
            if case == "sandbox-silent":
                raise ConnectionError("sandbox backend unreachable")
            return SimpleNamespace(
                error_type=None, return_code=1 if case == "probe-fails" else 0, stdout="", stderr=""
            )
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = probe_or_execute
    graded = case in ("process-killed", "failed-turn", "timed-out")
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
    probed = any(call.args[:1] == ("true",) for call in sandbox.exec.await_args_list)
    assert probed is (graded or case in ("sandbox-silent", "probe-fails"))
    expected_status = "incomplete" if case == "timed-out" else "failed"
    assert closed.json()["agent_observations"]["records"][0]["status"] == expected_status
    if not graded:
        assert result.status_code == 502, result.text
        return
    # A response, not an execution error: Resources grades it as a nonzero agent exit.
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["status"] == expected_status
    assert body["error"] is None
    assert "Fixed" in json.dumps(body["output"])
    assert body["metadata"]["graded_agent_error"].startswith(f"exit {sandbox.result['return_code']}: ")
    # No classified cause, so the Environment Server's outcome policy verifies it.
    assert "ng_agent_outcome" not in body["metadata"]


# Codex 0.154.0's final error once its retries against a failing endpoint are spent (a top-level error
# event, then turn.failed with the same message), captured from the CLI, with the retry notices it printed.
CODEX_0154_ENDPOINT_FAILURES = {
    "502": ("unexpected status 502 Bad Gateway: Unknown error, url: http://127.0.0.1:44879/v1/responses", 5),
    "503": ("unexpected status 503 Service Unavailable: Unknown error, url: http://127.0.0.1:36063/v1/responses", 5),
    "504": ("unexpected status 504 Gateway Timeout: Unknown error, url: http://127.0.0.1:47353/v1/responses", 5),
    "500": ("We're currently experiencing high demand, which may cause temporary errors.", 5),
    "transport": (
        "stream disconnected before completion: Transport error: network error: error decoding response body",
        5,
    ),
    "closed": ("stream disconnected before completion: stream closed before response.completed", 5),
    "send": (
        "stream disconnected before completion: error sending request for url (http://127.0.0.1:46443/v1/responses)",
        5,
    ),
    "idle": ("stream disconnected before completion: idle timeout waiting for SSE", 5),
    "429": ("exceeded retry limit, last status: 429 Too Many Requests", 0),
}
# Printed while the endpoint refuses connections; Codex keeps waiting rather than failing the turn.
CODEX_0154_WAITING_FOR_NETWORK = "Reconnecting... waiting for network (Connection failed: error sending request)"
CODEX_OUTPUT_CAP = "stream disconnected before completion: Incomplete response returned, reason: max_output_tokens"
# Codex 0.163.0's final error for the output cap, captured from the CLI. It sends the capped request once, and its
# message has no stream-disconnect prefix.
CODEX_0163_OUTPUT_CAP = "Incomplete response returned, reason: max_output_tokens"


def codex_error(message: str) -> list[dict]:
    """Codex 0.154.0's final error: a top-level error event, then turn.failed."""
    return [{"type": "error", "message": message}, {"type": "turn.failed", "error": {"message": message}}]


def retry_notice(message: str, attempt: int = 1) -> dict:
    return {"type": "error", "message": f"Reconnecting... {attempt}/5 ({message})"}


def run_codex_transcript(agent, sandbox, transcript: list[dict]):
    """Run one activation over ``transcript``; return the response, the closed session and whether the
    sandbox was probed for liveness (only a failed run that is not an endpoint failure is)."""
    agent.config.verify_after_agent_error = True
    sandbox.status = AsyncMock(return_value=SandboxStatus.RUNNING)
    sandbox.events = "\n".join(json.dumps([float(index), event]) for index, event in enumerate(transcript))
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
    probed = any(call.args[:1] == ("true",) for call in sandbox.exec.await_args_list)
    return result, closed.json(), probed


@pytest.mark.parametrize(
    "message",
    [
        *(message for message, _ in CODEX_0154_ENDPOINT_FAILURES.values()),
        # The same format for a 500 (0.154.0 reported the captured 500 as "high demand").
        "unexpected status 500 Internal Server Error: Unknown error, url: http://127.0.0.1:1/v1/responses",
    ],
)
def test_codex_0154_endpoint_failures_are_model_endpoint_errors(message) -> None:
    final = [(9.0, event) for event in codex_error(message)]
    assert _model_endpoint_error(final) is not None
    assert all(_model_endpoint_error([event]) is not None for event in final)
    assert _model_endpoint_error([(1.0, retry_notice(message))]) is not None
    assert _model_endpoint_error([(1.0, {"type": "error", "message": CODEX_0154_WAITING_FOR_NETWORK})]) is not None


@pytest.mark.parametrize(
    "message",
    [
        CODEX_OUTPUT_CAP,  # the output cap is a gradable outcome, not an endpoint failure
        CODEX_0163_OUTPUT_CAP,
        "",  # 0.154.0's message for a 400
        "unexpected status 400 Bad Request: Unknown error, url: http://127.0.0.1:1/v1/responses",
        "unexpected status 404 Not Found: Unknown error, url: http://127.0.0.1:1/v1/responses",
        "model error",
    ],
)
def test_other_codex_errors_are_not_model_endpoint_errors(message) -> None:
    assert _model_endpoint_error([(9.0, event) for event in codex_error(message)]) is None


MODEL_OUTPUT = {"type": "item.completed", "item": {"id": "msg-1", "type": "agent_message", "text": "Fixed"}}
WAITING = {"type": "error", "message": CODEX_0154_WAITING_FOR_NETWORK}
BAD_GATEWAY = CODEX_0154_ENDPOINT_FAILURES["502"][0]
IDLE = CODEX_0154_ENDPOINT_FAILURES["idle"][0]
BAD_REQUEST = "unexpected status 400 Bad Request: Unknown error, url: http://127.0.0.1:1/v1/responses"


@pytest.mark.parametrize(
    "transcript, ended_by_endpoint",
    [
        # Retries followed by model output were recovered; the run then ended for another reason.
        ([retry_notice(BAD_GATEWAY), MODEL_OUTPUT], False),  # e.g. then OOM-killed
        ([retry_notice(BAD_GATEWAY), MODEL_OUTPUT, *codex_error("model error")], False),
        ([WAITING, MODEL_OUTPUT, {"type": "turn.completed", "usage": {}}], False),
        # Only the terminal failure counts: the last call's retries timed out, but it failed on a 400.
        ([MODEL_OUTPUT, retry_notice(IDLE), retry_notice(IDLE, 2), *codex_error(BAD_REQUEST)], False),
        # The outage ended the run: retries spent, or Codex killed while it still retried or waited.
        ([retry_notice(BAD_GATEWAY), MODEL_OUTPUT, retry_notice(BAD_GATEWAY), *codex_error(BAD_GATEWAY)], True),
        ([MODEL_OUTPUT, retry_notice(BAD_GATEWAY)], True),
        ([MODEL_OUTPUT, WAITING, WAITING], True),
    ],
)
def test_only_the_failure_that_ended_the_run_is_checked(transcript, ended_by_endpoint) -> None:
    events = [(float(index), event) for index, event in enumerate(transcript)]
    assert (_model_endpoint_error(events) is not None) is ended_by_endpoint


@pytest.mark.parametrize("ending", ["retries-spent", "killed-while-retrying"])
@pytest.mark.parametrize("case", list(CODEX_0154_ENDPOINT_FAILURES))
def test_codex_0154_endpoint_outage_is_retried_not_graded(setup, case, ending) -> None:
    from environment_servers.single_agent_turn.app import OutcomeAction, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    message, retries = CODEX_0154_ENDPOINT_FAILURES[case]
    transcript = [
        {"type": "turn.started"},
        *(retry_notice(message, attempt) for attempt in range(1, retries + 1)),
        *codex_error(message),
    ]
    if ending == "retries-spent":
        sandbox.result["return_code"] = 1
    else:
        sandbox.result["return_code"] = 128 + signal.SIGKILL
        transcript.pop()  # killed after the error event, before turn.failed
    result, closed, probed = run_codex_transcript(agent, sandbox, transcript)
    # The sandbox was never probed for grading, and the episode is rerun.
    assert not probed
    assert closed["agent_observations"]["records"][0]["status"] == "failed"
    if ending == "killed-while-retrying":
        # An execution error.
        assert result.status_code == 502, result.text
        return
    # Codex reported the failure: its classified cause reaches the outcome policy, which retries it.
    assert result.status_code == 200, result.text
    response = NeMoGymResponse.model_validate(result.json())
    assert (response.status, response.error.message) == ("failed", message)
    assert "graded_agent_error" not in response.metadata
    assert agent_outcome_policy(response) == OutcomeAction.RETRY


# Codex's own messages for an endpoint at capacity (HTTP 503) and a timed-out model request (see
# test_native_errors_use_captured_attempt_facts).
CODEX_NATIVE_ENDPOINT_FAILURES = {
    "capacity": "Selected model is at capacity. Please try a different model.",
    "request-timeout": "request timed out",
}


@pytest.mark.parametrize("ending", ["reported", "killed-after-reporting"])
@pytest.mark.parametrize("case", list(CODEX_NATIVE_ENDPOINT_FAILURES))
def test_native_endpoint_failures_are_retried_not_graded(setup, case, ending) -> None:
    from environment_servers.single_agent_turn.app import OutcomeAction, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    message = CODEX_NATIVE_ENDPOINT_FAILURES[case]
    assert _model_endpoint_error([(9.0, event) for event in codex_error(message)]) is not None
    # Codex exits 1 on the reported failure, or its runner is killed right after it reports it.
    sandbox.result["return_code"] = 1 if ending == "reported" else 128 + signal.SIGKILL
    result, closed, probed = run_codex_transcript(agent, sandbox, [{"type": "turn.started"}, *codex_error(message)])
    assert not probed
    assert closed["agent_observations"]["records"][0]["status"] == "failed"
    if ending == "killed-after-reporting":
        assert result.status_code == 502, result.text
        return
    assert result.status_code == 200, result.text
    response = NeMoGymResponse.model_validate(result.json())
    assert (response.status, response.error.message) == ("failed", message)
    assert "graded_agent_error" not in response.metadata
    assert agent_outcome_policy(response) == OutcomeAction.RETRY


@pytest.mark.parametrize(
    "message, action",
    [
        ("model error", "retry"),
        ("stream error: Connection refused", "retry"),
        (BAD_REQUEST, "verify"),  # the outcome policy grades a request the model server rejected
    ],
)
def test_reported_provider_failure_keeps_its_classified_outcome(setup, message, action) -> None:
    """Codex exited 1 on turn.failed: the outcome policy decides it, not verify_after_agent_error."""
    from environment_servers.single_agent_turn.app import OutcomeAction, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    transcript = [{"type": "turn.started"}, MODEL_OUTPUT, *codex_error(message)]
    result, closed, probed = run_codex_transcript(agent, sandbox, transcript)
    assert result.status_code == 200, result.text
    response = NeMoGymResponse.model_validate(result.json())
    assert (response.status, response.error.message) == ("failed", message)
    assert "graded_agent_error" not in response.metadata
    assert agent_outcome_policy(response) == OutcomeAction(action)
    assert not probed


@pytest.mark.parametrize("ending", ["timed-out", "completed"])
def test_recovered_codex_0154_retries_keep_the_run_gradable(setup, ending) -> None:
    # Every endpoint message as a recovered retry; the run then hits its time limit or completes.
    agent, sandbox = setup
    transcript = [
        {"type": "turn.started"},
        *(retry_notice(message) for message, _ in CODEX_0154_ENDPOINT_FAILURES.values()),
        {"type": "error", "message": CODEX_0154_WAITING_FOR_NETWORK},
        *(json.loads(line)[1] for line in events().splitlines()),
    ]
    if ending == "timed-out":
        sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
        transcript.pop()  # stopped in its turn: no turn.completed
    result, closed, probed = run_codex_transcript(agent, sandbox, transcript)
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["error"] is None
    assert body["status"] == ("incomplete" if ending == "timed-out" else "completed")
    # Not an agent error at all: graded as the time limit (or the completion) it is.
    assert "graded_agent_error" not in body["metadata"]
    assert not probed
    assert "Fixed" in json.dumps(body["output"])


def test_recovered_codex_0154_retries_then_an_agent_error_is_graded(setup) -> None:
    # Endpoint retries early in the run, recovered; the run then ends on an unrelated agent error.
    agent, sandbox = setup
    transcript = [
        {"type": "turn.started"},
        *(retry_notice(message) for message, _ in CODEX_0154_ENDPOINT_FAILURES.values()),
        *(retry_notice(message) for message in CODEX_NATIVE_ENDPOINT_FAILURES.values()),
        WAITING,
        *[json.loads(line)[1] for line in events().splitlines()][:-1],  # model output, no turn.completed
    ]
    # Codex or its runner was killed after the model requests recovered.
    sandbox.result["return_code"] = 128 + signal.SIGKILL
    result, closed, probed = run_codex_transcript(agent, sandbox, transcript)
    # Graded as a nonzero agent exit, as the reference runs grade it.
    assert result.status_code == 200, result.text
    body = result.json()
    assert (body["status"], body["error"]) == ("failed", None)
    assert body["metadata"]["graded_agent_error"].startswith(f"exit {sandbox.result['return_code']}: ")
    assert probed
    assert closed["agent_observations"]["records"][0]["status"] == "failed"


def test_codex_0154_killed_while_waiting_for_the_network_is_rerun(setup) -> None:
    agent, sandbox = setup
    sandbox.result["return_code"] = 128 + signal.SIGKILL
    transcript = [
        {"type": "turn.started"},
        *[json.loads(line)[1] for line in events().splitlines()][:-1],
        WAITING,
        WAITING,
    ]
    result, _, probed = run_codex_transcript(agent, sandbox, transcript)
    assert result.status_code == 502, result.text
    assert not probed


@pytest.mark.parametrize("cap", [CODEX_OUTPUT_CAP, CODEX_0163_OUTPUT_CAP], ids=["0.154.0", "0.163.0"])
def test_output_cap_after_a_recovered_retry_is_gradable(setup, cap) -> None:
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    transcript = [
        {"type": "turn.started"},
        retry_notice(CODEX_0154_ENDPOINT_FAILURES["idle"][0]),
        {"type": "item.completed", "item": {"id": "partial", "type": "reasoning", "text": "Inspect first"}},
        *codex_error(cap),
    ]
    result, _, probed = run_codex_transcript(agent, sandbox, transcript)
    assert result.status_code == 200, result.text
    body = result.json()
    assert (body["status"], body["incomplete_details"]["reason"], body["error"]) == (
        "incomplete",
        "max_output_tokens",
        None,
    )
    assert not probed


@pytest.mark.parametrize(
    "ending",
    [[{"type": "turn.failed", "error": {"message": CODEX_OUTPUT_CAP}}], codex_error(CODEX_0163_OUTPUT_CAP)],
    ids=["0.144.4", "0.163.0"],
)
def test_incomplete_model_response_retains_reasoning_and_reports_usage_gap(setup, ending) -> None:
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.events = "\n".join(
        json.dumps([float(index), event])
        for index, event in enumerate(
            [
                {"type": "turn.started"},
                {"type": "item.completed", "item": {"id": "partial", "type": "reasoning", "text": "Inspect first"}},
                *ending,
            ]
        )
    )
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix multiply"})
        assert result.status_code == 200, result.text
        body = result.json()
        assert body["status"] == "incomplete"
        assert body["incomplete_details"]["reason"] == "max_output_tokens"
        assert body["error"] is None
        assert body["output"][0]["summary"][0]["text"] == "Inspect first"
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
        observations = closed.json()["agent_observations"]
        assert observations["records"][0]["status"] == "incomplete"
        assert observations["records"][0]["conversation"][-1]["summary"][0]["text"] == "Inspect first"
        assert "partial_model_usage_unavailable" in [gap["code"] for gap in observations["gaps"]]


@pytest.mark.parametrize(
    "warning,gap_code",
    [
        (
            "Model metadata for `test-model` not found. Defaulting to fallback metadata; "
            "this can degrade performance and cause issues.",
            "model_metadata_fallback",
        ),
        (
            "`[features].multi_agent` is deprecated. It still controls the V1 fallback. `[agents].enabled = false` "
            "disables subagent tools even when the model selects a subagent version, unless `[features].multi_agent_v2` "
            "is enabled.",
            "config_key_deprecated",
        ),
    ],
    ids=["model-metadata", "multi-agent-deprecation"],
)
@pytest.mark.parametrize(
    "condition", ["completed", "failed-turn", "failed-exit", "in-turn", "other-error", "later-error", "changed-text"]
)
def test_startup_advisory_requires_successful_turn(setup, condition, warning, gap_code) -> None:
    agent, sandbox = setup
    diagnostic = {
        "type": "item.completed",
        "item": {"id": "startup", "type": "error", "message": warning},
    }
    started = {"type": "turn.started"}
    if condition == "failed-turn":
        sandbox.events = events(stop_reason="error")
    elif condition == "failed-exit":
        sandbox.result["return_code"] = 1
    elif condition == "other-error":
        diagnostic["item"]["message"] = "Failed to initialize model client"
    elif condition == "changed-text":
        diagnostic["item"]["message"] += " The key is ignored."
    prefix = [started, diagnostic] if condition == "in-turn" else [diagnostic, started]
    if condition == "later-error":
        prefix.append(
            {"type": "item.completed", "item": {"id": "failed", "type": "error", "message": "Model call failed"}}
        )
    sandbox.events = "\n".join(json.dumps([-2 + i, event]) for i, event in enumerate(prefix)) + "\n" + sandbox.events
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == (200 if condition == "completed" else 502), response.text
        body = response.json()
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
        observations = closed.json()["agent_observations"]
        warnings = [gap for gap in observations["gaps"] if gap["code"] == gap_code]
        if condition == "completed":
            assert body["status"] == "completed"
            assert body["error"] is None
            assert body["usage"]["total_tokens"] == 22
            assert [gap["detail"] for gap in warnings] == [warning]
            assert observations["records"][0]["status"] == "completed"
        else:
            assert "detail" in body
            assert diagnostic["item"]["message"] in body["detail"]
            if condition == "failed-turn":
                assert "model error" in body["detail"]
            if condition == "later-error":
                assert "Model call failed" in body["detail"]
            assert not warnings
            assert observations["records"][0]["status"] == "failed"


@pytest.mark.parametrize(
    "condition",
    ["completed", "failed-turn", "failed-exit", "timed-out", "no-terminal", "other-error", "near-match", "no-start"],
)
def test_advisories_remain_visible_on_completion_or_gradable_limits(setup, condition) -> None:
    agent, sandbox = setup
    warning = (
        "Heads up: Long threads and multiple compactions can cause the model to be less accurate. "
        "Start a new thread when possible to keep threads small and targeted."
    )
    startup = (
        "Model metadata for `test-model` not found. Defaulting to fallback metadata; "
        "this can degrade performance and cause issues."
    )
    transcript = [
        {"type": "item.completed", "item": {"id": "startup", "type": "error", "message": startup}},
        *([] if condition == "no-start" else [{"type": "turn.started"}]),
    ]
    transcript.extend(json.loads(line)[1] for line in events().splitlines())
    # The real long Ansible trace had six successful compactions followed by a
    # normal final message and turn.completed, with all usage still available.
    for index in range(6):
        transcript.insert(
            -2,
            {
                "type": "item.completed",
                "item": {
                    "id": f"compaction-warning-{index}",
                    "type": "error",
                    "message": warning + (" Extra error" if condition == "near-match" else ""),
                },
            },
        )
    if condition == "failed-turn":
        transcript.append({"type": "turn.failed", "error": {"message": "Final model call failed"}})
    elif condition == "failed-exit":
        sandbox.result["return_code"] = 1
    elif condition == "timed-out":
        sandbox.result["timed_out"] = True
    elif condition == "no-terminal":
        transcript.pop()
    elif condition == "other-error":
        transcript.insert(
            -1, {"type": "item.completed", "item": {"type": "error", "message": "Unknown model call error"}}
        )
    sandbox.events = "\n".join(json.dumps([float(index), event]) for index, event in enumerate(transcript))
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == (200 if condition in ("completed", "timed-out") else 502), result.text
        body = result.json()
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
    observations = closed.json()["agent_observations"]
    advisories = [gap for gap in observations["gaps"] if gap["code"] == "compaction_accuracy_advisory"]
    startup_gaps = [gap for gap in observations["gaps"] if gap["code"] == "model_metadata_fallback"]
    if condition in ("completed", "timed-out"):
        expected_status = "incomplete" if condition == "timed-out" else "completed"
        assert body["status"] == expected_status
        assert body["error"] is None
        assert body["usage"]["total_tokens"] == 22
        assert [gap["detail"] for gap in advisories] == [warning] * 6
        assert [gap["detail"] for gap in startup_gaps] == [startup]
        assert observations["records"][0]["status"] == expected_status
    else:
        assert "detail" in body
        assert warning in body["detail"]
        assert startup in body["detail"]
        if condition == "other-error":
            assert "Unknown model call error" in body["detail"]
        if condition == "failed-turn":
            assert "Final model call failed" in body["detail"]
        assert not advisories
        assert not startup_gaps
        assert observations["records"][0]["status"] == "failed"


@pytest.mark.parametrize(
    "override",
    [
        {"max_output_tokens": 123},
        {"temperature": 0.2},
        {"seed": 42},
        {"top_p": 0.9},
        {"tools": [{"type": "function", "name": "foo"}]},
        {"input": [{"role": "assistant", "content": "old turn"}]},
    ],
)
def test_unsupported_request_is_not_silently_ignored(setup, override):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task", **override})
        assert result.status_code == 422, result.text
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    sandbox.launch.assert_not_awaited()


def test_rejected_request_does_not_consume_activation(setup):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).raise_for_status()
        path = "/ng-rollout/codex-smoke-a2/v1/responses"
        assert client.post(path, json={"input": "task", "temperature": 0.2}).status_code == 422
        sandbox.launch.assert_not_awaited()
        accepted = client.post(path, json={"input": "task"})
        assert accepted.status_code == 200, accepted.text
        assert client.post(path, json={"input": "task"}).json() == accepted.json()
        assert client.post(path, json={"input": "changed task"}).status_code == 409
    sandbox.launch.assert_awaited_once()


@pytest.mark.parametrize(
    "metadata",
    [
        {"extra_body": '{"temperature": 0.0, "max_tokens": 1}'},
        {"extra_body": "{}"},
        {"extra_body": ""},
        {"extra_body": "not-json"},
        {"chat_template_kwargs": '{"enable_thinking": false}'},
    ],
)
def test_metadata_overrides_rejected_without_consuming_activation(setup, metadata):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).raise_for_status()
        path = "/ng-rollout/codex-smoke-a2/v1/responses"
        rejected = client.post(path, json={"input": "task", "metadata": metadata})
        assert rejected.status_code == 422, rejected.text
        assert next(iter(metadata)) in rejected.json()["detail"]
        assert "model server" in rejected.json()["detail"]
        sandbox.launch.assert_not_awaited()
        accepted = client.post(path, json={"input": "task"})
        assert accepted.status_code == 200, accepted.text
        assert client.post(path, json={"input": "task"}).json() == accepted.json()
        client.post("/v1/agent_sessions/close", json=close_body(seed().agent_session_id)).raise_for_status()
    sandbox.launch.assert_awaited_once()


def test_no_session_keeps_existing_local_path(setup):
    agent, sandbox = setup
    with patch.object(agent, "_create_response", AsyncMock(side_effect=RuntimeError("legacy path reached"))) as legacy:
        with TestClient(agent.setup_webserver()) as client:
            with raises_agent_failure(RuntimeError, match="legacy path reached"):
                client.post("/v1/responses", json={"input": "task"})
        legacy.assert_awaited_once()
    sandbox.launch.assert_not_awaited()


async def activate(agent, sandbox):
    request = Request({"type": "http", "headers": [], "session": {}, "path_params": {"rollout_id": "codex-smoke-a2"}})
    seeded = await agent.seed_agent_session(request, seed())
    task = asyncio.create_task(agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task")))
    await asyncio.wait_for(sandbox.started.wait(), 2)
    return request, seeded.agent_session_id, task


async def test_close_stops_config_staging_before_releasing_the_sandbox(setup):
    agent, sandbox = setup
    events = []
    started = asyncio.Event()
    upload = sandbox.upload

    async def stall_config(source, destination):
        if not destination.endswith("/home/.codex/config.toml"):
            return await upload(source, destination)
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            events.append("upload cancelled")
            raise

    sandbox.upload = stall_config
    sandbox.disconnect.side_effect = lambda **_: events.append("sandbox released")
    request = Request({"type": "http", "headers": [], "session": {}, "path_params": {"rollout_id": "codex-smoke-a2"}})
    # The configuration carries the grant's headers.
    body = AgentSeedSessionRequest.model_validate({**seed().model_dump(mode="json"), "tool_accesses": [mcp_grant()]})
    seeded = await agent.seed_agent_session(request, body)
    task = asyncio.create_task(agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task")))
    await asyncio.wait_for(started.wait(), 5)
    await asyncio.wait_for(
        agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(seeded.agent_session_id))), 10
    )
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert events == ["upload cancelled", "sandbox released"]
    sandbox.launch.assert_not_awaited()


async def test_rollout_stop_ends_codex_as_a_timeout(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    sandbox.events = "\n".join(sandbox.events.splitlines()[:-1])
    request, session_id, task = await activate(agent, sandbox)
    rollout_id = seed().episode_id.capture_key
    assert (await agent.stop_rollout(rollout_id, RolloutStopRequest(reason="budget"))).stopped is True
    assert (await agent.stop_rollout(rollout_id)).stopped is False
    response = await task
    # The same response as at the run's own deadline, verified as a timeout, plus the stop's marker and no failure kind.
    assert response.status == "incomplete" and response.error is None
    assert json.loads(response.metadata["ng_rollout_stop"]) == {"reason": "budget"}
    assert "ng_agent_outcome" not in response.metadata
    assert [item.type for item in response.output] == ["reasoning", "function_call", "function_call_output", "message"]
    assert response.usage is None  # stopped after model work, which Codex's records may not fully count
    assert sandbox.signals == []
    assert (await agent.stop_rollout(rollout_id)).stopped is False
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert closed.agent_observations.records[0].status == "incomplete"
    with pytest.raises(HTTPException) as unknown:
        await agent.stop_rollout(rollout_id)
    assert unknown.value.status_code == 404


async def test_rollout_stop_before_activation_never_starts_codex(setup):
    agent, sandbox = setup
    request = Request({"type": "http", "headers": [], "session": {}, "path_params": {"rollout_id": "codex-smoke-a2"}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    assert (await agent.stop_rollout(seed().episode_id.capture_key)).stopped is True
    response = await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
    assert response.status == "incomplete" and response.error is None and response.output == []
    assert response.usage.total_tokens == 0  # no model call could run, so the zero is a measurement
    assert json.loads(response.metadata["ng_rollout_stop"]) == {"reason": None}
    assert "ng_agent_outcome" not in response.metadata
    launch = next(call.kwargs["command"] for call in sandbox.launch.await_args_list)
    assert "--expire-file" in launch
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


async def test_rollout_stop_before_the_worker_writes_events_is_an_empty_timeout(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    sandbox.writes_events = False
    request, session_id, task = await activate(agent, sandbox)
    assert (await agent.stop_rollout(seed().episode_id.capture_key, RolloutStopRequest(reason="budget"))).stopped
    response = await task
    # The launch ran and the supervisor ended it at the stop, with no transcript: graded like the timeout it is.
    assert response.status == "incomplete" and response.error is None and response.output == []
    assert response.usage.total_tokens == 0  # no turn started and no model call is on record
    assert json.loads(response.metadata["ng_rollout_stop"]) == {"reason": "budget"}
    assert "ng_agent_outcome" not in response.metadata
    state = agent._session_records[session_id].state
    assert state.session.expired and not state.session.expired_before_launch
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    sandbox.disconnect.assert_awaited_once()


async def test_rollout_stop_keeps_a_failed_transcript_download_an_error(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    download = sandbox.download

    async def lose_events(source, destination):
        if source.endswith("/events.jsonl"):
            raise ConnectionError("connection reset")
        if source.endswith("/output.log"):
            Path(destination).write_text("diagnostic from shared supervisor")
            return
        await download(source, destination)

    sandbox.download = AsyncMock(side_effect=lose_events)
    request, session_id, task = await activate(agent, sandbox)
    assert (await agent.stop_rollout(seed().episode_id.capture_key, RolloutStopRequest(reason="budget"))).stopped
    # The worker wrote events, so the stop is no evidence that there are none: the failed transfer stays an error.
    with pytest.raises(RuntimeError, match="Codex sandbox runner returned no valid result") as failure:
        await task
    assert "diagnostic from shared supervisor" in str(failure.value)
    assert isinstance(failure.value.__cause__, ConnectionError)
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    sandbox.disconnect.assert_awaited_once()


async def test_rollout_stop_without_a_transcript_check_reports_the_missing_events(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    sandbox.writes_events = False
    execute = sandbox.exec.side_effect

    async def unreachable_probe(command, **kwargs):
        if "echo absent" in command:
            raise ConnectionError("sandbox unreachable")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = unreachable_probe
    request, session_id, task = await activate(agent, sandbox)
    assert (await agent.stop_rollout(seed().episode_id.capture_key, RolloutStopRequest(reason="budget"))).stopped
    # Without confirmation that the transcript is absent, the missing events are reported as before.
    with pytest.raises(RuntimeError, match="Codex sandbox runner returned no valid result"):
        await task
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    sandbox.disconnect.assert_awaited_once()


async def test_close_cancels_active_codex_before_detaching(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    request, session_id, task = await activate(agent, sandbox)
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sandbox.signals == ["SIGTERM"]
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


async def test_close_during_the_startup_stderr_read_keeps_the_observations(setup):
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.events = json.dumps([0.0, {"type": "thread.started", "thread_id": "t"}])
    download = sandbox.download
    reading = asyncio.Event()

    async def hanging_stderr_download(source, destination):
        if source.endswith("/stderr.log"):
            reading.set()
            await asyncio.sleep(10)  # Bounded so a regression fails instead of hanging.
        await download(source, destination)

    sandbox.download = hanging_stderr_download
    request, session_id, task = await activate(agent, sandbox)
    await asyncio.wait_for(reading.wait(), 5)
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [record.status for record in closed.agent_observations.records] == ["failed"]


async def test_close_during_the_grading_probe_keeps_the_observations(setup):
    agent, sandbox = setup
    agent.config.verify_after_agent_error = True
    sandbox.result["return_code"] = 128 + signal.SIGKILL  # killed mid-turn, after a tool call and a message
    records = [json.loads(line) for line in events().splitlines()][:-1]
    records.insert(0, [-1.0, {"type": "turn.started"}])
    sandbox.events = "\n".join(json.dumps(record) for record in records)
    probing = asyncio.Event()

    async def hanging_status():
        probing.set()
        await asyncio.sleep(10)  # Bounded so a regression fails instead of hanging.
        return SandboxStatus.RUNNING

    sandbox.status = hanging_status
    request, session_id, task = await activate(agent, sandbox)
    await asyncio.wait_for(probing.wait(), 5)
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    with pytest.raises(asyncio.CancelledError):
        await task
    invocation, *tools = closed.agent_observations.records
    assert invocation.status == "failed"
    assert "Fixed" in json.dumps([item.model_dump(mode="json") for item in invocation.conversation])
    assert [tool.tool_call_id for tool in tools] == ["tool-1"]
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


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


@pytest.mark.parametrize("log_available", [False, True])
async def test_missing_events_use_shared_session_log_without_blocking_close(setup, log_available):
    agent, sandbox = setup
    download = sandbox.download
    log_reads = []

    async def download_artifact(source, destination):
        if source.endswith("/events.jsonl"):
            raise FileNotFoundError("events unavailable")
        if source.endswith("/output.log"):
            log_reads.append(source)
            if not log_available:
                raise FileNotFoundError("log unavailable")
            Path(destination).write_text("diagnostic from shared supervisor")
            return
        await download(source, destination)

    sandbox.download = AsyncMock(side_effect=download_artifact)
    request, session_id, task = await activate(agent, sandbox)
    with pytest.raises(RuntimeError, match="Codex sandbox runner returned no valid result") as failure:
        await task
    assert ("diagnostic from shared supervisor" in str(failure.value)) is log_available
    assert isinstance(failure.value.__cause__, FileNotFoundError)
    state = agent._session_records[session_id].state
    assert log_reads == [f"{state.session.session_dir}/output.log"]
    assert state.session.cleanup["cleanup_confirmed"] is True
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


def test_cleanup_receipt_is_required():
    with pytest.raises(ValueError):
        parse_cleanup_receipt({"return_code": 0, "error": None})


async def test_harness_agent_request_without_scope_keeps_local_path(setup):
    agent, sandbox = setup
    request = SimpleNamespace(path_params={})
    body = NeMoGymResponseCreateParamsNonStreaming(input="task")
    with patch.object(agent, "_create_response", AsyncMock()) as create:
        result = await agent.responses(request, body)
        assert result is create.return_value
        create.assert_awaited_once_with(body)
    sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize("artifact", ["missing_runtime", "invalid_runtime", "unknown_exit", "runtime_overrides_exit"])
async def test_worker_diagnostics_never_override_exit_or_cleanup(setup, artifact):
    agent, sandbox = setup
    download = sandbox.download
    if artifact == "unknown_exit":
        sandbox.result["return_code"] = None
    elif artifact == "runtime_overrides_exit":
        sandbox.result["return_code"] = 7

    async def download_artifact(source, destination):
        if source.endswith("/runtime.json"):
            if artifact == "missing_runtime":
                raise FileNotFoundError(source)
            if artifact == "invalid_runtime":
                Path(destination).write_text(json.dumps({"hostname": "sandbox", "pid": "invalid"}))
                return
            if artifact == "runtime_overrides_exit":
                Path(destination).write_text(json.dumps({"hostname": "sandbox", "pid": 123, "return_code": 0}))
                return
        await download(source, destination)

    sandbox.download = AsyncMock(side_effect=download_artifact)
    request, session_id, task = await activate(agent, sandbox)
    if artifact in ("missing_runtime", "invalid_runtime", "unknown_exit"):
        response = await task
        assert response.status == "completed"
        if artifact != "unknown_exit":
            assert "harness_hostname" not in response.metadata
    else:
        with pytest.raises(HTTPException, match="exited with code 7"):
            await task
    state = agent._session_records[session_id].state
    assert state.session.cleanup["cleanup_confirmed"] is True
    if artifact != "unknown_exit":
        assert state.runtime_info is None
        assert any(gap.code == "runtime_info_unavailable" for gap in state.observations.gaps)
    if artifact == "unknown_exit":
        assert state.session.cleanup["return_code"] is None
        assert any(gap.code == "worker_exit_code_unavailable" for gap in state.observations.gaps)
    elif artifact == "runtime_overrides_exit":
        assert state.session.cleanup["return_code"] == 7
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert agent._session_records[session_id].state is None
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


def test_instructions_and_text_parts_reach_codex_without_other_provider_credentials(setup):
    agent, sandbox = setup
    agent.config.system_prompt = "config instruction"
    agent.config.openai_api_key = "must-not-copy"
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post(
            "/ng-rollout/codex-smoke-a2/v1/responses",
            json={
                "instructions": "request instruction",
                "input": [
                    {"role": "system", "content": "input instruction"},
                    {"role": "user", "content": [{"type": "input_text", "text": "task"}]},
                ],
            },
        )
        assert response.status_code == 200, response.text
        payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        assert config["developer_instructions"] == "config instruction\n\nrequest instruction\n\ninput instruction"
        assert payload["prompt"] == "task"
        assert payload["env"][MODEL_API_KEY_ENV] == "gym"
        assert "must-not-copy" not in json.dumps(sandbox.files)
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        conversation = closed.json()["agent_observations"]["records"][0]["conversation"]
        assert conversation[0]["content"] == config["developer_instructions"]


def test_close_retry_and_stale_activation_do_not_run_host_codex(setup):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"}).raise_for_status()
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        repeated = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert repeated.status_code == 200
        assert repeated.json() == closed.json()
        bad = close_body(session_id)
        bad["episode_id"]["attempt"] = 99
        assert client.post("/v1/agent_sessions/close", json=bad).status_code == 409
        with patch.object(agent, "_run_codex", AsyncMock(side_effect=AssertionError("host Codex must not run"))):
            assert client.post("/v1/responses", json={"input": "task"}).status_code == 409
        assert client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).status_code == 409
    sandbox.disconnect.assert_awaited_once()


def test_http_close_retry_survives_other_session_closes(setup, monkeypatch):
    agent, sandbox = setup
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: 100.0)
    with TestClient(agent.setup_webserver()) as client:

        def seed_and_close(index):
            client.cookies.clear()
            body = seed().model_dump(mode="json")
            body["agent_session_id"] = f"codex-test-session-{index}"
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
    with pytest.raises(HTTPException) as stale_seed:
        await agent.seed_agent_session(request, seed())
    assert stale_seed.value.status_code == 409
    with patch.object(agent, "_create_response", AsyncMock(side_effect=AssertionError("host fallback"))):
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
    sandbox.disconnect.assert_awaited_once()


async def test_seed_prunes_expired_fences(setup, monkeypatch):
    agent, _ = setup
    clock = [100.0]
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: clock[0])
    request = Request({"type": "http", "session": {}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    clock[0] += agent.config.session_close_retry_window_seconds
    request.session.clear()
    await agent.seed_agent_session(request, seed().model_copy(update={"agent_session_id": "fresh-session"}))
    assert not agent._fenced_session_records


@pytest.mark.parametrize("window", [0, -1, float("inf")])
def test_close_retry_window_must_be_positive_and_finite(setup, window):
    agent, _ = setup
    with pytest.raises(ValidationError):
        CodexAgentConfig(**(agent.config.model_dump() | {"session_close_retry_window_seconds": window}))


async def test_unknown_launch_outcome_fails_closed(setup):
    agent, sandbox = setup
    request = Request({"type": "http", "session": {}, "path_params": {"rollout_id": "codex-smoke-a2"}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    sandbox.launch.side_effect = TimeoutError("lost launch response")
    with pytest.raises(TimeoutError):
        await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
    with pytest.raises(RuntimeError, match="launch outcome is unknown"):
        await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert agent._session_records[session_id].state is not None
    sandbox.disconnect.assert_not_awaited()
    sandbox.stop.assert_not_awaited()


async def test_lost_execution_is_never_graded(setup):
    """A provider error (a lost or unresponsive sandbox) stays an execution error that bypasses
    verification even with verify_after_agent_error, so the episode is retried."""
    agent, sandbox = setup
    agent.config.verify_after_agent_error = True
    sandbox.status = AsyncMock(return_value=SandboxStatus.RUNNING)
    sandbox.result["return_code"] = 128 + signal.SIGKILL
    create = sandbox.launch.side_effect

    async def lost(**kwargs):
        await create(**kwargs)
        raise RuntimeError("OpenSandbox background command status unresponsive")

    sandbox.launch.side_effect = lost
    request = Request({"type": "http", "session": {}, "path_params": {"rollout_id": "codex-smoke-a2"}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    with pytest.raises(RuntimeError, match="status unresponsive"):
        await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert closed.agent_observations.records[0].status == "incomplete"
    assert not any(call.args[:1] == ("true",) for call in sandbox.exec.await_args_list)
    sandbox.status.assert_not_awaited()


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("confirmation", ["launch", "next command"])
def test_a_sandbox_killed_at_its_memory_limit_is_a_failed_turn_of_that_kind(setup, owned, confirmation):
    """With report_agent_sandbox_oom, the turn of a sandbox that the provider reports killed at its memory limit is
    `failed` with the failure kind provider_oom_killed, which the default `agent_outcome_policy` verifies. That holds
    when the launch command reports the kill, and when the launch's status becomes unavailable and the provider
    confirms the kill on the next command for the sandbox. The reply and the close keep the kill as the sandbox's
    observation, and every reply to the activation keeps it as a failure event. The close's record of the run is
    `failed` too."""
    agent, sandbox = setup
    agent.config.report_agent_sandbox_oom = True
    body = seed()
    if owned:
        agent.config.sandbox_provider = "agent-provider"
        agent.config.sandbox_config = {"image": "test-image", "workdir": "/app"}
        body.sandbox_access = None
        sandbox.start = AsyncMock()
    error = sandbox_failure(
        operation="exec", failure_kind=PROVIDER_OOM_KILLED, provider="opensandbox", sandbox_id="resources-owned"
    )
    if confirmation == "launch":
        sandbox.launch.side_effect = error
    else:

        async def lose_status(**kwargs):
            sandbox.exec.side_effect = error
            raise sandbox_failure(
                operation="command status",
                failure_kind=PROVIDER_STATUS_UNAVAILABLE,
                provider="opensandbox",
                sandbox_id="resources-owned",
            )

        sandbox.launch.side_effect = lose_status
    webapp = agent.setup_webserver()
    agent.setup_exception_middleware(webapp)
    with (
        patch("responses_api_agents.codex_agent.app.AsyncSandbox", return_value=sandbox) as factory,
        TestClient(webapp) as client,
    ):
        factory.connect = AsyncMock(return_value=sandbox)
        created = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
        assert created.status_code == 200, created.text
        reply = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert reply.status_code == 200, reply.text
        # A caller that lost the reply sends the request again and gets the same reply.
        retried = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert retried.status_code == 200, retried.text
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        assert closed.status_code == 200, closed.text

    response = NeMoGymResponse.model_validate(reply.json())
    assert (response.status, response.output, response.usage) == ("failed", [], None)
    outcome = AgentOutcome.model_validate_json(response.metadata[AGENT_OUTCOME_METADATA_KEY])
    assert outcome == AgentOutcome(failure_kind=PROVIDER_OOM_KILLED)
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    observation = SandboxObservation.model_validate_json(response.metadata[NG_AGENT_SANDBOX_OBSERVATION_KEY])
    assert observation == SandboxObservation(
        role="agent",
        provider="opensandbox",
        sandbox_id="resources-owned",
        outcome="oom",
        stage="agent",
        failure_id=error.event_id,
    )
    assert set(response.metadata) == {NG_AGENT_SANDBOX_OBSERVATION_KEY, AGENT_OUTCOME_METADATA_KEY}
    assert retried.json() == reply.json()
    # Both replies carry the kill as an observed failure that they do not select, in the body and in the header.
    for report in (
        FailureReport.model_validate(reply.json()["failure_report"]),
        *map(FailureHeader.decode, (reply.headers, retried.headers)),
    ):
        assert report.failure_id is None
        assert report.events[error.event_id].failure_kind == PROVIDER_OOM_KILLED
    records = closed.json()["agent_observations"]["records"]
    assert observation.model_dump(mode="json") in records
    [invocation] = [record for record in records if record["kind"] == "agent_invocation"]
    assert (invocation["invocation_id"], invocation["status"], invocation["error_type"]) == (
        "codex-smoke-a2",
        "failed",
        "server_error",
    )
    # The dead sandbox is released as any other: its owner stops it, and a borrower only disconnects.
    if owned:
        sandbox.stop.assert_awaited_once()
        sandbox.disconnect.assert_not_awaited()
    else:
        sandbox.disconnect.assert_awaited_once()
        sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("report, kind", [(False, PROVIDER_OOM_KILLED), (True, PROVIDER_IO_TIMEOUT)])
def test_an_unreported_kill_and_other_sandbox_failures_stay_errors(setup, report, kind):
    """By default the failure of a sandbox killed at its memory limit ends the activation with that error, and the
    close's record of the run stays `incomplete`. With the setting, a sandbox failure of another kind still ends the
    activation with its error."""
    agent, sandbox = setup
    agent.config.report_agent_sandbox_oom = report
    error = sandbox_failure(operation="exec", failure_kind=kind, provider="opensandbox", sandbox_id="resources-owned")
    sandbox.launch.side_effect = error
    webapp = agent.setup_webserver()
    agent.setup_exception_middleware(webapp)
    with TestClient(webapp) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        reply = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix the code"})
        if kind == PROVIDER_OOM_KILLED:
            # A sandbox that was killed is released without the supervisor's receipt, so its session closes.
            closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
            assert closed.status_code == 200, closed.text
            records = closed.json()["agent_observations"]["records"]
            assert [(record["kind"], record["status"]) for record in records] == [("agent_invocation", "incomplete")]

    assert reply.status_code == 500 and reply.json() == repr(error)
    # The route's own failure is the reply's failure, and the provider's failure is its cause.
    failure = FailureHeader.decode(reply.headers)
    assert failure.events[failure.failure_id].cause_id == error.event_id


async def test_install_failure_disconnects_without_stopping_owner(setup):
    agent, sandbox = setup
    sandbox.exec.side_effect = [
        SimpleNamespace(error_type=None, return_code=0),
        SimpleNamespace(error_type=None, return_code=1, stdout="", stderr="npm failed"),
        SimpleNamespace(error_type=None, return_code=0),
    ]
    request = Request({"type": "http", "session": {}})
    with pytest.raises(RuntimeError, match="npm failed"):
        await agent.seed_agent_session(request, seed())
    assert not any(record.state is not None for record in agent._session_records.values())
    assert not request.session
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


async def test_cancelled_install_never_publishes_session_or_launches_codex(setup):
    agent, sandbox = setup
    sandbox.exec.side_effect = [
        SimpleNamespace(error_type=None, return_code=0),
        asyncio.CancelledError(),
        SimpleNamespace(error_type=None, return_code=0),
    ]
    request = Request({"type": "http", "session": {}})
    with pytest.raises(asyncio.CancelledError):
        await agent.seed_agent_session(request, seed())
    assert not any(record.state is not None for record in agent._session_records.values())
    assert not request.session
    sandbox.launch.assert_not_awaited()
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("stage", ["prepare", "install", "close"])
async def test_provider_error_type_blocks_success_even_with_zero_exit(setup, stage):
    agent, sandbox = setup
    request = Request({"type": "http", "session": {}})
    error = SimpleNamespace(return_code=0, error_type="timeout", stdout="", stderr="provider timeout")
    ok = SimpleNamespace(return_code=0, error_type=None, stdout="", stderr="")
    if stage == "prepare":
        sandbox.exec.side_effect = [error, ok]
    elif stage == "install":
        sandbox.exec.side_effect = [ok, error, ok]
    if stage != "close":
        with pytest.raises(RuntimeError, match="timeout"):
            await agent.seed_agent_session(request, seed())
        assert not request.session
        sandbox.disconnect.assert_awaited_once()
        if stage == "prepare":
            assert sandbox.exec.await_count == 2
            assert "mv /tmp/nemo-gym-codex-sessions/" in sandbox.exec.await_args.args[0]
        return
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    sandbox.exec.return_value = error
    with pytest.raises(RuntimeError, match="Could not remove Codex session files"):
        await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert agent._session_records[session_id].state is not None
    sandbox.disconnect.assert_not_awaited()
    sandbox.exec.return_value = ok
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    sandbox.disconnect.assert_awaited_once()


async def test_timeout_preserves_partial_tools_and_close_observations(setup):
    agent, sandbox = setup
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGKILL)
    sandbox.events = "\n".join(sandbox.events.splitlines()[:-1])
    request, session_id, task = await activate(agent, sandbox)
    response = await task
    assert response.status == "incomplete"
    assert [item.type for item in response.output] == ["reasoning", "function_call", "function_call_output", "message"]
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert closed.agent_observations.records[0].status == "incomplete"
    assert "partial_model_usage_unavailable" in [gap.code for gap in closed.agent_observations.gaps]


async def test_independent_sessions_do_not_share_identity_or_configuration(setup):
    agent, sandbox = setup
    first = Request({"type": "http", "session": {}})
    second = Request({"type": "http", "session": {}})
    a = (await agent.seed_agent_session(first, seed())).agent_session_id
    other = seed().model_copy(update={"agent_session_id": "codex-other", "episode_id": EpisodeId(rollout_id="other")})
    b = (await agent.seed_agent_session(second, other)).agent_session_id
    assert a != b
    assert agent._session_records[a].state.session.session_dir != agent._session_records[b].state.session.session_dir
    with pytest.raises(HTTPException):
        await agent.close_agent_session(second, AgentCloseSessionRequest(**close_body(a)))
    assert agent._session_records[a].state is not None and agent._session_records[b].state is not None


async def test_local_runtime_is_lazy_once_and_retries_failed_setup(setup):
    agent, sandbox = setup
    with patch(
        "responses_api_agents.codex_agent.app.ensure_codex", side_effect=[RuntimeError("install failed"), None]
    ) as install:
        assert not install.called
        with pytest.raises(RuntimeError, match="install failed"):
            await agent._ensure_local_runtime()
        await asyncio.gather(agent._ensure_local_runtime(), agent._ensure_local_runtime())
        assert install.call_count == 2
    sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "wrong-model"),
        ("prompt_cache_key", "key"),
        ("max_tool_calls", 2),
        ("reasoning", {"effort": "high"}),
        ("top_p", 0.9),
    ],
)
def test_model_boundary_options_are_rejected_before_activation(setup, field, value):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).raise_for_status()
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task", field: value})
        assert response.status_code == 422
        sandbox.launch.assert_not_awaited()
        accepted = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert accepted.status_code == 200, accepted.text


@pytest.mark.parametrize("marker", [None, 0, [], {}, ""])
async def test_malformed_session_markers_cannot_fall_back_to_host(setup, marker):
    agent, sandbox = setup
    request = Request({"type": "http", "session": {"agent_session_id": marker}})
    with patch.object(agent, "_create_response", AsyncMock(side_effect=AssertionError("host fallback"))) as legacy:
        with pytest.raises(HTTPException) as error:
            await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
        assert error.value.status_code == 409
        from responses_api_agents.codex_agent.app import CodexAgentRunRequest

        with pytest.raises(HTTPException) as error:
            await agent.run(request, CodexAgentRunRequest(responses_create_params={"input": "task"}))
        assert error.value.status_code == 409
        legacy.assert_not_awaited()
    with pytest.raises(HTTPException) as error:
        await agent.seed_agent_session(request, seed())
    assert error.value.status_code == 409
    with pytest.raises(HTTPException) as error:
        await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(seed().agent_session_id)))
    assert error.value.status_code == 409
    sandbox.launch.assert_not_awaited()


@pytest.mark.parametrize("record", [False, True], ids=["cli-events-only", "session-record"])
@pytest.mark.parametrize("complete", [False, True])
async def test_latest_item_update_survives_cancel_without_duplicate_completion(setup, complete, record):
    """A command stopped while it runs keeps the output of the CLI's latest item.updated, marked incomplete, and a
    finished one its result, each once. With Codex's session record the call is the model's own, with its ID and
    arguments, and the record has no result for it, so the result is the CLI's. The stopped run then ends at its time
    limit rather than by close, which cancels the activation: the Harbor verifier's trajectory is the response's."""
    from nemo_gym.trajectory import transcript_to_atif

    agent, sandbox = setup
    command = "/bin/bash -lc 'pytest -x'"
    started = {"id": "running-test", "type": "command_execution", "command": command, "status": "in_progress"}
    so_far = "collected 42 tests\ntest_first PASSED\n"
    updated = started | {"aggregated_output": so_far}
    items = [{"type": "item.started", "item": started}, {"type": "item.updated", "item": updated}]
    if complete:
        items += [
            {"type": "item.completed", "item": updated | {"status": "completed", "exit_code": 0}},
            {"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2}},
        ]
    sandbox.events = "\n".join(json.dumps([float(i), item]) for i, item in enumerate(items))
    arguments = json.dumps({"cmd": "pytest -x", "workdir": "/app", "yield_time_ms": 10000})
    if record:
        call = {"type": "function_call", "call_id": "call_test", "name": "exec_command", "arguments": arguments}
        user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}
        publish_session_record(sandbox, native_transcript([user, call]))
        if not complete:
            sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
    sandbox.blocked = not complete and not record
    request, session_id, task = await activate(agent, sandbox)
    response = await task if complete or record else None
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    if response is None:
        with pytest.raises(asyncio.CancelledError):
            await task
    if not record:
        if complete:
            assert len(response.output) == 2
        conversation = closed.agent_observations.records[0].conversation
        calls = [item for item in conversation if item.type == "function_call"]
        outputs = [item for item in conversation if item.type == "function_call_output"]
        assert len(calls) == len(outputs) == 1
        assert json.loads(calls[0].arguments) == {"cmd": command}
        assert outputs[0].output == so_far
        assert calls[0].status == outputs[0].status == ("completed" if complete else "incomplete")
        return

    assert response.status == ("completed" if complete else "incomplete")
    call, result = response.output
    assert (call.type, call.call_id, call.arguments) == ("function_call", "call_test", arguments)
    assert (result.type, result.call_id, result.output) == ("function_call_output", "call_test", so_far)
    assert result.status == ("completed" if complete else "incomplete")
    gaps = {gap.code: gap.detail for gap in closed.agent_observations.gaps}
    partial = "" if complete else " (partial)"
    assert gaps["tool_results_from_cli_events"] == f"the session record has no result for call_test{partial}"
    trajectory = transcript_to_atif(
        "task",
        [item.model_dump(mode="json") for item in response.output],
        session_id="rollout",
        agent_name="codex_agent",
        agent_version="test",
    )
    [step] = [step for step in trajectory.steps if step.tool_calls]
    assert [(c.tool_call_id, c.arguments) for c in step.tool_calls] == [("call_test", json.loads(arguments))]
    [observed] = step.observation.results
    assert (observed.source_call_id, observed.content) == ("call_test", so_far)
    assert observed.extra == (None if complete else {"nemo_gym": {"status": "incomplete"}})
    assert trajectory.extra["nemo_gym"]["conversion"]["open_tool_calls"] == []


@pytest.mark.parametrize("alias", ["workdir", "sessions", "runtime"])
def test_sandbox_prepare_rejects_symlink_overlap_before_writing(tmp_path, alias):
    from responses_api_agents.codex_agent.app import _sandbox_prepare_command

    repository = tmp_path / "repository"
    repository.mkdir()
    sessions = tmp_path / "sessions"
    runtime = tmp_path / "runtime"
    workdir = repository
    if alias == "workdir":
        workdir = tmp_path / "alias"
        workdir.symlink_to(tmp_path, target_is_directory=True)
    elif alias == "sessions":
        sessions.symlink_to(repository, target_is_directory=True)
    else:
        runtime.symlink_to(repository, target_is_directory=True)
    directory = sessions / "session-1"
    result = subprocess.run(
        ["sh", "-c", _sandbox_prepare_command(str(workdir), str(directory), str(runtime))],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )
    assert result.returncode != 0
    assert "must be disjoint" in result.stderr
    assert not directory.exists()


def test_sandbox_prepare_rejects_a_missing_workdir(tmp_path):
    from responses_api_agents.codex_agent.app import _sandbox_prepare_command

    directory = tmp_path / "sessions/session-1"
    result = subprocess.run(
        ["sh", "-c", _sandbox_prepare_command(str(tmp_path / "missing"), str(directory), str(tmp_path / "runtime"))],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )
    assert result.returncode != 0
    assert "must be an existing directory" in result.stderr
    assert not directory.exists()


def test_sandbox_prepare_accepts_disjoint_quoted_paths(tmp_path):
    from responses_api_agents.codex_agent.app import _sandbox_prepare_command

    repository = tmp_path / "task with 'quote"
    repository.mkdir()
    directory = tmp_path / "session with 'quote"
    result = subprocess.run(
        ["sh", "-c", _sandbox_prepare_command(str(repository), str(directory), str(tmp_path / "runtime"))],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert (directory / "home/.codex").is_dir()
    assert not list(repository.iterdir())


ROLLOUT = "rollout-2026-10-16T22-15-00-abc.jsonl"


def collecting_session(directory, *, logs_dir, rollout=True):
    """A session whose directory and commands are local, so that ``collect_artifacts`` copies real files.

    The session directory holds the events and, with ``rollout``, one session rollout. A command runs as a process
    of ``sandbox.processes``, which goes on when the wait for it is cancelled, as with a provider that ends only its
    client.
    """
    directory.mkdir(parents=True)
    (directory / "events.jsonl").write_text(events())
    if rollout:
        sessions = directory / "home/.codex/sessions/2026/10/16"
        sessions.mkdir(parents=True)
        (sessions / ROLLOUT).write_text('{"type":"event_msg","payload":{"type":"token_count"}}\n')
    commands, processes = [], []

    async def run(command, **kwargs):
        commands.append(command)
        process = await asyncio.create_subprocess_exec(
            "sh", "-c", command, cwd=kwargs.get("cwd"), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        processes.append(process)
        stdout, stderr = await process.communicate()
        return SimpleNamespace(
            return_code=process.returncode, error_type=None, stdout=stdout.decode(), stderr=stderr.decode()
        )

    async def download(source, target):
        shutil.copyfile(source, target)

    sandbox = SimpleNamespace(exec=run, download=download, commands=commands, processes=processes)
    session = SandboxSession(sandbox=sandbox, session_dir=str(directory), workdir="/app", harness="Codex")
    return CodexSandboxSession(
        request=seed(), session=session, runtime=str(directory.parent / "runtime"), logs_dir=logs_dir
    )


# The copy runs under timeout(1), which the local commands of ``collecting_session`` take from the host.
requires_timeout = pytest.mark.skipif(shutil.which("timeout") is None, reason="timeout is required")


@requires_timeout
async def test_session_rollouts_are_copied_to_the_logs_dir(tmp_path):
    """Codex's session rollouts (per-call token counts) survive the session directory, as Harbor keeps them."""
    state = collecting_session(tmp_path / "session", logs_dir=str(tmp_path / "logs/agent"))
    assert await state.collect_artifacts() == events()
    copied = tmp_path / "logs/agent/sessions/2026/10/16" / ROLLOUT
    assert copied.read_text() == '{"type":"event_msg","payload":{"type":"token_count"}}\n'
    # The copy is the last command of the collection.
    assert "cp -R" in state.session.sandbox.commands[-1]

    # --ephemeral (no sessions directory) and no logs_dir are both no-ops.
    state = collecting_session(tmp_path / "ephemeral", logs_dir=str(tmp_path / "logs2"), rollout=False)
    await state.collect_artifacts()
    assert not (tmp_path / "logs2").exists()
    state = collecting_session(tmp_path / "unset", logs_dir=None)
    await state.collect_artifacts()
    assert not any("cp -R" in command for command in state.session.sandbox.commands)


@requires_timeout
async def test_session_rollout_copy_ends_in_the_sandbox_before_the_capture_does(tmp_path, monkeypatch):
    # A cp that is still running when the capture budget ends, and that would write after it.
    late, pid = tmp_path / "late", tmp_path / "pid"
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "cp").write_text(f'#!/bin/sh\necho $$ > "{pid}"\nsleep 6\ntouch "{late}"\n')
    (tools / "cp").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    state = collecting_session(tmp_path / "session", logs_dir=str(tmp_path / "logs"))
    state.capture_budget_s = 5
    # SandboxSession cancels a collection that outlasts the close timeout, which is the capture budget.
    async with asyncio.timeout(state.capture_budget_s):
        assert await state.collect_artifacts() == events()
    # The copy's command has ended in the sandbox when the capture returns, and it wrote nothing afterwards.
    assert "cp -R" in state.session.sandbox.commands[-1]
    assert all(process.returncode is not None for process in state.session.sandbox.processes)
    # The slow cp ends at the copy's limit, or, when nothing ended it, after its late write.
    for _ in range(80):
        try:
            os.kill(int(pid.read_text()), 0)
        except (FileNotFoundError, ProcessLookupError):
            break
        await asyncio.sleep(0.05)
    assert not late.exists()


async def test_collect_copies_session_rollouts_after_reading_events(setup):
    agent, sandbox = setup
    agent.config.sandbox_logs_dir = "/logs/agent"
    body = seed()
    await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    state = agent._session_records[body.agent_session_id].state
    assert state.logs_dir == "/logs/agent"
    sandbox.files[f"{state.session.session_dir}/events.jsonl"] = events()
    sandbox.exec.reset_mock()
    assert await state.collect_artifacts() == events()
    copy = sandbox.exec.await_args_list[-1]
    assert f"{state.session.session_dir}/home/.codex/sessions" in copy.args[0]
    assert "/logs/agent/sessions" in copy.args[0]


def test_a_slow_session_rollout_copy_does_not_cost_the_run(setup, caplog):
    """The optional copy ends before the capture budget does, so the run is still returned and graded."""
    agent, sandbox = setup
    agent.config.sandbox_logs_dir = "/logs/agent"
    agent.config.session_close_timeout_seconds = 5
    execute = sandbox.exec.side_effect

    async def hanging_copy(command, **kwargs):
        if "cp -R" in command:
            try:
                await asyncio.sleep(10)  # Past the capture budget; bounded so a regression fails instead of hanging.
            except asyncio.CancelledError:
                await asyncio.sleep(3)  # A provider can take seconds to end a cancelled command.
                raise
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = hanging_copy
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["status"] == "completed"
    assert body["usage"]["total_tokens"] == 22
    assert closed.status_code == 200, closed.text
    invocation = closed.json()["agent_observations"]["records"][0]
    assert invocation["status"] == "completed"
    assert "Fixed" in json.dumps(invocation["conversation"])
    assert any("cp -R" in call.args[0] for call in sandbox.exec.await_args_list)
    ((level, text, traceback),) = [
        (record.levelname, record.getMessage(), record.exc_info is not None)
        for record in caplog.records
        if "not copied" in record.getMessage()
    ]
    assert (level, traceback) == ("WARNING", False)
    assert text.startswith("Codex session rollouts not copied: no result within ")


@pytest.mark.parametrize("value", ["/", "relative", "/logs/../tmp"])
def test_sandbox_logs_dir_must_be_an_absolute_directory_other_than_root(value):
    with pytest.raises(ValidationError):
        CodexAgentConfig(
            name="codex",
            host="localhost",
            port=8001,
            entrypoint="app.py",
            model_server={"type": "responses_api_models", "name": "policy"},
            codex_version="0.144.4",
            sandbox_logs_dir=value,
        )


def test_sandbox_prepare_accepts_root_workdir(tmp_path):
    """A task image without WORKDIR lends "/": the root holds the session and runtime paths, as under Harbor."""
    from responses_api_agents.codex_agent.app import _sandbox_prepare_command

    directory = tmp_path / "sessions" / "session-1"
    result = subprocess.run(
        ["sh", "-c", _sandbox_prepare_command("/", str(directory), str(tmp_path / "runtime"))],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert (directory / "home/.codex").is_dir()


def test_sandbox_prepare_rejects_other_workdir_holding_session_files(tmp_path):
    from responses_api_agents.codex_agent.app import _sandbox_prepare_command

    directory = tmp_path / "sessions" / "session-1"
    result = subprocess.run(
        ["sh", "-c", _sandbox_prepare_command(str(tmp_path), str(directory), str(tmp_path / "runtime"))],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )
    assert result.returncode != 0
    assert "must be disjoint" in result.stderr
    assert not directory.exists()


async def test_root_workdir_seeds_with_runtime_and_session_under_tmp(setup):
    agent, sandbox = setup
    body = seed()
    body.sandbox_access.workdir = "/"
    await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    state = agent._session_records[body.agent_session_id].state
    assert state.session.workdir == "/"
    assert state.session.session_dir.startswith("/tmp/nemo-gym-codex-sessions/")
    assert state.runtime.startswith("/tmp/nemo-gym-codex-node-")
    assert any(
        call.kwargs.get("cwd") == "/" and "install_codex_runtime.sh" in call.args[0]
        for call in sandbox.exec.await_args_list
    )
    await agent.close_agent_session(
        Request({"type": "http", "session": {}}), AgentCloseSessionRequest(**close_body(body.agent_session_id))
    )


@pytest.mark.parametrize(
    "workdir", ["/tmp", "/tmp/nemo-gym-codex-sessions/other", "/tmp/nemo-gym-codex-node-22.19.0-0.144.4"]
)
def test_seed_rejects_workdirs_that_hold_runtime_or_session_files(setup, workdir):
    agent, sandbox = setup
    body = seed()
    body.sandbox_access.workdir = workdir
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
    assert created.status_code == 422
    assert "outside SandboxAccess.workdir" in created.text
    sandbox.exec.assert_not_awaited()


async def test_seed_is_idempotent_and_binds_complete_payload(setup):
    agent, sandbox = setup
    first = Request({"type": "http", "session": {}})
    second = Request({"type": "http", "session": {}})
    body = seed()
    with patch.object(agent, "_seed_agent_session_state", wraps=agent._seed_agent_session_state) as initialize:
        results = await asyncio.gather(agent.seed_agent_session(first, body), agent.seed_agent_session(second, body))
        assert [result.agent_session_id for result in results] == [body.agent_session_id] * 2
        assert initialize.await_count == 1
        changed = body.model_copy(deep=True)
        changed.sandbox_access.workdir = "/other"
        with pytest.raises(HTTPException) as error:
            await agent.seed_agent_session(second, changed)
        assert error.value.status_code == 409
    await agent.close_agent_session(second, AgentCloseSessionRequest(**close_body(body.agent_session_id)))
    sandbox.disconnect.assert_awaited_once()


async def test_cookie_less_close_cleans_lost_seed_response(setup):
    agent, sandbox = setup
    body = seed()
    await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    request = Request({"type": "http", "session": {}})
    close = AgentCloseSessionRequest(**close_body(body.agent_session_id))
    first = await agent.close_agent_session(request, close)
    assert await agent.close_agent_session(Request({"type": "http", "session": {}}), close) == first
    assert not any(record.state is not None for record in agent._session_records.values())
    sandbox.disconnect.assert_awaited_once()


async def test_close_before_seed_leaves_a_fence_that_expires(setup, monkeypatch):
    agent, sandbox = setup
    clock = [100.0]
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: clock[0])
    agent.config.session_close_retry_window_seconds = 10
    body = seed()
    close = AgentCloseSessionRequest(**close_body(body.agent_session_id))
    stale = Request({"type": "http", "session": {}})
    await agent.close_agent_session(stale, close)
    with pytest.raises(HTTPException):
        await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    sandbox.exec.assert_not_awaited()
    clock[0] = 110.0
    with pytest.raises(HTTPException, match="no longer available"):
        await agent.close_agent_session(stale, close)
    with pytest.raises(HTTPException, match="no longer available"):
        await agent.seed_agent_session(stale, body)
    assert not agent._fenced_session_records


async def test_a_sandbox_cookie_without_an_agent_session_is_refused_instead_of_running_on_the_host(setup):
    agent, sandbox = setup
    # A cookie from the sandbox session adapter that names no agent session the agent still holds.
    stale = Request({"type": "http", "session": {_SANDBOX_SESSION_KEY: "gone"}, "path_params": {}})
    with pytest.raises(
        AgentSessionConflictError, match="^409: Codex session cookie names a session that is no longer"
    ):
        await agent.responses(stale, NeMoGymResponseCreateParamsNonStreaming(input="hi"))
    with pytest.raises(AgentSessionConflictError, match="Codex session cookie"):
        await agent.run(stale, MagicMock())
    sandbox.exec.assert_not_awaited()


async def test_close_waits_for_racing_seed_and_removes_completed_setup(setup):
    agent, sandbox = setup
    entered = asyncio.Event()
    release = asyncio.Event()
    initialize = agent._seed_agent_session_state

    async def blocked_initialize(body):
        entered.set()
        await release.wait()
        return await initialize(body)

    with patch.object(agent, "_seed_agent_session_state", side_effect=blocked_initialize):
        creation = asyncio.create_task(agent.seed_agent_session(Request({"type": "http", "session": {}}), seed()))
        await entered.wait()
        closure = asyncio.create_task(
            agent.close_agent_session(
                Request({"type": "http", "session": {}}),
                AgentCloseSessionRequest(**close_body(seed().agent_session_id)),
            )
        )
        await asyncio.sleep(0)
        assert not closure.done()
        release.set()
        await asyncio.gather(creation, closure)
    assert not any(record.state is not None for record in agent._session_records.values())
    sandbox.disconnect.assert_awaited_once()


async def test_caller_identifier_is_not_a_filesystem_path(setup):
    agent, sandbox = setup
    body = seed().model_copy(update={"agent_session_id": "../caller supplied/id"})
    request = Request({"type": "http", "session": {}})
    created = await agent.seed_agent_session(request, body)
    assert created.agent_session_id == body.agent_session_id
    directory = Path(agent._session_records[created.agent_session_id].state.session.session_dir)
    assert directory.parent == Path("/tmp/nemo-gym-codex-sessions")
    assert len(directory.name) == 32
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(created.agent_session_id)))


async def test_session_lifecycle_uses_shared_bookkeeping(setup):
    from nemo_gym.agents import SimpleResponsesAPIAgent

    agent, sandbox = setup
    assert type(agent).close_agent_session is SimpleResponsesAPIAgent.close_agent_session
    request = Request({"type": "http", "session": {}})
    session_id = (await agent.seed_agent_session(request, seed())).agent_session_id
    assert not hasattr(agent, "_session_reapers")
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize("outcome", ["completed", "provider-failure", "graded-failure"])
async def test_independent_configs_collect_flat_rows_through_environment_run(setup, monkeypatch, outcome):
    """Exercise the checked-in recipe through collector, real environment, and real Codex lifecycle.

    A failed Codex run bypasses verification unless verify_after_agent_error grades it."""
    from environment_servers.single_agent_turn_legacy.app import (
        SingleAgentTurnLegacyEnvironmentServer,
        SingleAgentTurnLegacyEnvironmentServerConfig,
    )
    from nemo_gym.config import BaseServerConfig, GlobalConfigDictParser
    from nemo_gym.rollouts import RolloutCollectionConfig, RolloutCollectionHelper

    agent, sandbox = setup
    provider_failure = outcome == "provider-failure"
    if outcome != "completed":
        # Codex started its turn, which then failed.
        sandbox.events = "\n".join([json.dumps([-1.0, {"type": "turn.started"}]), events(stop_reason="error")])
    root = Path(__file__).parents[3]
    parser = GlobalConfigDictParser()
    _, configs = parser.load_extra_config_paths(
        [
            str(root / "resources_servers/swebench_pro/configs/swebench_pro.yaml"),
            str(root / "responses_api_agents/codex_agent/configs/codex_agent.yaml"),
            str(root / "environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml"),
        ]
    )
    config = OmegaConf.merge(*configs)
    config.policy_model_name = "test-model"
    environment_name = "single_agent_turn_legacy"
    environment_config = config[environment_name].environment_servers.single_agent_turn_legacy
    environment_config.agent_server.name = "codex_agent"
    environment_config.resources_server.name = "swebench_pro_resources_server"
    agent_name = environment_config.agent_server.name
    resources_name = environment_config.resources_server.name
    assert config[agent_name].responses_api_agents.codex_agent.resources_server is None
    agent.config = CodexAgentConfig(
        name=agent_name,
        host="localhost",
        port=8001,
        **OmegaConf.to_container(config[agent_name].responses_api_agents.codex_agent, resolve=True),
    )
    if outcome == "graded-failure":
        agent.config.verify_after_agent_error = True
        sandbox.status = AsyncMock(return_value=SandboxStatus.RUNNING)
    config.policy_model = {"responses_api_models": {"openai_model": {"host": "model.example", "port": 9000}}}
    transport = ServerClient(head_server_config=BaseServerConfig(host="head", port=1), global_config_dict=config)
    agent.server_client = transport
    environment = SingleAgentTurnLegacyEnvironmentServer(
        config=SingleAgentTurnLegacyEnvironmentServerConfig(
            name=environment_name,
            host="localhost",
            port=8002,
            **OmegaConf.to_container(environment_config, resolve=True),
        ),
        server_client=transport,
    )
    calls = []
    close_replies = []
    cookies = {}

    class Response:
        ok = True

        def __init__(self, body, *, cookie=None):
            self.body = json.dumps(body).encode()
            self.cookies = {} if cookie is None else {"session": SimpleNamespace(value=cookie)}
            self.headers = {}

        async def read(self):
            return self.body

    async def post(self, server_name, url_path, **kwargs):
        body = kwargs["json"]
        calls.append((server_name, url_path))
        if server_name == environment_name:
            assert url_path == "/run"
            return Response(await environment.run_legacy(body))
        if server_name == resources_name:
            if url_path == "/seed_session":
                assert body["task_data"]["instance_id"] == "instance"
                return Response(
                    {
                        "resources_session_id": body["resources_session_id"],
                        "sandbox_access": seed().sandbox_access.model_dump(),
                    },
                    cookie="resources-cookie",
                )
            assert kwargs["cookies"] == {"session": "resources-cookie"}
            if url_path == "/verify":
                assert not any(record.state is not None for record in agent._session_records.values())
                assert sandbox.disconnect.await_count == 1
                if outcome == "completed":
                    assert body["response"]["usage"]["total_tokens"] == 22
                else:
                    # The graded run did model work after the CLI's last total: its usage is unknown, not zero.
                    assert body["response"]["usage"] is None
                assert body["response"]["status"] == ("completed" if outcome == "completed" else "failed")
                return Response({**body, "reward": 1.0})
            assert url_path == "/close_session"
            return Response({"resources_session_id": body["resources_session_id"]})
        assert server_name == agent_name
        request = Request({"type": "http", "session": cookies})
        if url_path == "/v1/agent_sessions":
            result = await agent.seed_agent_session(request, AgentSeedSessionRequest.model_validate(body))
            assert result.agent_session_id == body["agent_session_id"]
        elif url_path == "/v1/agent_sessions/close":
            result = await agent.close_agent_session(request, AgentCloseSessionRequest.model_validate(body))
            close_replies.append(result)
        else:
            assert url_path.endswith("/v1/responses")
            request.scope["path_params"] = {"rollout_id": url_path.split("/")[2]}
            result = await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming.model_validate(body))
        return Response(result.model_dump(mode="json"), cookie="agent-cookie")

    monkeypatch.setattr(ServerClient, "post", post)
    monkeypatch.setattr(ServerClient, "_resolve_base_url", lambda self, name: f"http://{name}:8000")
    monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", lambda self, head=None: transport)
    materialized = {"responses_create_params": {"input": "Fix it"}, "instance_id": "instance"}
    collection_config = RolloutCollectionConfig(
        input_jsonl_fpath="input.jsonl",
        output_jsonl_fpath="output.jsonl",
        agent_name=agent_name,
        num_repeats=1,
    )
    rows = RolloutCollectionHelper._preprocess_raw_rows(
        [(0, json.dumps(materialized), materialized)], collection_config
    )
    _, result = await next(RolloutCollectionHelper().run_examples(rows))
    if provider_failure:
        assert "reward" not in result
        assert result["_ng_failure_stage"] == "agent"
        assert "model error" in result["_ng_failure_message"]
        assert (resources_name, "/verify") not in calls
    else:
        assert result.get("reward") == 1.0, result
        if outcome == "completed":
            assert result["response"]["usage"]["total_tokens"] == 22
        else:
            assert result["response"]["usage"] is None
        assert result["ng_agent_observations"]["source"] == "codex"
    assert close_replies[-1].agent_observations.source == "codex"
    assert close_replies[-1].agent_observations.records[0].status == (
        "completed" if outcome == "completed" else "failed"
    )
    expected = [
        (environment_name, "/run"),
        (resources_name, "/seed_session"),
        (agent_name, "/v1/agent_sessions"),
        (agent_name, "/ng-rollout/0-0/v1/responses"),
        (agent_name, "/v1/agent_sessions/close"),
        (resources_name, "/verify"),
        (resources_name, "/close_session"),
    ]
    if provider_failure:
        expected.remove((resources_name, "/verify"))
    assert calls == expected
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_failed_setup_preserves_handle_until_cleanup_confirmed(setup, cleanup_fails):
    agent, sandbox = setup
    ok = SimpleNamespace(error_type=None, return_code=0, stdout="", stderr="")
    failed = SimpleNamespace(error_type=None, return_code=1, stdout="", stderr="install failed")
    sandbox.exec.side_effect = [ok, failed, ok]
    if cleanup_fails:
        sandbox.disconnect.side_effect = RuntimeError("disconnect failed")
    request = Request({"type": "http", "session": {}})
    with pytest.raises(RuntimeError, match="installer exited"):
        await agent.seed_agent_session(request, seed())
    session_id = seed().agent_session_id
    if cleanup_fails:
        assert agent._session_records[session_id].state.session.closing
        with pytest.raises(HTTPException):
            await agent.seed_agent_session(Request({"type": "http", "session": {}}), seed())
    else:
        assert not any(record.state is not None for record in agent._session_records.values())
    sandbox.exec.side_effect = None
    sandbox.disconnect.side_effect = None
    result = await agent.close_agent_session(
        Request({"type": "http", "session": {}}), AgentCloseSessionRequest(**close_body(session_id))
    )
    assert result.agent_session_id == session_id
    assert not any(record.state is not None for record in agent._session_records.values())
    sandbox.stop.assert_not_awaited()


async def test_cancelled_http_waiter_does_not_cancel_shared_activation(setup):
    agent, sandbox = setup
    sandbox.blocked = True
    request, session_id, waiter = await activate(agent, sandbox)
    state = agent._session_records[session_id].state
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not state.task.done()
    body = NeMoGymResponseCreateParamsNonStreaming(input="task")
    retry = asyncio.create_task(agent.responses(request, body))
    sandbox.exited.set()
    response = await asyncio.wait_for(retry, 2)
    response.output.clear()
    replay = await agent.responses(request, body)
    assert replay.output
    sandbox.launch.assert_awaited_once()
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


@pytest.fixture
async def local_session(setup, tmp_path):
    """Exercise the adapter's actual launch and stop commands against real Linux processes."""
    agent, sandbox = setup
    body = seed()
    body.sandbox_access.workdir = str(tmp_path)
    await agent.seed_agent_session(Request({"type": "http", "session": {}}), body)
    state = agent._session_records[body.agent_session_id].state
    directory = tmp_path / "session"
    directory.mkdir()
    state.session.session_dir = str(directory)
    shutil.copyfile(HARNESS_RUNNER_SCRIPT, directory / HARNESS_RUNNER_FILE)
    shutil.copyfile(Path(__file__).parents[1] / LAUNCHER_FILE, directory / LAUNCHER_FILE)
    if shutil.which("node") is not None:
        (tmp_path / "runtime/node/bin").mkdir(parents=True)
        (tmp_path / "runtime/node/bin/node").symlink_to(shutil.which("node"))
    state.runtime = str(tmp_path / "runtime")
    sandbox.upload = AsyncMock(side_effect=shutil.copyfile)
    sandbox.download = AsyncMock(side_effect=shutil.copyfile)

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
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=8)
            return SimpleNamespace(
                return_code=process.returncode,
                error_type=None,
                stdout=stdout.decode(errors="replace"),
                stderr=stderr.decode(errors="replace"),
            )
        finally:
            if process.returncode is None:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()

    sandbox.exec.side_effect = execute
    return state, execute


@pytest.mark.skipif(sys.platform != "linux", reason="Linux sandbox contract")
@pytest.mark.parametrize("failure", ["cancel", "failed-before-spawn"])
async def test_close_fences_delayed_launch_before_and_after_removing_session(local_session, failure):
    state, execute = local_session
    waiting = asyncio.Event()
    commands = []

    async def queued_exec(command, **kwargs):
        if "--receipt" in command and "process_supervisor.sh" in command:
            commands.append(command)
            waiting.set()
            if failure == "cancel":
                await asyncio.Event().wait()
            raise OSError("lost launch response")
        return await execute(command, **kwargs)

    state.session.sandbox.exec.side_effect = queued_exec
    state.task = asyncio.create_task(state.execute({"prompt": ""}, timeout=5, close_timeout=2))
    await asyncio.wait_for(waiting.wait(), 2)
    if failure == "cancel":
        state.task.cancel()
    with pytest.raises(asyncio.CancelledError if failure == "cancel" else OSError):
        await state.task
    directory = Path(state.session.session_dir)
    assert state.session.cleanup["cleanup_confirmed"] is True
    assert (directory / "launch.claim").readlink() == Path("stop")
    assert (await execute(commands[0])).return_code == 0
    assert not (directory / "supervisor.pid").exists()
    await state.close(2)
    assert not directory.exists()
    assert (await execute(commands[0])).return_code == 0
    assert not directory.exists()
    state.session.sandbox.disconnect.assert_awaited_once()
    state.session.sandbox.stop.assert_not_awaited()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux sandbox contract")
async def test_launch_claim_without_receipt_blocks_close(local_session):
    state, _ = local_session
    (Path(state.session.session_dir) / "launch.claim").symlink_to("launch")
    state.session.launch_started = True
    with pytest.raises(RuntimeError, match="launch outcome is unknown"):
        await state.close(1)
    state.session.sandbox.disconnect.assert_not_awaited()
    assert state.session.cleanup is None


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("node") is None, reason="Linux sandbox contract, Node")
async def test_adapter_uses_shared_supervisor_and_captures_real_events(local_session):
    state, _ = local_session
    payload = {
        "directory": state.session.session_dir,
        "cwd": state.request.sandbox_access.workdir,
        "command": [sys.executable, "-c", "import json,sys; print(json.dumps({'prompt':sys.stdin.read()}))"],
        "env": {},
        "prompt": "real invocation",
    }
    raw = await state.execute(payload, timeout=3, close_timeout=2)
    _, event = json.loads(raw)
    assert event == {"prompt": "real invocation"}
    assert state.session.cleanup["cleanup_confirmed"] and state.session.cleanup["return_code"] == 0
    assert state.runtime_info.hostname
    await state.close(2)
    assert not Path(state.session.session_dir).exists()
    state.session.sandbox.stop.assert_not_awaited()


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("node") is None, reason="Linux sandbox contract, Node")
async def test_close_confirms_cleanup_before_provider_cancellation(local_session):
    state, _ = local_session
    processes_path = Path(state.session.session_dir).parent / "children.json"
    # A completed tool leaves a service adopted before close. A direct child of
    # the still-running CLI would instead be an in-flight tool and must be stopped.
    service_tool = (
        "import subprocess,sys; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'], "
        "start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "print(child.pid)"
    )
    code = (
        "import json,os,subprocess,sys,time; from pathlib import Path; "
        f"service_pid=int(subprocess.check_output([sys.executable,'-c',{service_tool!r}],text=True)); "
        f"Path({str(processes_path)!r}).write_text(json.dumps([os.getpid(),service_pid])); time.sleep(60)"
    )
    payload = {
        "directory": state.session.session_dir,
        "cwd": state.request.sandbox_access.workdir,
        "command": [sys.executable, "-c", code],
        "env": {},
        "prompt": "",
    }
    state.task = asyncio.create_task(state.execute(payload, timeout=30, close_timeout=3))
    processes = []
    try:
        async with asyncio.timeout(5):
            # The child creates the file before it writes the PIDs, so wait for the whole list.
            while True:
                try:
                    processes = json.loads(processes_path.read_text())
                    break
                except (FileNotFoundError, json.JSONDecodeError):
                    await asyncio.sleep(0.01)
        processes.append(json.loads((Path(state.session.session_dir) / "runtime.json").read_text())["pid"])
        await state.close(3)
        assert state.session.closed and state.session.cleanup["cleanup_confirmed"] is True
        cli_pid, service_pid, wrapper_pid = processes
        assert all(not Path(f"/proc/{pid}").exists() for pid in (cli_pid, wrapper_pid))
        assert Path(f"/proc/{service_pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        state.session.sandbox.disconnect.assert_awaited_once()
        state.session.sandbox.stop.assert_not_awaited()
    finally:
        for pid in processes:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if not state.task.done():
            state.task.cancel()
        await asyncio.gather(state.task, return_exceptions=True)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux sandbox contract")
async def test_receipt_read_failure_does_not_signal_reused_pid(local_session):
    state, _ = local_session
    unrelated = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(60)")
    directory = Path(state.session.session_dir)
    (directory / "launch.claim").symlink_to("launch")
    (directory / "supervisor.pid").write_text(str(unrelated.pid))
    (directory / "cleanup.json").write_text(json.dumps({"cleanup_confirmed": True, "error": None}))
    state.session.launch_started = True
    downloads = 0

    async def download(source, destination):
        nonlocal downloads
        downloads += 1
        if downloads == 1:
            raise OSError("transient receipt download failure")
        shutil.copyfile(source, destination)

    state.session.sandbox.download.side_effect = download
    try:
        await state.session.stop_harness(timeout=2)
        assert state.session.cleanup["cleanup_confirmed"] is True
        assert unrelated.returncode is None
        os.kill(unrelated.pid, 0)
    finally:
        if unrelated.returncode is None:
            unrelated.terminate()
        await unrelated.wait()


@pytest.mark.parametrize("outcome", ["completed", "provider", "runtime", "output-limit", "wall-time"])
async def test_execution_outcomes_preserve_evidence_and_only_limits_are_gradable(setup, outcome):
    agent, sandbox = setup
    if outcome == "provider":
        sandbox.events = events(stop_reason="error")
    elif outcome == "runtime":
        sandbox.result["return_code"] = 7
    elif outcome == "output-limit":
        sandbox.result["return_code"] = 1
        rows = [json.loads(line) for line in events().splitlines()[:-1]]
        rows.append(
            [
                5.0,
                {
                    "type": "turn.failed",
                    "error": {
                        "message": "stream disconnected before completion: Incomplete response returned, reason: max_output_tokens"
                    },
                },
            ]
        )
        sandbox.events = "\n".join(json.dumps(row) for row in rows)
    elif outcome == "wall-time":
        sandbox.result.update(timed_out=True, return_code=128 + signal.SIGKILL)
        sandbox.events = "\n".join(events().splitlines()[:-1])
    request, session_id, task = await activate(agent, sandbox)
    if outcome in ("provider", "runtime"):
        with pytest.raises(HTTPException) as failed:
            await task
        assert failed.value.status_code == 502
        with pytest.raises(HTTPException) as replay:
            await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
        assert replay.value.detail == failed.value.detail
    else:
        result = await task
        assert result.status == ("completed" if outcome == "completed" else "incomplete")
        assert result.error is None
        assert result.output[-1].content[0].text == "Fixed"
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    invocation = closed.agent_observations.records[0]
    assert invocation.status == (
        "failed" if outcome in ("provider", "runtime") else "completed" if outcome == "completed" else "incomplete"
    )
    assert invocation.conversation[-1].content[0].text == "Fixed"
    sandbox.launch.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("cancelled", [False, True])
async def test_failed_setup_is_cleanup_only_and_preserves_original_exception(setup, cancelled):
    agent, sandbox = setup
    original = asyncio.CancelledError() if cancelled else RuntimeError("original install failure")
    ok = SimpleNamespace(error_type=None, return_code=0, stdout="", stderr="")
    sandbox.exec.side_effect = [ok, original, ok]
    sandbox.disconnect.side_effect = RuntimeError("cleanup unavailable")
    request = Request({"type": "http", "session": {}, "path_params": {"rollout_id": seed().episode_id.capture_key}})
    with pytest.raises(type(original)) as raised:
        await agent.seed_agent_session(request, seed())
    assert raised.value is original
    assert request.session == {}
    request.session["agent_session_id"] = seed().agent_session_id
    with pytest.raises(HTTPException) as activation:
        await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task"))
    assert activation.value.status_code == 409
    sandbox.launch.assert_not_awaited()
    sandbox.exec.side_effect = None
    sandbox.disconnect.side_effect = None
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(seed().agent_session_id)))
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("owned", [False, True])
def test_sandbox_source_controls_ownership_and_session_routing(setup, owned):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/agent-workspace"}
    sandbox.expected_workdir = "/agent-workspace" if owned else "/app"
    body = seed()
    if owned:
        body.sandbox_access = None
    sandbox.start = AsyncMock()
    module = "responses_api_agents.codex_agent.app"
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
    body["tool_accesses"] = [mcp_grant("search", required=False, url="http://resources.example:7000/mcp")]
    return body


def seed_owned(agent, sandbox, body: dict):
    """Seed an agent-owned session; return the spec it started the sandbox with and the seed response."""
    sandbox.start = AsyncMock()
    module = "responses_api_agents.codex_agent.app"
    with (
        patch(f"{module}.AsyncSandbox", return_value=sandbox),
        patch(f"{module}.create_provider", return_value=SimpleNamespace(name="opensandbox", aclose=AsyncMock())),
        TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client,
    ):
        created = client.post("/v1/agent_sessions", json=body)
    return (sandbox.start.await_args.args[0] if sandbox.start.await_args else None), created


def owned_seed_with_several_grants(*, required: bool = True) -> dict:
    """A required and an optional MCP grant on different hosts, plus an optional direct HTTP grant Codex skips."""
    body = owned_seed_with_search_grant()
    body["tool_accesses"] = [
        mcp_grant("search", required=required, url="http://resources.example:7000/mcp"),
        mcp_grant("docs", required=False, url="http://docs.example:9000/mcp"),
        {"kind": "direct_http", "name": "direct", "base_url": "http://direct.example", "required": False},
    ]
    return body


@pytest.mark.parametrize(
    ("network_access", "required", "allowed"),
    [
        ("inherit", True, None),
        # A required grant under model_only is refused (see the required-grant test), so this case grants optional ones.
        ("model_only", False, ["model.example"]),
        ("model_and_tools", True, ["docs.example", "model.example", "resources.example"]),
    ],
)
def test_owned_sandbox_egress_allows_only_model_and_granted_tool_hosts(setup, network_access, required, allowed):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    agent.config.network_access = network_access
    sandbox.expected_workdir = "/workspace"

    spec, created = seed_owned(agent, sandbox, owned_seed_with_several_grants(required=required))

    assert created.status_code == 200, created.text
    policy = spec.provider_options.get("network_policy")
    if allowed is None:
        assert policy is None
    else:
        assert policy == {"defaultAction": "deny", "egress": [{"action": "allow", "target": host} for host in allowed]}


def test_tool_egress_leaves_out_the_mcp_grants_codex_skips(setup):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    agent.config.network_access = "model_and_tools"
    sandbox.expected_workdir = "/workspace"
    body = owned_seed_with_search_grant()
    # Codex leaves out an optional grant whose name config.toml cannot hold; its host must stay closed too.
    body["tool_accesses"].append(mcp_grant("bad.name", required=False, url="http://skipped.example:7000/mcp"))

    spec, created = seed_owned(agent, sandbox, body)

    assert created.status_code == 200, created.text
    assert spec.provider_options["network_policy"] == {
        "defaultAction": "deny",
        "egress": [{"action": "allow", "target": host} for host in ["model.example", "resources.example"]],
    }


@pytest.mark.parametrize("network_access", ["model_only", "model_and_tools"])
def test_network_access_with_borrowed_sandbox_is_rejected_before_connecting(setup, network_access):
    agent, sandbox = setup
    agent.config.network_access = network_access
    module = "responses_api_agents.codex_agent.app"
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
    module = "responses_api_agents.codex_agent.app"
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


@pytest.mark.parametrize(
    ("reported", "return_code", "error_type", "outcome"),
    [
        ("codex-cli 0.144.4", 0, None, "accepted"),
        ("WARNING: could not create PATH aliases\ncodex-cli 0.144.4", 0, None, "accepted"),
        ("WARNING: could not create PATH aliases\ncodex-cli 0.143.0", 0, None, "refused"),
        ("codex-cli 0.144.4\ncodex-cli 0.143.0", 0, None, "refused"),
        ("codex-cli 0.143.0", 0, None, "refused"),
        # The check is exact: a version that only starts with the pinned one is another version.
        ("codex-cli 0.144.40", 0, None, "refused"),
        ("codex-cli 0.144.4", 1, None, "refused"),
        # A transport failure or timeout may pass on another attempt, so it stays retryable.
        ("", None, "timeout", "retried"),
    ],
    ids=[
        "pinned",
        "warning",
        "warning_wrong_version",
        "ambiguous",
        "other_version",
        "version_prefix",
        "failed_run",
        "timeout",
    ],
)
def test_preinstalled_runtime_is_checked_instead_of_installed(setup, reported, return_code, error_type, outcome):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    agent.config.sandbox_runtime_dir = "/opt/codex-runtime"
    sandbox.expected_workdir = "/workspace"
    execute = sandbox.execute

    async def report_version(command, **kwargs):
        if command.endswith("codex.js --version"):
            return SimpleNamespace(error_type=error_type, return_code=return_code, stdout=reported + "\n", stderr="")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = report_version
    sandbox.start = AsyncMock()
    body = owned_seed_with_search_grant()
    module = "responses_api_agents.codex_agent.app"
    with (
        patch(f"{module}.AsyncSandbox", return_value=sandbox),
        patch(f"{module}.create_provider", return_value=SimpleNamespace(name="opensandbox", aclose=AsyncMock())),
        TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client,
    ):
        created = client.post("/v1/agent_sessions", json=body)
        record = agent._session_records.get(body["agent_session_id"])
        runtime = record.state.runtime if record is not None and record.state is not None else None

    commands = [call.args[0] for call in sandbox.exec.await_args_list]
    (check,) = [command for command in commands if command.endswith("codex.js --version")]
    # The check uses private Node, with no task Python and CODEX_HOME under the session directory.
    assert "python" not in check
    assert "CODEX_HOME=/tmp/nemo-gym-codex-sessions/" in check
    assert check.endswith(
        "/opt/codex-runtime/node/bin/node /opt/codex-runtime/codex/node_modules/@openai/codex/bin/codex.js --version"
    )
    assert not any("install_codex_runtime.sh" in command for command in commands)
    assert not any(path.endswith("/install_codex_runtime.sh") for path in sandbox.files)
    if outcome == "accepted":
        assert created.status_code == 200, created.text
        # Activation runs Codex from the preinstalled runtime, not from the default path.
        assert runtime == "/opt/codex-runtime"
    else:
        assert created.status_code == (422 if outcome == "refused" else 500), created.text
        sandbox.stop.assert_awaited_once()


def test_runtime_dir_must_be_absolute(setup):
    agent, _ = setup
    with pytest.raises(ValidationError):
        CodexAgentConfig.model_validate({**agent.config.model_dump(), "sandbox_runtime_dir": "opt/codex"})


def test_owned_stop_failure_blocks_close_until_retry(setup):
    agent, sandbox = setup
    agent.config.sandbox_provider = "agent-provider"
    agent.config.sandbox_config = {"image": "test-image", "workdir": "/workspace"}
    sandbox.start = AsyncMock()
    body = seed()
    body.sandbox_access = None
    with (
        patch("responses_api_agents.codex_agent.app.AsyncSandbox", return_value=sandbox),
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
                stage == "install" and command.startswith("bash ") and "install_codex_runtime.sh" in command
            ):
                raise original
            return await execute(command, **kwargs)

        sandbox.exec.side_effect = fail_at_stage
    sandbox.stop.side_effect = [RuntimeError("stop failed"), None]
    with (
        patch("responses_api_agents.codex_agent.app.AsyncSandbox", return_value=sandbox),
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
    module = "responses_api_agents.codex_agent.app"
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
        patch("responses_api_agents.codex_agent.app.AsyncSandbox") as factory,
        TestClient(agent.setup_webserver()) as client,
    ):
        assert client.post("/v1/agent_sessions", json=body.model_dump(mode="json")).status_code == 422
        factory.assert_not_called()
        sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize("owned", [False, True])
async def test_close_keeps_captured_events_after_sandbox_release(setup, owned):
    agent, sandbox = setup
    sandbox.events += "\n{"  # A terminated writer can leave a partial final record.
    request = Request(
        {"type": "http", "headers": [], "session": {}, "path_params": {"rollout_id": seed().episode_id.capture_key}}
    )
    seeded = await agent.seed_agent_session(request, seed())
    state = agent._session_records[seeded.agent_session_id].state
    state.session.owns_sandbox = owned
    captured = asyncio.Event()
    execute = state.execute

    async def pause_after_capture(*args, **kwargs):
        await execute(*args, **kwargs)
        captured.set()
        await asyncio.Future()

    state.execute = pause_after_capture
    sandbox.stop.side_effect = lambda **_: sandbox.files.clear()
    sandbox.disconnect.side_effect = lambda **_: sandbox.files.clear()
    task = asyncio.create_task(agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="task")))
    await asyncio.wait_for(captured.wait(), 2)
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(seeded.agent_session_id)))
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sandbox.files == {}
    assert state.session.closed
    assert state.session.artifacts == sandbox.events
    assert closed.agent_observations is not None
    observations = closed.agent_observations.model_dump(mode="json")
    assert any(record.get("kind") == "tool_call" for record in observations["records"])
    assert "Fixed" in json.dumps(observations["records"])
    assert any(gap["code"] == "agent_activation_interrupted" for gap in observations["gaps"])
    assert sandbox.stop.await_count == int(owned)
    assert sandbox.disconnect.await_count == int(not owned)


@pytest.mark.parametrize("owned", [False, True])
async def test_malformed_exit_diagnostics_keep_valid_output_and_cleanup(setup, owned):
    agent, sandbox = setup
    sandbox.result["return_code"] = "invalid-diagnostic"
    request, session_id, task = await activate(agent, sandbox)
    state = agent._session_records[session_id].state
    state.session.owns_sandbox = owned
    response = await task
    assert response.status == "completed"
    assert response.output
    assert state.session.cleanup["cleanup_confirmed"] is True
    assert state.session.cleanup["return_code"] is None
    assert any(gap.code == "worker_exit_code_unavailable" for gap in state.observations.gaps)
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert closed.agent_observations.records
    assert sandbox.stop.await_count == int(owned)
    assert sandbox.disconnect.await_count == int(not owned)


async def test_missing_exit_and_empty_output_are_not_success(setup):
    agent, sandbox = setup
    sandbox.result["return_code"] = None
    sandbox.events = ""
    request, session_id, task = await activate(agent, sandbox)
    with pytest.raises(HTTPException, match="without turn.completed"):
        await task
    state = agent._session_records[session_id].state
    assert state.session.cleanup["cleanup_confirmed"] is True
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    sandbox.disconnect.assert_awaited_once()


@pytest.mark.parametrize(
    "budget,expected", [(None, 1800), ("900.0", 900), ("12.5", 12.5), ("3600", 1800), ("nan", 1800)]
)
def test_task_timeout_metadata_reaches_sandbox_supervisor(
    setup: tuple[CodexAgent, Sandbox], tmp_path: Path, budget: str | None, expected: float
) -> None:
    agent, sandbox = setup
    agent.config.timeout = 1800
    (tmp_path / "task.toml").write_text("[agent]\ntimeout_sec = 900.0\n")
    (tmp_path / "instruction.md").write_text("Fix the code")
    (tmp_path / "tests").mkdir()
    body = materialize_task(load_task(tmp_path), "timeout-test").task_input.responses_create_params
    if budget != "900.0":
        body.metadata = None if budget is None else {"agent_timeout_sec": budget}
    if body.metadata is not None:
        body.metadata["instance_id"] = "task-1"
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        session_id = created.json()["agent_session_id"]
        started = time.monotonic()
        response = client.post(
            "/ng-rollout/codex-smoke-a2/v1/responses", json=body.model_dump(mode="json", exclude_unset=True)
        )
        elapsed = time.monotonic() - started
        assert response.status_code == 200, response.text
        command = shlex.split(sandbox.launch.await_args.kwargs["command"])
        remaining = float(command[command.index("--timeout") + 1])
        assert 0 < remaining <= expected
        assert remaining >= expected - elapsed
        assert agent.config.timeout == 1800
        assert response.json()["metadata"]["agent_timeout_sec"] == str(float(expected))
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text


def test_reasoning_effort_requires_an_explicit_opt_in(setup) -> None:
    agent, sandbox = setup
    agent.config.reasoning_effort = "max"
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert response.status_code == 422
    assert "model_server_forwards_reasoning_effort" in response.json()["detail"]
    sandbox.exec.assert_not_awaited()


def test_opted_in_reasoning_effort_reaches_the_sandbox_config(setup) -> None:
    agent, sandbox = setup
    agent.config.reasoning_effort = "max"
    agent.config.model_server_forwards_reasoning_effort = True
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix multiply"})
        assert result.status_code == 200, result.text
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        assert config["model_reasoning_effort"] == "max"
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200


@pytest.mark.parametrize("inherit", [False, True])
def test_sandbox_environment_inheritance_is_opt_in(setup, inherit) -> None:
    agent, sandbox = setup
    agent.config.inherit_sandbox_environment = inherit
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix multiply"})
        assert result.status_code == 200, result.text
        payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    assert payload["inherit_env"] is inherit
    # HOME and the XDG directories come from the sandbox either way; only CODEX_HOME and the provider key are
    # private. No OPENAI_* variable is set, so a task's own OPENAI_API_KEY reaches Codex's shell commands.
    assert payload["env"] == {
        "CODEX_HOME": f"{sandbox.directory}/home/.codex",
        MODEL_API_KEY_ENV: "gym",  # pragma: allowlist secret
    }
    # The Gym provider reads its key from that variable and keeps the Gym model server's address.
    assert config["model_provider"] == "gym"
    assert config["model_providers"]["gym"]["env_key"] == MODEL_API_KEY_ENV
    assert config["model_providers"]["gym"]["base_url"].startswith("http://model.example:9000/")


def test_sandbox_access_env_reaches_codex(setup) -> None:
    agent, sandbox = setup
    request = seed()
    # The last name contains a reserved prefix without beginning with it.
    env = {"TASK_API_TOKEN": "task-value", "HOME": "/task-home", "TASK_OPENAI_BASE_URL": "http://task.example"}
    request.sandbox_access.env = env
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=request.model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix multiply"})
        assert result.status_code == 200, result.text
        payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
        assert client.post("/v1/agent_sessions/close", json=close_body(session_id)).status_code == 200
    assert payload["env"] == {
        **env,
        "CODEX_HOME": f"{sandbox.directory}/home/.codex",
        MODEL_API_KEY_ENV: "gym",  # pragma: allowlist secret
    }


@pytest.mark.parametrize(
    ("env", "rejected"),
    [
        ({"HOME": "/task-home", "OPENAI_BASE_URL": "http://model.invalid"}, ["OPENAI_BASE_URL"]),
        ({"CODEX_HOME": "/codex-home-value"}, ["CODEX_HOME"]),
        ({"OPENAI_API_KEY": "openai-key-value"}, ["OPENAI_API_KEY"]),  # pragma: allowlist secret
        ({"NEMO_GYM_SUPERVISOR": "supervisor-value"}, ["NEMO_GYM_SUPERVISOR"]),
        (
            {
                "OPENAI_BASE_URL": "http://model.invalid",
                "TASK_API_TOKEN": "task-value",
                "NEMO_GYM_SUPERVISOR": "supervisor-value",
                "CODEX_OTHER": "codex-other-value",
            },
            ["CODEX_OTHER", "NEMO_GYM_SUPERVISOR", "OPENAI_BASE_URL"],
        ),
        ({"HOME": "/task-home", "BAD-NAME": "task-value"}, ["BAD-NAME"]),
        ({"TASK_TOKEN": "secret\0token"}, ["TASK_TOKEN"]),
    ],
    ids=["allowed_and_reserved", "codex", "openai", "nemo_gym", "several_sorted", "invalid_name", "nul_value"],
)
def test_sandbox_access_env_that_codex_cannot_take_is_rejected_before_connecting(setup, env, rejected) -> None:
    agent, sandbox = setup
    request = seed()
    request.sandbox_access.env = env
    with (
        patch("responses_api_agents.codex_agent.app.create_provider") as create_provider,
        patch("responses_api_agents.codex_agent.app.AsyncSandbox") as factory,
        TestClient(agent.setup_webserver()) as client,
    ):
        factory.connect = AsyncMock(return_value=sandbox)
        refused = client.post("/v1/agent_sessions", json=request.model_dump(mode="json"))
    assert refused.status_code == 422, refused.text
    # The refusal names only the rejected entries, in sorted order, and no part of a value.
    detail = refused.json()["detail"]
    assert detail.endswith(f": {rejected}")
    assert not any(part in detail for value in env.values() for part in value.split("\0"))
    create_provider.assert_not_called()
    factory.connect.assert_not_awaited()
    sandbox.exec.assert_not_awaited()
    assert request.agent_session_id not in agent._session_records


@pytest.mark.parametrize("status", [400, 401, 429, 503])
async def test_native_model_error_is_reported_with_classification(setup, status):
    agent, sandbox = setup
    message = f"unexpected status {status}: provider error"
    sandbox.events = "\n".join(
        json.dumps([float(i), event])
        for i, event in enumerate(
            [
                {
                    "type": "item.completed",
                    "item": {
                        "type": "error",
                        "message": "Model metadata for `test-model` not found. Defaulting to fallback metadata; "
                        "this can degrade performance and cause issues.",
                    },
                },
                {"type": "turn.started"},
                {"type": "error", "message": f"Reconnecting... 1/5 ({message})"},
                {"type": "turn.failed", "error": {"message": message}},
            ]
        )
    )
    sandbox.result["return_code"] = 1
    request, session_id, task = await activate(agent, sandbox)
    response = await task
    assert response.status == "failed"
    assert response.error.message.endswith(message)
    assert json.loads(response.metadata["ng_agent_outcome"]) == {
        "failure_kind": "model_request_error",
        "status_code": status,
    }
    closed = await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    assert closed.agent_observations.records[0].status == "failed"


async def test_native_failure_without_http_status_reports_unknown(setup):
    agent, sandbox = setup
    message = json.dumps({"error": {"message": "rejected", "code": "400"}})
    sandbox.events = json.dumps([1.0, {"type": "turn.failed", "error": {"message": message}}])
    sandbox.result["return_code"] = 1
    request, session_id, task = await activate(agent, sandbox)
    response = await task
    assert response.status == "failed"
    assert response.error.message == message
    assert json.loads(response.metadata["ng_agent_outcome"]) == {"failure_kind": "unknown"}
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


def native_transcript(items):
    return "\n".join(
        json.dumps({"type": "response_item", "timestamp": f"2026-10-19T12:00:0{index}Z", "payload": item})
        for index, item in enumerate(items)
    )


@pytest.mark.parametrize("custom", [False, True])
def test_session_uses_native_call_identity_arguments_and_results(setup, custom):
    agent, sandbox = setup
    native_output = "Process exited with code 7\nOutput:\noriginal result"
    transcript = native_transcript(
        [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
            {
                "type": "custom_tool_call" if custom else "function_call",
                "call_id": "provider-call",
                "name": "apply_patch" if custom else "exec_command",
                ("input" if custom else "arguments"): "*** Begin Patch\n*** End Patch"
                if custom
                else '{"cmd":"exit 7"}',
            },
            {
                "type": "custom_tool_call_output" if custom else "function_call_output",
                "call_id": "provider-call",
                "output": native_output,
            },
            # The record holds the reply the CLI events show, so it is not behind them.
            {
                "type": "message",
                "role": "assistant",
                "id": "msg_1",
                "content": [{"type": "output_text", "text": "done"}],
            },
        ]
    )
    if custom:
        transcript += "\n" + json.dumps(
            {"type": "event_msg", "payload": {"type": "patch_apply_end", "call_id": "provider-call", "success": False}}
        )
    original_publish = sandbox.publish

    def publish():
        original_publish()
        sandbox.files[f"{sandbox.directory}/native_session.jsonl"] = transcript
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = '{"status":200}\n'

    sandbox.publish = publish
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        # The output is built from the session record: it holds the model's own call.
        assert "provider-call" in [item.get("call_id") for item in response.json()["output"]]
        payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
        assert "--ephemeral" not in payload["command"]
        assert payload["invocation_id"] == "codex-smoke-a2"
        assert payload["model_base_url"] == "http://model.example:9000/ng-rollout/codex-smoke-a2/v1"
        config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
        assert config["model_providers"]["gym"]["http_headers"] == {"x-session-id": "codex-smoke-a2"}
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
    bundle = closed["agent_observations"]
    invocation, tool = bundle["records"]
    assert invocation["conversation"][1]["call_id"] == tool["tool_call_id"] == "provider-call"
    assert invocation["conversation"][2]["call_id"] == tool["tool_call_id"]
    assert tool["native_tool_call_id"] == "provider-call"
    # The agent session reports schema 2.0 transcript attempts owned by this run's instance and clock.
    assert bundle["schema_version"] == "2.0"
    assert invocation["agent_instance"] == tool["agent_instance"] and tool["agent_instance"].startswith("codex-agent:")
    assert tool["timings"][0]["boundary"] == "transcript"
    assert tool["timings"][0]["clock_domain"].startswith("codex-wall:")
    assert invocation["conversation"][1]["input" if custom else "arguments"] == (
        "*** Begin Patch\n*** End Patch" if custom else '{"cmd":"exit 7"}'
    )
    assert invocation["conversation"][2]["output"] == native_output
    assert tool["status"] == "failed" and tool["error_type"] == ("tool_error" if custom else "nonzero_exit")
    assert not any(gap["code"] == "model_call_join_key_unavailable" for gap in bundle["gaps"])


def publish_session_record(sandbox, transcript: str) -> None:
    """Have the sandbox leave Codex's session record beside the events, as the runner's snapshot does."""
    original_publish = sandbox.publish

    def publish():
        original_publish()
        sandbox.files[f"{sandbox.directory}/native_session.jsonl"] = transcript
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = '{"status":200}\n'

    sandbox.publish = publish


SKILL_COMMAND = "sed -n '1,120p' \"$SKILLS/demo/SKILL.md\""


def executed_form_events() -> str:
    """The CLI's events for a run of three commands: it shows each as the shell command Codex executed (the call's
    ``cmd`` under the shell), under a display ID, with the slow command's result merged with its polls and reported
    when the process ended."""
    slow = "sleep 5 && echo slow"
    commands = {
        "item_0": (f"/bin/bash -lc {shlex.quote(slow)}", "slow\n"),
        "item_1": (f"/bin/bash -lc {shlex.quote(SKILL_COMMAND)}", "skill text\n"),
    }
    records = [{"type": "turn.started"}]
    records += [
        {"type": "item.started", "item": {"id": key, "type": "command_execution", "command": command}}
        for key, (command, _) in commands.items()
    ]
    records += [
        {
            "type": "item.completed",
            "item": {
                "id": key,
                "type": "command_execution",
                "command": command,
                "aggregated_output": output,
                "exit_code": 0,
                "status": "completed",
            },
        }
        for key, (command, output) in reversed(commands.items())
    ]
    records += [
        {"type": "item.completed", "item": {"id": "item_2", "type": "agent_message", "text": "Done"}},
        {"type": "turn.completed", "usage": {"input_tokens": 17, "output_tokens": 5}},
    ]
    return "\n".join(json.dumps([float(index), record]) for index, record in enumerate(records))


def test_session_output_holds_the_models_calls_not_the_cli_display(setup):
    """The Harbor verifier's trajectory is exported from response.output: it must show the commands the model sent,
    with their arguments and IDs, in the order the model made them, and the polls of a long-running command."""
    from nemo_gym.trajectory import transcript_to_atif

    agent, sandbox = setup
    sandbox.events = executed_form_events()
    skill = SKILL_COMMAND
    publish_session_record(
        sandbox,
        native_transcript(
            [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
                {
                    "type": "function_call",
                    "call_id": "call_slow",
                    "name": "exec_command",
                    "arguments": json.dumps({"cmd": "sleep 5 && echo slow", "yield_time_ms": 1000}),
                },
                {
                    "type": "function_call",
                    "call_id": "call_skill",
                    "name": "exec_command",
                    "arguments": json.dumps({"cmd": skill, "workdir": "/workspace"}),
                },
                {"type": "function_call_output", "call_id": "call_skill", "output": "Process exited with code 0"},
                {
                    "type": "function_call_output",
                    "call_id": "call_slow",
                    "output": "Process running with session ID 3",
                },
                {
                    "type": "function_call",
                    "call_id": "call_poll",
                    "name": "write_stdin",
                    "arguments": '{"session_id":3,"chars":""}',
                },
                {"type": "function_call_output", "call_id": "call_poll", "output": "Process exited with code 0"},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]},
            ]
        ),
    )
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
    assert [(item["type"], item.get("call_id")) for item in body["output"]] == [
        ("function_call", "call_slow"),
        ("function_call", "call_skill"),
        ("function_call_output", "call_skill"),
        ("function_call_output", "call_slow"),
        ("function_call", "call_poll"),
        ("function_call_output", "call_poll"),
        ("message", None),
    ]
    assert body["output"][1]["arguments"] == json.dumps({"cmd": skill, "workdir": "/workspace"})
    assert body["output"][4]["name"] == "write_stdin"
    # Usage still comes from the CLI's turn.completed.
    assert body["usage"]["total_tokens"] == 22
    assert "tool_calls_in_executed_form" not in [gap["code"] for gap in closed["agent_observations"]["gaps"]]

    trajectory = transcript_to_atif(
        "task", body["output"], session_id="rollout", agent_name="codex_agent", agent_version="test"
    )
    exported = [call for step in trajectory.steps for call in step.tool_calls or []]
    assert [(call.tool_call_id, call.function_name) for call in exported] == [
        ("call_slow", "exec_command"),
        ("call_skill", "exec_command"),
        ("call_poll", "write_stdin"),
    ]
    assert exported[1].arguments == {"cmd": skill, "workdir": "/workspace"}
    # The parallel pair is one step whose results keep the order they finished in.
    pair = next(step for step in trajectory.steps if len(step.tool_calls or []) == 2)
    assert [result.source_call_id for result in pair.observation.results] == ["call_skill", "call_slow"]


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (None, "the Codex session record is unavailable"),
        (
            native_transcript([{"type": "function_call_output", "call_id": "orphan", "output": "x"}]),
            "the result of call orphan matches no open call",
        ),
        (native_transcript([{"type": "ghost_snapshot"}]), "unsupported session item 'ghost_snapshot'"),
        (
            native_transcript([{"type": "function_call", "call_id": "c1", "name": "", "arguments": "{}"}]),
            "a function_call record lacks its call_id, name or arguments",
        ),
        (
            native_transcript([{"type": "message", "role": "assistant", "content": 5}]),
            "a session record has an unexpected shape: TypeError: 'int' object is not iterable",
        ),
        # Decoding raises RecursionError; the observation reader that reads the same record must not raise it either.
        ("[" * 100_000 + "]" * 100_000, "a session record is not JSON"),
        # With no content, the output model would read this as a copied input message, which the export rejects.
        (
            native_transcript([{"type": "message", "role": "assistant", "id": 7, "content": []}]),
            "a message record has an ID that is not text",
        ),
    ],
    ids=[
        "missing",
        "orphan-result",
        "unsupported-item",
        "blank-tool-name",
        "malformed-record",
        "nested-too-deeply",
        "message-id-not-text",
    ],
)
def test_session_output_without_a_usable_session_record_keeps_the_cli_events_and_says_so(
    setup, caplog, record, reason
):
    agent, sandbox = setup
    if record is not None:
        publish_session_record(sandbox, record)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
    call = next(item for item in body["output"] if item["type"] == "function_call")
    assert (call["call_id"], call["arguments"]) == ("tool-1", '{"cmd": "pwd"}')
    gaps = [gap for gap in closed["agent_observations"]["gaps"] if gap["code"] == "tool_calls_in_executed_form"]
    assert [gap["detail"] for gap in gaps] == [reason]
    # The exported trajectory does not show the fallback, so the server log names it and why.
    warnings = [
        entry.getMessage()
        for entry in caplog.records
        if entry.name == "responses_api_agents.codex_agent.app" and entry.levelno == logging.WARNING
    ]
    assert f"Codex tool calls are kept in the executed form the CLI shows: {reason}" in warnings


def test_session_output_leaves_out_records_without_model_output_and_names_unknown_kinds(setup, caplog):
    """Codex 0.155.1 writes a token_usage_record after each model response: the output is still the model's calls.
    A record of a kind no checked version writes is left out too, and named in a gap and the server log."""
    agent, sandbox = setup
    record = native_transcript(
        [
            {"type": "function_call", "call_id": "call_ls", "name": "exec_command", "arguments": '{"cmd":"ls"}'},
            {"type": "function_call_output", "call_id": "call_ls", "output": "Process exited with code 0"},
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done"}],
            },
        ]
    )
    record += "\n" + "\n".join(
        json.dumps(line)
        for line in (
            {"type": "token_usage_record", "payload": {"response_id": "resp-1", "usage": {"input_tokens": 3}}},
            {"type": "retained_context", "payload": {}},
            {"type": "security_risk_score", "payload": {}},
            {"type": "future_bookkeeping", "payload": {}},
        )
    )
    publish_session_record(sandbox, record)
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
    assert [(item["type"], item.get("call_id")) for item in response.json()["output"]] == [
        ("function_call", "call_ls"),
        ("function_call_output", "call_ls"),
        ("message", None),
    ]
    gaps = [(gap["code"], gap.get("detail")) for gap in closed["agent_observations"]["gaps"]]
    codes = [code for code, _ in gaps]
    assert "tool_calls_in_executed_form" not in codes
    # The observations skip the same records, so the call keeps its timing; the unknown kind is named once.
    assert "agent_artifact_record_unparseable" not in codes and "tool_timing_unavailable" not in codes
    assert [gap for gap in gaps if gap[0] == "unknown_session_records_skipped"] == [
        ("unknown_session_records_skipped", "future_bookkeeping 1")
    ]
    assert "Codex session records of unknown kinds are left out: future_bookkeeping 1" in caplog.text


def stopped_batch(*, second: str = "echo fast", finished: str = "echo fast") -> tuple[list[dict], str]:
    """A run stopped at its time limit during a parallel batch: the first command still runs. The CLI reported the
    second when it ended; Codex writes a batch's results in call order, so the record has neither result."""
    slow = "sleep 30 && echo slow"
    events = [
        {"type": "turn.started"},
        *(
            {
                "type": "item.started",
                "item": {"id": key, "type": "command_execution", "command": f"/bin/bash -lc {shlex.quote(command)}"},
            }
            for key, command in (("item_0", slow), ("item_1", finished))
        ),
        {
            "type": "item.completed",
            "item": {
                "id": "item_1",
                "type": "command_execution",
                "command": f"/bin/bash -lc {shlex.quote(finished)}",
                "aggregated_output": "fast\n",
                "exit_code": 0,
                "status": "completed",
            },
        },
    ]
    record = native_transcript(
        [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
            {
                "type": "function_call",
                "call_id": "call_slow",
                "name": "exec_command",
                "arguments": json.dumps({"cmd": slow}),
            },
            {
                "type": "function_call",
                "call_id": "call_fast",
                "name": "exec_command",
                "arguments": json.dumps({"cmd": second, "workdir": "/app"}),
            },
        ]
    )
    return events, record


def test_a_stopped_run_keeps_the_cli_result_the_session_record_has_not_written(setup, caplog):
    agent, sandbox = setup
    events, record = stopped_batch()
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
    publish_session_record(sandbox, record)
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["status"] == "incomplete"
    # The model's calls, in its order; the finished command keeps the result the CLI showed, the running one none.
    assert [(item["type"], item.get("call_id")) for item in body["output"]] == [
        ("function_call", "call_slow"),
        ("function_call", "call_fast"),
        ("function_call_output", "call_fast"),
    ]
    assert body["output"][2]["output"] == "fast\n"
    assert json.loads(body["output"][1]["arguments"]) == {"cmd": "echo fast", "workdir": "/app"}
    gaps = {gap["code"]: gap.get("detail") for gap in closed["agent_observations"]["gaps"]}
    assert gaps["tool_results_from_cli_events"] == "the session record has no result for call_fast"
    assert "tool_calls_in_executed_form" not in gaps
    assert "Codex tool results are kept as the CLI events show them" in caplog.text


def test_a_stopped_run_joins_a_cli_result_to_neither_of_two_calls_of_one_command(setup):
    agent, sandbox = setup
    # Two calls of one command: either could be the one that finished.
    events, record = stopped_batch(second="sleep 30 && echo slow", finished="sleep 30 && echo slow")
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
    publish_session_record(sandbox, record)
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    assert [(item["type"], item.get("call_id")) for item in result.json()["output"]] == [
        ("function_call", "call_slow"),
        ("function_call", "call_fast"),
    ]
    assert "tool_results_from_cli_events" not in [gap["code"] for gap in closed["agent_observations"]["gaps"]]


def test_a_stopped_run_whose_finished_command_is_no_call_of_the_record_keeps_the_cli_events(setup):
    agent, sandbox = setup
    # The command that finished is not the text of a call the record holds, so the record lacks its call.
    events, record = stopped_batch(second="echo fast", finished="echo other")
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
    publish_session_record(sandbox, record)
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    output = result.json()["output"]
    assert all(item["call_id"].startswith("item_") for item in output if item["type"] == "function_call")
    assert "/bin/bash -lc 'echo other'" in [
        json.loads(item["arguments"])["cmd"] for item in output if item["type"] == "function_call"
    ]
    gaps = {gap["code"]: gap.get("detail") for gap in closed["agent_observations"]["gaps"]}
    assert gaps["tool_calls_in_executed_form"] == (
        "the session record is behind the CLI events: it lacks 1 finished command"
    )
    assert "tool_results_from_cli_events" not in gaps


MCP_CALL = {
    "type": "function_call",
    "call_id": "call_mcp",
    "name": "search_docs",
    "namespace": "mcp__gym_docs",
    "arguments": '{"query": "pdf report", "limit": 2}',
}


def stopped_mcp_batch(*, server: str, cli_arguments: dict, calls: list[dict]) -> tuple[list[dict], str]:
    """A run stopped during a batch of a shell command and a read-only MCP call, which Codex runs at once: the MCP
    call ended and the CLI reported it, but the record waits for the command, the batch's first call."""
    slow = "sleep 30 && echo slow"
    mcp_item = {
        "id": "item_1",
        "type": "mcp_tool_call",
        "server": server,
        "tool": "search_docs",
        "arguments": cli_arguments,
    }
    events = [
        {"type": "turn.started"},
        {
            "type": "item.started",
            "item": {"id": "item_0", "type": "command_execution", "command": f"/bin/bash -lc {shlex.quote(slow)}"},
        },
        {"type": "item.started", "item": mcp_item | {"result": None, "error": None, "status": "in_progress"}},
        {
            "type": "item.completed",
            "item": mcp_item
            | {"result": {"content": [{"type": "text", "text": "doc hit"}]}, "error": None, "status": "completed"},
        },
    ]
    record = native_transcript(
        [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
            {
                "type": "function_call",
                "call_id": "call_slow",
                "name": "exec_command",
                "arguments": json.dumps({"cmd": slow}),
            },
            *calls,
        ]
    )
    return events, record


@pytest.mark.parametrize(
    ("server", "namespace"),
    [("gym-docs", "mcp__gym_docs"), ("mcp__docs", "mcp__docs")],
    ids=["hyphen-written-as-underscore", "server-named-with-the-prefix"],
)
def test_a_stopped_run_keeps_the_cli_result_of_an_mcp_call_the_session_record_has_not_written(
    setup, caplog, server, namespace
):
    agent, sandbox = setup
    events, record = stopped_mcp_batch(
        server=server, cli_arguments={"limit": 2, "query": "pdf report"}, calls=[MCP_CALL | {"namespace": namespace}]
    )
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
    publish_session_record(sandbox, record)
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    output = result.json()["output"]
    assert [(item["type"], item.get("call_id")) for item in output] == [
        ("function_call", "call_slow"),
        ("function_call", "call_mcp"),
        ("function_call_output", "call_mcp"),
    ]
    # The model's call as it made it, and the MCP tool's text as the CLI showed it.
    assert (output[1]["namespace"], output[1]["name"], output[1]["arguments"]) == (
        namespace,
        "search_docs",
        MCP_CALL["arguments"],
    )
    assert output[2]["output"] == "doc hit"
    gaps = {gap["code"]: gap.get("detail") for gap in closed["agent_observations"]["gaps"]}
    assert gaps["tool_results_from_cli_events"] == "the session record has no result for call_mcp"
    assert "Codex tool results are kept as the CLI events show them" in caplog.text


def test_a_stopped_run_keeps_the_error_message_of_a_failed_mcp_call_the_session_record_has_not_written(setup):
    agent, sandbox = setup
    events, record = stopped_mcp_batch(
        server="gym-docs", cli_arguments={"limit": 2, "query": "pdf report"}, calls=[MCP_CALL]
    )
    # The MCP call failed: the CLI reports no result, and the error as an object that holds the message.
    events[-1]["item"] |= {"result": None, "error": {"message": "tool call timed out"}, "status": "failed"}
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
    publish_session_record(sandbox, record)
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    output = result.json()["output"]
    assert [(item["type"], item.get("call_id")) for item in output] == [
        ("function_call", "call_slow"),
        ("function_call", "call_mcp"),
        ("function_call_output", "call_mcp"),
    ]
    assert output[2]["output"] == "error: tool call timed out"
    gaps = {gap["code"]: gap.get("detail") for gap in closed["agent_observations"]["gaps"]}
    assert gaps["tool_results_from_cli_events"] == "the session record has no result for call_mcp"


@pytest.mark.parametrize(
    ("server", "cli_arguments", "calls"),
    [
        ("gym-docs", {"query": "other"}, [MCP_CALL]),
        ("other-docs", {"query": "pdf report", "limit": 2}, [MCP_CALL]),
        ("gym-docs", {"query": "pdf report", "limit": 2}, [MCP_CALL, MCP_CALL | {"call_id": "call_mcp_2"}]),
        # Codex adds a hash to a namespace only to tell two servers' names apart.
        ("gym-docs", {"query": "pdf report", "limit": 2}, [MCP_CALL | {"namespace": "mcp__gym_docs_0123456789ab"}]),
    ],
    ids=["other-arguments", "other-server", "same-call-twice", "renamed-namespace"],
)
def test_a_stopped_run_joins_an_mcp_result_to_no_call_it_cannot_prove_is_its(setup, server, cli_arguments, calls):
    agent, sandbox = setup
    events, record = stopped_mcp_batch(server=server, cli_arguments=cli_arguments, calls=calls)
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
    publish_session_record(sandbox, record)
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    assert [(item["type"], item.get("call_id")) for item in result.json()["output"]] == [
        ("function_call", "call_slow"),
        *(("function_call", call["call_id"]) for call in calls),
    ]
    assert "tool_results_from_cli_events" not in [gap["code"] for gap in closed["agent_observations"]["gaps"]]


RUNNING_PYTEST = {
    "id": "item_0",
    "type": "command_execution",
    "command": "/bin/bash -lc 'pytest -x'",
    "status": "in_progress",
}
PYTEST_CALL = {
    "type": "function_call",
    "call_id": "call_test",
    "name": "exec_command",
    "arguments": json.dumps({"cmd": "pytest -x"}),
}


def command_events(item: dict, output: str, *, finished: bool = False) -> list[dict]:
    """The CLI's events for a command: it started, showed its output so far, and, when ``finished``, ended."""
    events = [
        {"type": "item.started", "item": item},
        {"type": "item.updated", "item": item | {"aggregated_output": output}},
    ]
    if finished:
        ended = item | {"aggregated_output": output, "exit_code": 0, "status": "completed"}
        events.append({"type": "item.completed", "item": ended})
    return events


@pytest.mark.parametrize(
    ("calls", "events"),
    [
        (
            [PYTEST_CALL, PYTEST_CALL | {"call_id": "call_again"}],
            command_events(RUNNING_PYTEST, "collected 42 tests\n"),
        ),
        (
            [PYTEST_CALL],
            [
                *command_events(RUNNING_PYTEST, "collected 42 tests\n"),
                *command_events(RUNNING_PYTEST | {"id": "item_1"}, "collected 7 tests\n"),
            ],
        ),
        (
            [PYTEST_CALL],
            [
                *command_events(RUNNING_PYTEST, "collected 42 tests\n"),
                *command_events(RUNNING_PYTEST | {"id": "item_1"}, "7 passed\n", finished=True),
            ],
        ),
        (
            [MCP_CALL],
            [
                {
                    "type": "item.updated",
                    "item": {
                        "id": "item_0",
                        "type": "mcp_tool_call",
                        "server": "gym-docs",
                        "tool": "search_docs",
                        "arguments": {"query": "pdf report", "limit": 2},
                        "result": {"content": [{"type": "text", "text": "doc hit"}]},
                        "status": "in_progress",
                    },
                }
            ],
        ),
    ],
    ids=["same-command-twice", "command-running-twice", "command-also-finished", "mcp-call-running"],
)
def test_a_stopped_run_joins_output_so_far_to_no_call_it_cannot_prove_is_its(setup, calls, events):
    """A running command's output so far joins its call only as a finished command's result does: when no other call
    and no other CLI item, finished or not, has the command. An MCP call that had not ended has no result to join."""
    agent, sandbox = setup
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
    user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}
    publish_session_record(sandbox, native_transcript([user, *calls]))
    result, closed, _ = run_codex_transcript(agent, sandbox, [{"type": "turn.started"}, *events])
    assert result.status_code == 200, result.text
    assert [(item["type"], item.get("call_id")) for item in result.json()["output"]] == [
        ("function_call", call["call_id"]) for call in calls
    ]
    assert "tool_results_from_cli_events" not in [gap["code"] for gap in closed["agent_observations"]["gaps"]]


def run_of_two_commands() -> tuple[list[dict], list[dict]]:
    """A run of two commands, each followed by a message, that was stopped before its turn ended: the CLI's events
    (the turn's start, then each command's start, its end and the message), and the items of the session record once
    Codex has written them all (the task, then each command's call, its result and the message)."""
    events: list[dict] = [{"type": "turn.started"}]
    record: list[dict] = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}]
    for index, (command, output, said) in enumerate(
        [("echo one", "one\n", "One ran."), ("echo two", "two\n", "Both ran.")]
    ):
        item = {
            "id": f"item_{2 * index}",
            "type": "command_execution",
            "command": f"/bin/bash -lc {shlex.quote(command)}",
        }
        events += [
            {"type": "item.started", "item": item | {"status": "in_progress"}},
            {
                "type": "item.completed",
                "item": item | {"aggregated_output": output, "exit_code": 0, "status": "completed"},
            },
            {"type": "item.completed", "item": {"id": f"item_{2 * index + 1}", "type": "agent_message", "text": said}},
        ]
        record += [
            {
                "type": "function_call",
                "call_id": f"call_{index}",
                "name": "exec_command",
                "arguments": json.dumps({"cmd": command, "workdir": "/app"}),
            },
            {
                "type": "function_call_output",
                "call_id": f"call_{index}",
                "output": f"Process exited with code 0\n{output}",
            },
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": said}]},
        ]
    return events, record


@pytest.mark.parametrize(
    ("written", "lacks"),
    [
        (4, "1 finished command, 1 agent message"),
        (6, "1 agent message"),
        (2, "1 finished command, 2 agent messages"),
    ],
    ids=["up-to-the-first-message", "all-but-the-last-message", "the-first-call-only"],
)
def test_a_killed_run_whose_session_record_is_behind_the_cli_events_keeps_the_cli_events_and_says_so(
    setup, caplog, written, lacks
):
    """Codex hands each record line to a writer task, so a run that is killed can end before the lines for work the
    CLI has reported are written. Output built from that record, and the Harbor verifier's trajectory with it, would
    end before the run did, so the output is the CLI's, as it is when the record is unusable."""
    from nemo_gym.trajectory import transcript_to_atif

    agent, sandbox = setup
    events, record = run_of_two_commands()
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGKILL)
    publish_session_record(sandbox, native_transcript(record[:written]))
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    body = result.json()
    assert [(item["type"], item.get("call_id")) for item in body["output"]] == [
        ("function_call", "item_0"),
        ("function_call_output", "item_0"),
        ("message", None),
        ("function_call", "item_2"),
        ("function_call_output", "item_2"),
        ("message", None),
    ]
    reason = f"the session record is behind the CLI events: it lacks {lacks}"
    gaps = closed["agent_observations"]["gaps"]
    assert [gap["detail"] for gap in gaps if gap["code"] == "tool_calls_in_executed_form"] == [reason]
    assert "tool_results_from_cli_events" not in [gap["code"] for gap in gaps]
    assert f"Codex tool calls are kept in the executed form the CLI shows: {reason}" in caplog.text

    trajectory = transcript_to_atif(
        "task", body["output"], session_id="rollout", agent_name="codex_agent", agent_version="test"
    )
    last_call = [call for step in trajectory.steps for call in step.tool_calls or []][-1]
    assert last_call.arguments == {"cmd": "/bin/bash -lc 'echo two'"}
    last_result = [result for step in trajectory.steps if step.observation for result in step.observation.results][-1]
    assert (last_result.source_call_id, last_result.content) == (last_call.tool_call_id, "two\n")
    assert trajectory.steps[-1].message == "Both ran."


@pytest.mark.parametrize("answered", [True, False], ids=["patch-command-test", "patch-test"])
def test_a_killed_run_keeps_the_cli_events_when_an_earlier_patch_stands_in_the_record_for_a_missing_command(
    setup, answered
):
    """A patch sent through ``exec_command`` is a call in the record that the CLI shows as a file change, not as a
    command. Counted alone, it would stand for the finished test run whose call the record lacks, with or without
    another command that both sides hold."""
    agent, sandbox = setup
    patch = "apply_patch <<'EOF'\n*** Begin Patch\n*** Add File: fix.py\n+x = 1\n*** End Patch\nEOF"

    def command(item_id: str, text: str, output: str, exit_code: int = 0) -> dict:
        item = {"id": item_id, "type": "command_execution", "command": f"/bin/bash -lc {shlex.quote(text)}"}
        return {
            "type": "item.completed",
            "item": item | {"aggregated_output": output, "exit_code": exit_code, "status": "completed"},
        }

    def call(call_id: str, text: str, output: str) -> list[dict]:
        arguments = json.dumps({"cmd": text, "workdir": "/app"})
        return [
            {"type": "function_call", "call_id": call_id, "name": "exec_command", "arguments": arguments},
            {"type": "function_call_output", "call_id": call_id, "output": output},
        ]

    events = [
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {
                "id": "item_0",
                "type": "file_change",
                "changes": [{"path": "/app/fix.py", "kind": "add"}],
                "status": "completed",
            },
        },
        *([command("item_1", "pwd", "/app\n")] if answered else []),
        command("item_2", "pytest -x", "FAILED test_security\n", exit_code=1),
    ]
    record = [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
        *call("call_patch", patch, "Success. Updated the following files:\nA fix.py\n"),
        *(call("call_pwd", "pwd", "Process exited with code 0\n/app\n") if answered else []),
    ]
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGKILL)
    publish_session_record(sandbox, native_transcript(record))
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    output = result.json()["output"]
    # The CLI's own items: the record holds as many exec_command calls as the CLI shows finished commands, but none
    # for the test run.
    assert [(item["type"], item.get("call_id"), item.get("name")) for item in output] == [
        ("function_call", "item_0", "apply_patch"),
        ("function_call_output", "item_0", None),
        *([("function_call", "item_1", "exec_command"), ("function_call_output", "item_1", None)] if answered else []),
        ("function_call", "item_2", "exec_command"),
        ("function_call_output", "item_2", None),
    ]
    assert "FAILED test_security" in output[-1]["output"]
    assert [
        gap["detail"] for gap in closed["agent_observations"]["gaps"] if gap["code"] == "tool_calls_in_executed_form"
    ] == ["the session record is behind the CLI events: it lacks 1 finished command"]


def test_a_killed_run_whose_session_record_lacks_a_finished_mcp_call_keeps_the_cli_events(setup):
    agent, sandbox = setup
    events, record = stopped_mcp_batch(server="gym-docs", cli_arguments={"query": "pdf report"}, calls=[])
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGKILL)
    publish_session_record(sandbox, record)
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    output = result.json()["output"]
    # The MCP call as the CLI showed it, then the command that had not ended.
    assert [(item["type"], item.get("call_id"), item.get("name")) for item in output] == [
        ("function_call", "item_1", "search_docs"),
        ("function_call_output", "item_1", None),
        ("function_call", "item_0", "exec_command"),
        ("function_call_output", "item_0", None),
    ]
    assert [
        gap["detail"] for gap in closed["agent_observations"]["gaps"] if gap["code"] == "tool_calls_in_executed_form"
    ] == ["the session record is behind the CLI events: it lacks 1 finished MCP call"]


@pytest.mark.parametrize(
    "case",
    [
        "record-ahead",
        "command-still-running",
        "running-command-not-in-record",
        "completion-shown-twice",
        "another-shell-tool",
    ],
)
def test_a_stopped_run_whose_session_record_holds_what_the_cli_shows_finished_keeps_the_models_calls(setup, case):
    agent, sandbox = setup
    events, record = run_of_two_commands()
    if case == "record-ahead":
        events = events[:4]  # The CLI's events were cut after the first message.
    elif case == "command-still-running":
        # The second command had not ended: it is not work the record lacks, and its call takes the output so far.
        events = [*events[:5], {"type": "item.updated", "item": events[4]["item"] | {"aggregated_output": "tw"}}]
        record = record[:5]
    elif case == "running-command-not-in-record":
        # The record lacks the call of a command that had not ended. Only finished work is counted, so the record is
        # not behind, and there is no call to give the output so far.
        events = [*events[:5], {"type": "item.updated", "item": events[4]["item"] | {"aggregated_output": "tw"}}]
        record = record[:4]
    elif case == "completion-shown-twice":
        events = [*events, events[2]]  # One command under one display ID, not a third command.
    else:
        # The CLI shows a command of another shell tool as it shows one of exec_command, so with such a call in
        # the record the commands the CLI shows cannot be counted against the record's exec_command calls.
        record = [item | {"name": "shell_command"} if item["type"] == "function_call" else item for item in record]
    sandbox.result.update(timed_out=True, return_code=128 + signal.SIGTERM)
    publish_session_record(sandbox, native_transcript(record))
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    output = result.json()["output"]
    shape = [(item["type"], item.get("call_id")) for item in record[1:]]
    partial = [("function_call_output", "call_1")] if case == "command-still-running" else []
    assert [(item["type"], item.get("call_id")) for item in output] == shape + partial
    gaps = {gap["code"]: gap.get("detail") for gap in closed["agent_observations"]["gaps"]}
    assert "tool_calls_in_executed_form" not in gaps
    if partial:
        assert (output[-1]["output"], output[-1]["status"]) == ("tw", "incomplete")
        assert gaps["tool_results_from_cli_events"] == "the session record has no result for call_1 (partial)"
    else:
        assert "tool_results_from_cli_events" not in gaps


def cli_events_of(records: list[dict]) -> list[dict]:
    """The events ``codex exec --json`` prints for the run of a session record, from the runtime events Codex wrote
    into it: the CLI prints its items from those events, and the output is not built from them. A message for each
    ``agent_message`` event (Codex 0.144.4) or ``AgentMessage`` item, and a command for each ``CommandExecution``
    item. Codex 0.144.4 writes no event for a command, so each call of its record, all of which ran to their end, is
    a command."""
    runtime = [record["payload"] for record in records if record["type"] == "event_msg"]
    ended = [event["item"] for event in runtime if event["type"] == "item_completed"]
    commands = [item["command"] for item in ended if item["type"] == "CommandExecution"] or [
        ["/bin/bash", "-lc", json.loads(record["payload"]["arguments"])["cmd"]]
        for record in records
        if record["type"] == "response_item" and record["payload"]["type"] == "function_call"
    ]
    messages = [event["message"] for event in runtime if event["type"] == "agent_message"] or [
        "".join(part["text"] for part in item["content"]) for item in ended if item["type"] == "AgentMessage"
    ]
    items = [
        {"type": "command_execution", "command": shlex.join(command), "exit_code": 0, "status": "completed"}
        for command in commands
    ] + [{"type": "agent_message", "text": message} for message in messages]
    return [
        {"type": "turn.started"},
        *({"type": "item.completed", "item": item | {"id": f"item_{index}"}} for index, item in enumerate(items)),
        {"type": "turn.completed", "usage": {"input_tokens": 17, "output_tokens": 5}},
    ]


@pytest.mark.parametrize(("version", "messages"), [("0.144.4", 2), ("0.154.0", 4), ("0.155.1", 4)])
def test_the_session_record_of_a_pinned_codex_version_is_not_behind_the_cli_events_of_its_run(
    setup, version, messages
):
    """The session file of a real run that ended (see test_observability.py), with what the CLI printed for it: as
    many commands and messages as the record holds calls and assistant messages, so the output is the record's."""
    agent, sandbox = setup
    transcript = (Path(__file__).parent / "fixtures" / f"codex_{version}_session.jsonl").read_text()
    records = [json.loads(line) for line in transcript.splitlines()]
    events = cli_events_of(records)
    shown = [event["item"]["type"] for event in events if "item" in event]
    assert (shown.count("command_execution"), shown.count("agent_message")) == (5, messages)
    publish_session_record(sandbox, transcript)
    result, closed, _ = run_codex_transcript(agent, sandbox, events)
    assert result.status_code == 200, result.text
    output = result.json()["output"]
    written = [
        record["payload"]["call_id"]
        for record in records
        if record["type"] == "response_item" and record["payload"]["type"] == "function_call"
    ]
    assert [item["call_id"] for item in output if item["type"] == "function_call"] == written
    assert sum(item["type"] == "message" for item in output) == messages
    gaps = [gap["code"] for gap in closed["agent_observations"]["gaps"]]
    assert "tool_calls_in_executed_form" not in gaps and "tool_results_from_cli_events" not in gaps


def test_session_without_tool_calls_has_nothing_to_note_when_the_record_is_missing(setup, caplog):
    agent, sandbox = setup
    sandbox.events = "\n".join(
        json.dumps([float(index), event])
        for index, event in enumerate(
            [
                {"type": "turn.started"},
                {"type": "item.completed", "item": {"id": "msg-1", "type": "agent_message", "text": "Hello"}},
                {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}},
            ]
        )
    )
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
    assert [item["type"] for item in response.json()["output"]] == ["message"]
    assert "tool_calls_in_executed_form" not in [gap["code"] for gap in closed["agent_observations"]["gaps"]]
    assert "executed form" not in caplog.text


@pytest.mark.parametrize(
    "statuses,timed_out,returncode,worker_error,extra_error,accepted",
    [
        ([400], False, 1, None, None, True),
        ([200, 400], False, 1, None, None, True),
        ([429, 400], False, 1, None, None, True),
        ([400, 200], False, 1, None, None, True),
        ([401], False, 1, None, None, True),
        ([403], False, 1, None, None, True),
        ([429, 429, 429], False, 1, None, None, True),
        ([500], False, 1, None, None, True),
        ([], False, 1, None, None, True),
        ([429, None], False, 1, None, None, True),
        ([400], True, 1, None, None, False),
        ([400], False, None, None, None, False),
        ([400], False, 0, None, None, False),
        ([400], False, 7, None, None, False),
        ([400], False, 1, "worker failed", None, False),
        ([400], False, 1, None, "sandbox state lost", False),
    ],
)
def test_terminal_model_error_preserves_provider_and_worker_error_boundary(
    setup, statuses, timed_out, returncode, worker_error, extra_error, accepted
):
    agent, sandbox = setup
    sandbox.result.update(return_code=returncode, timed_out=timed_out, error=worker_error)
    records = [
        {"type": "turn.started"},
        {"type": "turn.failed", "error": {"message": "model rejected request"}},
    ]
    if extra_error:
        records.insert(1, {"type": "item.completed", "item": {"type": "error", "message": extra_error}})
    sandbox.events = "\n".join(json.dumps([float(i), event]) for i, event in enumerate(records))
    original_publish = sandbox.publish

    def publish():
        original_publish()
        sandbox.files[f"{sandbox.directory}/native_session.jsonl"] = native_transcript(
            [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}]
        )
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = "\n".join(
            json.dumps({"status": status}) for status in statuses
        )

    sandbox.publish = publish
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == (200 if accepted else 502), response.text
        if accepted:
            body = response.json()
            assert body["status"] == "failed"
            assert body["error"] == {
                "code": "rate_limit_exceeded" if statuses and statuses[-1] == 429 else "server_error",
                "message": "model rejected request",
            }
            assert body["output"] == []
            outcome = json.loads(body["metadata"]["ng_agent_outcome"])
            if statuses and statuses[-1] is None:
                assert outcome == {"failure_kind": "model_transport_error"}
            elif statuses and statuses[-1] >= 400:
                assert outcome == {"failure_kind": "model_request_error", "status_code": statuses[-1]}
            else:
                assert outcome == {"failure_kind": "unknown"}
            if 200 in statuses or not statuses:
                assert body["usage"] is None
            else:
                assert body["usage"]["total_tokens"] == 0
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
        invocation = closed["agent_observations"]["records"][0]
        assert invocation["status"] == "failed"
        if accepted:
            assert invocation["error_type"] == "provider_error"
        assert all(item.get("role") == "user" for item in invocation["conversation"])


@pytest.mark.parametrize("usage_source", ["native", "cli", "missing"])
def test_later_rejection_preserves_real_tool_output_and_available_usage(setup, usage_source):
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    # Pinned 0.144.4 emits this shape after a successful tool call then HTTP 400:
    # no turn.completed, but the native token_count retains the completed call's usage.
    rejection = '{"error":{"message":"controlled model failure","type":"conformance_error","code":"400"}}'
    tool = {"id": "item_1", "type": "command_execution", "command": "printf retained", "status": "in_progress"}
    records = [
        {"type": "turn.started"},
        {"type": "item.started", "item": tool},
        {
            "type": "item.completed",
            "item": tool | {"status": "completed", "exit_code": 0, "aggregated_output": "retained"},
        },
        {"type": "error", "message": rejection},
        {"type": "turn.failed", "error": {"message": rejection}},
    ]
    if usage_source == "cli":
        records.insert(-2, {"type": "turn.completed", "usage": {"input_tokens": 17, "output_tokens": 5}})
    sandbox.events = "\n".join(json.dumps([float(i), event]) for i, event in enumerate(records))
    native_output = "Process exited with code 0\nOutput:\nretained"
    transcript = native_transcript(
        [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
            {
                "type": "function_call",
                "call_id": "provider-call",
                "name": "exec_command",
                "arguments": '{"cmd":"printf retained"}',
            },
            {"type": "function_call_output", "call_id": "provider-call", "output": native_output},
        ]
    )
    if usage_source != "missing":
        transcript += "\n" + json.dumps(
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 20,
                            "output_tokens": 8,
                            "total_tokens": 28,
                            "cached_input_tokens": 3,
                            "reasoning_output_tokens": 2,
                        }
                    },
                },
            }
        )
    original_publish = sandbox.publish

    def publish():
        original_publish()
        sandbox.files[f"{sandbox.directory}/native_session.jsonl"] = transcript
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = '{"status":200}\n{"status":400}\n'

    sandbox.publish = publish
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "failed"
        assert body["error"] == {"code": "server_error", "message": rejection}
        assert [item["type"] for item in body["output"]] == ["function_call", "function_call_output"]
        # The call and result are the model's own, from the session record, not the CLI's display of the command.
        assert (body["output"][0]["call_id"], body["output"][0]["arguments"]) == (
            "provider-call",
            '{"cmd":"printf retained"}',
        )
        assert body["output"][1]["output"] == native_output
        if usage_source == "native":
            assert body["usage"] == {
                "input_tokens": 20,
                "output_tokens": 8,
                "total_tokens": 28,
                "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": None},
                "output_tokens_details": {"reasoning_tokens": 2},
            }
        elif usage_source == "cli":
            assert body["usage"]["input_tokens"] == 17
            assert body["usage"]["output_tokens"] == 5
            assert body["usage"]["total_tokens"] == 22
        else:
            assert body["usage"] is None
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id)).json()
        invocation, observed_tool = closed["agent_observations"]["records"]
        assert invocation["status"] == "failed"
        assert observed_tool["status"] == "completed"
        assert invocation["conversation"][1]["call_id"] == observed_tool["tool_call_id"] == "provider-call"
        assert observed_tool["native_tool_call_id"] == "provider-call"
        assert invocation["conversation"][2]["output"] == native_output


@pytest.mark.parametrize("usage_source", ["native", "missing"])
def test_graded_failure_reports_native_usage_or_none(setup, usage_source):
    """A killed run that is graded reports the native cumulative usage, or none, never the CLI's zero."""
    agent, sandbox = setup
    agent.config.verify_after_agent_error = True
    sandbox.status = AsyncMock(return_value=SandboxStatus.RUNNING)
    sandbox.result["return_code"] = 128 + signal.SIGKILL  # killed after a completed tool call, before turn.completed
    tool = {"id": "item_1", "type": "command_execution", "command": "printf retained", "status": "in_progress"}
    records = [
        {"type": "turn.started"},
        {"type": "item.started", "item": tool},
        {"type": "item.completed", "item": tool | {"status": "completed", "exit_code": 0, "aggregated_output": "ok"}},
    ]
    sandbox.events = "\n".join(json.dumps([float(i), event]) for i, event in enumerate(records))
    transcript = native_transcript(
        [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}]
    )
    if usage_source == "native":
        transcript += "\n" + json.dumps(
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 20,
                            "output_tokens": 8,
                            "total_tokens": 28,
                            "cached_input_tokens": 3,
                            "reasoning_output_tokens": 2,
                        }
                    },
                },
            }
        )
    original_publish = sandbox.publish

    def publish():
        original_publish()
        sandbox.files[f"{sandbox.directory}/native_session.jsonl"] = transcript
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = '{"status":200}\n'

    sandbox.publish = publish
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        client.post("/v1/agent_sessions/close", json=close_body(session_id))
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["status"], body["error"]) == ("failed", None)
    assert body["metadata"]["graded_agent_error"].startswith("exit 137: ")
    assert "ng_agent_outcome" not in body["metadata"]
    if usage_source == "native":
        assert body["usage"] == {
            "input_tokens": 20,
            "output_tokens": 8,
            "total_tokens": 28,
            "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": None},
            "output_tokens_details": {"reasoning_tokens": 2},
        }
    else:
        assert body["usage"] is None


@pytest.mark.parametrize("session_total", [True, False], ids=["session-total", "no-session-total"])
@pytest.mark.parametrize("budget", ["output-limit", "wall-time", "wall-time-during-429-retry"])
def test_budget_stop_after_model_work_reports_unknown_usage(setup, budget, session_total):
    """A run stopped at its output or wall-time budget reports unknown usage, never the CLI's zero or a subtotal.

    Codex records no usage for a capped response and writes a call's token_count only after the call's tools finish,
    so the session-file total of a stopped run can omit calls.
    """
    agent, sandbox = setup
    sandbox.status = AsyncMock(return_value=SandboxStatus.RUNNING)
    tool = {"id": "item_1", "type": "command_execution", "command": "printf retained", "status": "in_progress"}
    records = [
        {"type": "turn.started"},
        {"type": "item.started", "item": tool},
        {"type": "item.completed", "item": tool | {"status": "completed", "exit_code": 0, "aggregated_output": "ok"}},
    ]
    if budget == "output-limit":
        sandbox.result["return_code"] = 1
        records.append({"type": "turn.failed", "error": {"message": CODEX_OUTPUT_CAP}})
        attempts = [200] * 7  # one completed call, then the capped call and Codex's five stream retries of it
    else:
        sandbox.result["return_code"] = 128 + signal.SIGKILL
        sandbox.result["timed_out"] = True
        attempts = [200]  # one completed call; the next one was still running at the stop
    if budget == "wall-time-during-429-retry":
        # Stopped while the forwarder retried a 429: no output and no completed call on record.
        records = [{"type": "turn.started"}]
        attempts = [429]
    sandbox.events = "\n".join(json.dumps([float(i), event]) for i, event in enumerate(records))
    transcript = native_transcript(
        [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}]
    )
    if session_total:
        transcript += "\n" + json.dumps(
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 20,
                            "output_tokens": 8,
                            "total_tokens": 28,
                            "cached_input_tokens": 3,
                            "reasoning_output_tokens": 2,
                        }
                    },
                },
            }
        )
    original_publish = sandbox.publish

    def publish():
        original_publish()
        sandbox.files[f"{sandbox.directory}/native_session.jsonl"] = transcript
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = "".join(
            json.dumps({"status": status}) + "\n" for status in attempts
        )

    sandbox.publish = publish
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["status"], body["error"]) == ("incomplete", None)
    assert body["incomplete_details"] == ({"reason": "max_output_tokens"} if budget == "output-limit" else None)
    assert "graded_agent_error" not in body["metadata"]
    assert "ng_agent_outcome" not in body["metadata"]
    if budget == "wall-time-during-429-retry":
        assert body["output"] == []
    else:
        assert [item["type"] for item in body["output"]] == ["function_call", "function_call_output"]
        assert body["output"][1]["output"] == "ok"
    assert body["usage"] is None
    assert closed.status_code == 200, closed.text
    gaps = {gap["code"] for gap in closed.json()["agent_observations"]["gaps"]}
    assert {
        "partial_model_usage_unavailable",
        "cached_token_usage_unavailable",
        "reasoning_token_usage_unavailable",
    } <= gaps


async def test_activation_failure_takes_precedence_over_recorded_rejection(setup):
    agent, sandbox = setup
    state = await agent._seed_agent_session_state(seed())
    state.session.cleanup = sandbox.result | {"return_code": 1}
    state.session.artifacts = json.dumps(
        [1.0, {"type": "turn.failed", "error": {"message": "model rejected request"}}]
    )
    state.model_attempts = [{"status": 200}, {"status": 400}]
    with patch.object(state, "execute", AsyncMock(side_effect=RuntimeError("sandbox connection lost"))):
        with pytest.raises(RuntimeError, match="sandbox connection lost"):
            await agent._sandbox_response(
                state, NeMoGymResponseCreateParamsNonStreaming(input="task"), prompt="task", system=""
            )
    assert state.observations.records[0].status == "incomplete"


@pytest.mark.asyncio
async def test_failed_native_snapshot_preserves_collected_cli_events(setup):
    agent, sandbox = setup
    state = await agent._seed_agent_session_state(seed())
    original_execute = sandbox.execute

    async def execute(command, **kwargs):
        if "--snapshot" in command:
            raise OSError("snapshot transport failed")
        return await original_execute(command, **kwargs)

    sandbox.exec.side_effect = execute
    try:
        response = await agent._sandbox_response(
            state, NeMoGymResponseCreateParamsNonStreaming(input="task"), prompt="task", system=""
        )
        assert response.output[-1].content[0].text == "Fixed"
        assert state.observations.records[0].conversation[-1].content[0].text == "Fixed"
        assert any(gap.code == "model_call_join_key_unavailable" for gap in state.observations.gaps)
    finally:
        await state.close(1)


@pytest.mark.parametrize(
    ("capture", "served", "oversized", "expected"),
    [
        (True, True, False, "resp_turn_2"),
        (False, True, False, None),
        (True, False, False, None),
        (True, True, True, None),
    ],
    ids=["capture", "capture-off", "no-served-response", "unread-final-event"],
)
async def test_capture_names_the_response_by_the_root_threads_last_served_call(
    setup, capture, served, oversized, expected
):
    agent, sandbox = setup
    state = await agent._seed_agent_session_state(seed())
    root = seed().episode_id.capture_key

    def attempt(response_id, *, invocation=root, kind="turn"):
        record = {"status": 200, "invocation_id": invocation, "request_kind": kind}
        if served:
            record["served_response"] = {"response_id": response_id, "status": "completed"}
        return record

    # A turn call, the compaction summary, the turn call after the summary, then a child thread's call.
    attempts = [
        attempt("resp_turn_1"),
        attempt("resp_summary", kind="compaction"),
        attempt("resp_turn_2"),
        attempt("resp_child", invocation=f"{root}.child-thread"),
    ]
    if oversized:
        # An event of the last turn's stream was too large to read, so the turn's record names no response.
        attempts[2] = {"status": 200, "invocation_id": root, "request_kind": "turn", "served_event_oversized": True}
    original_publish = sandbox.publish

    def publish():
        original_publish()
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = "".join(json.dumps(a) + "\n" for a in attempts)

    sandbox.publish = publish
    try:
        with patch.object(agent, "_token_id_capture_enabled", return_value=capture):
            response = await agent._sandbox_response(
                state, NeMoGymResponseCreateParamsNonStreaming(input="task"), prompt="task", system=""
            )
    finally:
        await state.close(1)
    assert response.output[-1].content[0].text == "Fixed"
    if expected is not None:
        assert response.id == expected
    else:
        assert response.id.startswith("resp_")
        assert response.id not in {"resp_turn_1", "resp_summary", "resp_turn_2", "resp_child"}


@pytest.mark.parametrize("transport_error", ["timed out", "IncompleteRead(0 bytes read, 20 more expected)", None])
def test_post_header_failure_reaches_outcome_policy(setup, transport_error):
    from nemo_gym.agents import OutcomeAction, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    records = [
        {"type": "turn.started"},
        {"type": "turn.failed", "error": {"message": "stream disconnected before completion: server error"}},
    ]
    sandbox.events = "\n".join(json.dumps([float(i), event]) for i, event in enumerate(records))
    original_publish = sandbox.publish

    def publish():
        original_publish()
        attempt = {"status": 200}
        if transport_error is not None:
            attempt["transport_error"] = transport_error
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = json.dumps(attempt) + "\n"

    sandbox.publish = publish
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "failed"
        assert body["usage"] is None
        outcome = json.loads(body["metadata"]["ng_agent_outcome"])
        assert outcome == {"failure_kind": "model_transport_error" if transport_error is not None else "unknown"}
        policy = agent_outcome_policy(NeMoGymResponse.model_validate(body))
        assert policy == OutcomeAction.RETRY
        client.post("/v1/agent_sessions/close", json=close_body(session_id)).raise_for_status()


# Native Display strings from codex-rs/protocol/src/error.rs at rust-v0.144.4.
@pytest.mark.parametrize(
    "attempt,message,expected",
    [
        (
            {"status": 400},
            '{"error":{"message":"invalid input","code":"bad_request"}}',
            {"failure_kind": "model_request_error", "status_code": 400},
        ),
        (
            {"status": 429},
            "exceeded retry limit, last status: 429 Too Many Requests",
            {"failure_kind": "model_request_error", "status_code": 429},
        ),
        (
            {"status": 500},
            "We're currently experiencing high demand, which may cause temporary errors.",
            {"failure_kind": "model_request_error", "status_code": 500},
        ),
        (
            {"status": 503},
            "Selected model is at capacity. Please try a different model.",
            {"failure_kind": "model_request_error", "status_code": 503},
        ),
        ({"status": None, "error": "timed out"}, "request timed out", {"failure_kind": "model_transport_error"}),
        (
            {"status": 429, "transport_error": "timed out"},
            "request timed out",
            {"failure_kind": "model_transport_error"},
        ),
        (
            {"status": 200, "transport_error": "timed out"},
            "request timed out",
            {"failure_kind": "model_transport_error"},
        ),
    ],
)
def test_native_errors_use_captured_attempt_facts(setup, attempt, message, expected):
    from nemo_gym.agents import OutcomeAction, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    sandbox.events = json.dumps([1.0, {"type": "turn.failed", "error": {"message": message}}])
    original_publish = sandbox.publish

    def publish():
        original_publish()
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = json.dumps(attempt) + "\n"

    sandbox.publish = publish
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200
        result = NeMoGymResponse.model_validate(response.json())
        assert result.status == "failed"
        assert result.error.message == message
        assert result.error.code == ("rate_limit_exceeded" if expected.get("status_code") == 429 else "server_error")
        assert json.loads(result.metadata["ng_agent_outcome"]) == expected
        assert agent_outcome_policy(result) == (
            OutcomeAction.VERIFY if attempt["status"] == 400 else OutcomeAction.RETRY
        )
        client.post("/v1/agent_sessions/close", json=close_body(session_id)).raise_for_status()


# Codex's final error for a model request that the model server refused with the error code
# `context_length_exceeded`, captured from the CLI. Codex 0.144.4 and 0.172.0 report this message when the code
# arrives in a `response.failed` event, and Codex 0.172.0 also when it arrives with the HTTP status 400.
CODEX_CONTEXT_OVERFLOW = (
    "Codex ran out of room in the model's context window. Start a new thread or clear earlier history before retrying."
)
# Codex 0.144.4's final error when that code arrives with the HTTP status 400: the body of the answer.
CODEX_0144_CONTEXT_OVERFLOW_BODY = (
    '{"error":{"message":"Input length (32818) exceeds model\'s maximum context length (32768).",'
    '"type":"invalid_request_error","param":null,"code":"context_length_exceeded"}}'
)
# Codex 0.144.4's final error for a refused reasoning effort, captured from the CLI: the engine's body.
REFUSED_PARAMETER_BODY = (
    '{"object": "error", "message": "Unexpected reasoning effort high. Supported types are xhigh (default), medium, '
    'and low.", "type": "BadRequestError", "param": null, "code": 400}'
)
# The body with which vllm_model passes on a refusal that names only the output-token parameter: it has no code.
REFUSED_OUTPUT_BUDGET_BODY = (
    '{"error":{"message":"max_completion_tokens=40000 cannot be greater than max_model_len (32768).",'
    '"type":"invalid_request_error","param":null,"code":null}}'
)


def run_turn_that_ends_on_a_refused_request(agent, sandbox, message: str, statuses: list[int]) -> tuple[dict, dict]:
    """Run one activation in which a tool call succeeds and Codex then reports ``message`` as its final error.

    ``statuses`` are the HTTP statuses that the forwarder recorded for the turn's model requests. The native
    transcript holds the tool call and the usage of the answered request. When Codex reports its own message for a
    context overflow, it then records the size of the context window as its last token total, as captured from the
    session file. Return the response and the invocation that the closed session observed.
    """
    sandbox.result["return_code"] = 1
    tool = {"id": "item_1", "type": "command_execution", "command": "printf retained", "status": "in_progress"}
    records = [
        {"type": "turn.started"},
        {"type": "item.started", "item": tool},
        {
            "type": "item.completed",
            "item": tool | {"status": "completed", "exit_code": 0, "aggregated_output": "retained"},
        },
        *codex_error(message),
    ]
    sandbox.events = "\n".join(json.dumps([float(i), event]) for i, event in enumerate(records))
    transcript = native_transcript(
        [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
            {
                "type": "function_call",
                "call_id": "provider-call",
                "name": "exec_command",
                "arguments": '{"cmd":"printf retained"}',
            },
            {"type": "function_call_output", "call_id": "provider-call", "output": "retained"},
        ]
    )
    totals = [{"input_tokens": 20, "output_tokens": 8, "total_tokens": 28}]
    if message == CODEX_CONTEXT_OVERFLOW:
        totals.append({"input_tokens": 0, "output_tokens": 0, "total_tokens": 258400})
    token_counts = [
        json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": total}}})
        for total in totals
    ]
    original_publish = sandbox.publish

    def publish():
        original_publish()
        sandbox.files[f"{sandbox.directory}/native_session.jsonl"] = "\n".join([transcript, *token_counts])
        sandbox.files[f"{sandbox.directory}/model_attempts.jsonl"] = "\n".join(
            json.dumps({"status": status}) for status in statuses
        )

    sandbox.publish = publish
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
    return response.json(), closed.json()["agent_observations"]["records"][0]


@pytest.mark.parametrize(
    "message, statuses",
    [
        (CODEX_0144_CONTEXT_OVERFLOW_BODY, [200, 400]),
        (CODEX_CONTEXT_OVERFLOW, [200, 400]),
        (CODEX_CONTEXT_OVERFLOW, [200, 200]),
    ],
    ids=["0.144.4-status-400", "0.172.0-status-400", "after-the-stream-opened"],
)
def test_context_overflow_is_incomplete_with_its_cause(setup, message, statuses):
    from nemo_gym.agents import AgentOutcomePolicyConfig, OutcomeAction, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    body, invocation = run_turn_that_ends_on_a_refused_request(agent, sandbox, message, statuses)
    assert (body["status"], body["error"], body["incomplete_details"]) == ("incomplete", None, None)
    assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "model_context_limit"}
    # The tool call before the refused request and the usage of the answered request are kept.
    assert [item["type"] for item in body["output"]] == ["function_call", "function_call_output"]
    assert body["output"][1]["output"] == "retained"
    assert {name: body["usage"][name] for name in ("input_tokens", "output_tokens", "total_tokens")} == {
        "input_tokens": 20,
        "output_tokens": 8,
        "total_tokens": 28,
    }
    assert (invocation["status"], invocation["error_type"]) == ("incomplete", "context_limit")
    assert invocation["conversation"][2]["output"] == "retained"
    # An incomplete response is verified, also under a policy that fails a request refused with the status 400.
    response = NeMoGymResponse.model_validate(body)
    status_400_fails = AgentOutcomePolicyConfig(by_status_code={400: "fail"})
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    assert agent_outcome_policy(response, config=status_400_fails) == OutcomeAction.VERIFY


@pytest.mark.parametrize(
    "message", [REFUSED_PARAMETER_BODY, REFUSED_OUTPUT_BUDGET_BODY], ids=["refused-parameter", "refused-output-budget"]
)
def test_status_400_without_the_overflow_code_stays_a_failed_model_request(setup, message):
    from nemo_gym.agents import AgentOutcomePolicyConfig, OutcomeAction, agent_outcome_policy
    from nemo_gym.core import NeMoGymResponse

    agent, sandbox = setup
    body, invocation = run_turn_that_ends_on_a_refused_request(agent, sandbox, message, [200, 400])
    assert (body["status"], body["error"]) == ("failed", {"code": "server_error", "message": message})
    assert json.loads(body["metadata"]["ng_agent_outcome"]) == {
        "failure_kind": "model_request_error",
        "status_code": 400,
    }
    assert [item["type"] for item in body["output"]] == ["function_call", "function_call_output"]
    assert (invocation["status"], invocation["error_type"]) == ("failed", "provider_error")
    response = NeMoGymResponse.model_validate(body)
    status_400_fails = AgentOutcomePolicyConfig(by_status_code={400: "fail"})
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    assert agent_outcome_policy(response, config=status_400_fails) == OutcomeAction.FAIL


# A body that names the overflow code only in its message text. Its `error.code` is another code.
OVERFLOW_CODE_IN_MESSAGE_BODY = (
    '{"error":{"message":"context_length_exceeded","type":"invalid_request_error","param":null,"code":"bad_request"}}'
)
# Codex's warning before the turn for a model that its catalog does not list.
MODEL_METADATA_FALLBACK = (
    "Model metadata for `test-model` not found. Defaulting to fallback metadata; "
    "this can degrade performance and cause issues."
)


@pytest.mark.parametrize(
    "message, status, expected",
    [
        (f"{CODEX_CONTEXT_OVERFLOW} More text.", 200, {"failure_kind": "unknown"}),
        (OVERFLOW_CODE_IN_MESSAGE_BODY, 400, {"failure_kind": "model_request_error", "status_code": 400}),
    ],
    ids=["longer-message", "code-in-the-message-text"],
)
def test_context_limit_needs_the_whole_message_of_codex_or_the_error_code(setup, message, status, expected):
    agent, _ = setup
    terminal = {"type": "turn.failed", "error": {"message": message}, "upstream_attempt": {"status": status}}
    assert agent.classify_outcome(terminal).model_dump(exclude_none=True) == expected


def test_context_limit_is_read_before_the_forwarder_record(setup):
    agent, _ = setup
    # Without Codex's message, the forwarder's record of a cut-short answer is a transport error.
    attempt = {"status": 200, "transport_error": "upstream response ended early"}
    terminal = {"type": "turn.failed", "error": {"message": CODEX_CONTEXT_OVERFLOW}, "upstream_attempt": attempt}
    assert agent.classify_outcome(terminal).model_dump(exclude_none=True) == {"failure_kind": "model_context_limit"}


@pytest.mark.parametrize(
    "message", [CODEX_0144_CONTEXT_OVERFLOW_BODY, CODEX_CONTEXT_OVERFLOW], ids=["body", "own-message"]
)
def test_context_overflow_keeps_the_startup_warning_as_a_gap(setup, message):
    agent, sandbox = setup
    sandbox.result["return_code"] = 1
    records = [
        {"type": "item.completed", "item": {"id": "item_0", "type": "error", "message": MODEL_METADATA_FALLBACK}},
        {"type": "turn.started"},
        *codex_error(message),
    ]
    sandbox.events = "\n".join(json.dumps([float(i), event]) for i, event in enumerate(records))
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "incomplete"
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
    gaps = closed.json()["agent_observations"]["gaps"]
    assert [gap["detail"] for gap in gaps if gap["code"] == "model_metadata_fallback"] == [MODEL_METADATA_FALLBACK]


def test_context_overflow_message_after_another_exit_code_stays_an_execution_error(setup):
    agent, sandbox = setup
    sandbox.result["return_code"] = 2
    records = [{"type": "turn.started"}, *codex_error(CODEX_CONTEXT_OVERFLOW)]
    sandbox.events = "\n".join(json.dumps([float(i), event]) for i, event in enumerate(records))
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 502, response.text
        assert CODEX_CONTEXT_OVERFLOW in response.json()["detail"]
        client.post("/v1/agent_sessions/close", json=close_body(session_id)).raise_for_status()


@pytest.mark.parametrize("case", ["reported", "runner-error", "killed-after-reporting"])
def test_context_overflow_cause_and_graded_agent_error_exclude_each_other(setup, case) -> None:
    """Codex's last turn.failed is a context overflow, and verify_after_agent_error is set.

    The overflow is the turn's cause only after exit code 1 without a runner error, and such a run has no error to
    grade.
    """
    agent, sandbox = setup
    sandbox.result["return_code"] = 128 + signal.SIGKILL if case == "killed-after-reporting" else 1
    if case == "runner-error":
        sandbox.result["error"] = "cleanup: Sandbox tool processes remain alive"
    transcript = [{"type": "turn.started"}, MODEL_OUTPUT, *codex_error(CODEX_CONTEXT_OVERFLOW)]
    result, _, probed = run_codex_transcript(agent, sandbox, transcript)
    assert probed is (case == "killed-after-reporting")
    if case == "runner-error":
        # The runner's error is not graded: an execution error.
        assert result.status_code == 502, result.text
        return
    assert result.status_code == 200, result.text
    response = NeMoGymResponse.model_validate(result.json())
    assert response.error is None
    if case == "reported":
        assert response.status == "incomplete"
        assert "graded_agent_error" not in response.metadata
        assert json.loads(response.metadata["ng_agent_outcome"]) == {"failure_kind": "model_context_limit"}
    else:
        assert response.status == "failed"
        assert response.metadata["graded_agent_error"].startswith(f"exit {sandbox.result['return_code']}: ")
        assert "ng_agent_outcome" not in response.metadata
    # The Environment Server's outcome policy verifies both responses.
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY


@pytest.mark.parametrize("case", ["budget", "operator", "unknown_kill", "cleanup_failed"])
async def test_stopped_response_keeps_its_outcome_through_collection_and_resume(setup, tmp_path, monkeypatch, case):
    """An acknowledged stop marks the response; actual verification and failures still decide its outcome."""
    from httpx import ASGITransport, AsyncClient

    from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY, AgentOutcome
    from nemo_gym.rollouts import RolloutCollectionConfig, RolloutCollectionHelper, RolloutStore
    from tests.helpers.single_agent_turn import _environment_server, _request, _Response
    from tests.unit_tests.rollouts.test_rollout_collection import FakeResponse, install_fake_server_client

    agent, sandbox = setup
    sandbox.blocked = True
    sandbox.events = "\n".join(sandbox.events.splitlines()[:-1])
    request, session_id, task = await activate(agent, sandbox)
    reason = "operator" if case == "operator" else "budget"
    stopped = await agent.stop_rollout(seed().episode_id.capture_key, RolloutStopRequest(reason=reason))
    assert stopped.stopped
    response = await task
    assert response.status == "incomplete" and response.error is None
    assert json.loads(response.metadata["ng_rollout_stop"]) == {"reason": reason}
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))

    environment, dependency = _environment_server()
    returned = response.model_dump(mode="json")
    if case == "unknown_kill":
        # A separate failed outcome remains a failure even if it also carries an operator marker.
        returned.update(status="failed")
        returned["metadata"][AGENT_OUTCOME_METADATA_KEY] = AgentOutcome(failure_kind="kill_shaped").model_dump_json()
        del dependency.responses[4]  # No verifier response is available for an ungraded interruption.
    else:
        verified = json.loads(dependency.responses[4].body)
        verified.update(response=returned, reward=0.0)
        dependency.responses[4] = _Response(verified)
    dependency.responses[2] = _Response(returned)
    if case == "cleanup_failed":
        dependency.responses[5] = ConnectionError("resources cleanup disconnected")
        dependency.responses.append(ConnectionError("resources cleanup still disconnected"))

    materialized = _request().task.model_dump(mode="json")
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(materialized) + "\n")
    config = RolloutCollectionConfig(
        input_jsonl_fpath=str(source),
        output_jsonl_fpath=str(tmp_path / "out.jsonl"),
        environment_server_routes={"test:source": "environment"},
        disable_aggregation=True,
        disable_health_check=True,
        route_failures_to_sidecar=True,
    )
    run_calls = []
    async with AsyncClient(
        transport=ASGITransport(app=environment.setup_webserver()), base_url="http://environment"
    ) as http:

        async def post(*, server_name, url_path, json, **kwargs):
            assert server_name == "environment" and url_path == "/run"
            run_calls.append(json)
            result = await http.post(url_path, json=json)
            result.raise_for_status()
            return FakeResponse(result.status_code, result.json())

        collector = install_fake_server_client(monkeypatch, AsyncMock(side_effect=post))
        collector.global_config_dict = OmegaConf.create({"environment": {"environment_servers": {"custom": {}}}})
        if case == "unknown_kill":
            from nemo_gym.rollouts import IncompleteEvaluationError

            with pytest.raises(IncompleteEvaluationError, match="no score"):
                await RolloutCollectionHelper().run_from_config(config)
        else:
            await RolloutCollectionHelper().run_from_config(config)
        store = RolloutStore.read(Path(config.output_jsonl_fpath))
        coverage = store.coverage()
        if case == "unknown_kill":
            assert coverage["successful"] == 0 and coverage.get("final_zeros", 0) == 0
            assert len(store.failures()) == 1
            assert "/verify" not in [path for _, path, _ in dependency.calls]
        else:
            assert coverage["successful"] == 1 and coverage.get("final_zeros", 0) == 0
            rows = [json.loads(line) for line in Path(config.output_jsonl_fpath).read_text().splitlines()]
            assert rows[0]["reward"] == 0.0
            assert rows[0]["response"]["metadata"]["ng_rollout_stop"] == response.metadata["ng_rollout_stop"]
            assert [path for _, path, _ in dependency.calls].count("/verify") == 1
            if case == "cleanup_failed":
                events = rows[0]["_ng_failure_events"]
                cleanup_events = [event for event in events.values() if event["operation"] == "episode.cleanup"]
                assert len(cleanup_events) == 2
                assert {event["failure_kind"] for event in cleanup_events} == {"session_release_failed"}
                assert {event["stage"] for event in cleanup_events} == {"cleanup"}
                assert rows[0].get("_ng_failure_id") is None
                assert all(
                    event["foreign_error"]["exception_type"].endswith("ConnectionError") for event in cleanup_events
                )
        assert store.pending() == []
        await RolloutCollectionHelper().run_from_config(config.model_copy(update={"resume_from_cache": True}))
        if case == "unknown_kill":
            assert RolloutStore.read(Path(config.output_jsonl_fpath)).coverage()["complete"] is False
            with pytest.raises(RuntimeError, match="0/1"):
                await RolloutCollectionHelper().run_from_config(
                    config.model_copy(update={"resume_from_cache": True, "require_complete": True})
                )
        assert len(run_calls) == 1
    sandbox.launch.assert_awaited_once()


def image_bytes(gray: int = 0) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes([0, gray])))
        + chunk(b"IEND", b"")
    )


def image_part(gray: int = 0) -> dict:
    return {
        "type": "input_image",
        "image_url": "data:image/png;base64," + base64.b64encode(image_bytes(gray)).decode(),
        "detail": "auto",
    }


@pytest.mark.parametrize("image_only", [False, True])
def test_session_stages_images_once_and_attaches_in_order(setup, image_only):
    agent, sandbox = setup
    grays = (0, 1, 1)  # A reversed attachment order must fail while repeated images still share a file.
    content = [image_part(gray) for gray in grays]
    if not image_only:
        content.insert(1, {"type": "input_text", "text": "Describe these"})
    body = {"input": [{"role": "system", "content": "system"}, {"role": "user", "content": content}]}
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json=body)
        assert result.status_code == 200, result.text
        replay = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json=body)
        assert replay.json() == result.json()
        changed = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={**body, "instructions": "changed"})
        assert changed.status_code == 409
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
    payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
    command = payload["command"]
    paths = [command[i + 1] for i, arg in enumerate(command) if arg == "--image"]
    assert paths == [f"{MEDIA_DIRECTORY}/{hashlib.sha256(image_bytes(gray)).hexdigest()}.png" for gray in grays]
    assert [sandbox.files[path] for path in paths] == [image_bytes(gray) for gray in grays]
    assert command[-2:] == ["--", "" if image_only else "-"]
    assert payload["prompt"] == ("" if image_only else "Describe these")
    assert len([path for path in sandbox.files if path.startswith(f"{MEDIA_DIRECTORY}/")]) == 2
    sandbox.launch.assert_awaited_once()
    invocation = closed.json()["agent_observations"]["records"][0]
    images = [
        part
        for msg in invocation["conversation"]
        if msg.get("role") == "user"
        for part in msg["content"]
        if part["type"] == "input_image"
    ]
    assert [part["image_url"] for part in images] == [image_part(gray)["image_url"] for gray in grays]


@pytest.mark.parametrize("ending", ["completed", "output-limit", "context-limit", "wall-timeout", "model-error"])
@pytest.mark.parametrize("retained", [0, 1, 2])
def test_session_requires_every_native_prompt_image(setup, ending, retained):
    agent, sandbox = setup
    if ending in ("output-limit", "context-limit"):
        transcript = [json.loads(line) for line in sandbox.events.splitlines()]
        transcript[-1][1] = {
            "type": "turn.failed",
            "error": {"message": CODEX_OUTPUT_CAP if ending == "output-limit" else CODEX_CONTEXT_OVERFLOW},
        }
        sandbox.events = "\n".join(json.dumps(event) for event in transcript)
        sandbox.result["return_code"] = 1
    elif ending == "wall-timeout":
        sandbox.result.update(timed_out=True, return_code=-signal.SIGTERM)
    elif ending == "model-error":
        sandbox.events = json.dumps([1.0, {"type": "turn.failed", "error": {"message": BAD_REQUEST}}])
        sandbox.result["return_code"] = 1
    publish = sandbox.publish

    def publish_images():
        publish()
        sandbox.files[f"{sandbox.directory}/native_session.jsonl"] = native_transcript(
            [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        *[image_part() for _ in range(retained)],
                        {"type": "input_text", "text": "image content omitted because it could not be processed"},
                    ],
                }
            ]
        )

    sandbox.publish = publish_images
    body = {"input": [{"role": "user", "content": [image_part(), image_part()]}]}
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json=body)
        missing = retained < 2 and ending in {"completed", "output-limit", "context-limit"}
        if missing:
            assert result.status_code == 502, result.text
            assert f"Codex attached {retained} of 2 prompt images" in result.json()["detail"]
        else:
            assert result.status_code == 200, result.text
            assert result.json()["status"] == (
                "failed" if ending == "model-error" else "completed" if ending == "completed" else "incomplete"
            )
            if ending != "model-error":
                assert "Fixed" in json.dumps(result.json()["output"])
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
        if missing:
            invocation = closed.json()["agent_observations"]["records"][0]
            assert (invocation["status"], invocation["error_type"]) == ("failed", None)


@pytest.mark.parametrize(
    "role,part,detail",
    [
        ("user", {"type": "input_image", "image_url": "https://example.com/a.png"}, "base64 data URI"),
        ("user", {"type": "input_image", "file_id": "file-id"}, "base64 data URI"),
        ("user", {"type": "input_image", "image_url": "data:image/png;base64,%%%"}, "invalid base64"),
        ("user", {"type": "input_image", "image_url": "data:image/png;base64,é"}, "invalid base64"),
        ("user", {"type": "input_image", "image_url": "data:image/svg+xml;base64,PHN2Zy8+"}, "Unsupported media type"),
        (
            "user",
            {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8="},
            "no data of a supported media type",
        ),
        ("system", image_part(), "only in the user prompt"),
        ("developer", image_part(), "only in the user prompt"),
    ],
)
def test_session_rejects_invalid_images_before_consuming_activation(setup, role, part, detail):
    agent, sandbox = setup
    content = [{"role": role, "content": [{"detail": "auto", **part}]}]
    if role != "user":
        content.append({"role": "user", "content": "question"})
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": content})
        assert response.status_code == 422 and detail in response.text
        sandbox.launch.assert_not_awaited()
        recovery = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "text recovery"})
        assert recovery.status_code == 200, recovery.text
        client.post("/v1/agent_sessions/close", json=close_body(session_id)).raise_for_status()


async def start_image_activation(agent, *, timeout=None):
    request = Request({"type": "http", "headers": [], "session": {}, "path_params": {"rollout_id": "codex-smoke-a2"}})
    seeded = await agent.seed_agent_session(request, seed())
    body = NeMoGymResponseCreateParamsNonStreaming(
        input=[{"role": "user", "content": [image_part()]}],
        metadata={AGENT_TIMEOUT_METADATA_KEY: str(timeout)} if timeout else None,
    )
    return request, seeded.agent_session_id, asyncio.create_task(agent.responses(request, body))


async def test_close_cancels_image_staging_before_sandbox_release(setup):
    agent, sandbox = setup
    staging = asyncio.Event()
    order = []
    upload = sandbox.upload

    async def stall(source, destination):
        if destination.startswith(f"{MEDIA_DIRECTORY}/"):
            staging.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                order.append("staging cancelled")
                raise
        await upload(source, destination)

    sandbox.upload = stall
    sandbox.disconnect.side_effect = lambda **_: order.append("sandbox released")
    request, session_id, task = await start_image_activation(agent)
    await asyncio.wait_for(staging.wait(), 2)
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
    with pytest.raises(asyncio.CancelledError):
        await task
    assert order == ["staging cancelled", "sandbox released"]
    sandbox.launch.assert_not_awaited()
    assert not [path for path in sandbox.files if path.startswith(f"{MEDIA_DIRECTORY}/")]


async def test_image_staging_spends_the_activation_deadline(setup):
    agent, sandbox = setup
    upload = sandbox.upload

    async def stall(source, destination):
        if destination.startswith(f"{MEDIA_DIRECTORY}/"):
            await asyncio.sleep(5)
        await upload(source, destination)

    sandbox.upload = stall
    request, session_id, task = await start_image_activation(agent, timeout=0.2)
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(task, 2)
    assert time.monotonic() - started < 2
    sandbox.launch.assert_not_awaited()
    assert not [path for path in sandbox.files if path.startswith(f"{MEDIA_DIRECTORY}/")]
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


@pytest.mark.parametrize(
    "return_code,error_type,error", [(None, "timeout", SandboxUnavailableError), (1, None, SandboxTransferError)]
)
async def test_image_staging_failure_keeps_sandbox_error(setup, return_code, error_type, error):
    agent, sandbox = setup
    execute = sandbox.execute

    async def fail_rename(command, **kwargs):
        if "mv -f -- " in command:
            return SimpleNamespace(return_code=return_code, error_type=error_type, stderr="rename failed", stdout="")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = fail_rename
    request, session_id, task = await start_image_activation(agent)
    with pytest.raises(error) as failure:
        await task
    assert not isinstance(failure.value, TimeoutError)
    sandbox.launch.assert_not_awaited()
    assert not [path for path in sandbox.files if path.startswith(f"{MEDIA_DIRECTORY}/")]
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))
