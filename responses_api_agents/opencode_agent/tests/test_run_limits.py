# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""max_turns: run_limits.mjs refuses an OpenCode run's model call past the cap before it is sent, and the adapter
reads that end as Pi's: the turns made are the conversation, ``incomplete`` with stop_reason ``max_turns``."""

import json
import os
import shutil
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig, _refused_by_run_limits
from responses_api_agents.opencode_agent.legacy_app import OpenCodeLegacyAgent
from responses_api_agents.opencode_agent.runtime import (
    OPENCODE_VERSION,
    RUN_LIMITS_PLUGIN_FILE,
    RUN_LIMITS_PLUGIN_SOURCE,
    RUN_STOP_RECORD_FILE,
    TASK_ENVIRONMENT_PLUGIN_FILE,
)
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import (
    close_body,
    seed,
    setup,  # noqa: F401
)


ROLLOUT_PATH = "/ng-rollout/opencode-smoke-a2/v1/responses"
LOADED = {"reason": None, "calls": 1, "max_turns": 100}
CAPPED = {"reason": "max_turns", "calls": 1, "max_turns": 1}


def _tool_call_turn() -> dict:
    """A model turn that ended in a tool call: OpenCode's loop goes on to the next model call."""
    return {
        "id": "msg-turn",
        "info": {
            "id": "msg-turn",
            "role": "assistant",
            "time": {"created": 90, "completed": 100},
            "finish": "tool-calls",
            "tokens": {"input": 10, "output": 2, "reasoning": 1, "cache": {"read": 3}},
        },
        "parts": [
            {"type": "step-start"},
            {"type": "reasoning", "text": "Inspect"},
            {
                "type": "tool",
                "callID": "tool-1",
                "tool": "bash",
                "state": {"status": "completed", "input": {"command": "pwd"}, "output": "/app"},
            },
            {"type": "step-finish"},
        ],
    }


def _refused() -> dict:
    """The assistant message OpenCode opened for the call run_limits.mjs refused: the hook's error, no model output."""
    message = "Model call limit reached (1 calls); no further call is sent."
    return {
        "id": "msg-refused",
        "info": {
            "id": "msg-refused",
            "role": "assistant",
            "time": {"created": 200, "completed": 201},
            "error": {"name": "UnknownError", "data": {"message": message}},
            "tokens": {"input": 0, "output": 0, "reasoning": 0, "cache": {"read": 0, "write": 0}},
        },
        "parts": [],
    }


def _events(*messages: dict) -> str:
    rows = [
        {"id": "msg-user", "info": {"id": "msg-user", "role": "user"}, "parts": [{"type": "text", "text": "task"}]}
    ]
    rows += messages
    return json.dumps(
        {
            "messages": rows,
            "activation_message_ids": [row["id"] for row in rows],
            "usage_messages": [row["info"] for row in rows],
        }
    )


def _record_on_exit(sandbox, record) -> None:
    """The record run_limits.mjs leaves: written when it loads, again when it stops the run. ``None`` leaves the one the
    adapter staged; ``"missing"`` removes it."""
    wait_exit = sandbox.wait_exit

    async def exit_with_record():
        result = await wait_exit()
        path = f"{sandbox.directory}/{RUN_STOP_RECORD_FILE}"
        if record == "missing":
            sandbox.files.pop(path, None)
        elif record is not None:
            sandbox.files[path] = json.dumps(record)
        return result

    sandbox.wait_exit = exit_with_record


def _activate(agent, sandbox, record=LOADED) -> dict:
    _record_on_exit(sandbox, record)
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        result = client.post(ROLLOUT_PATH, json={"input": "task"})
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()
    return {"status": result.status_code, "body": result.json() if result.status_code == 200 else result.text}


def test_without_max_turns_no_limit_is_staged_or_read(setup):
    agent, sandbox = setup
    result = _activate(agent, sandbox, record=None)
    assert result["status"] == 200, result["body"]
    assert result["body"]["status"] == "completed"
    assert not any("run_limits" in path or "run-limits" in path or "run-stop" in path for path in sandbox.files)
    plugins = json.loads(sandbox.params()["env"]["OPENCODE_CONFIG_CONTENT"])["plugin"]
    assert not any(RUN_LIMITS_PLUGIN_FILE in plugin for plugin in plugins)


def test_the_plugin_and_its_cap_are_staged_and_loaded(setup):
    agent, sandbox = setup
    agent.config.max_turns = 100
    result = _activate(agent, sandbox)
    assert result["status"] == 200, result["body"]
    directory = sandbox.directory
    assert sandbox.files[f"{directory}/{RUN_LIMITS_PLUGIN_FILE}"] == RUN_LIMITS_PLUGIN_SOURCE.read_text()
    assert json.loads(sandbox.files[f"{directory}/run-limits.json"]) == {"max_turns": 100}
    plugins = json.loads(sandbox.params()["env"]["OPENCODE_CONFIG_CONTENT"])["plugin"]
    # Right after the task environment's plugin, before any that acts on a model call.
    task_environment = (Path(directory) / TASK_ENVIRONMENT_PLUGIN_FILE).as_uri()
    assert plugins[plugins.index(task_environment) + 1] == (Path(directory) / RUN_LIMITS_PLUGIN_FILE).as_uri()
    # A run the cap did not stop answers as before.
    assert result["body"]["status"] == "completed"
    assert "stop_reason" not in result["body"]["metadata"]


def test_the_adapter_stages_the_record_as_null_until_the_plugin_writes_it(setup):
    agent, sandbox = setup
    agent.config.max_turns = 100
    staged = {}
    upload = sandbox.upload

    async def watch(source, destination):
        await upload(source, destination)
        if destination.endswith(f"/{RUN_STOP_RECORD_FILE}"):
            staged[destination] = sandbox.files[destination]

    sandbox.upload = watch
    assert _activate(agent, sandbox)["status"] == 200
    assert list(staged.values()) == ["null"]


def test_a_run_max_turns_ended_answers_with_the_turns_it_made(setup):
    agent, sandbox = setup
    agent.config.max_turns = 1
    sandbox.events = _events(_tool_call_turn(), _refused())
    # `opencode run` exits 1 when its session ends on an error, as the refused call's does.
    sandbox.result["return_code"] = 1
    result = _activate(agent, sandbox, record=CAPPED)
    assert result["status"] == 200, result["body"]
    body = result["body"]
    assert (body["status"], body["error"], body["metadata"]["stop_reason"]) == ("incomplete", None, "max_turns")
    # The refused call made no turn: the conversation is the turn before it, the usage that turn's alone.
    assert [item["type"] for item in body["output"]] == ["reasoning", "function_call", "function_call_output"]
    assert (body["usage"]["input_tokens"], body["usage"]["output_tokens"]) == (13, 3)


def test_a_refused_call_the_record_does_not_show_fails(setup):
    agent, sandbox = setup
    agent.config.max_turns = 1
    sandbox.events = _events(_tool_call_turn(), _refused())
    sandbox.result["return_code"] = 1
    # A record that says the plugin did not stop the run: OpenCode's exit and the message's error stand.
    result = _activate(agent, sandbox, record=LOADED)
    assert result["status"] == 502
    assert "exited with code 1" in result["body"]


def test_a_capped_run_that_exits_otherwise_fails(setup):
    agent, sandbox = setup
    agent.config.max_turns = 1
    sandbox.events = _events(_tool_call_turn(), _refused())
    sandbox.result["return_code"] = 137
    result = _activate(agent, sandbox, record=CAPPED)
    assert result["status"] == 502
    assert "exited with code 137" in result["body"]


def test_a_record_the_messages_do_not_end_with_decides_nothing(setup):
    agent, sandbox = setup
    agent.config.max_turns = 1
    result = _activate(agent, sandbox, record=CAPPED)
    assert result["status"] == 200, result["body"]
    assert result["body"]["status"] == "completed"
    assert "stop_reason" not in result["body"]["metadata"]


@pytest.mark.parametrize(
    "record,error",
    [
        # Still the adapter's null: OpenCode did not load the plugin and ran on without it.
        (None, "model call limit was not confirmed: run_limits.mjs did not load"),
        ("missing", "model call limit was not confirmed: its run record is unavailable"),
        ({"reason": "elsewhere"}, "run record is malformed"),
        (["max_turns"], "run record is malformed"),
    ],
)
def test_a_run_whose_cap_is_not_confirmed_fails(setup, record, error):
    agent, sandbox = setup
    agent.config.max_turns = 100
    result = _activate(agent, sandbox, record=record)
    assert result["status"] == 502
    assert error in result["body"]


def test_a_capped_session_starts_its_episode_over_after_a_crash(setup):
    agent, _ = setup
    assert agent._seed_restarts(seed()) is False
    agent.config.max_turns = 100
    # A relaunch would start the cap's count again.
    assert agent._seed_restarts(seed()) is True


def test_max_turns_is_refused_without_an_agent_session(setup):
    agent, sandbox = setup
    agent.config.max_turns = 100
    agent = OpenCodeLegacyAgent(config=agent.config, server_client=agent.server_client)
    detail = "OpenCode requires an agent session for max_turns. Unset max_turns to run locally."
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/responses", json={"input": "task"})
        assert (response.status_code, response.json()["detail"]) == (422, detail)
        run = client.post("/run", json={"responses_create_params": {"input": "task"}})
        assert (run.status_code, run.json()["detail"]) == (422, detail)
    agent.server_client.post.assert_not_called()
    sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize(
    "settings,error",
    [({"max_turns": 0}, "greater than 0"), ({"opencode_version": "2.3.2", "max_turns": 100}, "OpenCode 2")],
)
def test_max_turns_must_be_positive_and_needs_opencode_1(settings, error):
    with pytest.raises(ValidationError, match=error):
        OpenCodeAgentConfig(name="opencode", host="localhost", port=8001, entrypoint="app.py", **settings)


def _run_plugin(tmp_path: Path, limits: object, calls: int) -> subprocess.CompletedProcess:
    """Load run_limits.mjs as OpenCode does and call its chat.params hook ``calls`` times; one line per call: ``sent``,
    or the error it threw."""
    shutil.copy(RUN_LIMITS_PLUGIN_SOURCE, tmp_path / RUN_LIMITS_PLUGIN_FILE)
    (tmp_path / "run-limits.json").write_text(json.dumps(limits))
    script = tmp_path / "check.mjs"
    script.write_text(
        f'import {{ RunLimits }} from "./{RUN_LIMITS_PLUGIN_FILE}";\n'
        "const hooks = await RunLimits({});\n"
        f"for (let call = 0; call < {calls}; call++) {{\n"
        "  try { await hooks['chat.params']({}, {}); console.log('sent'); }\n"
        "  catch (error) { console.log(error.message); }\n"
        "}\n"
    )
    return subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for the OpenCode plugin")
def test_the_plugin_refuses_the_call_past_max_turns_and_every_later_one(tmp_path):
    result = _run_plugin(tmp_path, {"max_turns": 2}, 4)
    assert result.returncode == 0, result.stderr
    refusal = "Model call limit reached (2 calls); no further call is sent."
    assert result.stdout.splitlines() == ["sent", "sent", refusal, refusal]
    # The adapter recognizes the message OpenCode keeps for a refused call by this error.
    message = {"info": {"role": "assistant", "error": {"name": "UnknownError", "data": {"message": refusal}}}}
    assert _refused_by_run_limits(message | {"parts": [{"type": "step-start"}]})
    assert not _refused_by_run_limits(message | {"parts": [{"type": "text", "text": "Done"}]})
    assert json.loads((tmp_path / RUN_STOP_RECORD_FILE).read_text()) == {
        "reason": "max_turns",
        "calls": 2,
        "max_turns": 2,
    }
    assert not list(tmp_path.glob(f"{RUN_STOP_RECORD_FILE}.*"))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for the OpenCode plugin")
def test_the_plugin_writes_its_record_when_it_loads(tmp_path):
    # Loaded, no model call yet: the record replaces the adapter's null, not stopped.
    (tmp_path / RUN_STOP_RECORD_FILE).write_text("null")
    result = _run_plugin(tmp_path, {"max_turns": 3}, 0)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / RUN_STOP_RECORD_FILE).read_text()) == {"reason": None, "calls": 0, "max_turns": 3}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for the OpenCode plugin")
@pytest.mark.parametrize("limits", [{"max_turns": 0}, {"max_turns": -1}, {"max_turns": 1.5}, {"max_turns": None}, {}])
def test_the_plugin_refuses_to_load_with_a_bad_cap(tmp_path, limits):
    (tmp_path / RUN_STOP_RECORD_FILE).write_text("null")
    result = _run_plugin(tmp_path, limits, 0)
    assert result.returncode != 0
    assert "must hold a positive max_turns" in result.stderr
    # The adapter's null stays: it fails a run whose cap did not load.
    assert (tmp_path / RUN_STOP_RECORD_FILE).read_text() == "null"


@contextmanager
def _looping_model(requests: list):
    """A chat-completions server whose every reply runs `ls` with bash, so OpenCode's loop never ends by itself."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            call = {"index": 0, "id": f"call-{len(requests)}", "type": "function"}
            call["function"] = {"name": "bash", "arguments": json.dumps({"command": "ls", "description": "List"})}
            chunk = {"id": f"chat-{len(requests)}", "object": "chat.completion.chunk", "created": 0, "model": "m"}
            chunk["choices"] = [
                {"index": 0, "delta": {"role": "assistant", "tool_calls": [call]}, "finish_reason": "tool_calls"}
            ]
            usage = {
                **chunk,
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            body = f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


def test_pinned_opencode_stops_at_max_turns(tmp_path, monkeypatch):
    """The pinned `opencode run` with run_limits.mjs, against a model that always calls a tool: the model server gets
    exactly max_turns calls, OpenCode exits 1 on the refusal, and the message it saves for the refused call is the one
    the adapter leaves out."""
    configured_binary = os.environ.get("GYM_TEST_OPENCODE_BINARY")
    binary = configured_binary or shutil.which("opencode")
    if binary is None:
        pytest.skip(f"Set GYM_TEST_OPENCODE_BINARY to the pinned OpenCode {OPENCODE_VERSION} executable")
    version = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30)
    if configured_binary is None and version.stdout.strip() != OPENCODE_VERSION:
        pytest.skip(f"PATH OpenCode is not {OPENCODE_VERSION}; set GYM_TEST_OPENCODE_BINARY to the pinned executable")
    assert version.returncode == 0 and version.stdout.strip() == OPENCODE_VERSION
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    session = tmp_path / "session"
    session.mkdir()
    shutil.copy(RUN_LIMITS_PLUGIN_SOURCE, session / RUN_LIMITS_PLUGIN_FILE)
    (session / "run-limits.json").write_text(json.dumps({"max_turns": 3}))
    (session / RUN_STOP_RECORD_FILE).write_text("null")
    work = tmp_path / "work"
    work.mkdir()
    requests = []
    with _looping_model(requests) as model_url:
        config = {
            "model": "nemo_gym/policy",
            "provider": {
                "nemo_gym": {
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {"baseURL": model_url, "apiKey": "unused"},  # pragma: allowlist secret
                    "models": {"policy": {"name": "policy", "tool_call": True}},
                }
            },
            "plugin": [(session / RUN_LIMITS_PLUGIN_FILE).as_uri()],
            "permission": {"bash": "allow"},
        }
        env = {
            **os.environ,
            "HOME": str(tmp_path / "home"),
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "XDG_DATA_HOME": str(tmp_path / "data"),
            "XDG_STATE_HOME": str(tmp_path / "state"),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "OPENCODE_CONFIG_CONTENT": json.dumps(config),
            "OPENCODE_DISABLE_AUTOUPDATE": "true",
            "OPENCODE_DISABLE_MODELS_FETCH": "true",
            "OPENCODE_DISABLE_PROJECT_CONFIG": "true",
        }
        run = subprocess.run(
            [binary, "run", "--format", "json", "--title", "task", "List the files."],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        # As the adapter exports (cli_environment): without the run's configuration, so no plugin loads again.
        exported = subprocess.run(
            [binary, "export", json.loads(run.stdout.splitlines()[0])["sessionID"]],
            cwd=work,
            env={key: value for key, value in env.items() if key != "OPENCODE_CONFIG_CONTENT"},
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert run.returncode == 1, run.stderr[-2000:]
    assert len(requests) == 3
    assert json.loads((session / RUN_STOP_RECORD_FILE).read_text()) == {
        "reason": "max_turns",
        "calls": 3,
        "max_turns": 3,
    }
    assert exported.returncode == 0, exported.stderr[-2000:]
    messages = json.loads(exported.stdout[exported.stdout.index("{") :])["messages"]
    assistants = [message for message in messages if message["info"]["role"] == "assistant"]
    # Three turns that called the tool, then the message of the refused call, which the adapter leaves out.
    assert [message["info"].get("finish") for message in assistants[:3]] == ["tool-calls"] * 3
    assert len(assistants) == 4 and _refused_by_run_limits(assistants[3])
