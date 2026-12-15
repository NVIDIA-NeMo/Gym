# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""max_turns: the launcher's forwarder answers a Codex run's model call past the cap with a 400 instead of sending it
on, and the adapter reads that end as Pi's and OpenCode's: the turns made, ``incomplete``, stop_reason ``max_turns``."""

import json
import os
import shutil
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nemo_gym.models import synthesize_responses_sse
from responses_api_agents.codex_agent.app import CodexAgentConfig, toml_dumps
from responses_api_agents.codex_agent.sandbox import LAUNCHER_FILE, RUN_STOP_RECORD_FILE
from responses_api_agents.codex_agent.tests.test_sandbox_sessions import (
    close_body,
    seed,
    setup,  # noqa: F401
)


LAUNCHER = Path(__file__).parents[1] / LAUNCHER_FILE
node = pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the Codex launcher")
# The launcher's 400 body for a cap of 2, as Codex 0.144.4 reports it in an error event and in turn.failed.
REFUSAL = json.dumps(
    {
        "error": {
            "message": "Model call limit reached (2 calls); no further call is sent.",
            "type": "invalid_request_error",
            "code": "max_turns",
        }
    },
    separators=(",", ":"),
)
CAPPED = {"reason": "max_turns", "calls": 2, "max_turns": 2}


def capped_events(*, other_error: str | None = None) -> list[dict]:
    """What Codex 0.144.4 printed for a run whose third call the cap refused: two turns that each ran a command, then
    the refusal."""
    events = [
        {"type": "thread.started", "thread_id": "thread-1"},
        {
            "type": "item.completed",
            "item": {
                "id": "item_0",
                "type": "error",
                "message": "Model metadata for `policy` not found. Defaulting to fallback metadata; this can degrade "
                "performance and cause issues.",
            },
        },
        {"type": "turn.started"},
    ]
    for step in (1, 2):
        command = {"id": f"cmd-{step}", "type": "command_execution", "command": f"echo step {step}"}
        events += [
            {"type": "item.completed", "item": {"id": f"think-{step}", "type": "reasoning", "text": f"think {step}"}},
            {"type": "item.started", "item": {**command, "aggregated_output": "", "status": "in_progress"}},
            {
                "type": "item.completed",
                "item": {**command, "aggregated_output": f"step {step}\n", "exit_code": 0, "status": "completed"},
            },
        ]
    if other_error is not None:
        events.append({"type": "item.completed", "item": {"id": "err", "type": "error", "message": other_error}})
    return [*events, {"type": "error", "message": REFUSAL}, {"type": "turn.failed", "error": {"message": REFUSAL}}]


def run_capped(agent, sandbox, events: list[dict], *, record, return_code: int = 1):
    """One activation over ``events``, the launcher's record ``record`` (``None``: none) left in the session."""
    agent.config.max_turns = 2
    sandbox.events = "\n".join(json.dumps([float(index), event]) for index, event in enumerate(events))
    sandbox.result["return_code"] = return_code
    publish = sandbox.publish

    def publish_with_record():
        publish()
        if record is not None:
            sandbox.files[f"{sandbox.directory}/{RUN_STOP_RECORD_FILE}"] = json.dumps(record)

    sandbox.publish = publish_with_record
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text
    return result, closed.json()


@pytest.mark.parametrize("max_turns", [None, 7])
def test_the_launcher_gets_max_turns_only_when_set(setup, max_turns):
    agent, sandbox = setup
    agent.config.max_turns = max_turns
    downloads = []
    download = sandbox.download

    async def recorded_download(source, destination):
        downloads.append(source)
        await download(source, destination)

    sandbox.download = recorded_download
    with TestClient(agent.setup_webserver()) as client:
        session_id = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).json()["agent_session_id"]
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
        client.post("/v1/agent_sessions/close", json=close_body(session_id)).raise_for_status()
    assert payload.get("max_turns") == max_turns and ("max_turns" in payload) is (max_turns is not None)
    # A run the cap did not stop answers as before, and its record is not read: nothing in the run reports a refusal.
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "completed"
    assert "stop_reason" not in result.json()["metadata"]
    assert not any(path.endswith(f"/{RUN_STOP_RECORD_FILE}") for path in downloads)


def test_a_run_the_cap_ended_answers_incomplete_with_the_turns_it_made(setup):
    agent, sandbox = setup
    result, closed = run_capped(agent, sandbox, capped_events(), record=CAPPED)
    assert result.status_code == 200, result.text
    body = result.json()
    assert (body["status"], body["error"], body["metadata"]["stop_reason"]) == ("incomplete", None, "max_turns")
    assert "ng_agent_outcome" not in body["metadata"]
    types = [item["type"] for item in body["output"]]
    assert types == ["reasoning", "function_call", "function_call_output"] * 2
    [invocation] = [
        record for record in closed["agent_observations"]["records"] if record["kind"] == "agent_invocation"
    ]
    assert invocation["status"] == "incomplete"
    gaps = [gap["code"] for gap in closed["agent_observations"]["gaps"]]
    # Codex's startup advisory stays a gap, as on any run that ended without an error of its own.
    assert "model_metadata_fallback" in gaps


def test_a_refusal_the_record_does_not_show_is_the_runs_failure(setup):
    agent, sandbox = setup
    result, _ = run_capped(agent, sandbox, capped_events(), record={"reason": None, "calls": 2, "max_turns": 2})
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["status"] == "failed" and body["error"]["message"] == REFUSAL
    assert "stop_reason" not in body["metadata"]


@pytest.mark.parametrize("record", [None, {"reason": "elsewhere"}, ["max_turns"]])
def test_without_a_readable_record_the_run_is_read_by_its_own_end(setup, record):
    agent, sandbox = setup
    result, _ = run_capped(agent, sandbox, capped_events(), record=record)
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "failed"
    assert "stop_reason" not in result.json()["metadata"]


def test_a_capped_run_keeps_its_other_errors(setup):
    agent, sandbox = setup
    result, _ = run_capped(agent, sandbox, capped_events(other_error="apply_patch failed"), record=CAPPED)
    assert result.status_code == 502
    assert "apply_patch failed" in result.text


def test_a_capped_run_that_exits_otherwise_fails(setup):
    agent, sandbox = setup
    result, _ = run_capped(agent, sandbox, capped_events(), record=CAPPED, return_code=137)
    assert result.status_code == 502
    assert "exited with code 137" in result.text


def test_max_turns_is_refused_without_an_agent_session(setup):
    agent, sandbox = setup
    agent.config.max_turns = 2
    agent.config.resources_server = {"type": "resources_servers", "name": "resources"}
    detail = "Codex requires an agent session for max_turns. Unset max_turns to run locally."
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/responses", json={"input": "task"})
        assert (response.status_code, response.json()["detail"]) == (422, detail)
        run = client.post("/run", json={"responses_create_params": {"input": "task"}})
        assert (run.status_code, run.json()["detail"]) == (422, detail)
    agent.server_client.post.assert_not_called()
    sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize("value", [0, -1, "2", 2.0])
def test_max_turns_is_a_positive_integer(value):
    with pytest.raises(ValidationError):
        CodexAgentConfig(name="codex", host="h", port=1, entrypoint="app.py", codex_version="0.144.4", max_turns=value)


@contextmanager
def responses_server(reply):
    """A Responses endpoint on 127.0.0.1 that streams ``reply(n)`` (a response object) to the n-th request."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            wire = "".join(synthesize_responses_sse(reply(len(requests)))).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()


def exec_command_reply(n: int) -> dict:
    """A completed response that runs one command, so Codex's turn goes on to another model call."""
    call = {"cmd": f"echo step {n}"}
    return {
        "id": f"resp_{n}",
        "object": "response",
        "created_at": n,
        "model": "policy",
        "status": "completed",
        "output": [
            {
                "id": f"fc_{n}",
                "type": "function_call",
                "call_id": f"call_{n}",
                "status": "completed",
                "name": "exec_command",
                "arguments": json.dumps(call),
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    }


@node
def test_the_cap_refuses_the_call_past_max_turns_without_sending_it(tmp_path):
    driver = """
const [launcher, baseUrl, attempts, record] = process.argv.slice(1);
const { callCap, rateLimitProxy } = await import(launcher);
const cap = callCap(2, record);
const server = await rateLimitProxy(baseUrl, "invocation", attempts, { timeoutMs: 10000, cap });
console.log(`http://127.0.0.1:${server.address().port}`);
process.stdin.on("end", () => process.exit(0)).resume();
"""
    record = tmp_path / RUN_STOP_RECORD_FILE
    attempts = tmp_path / "attempts.jsonl"
    with responses_server(exec_command_reply) as (upstream, requests):
        process = subprocess.Popen(
            ["node", "--input-type=module", "-e", driver, LAUNCHER.as_uri(), upstream, str(attempts), str(record)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            proxy = process.stdout.readline().strip()
            # Written when the cap is made, before any call.
            assert json.loads(record.read_text()) == {"reason": None, "calls": 0, "max_turns": 2}
            statuses, bodies = [], []
            for _ in range(4):
                try:
                    with urlopen(Request(f"{proxy}/responses", data=b'{"input":"task"}'), timeout=10) as response:
                        statuses.append(response.status)
                        response.read()
                except HTTPError as error:
                    statuses.append(error.code)
                    bodies.append(error.read().decode())
        finally:
            process.stdin.close()
            process.wait(timeout=10)
    assert statuses == [200, 200, 400, 400]
    assert bodies == [REFUSAL, REFUSAL]
    # Only the calls under the cap reached the model server, and only they are upstream attempts.
    assert len(requests) == 2
    assert [json.loads(line)["status"] for line in attempts.read_text().splitlines()] == [200, 200]
    assert json.loads(record.read_text()) == CAPPED
    assert not list(tmp_path.glob(f"{RUN_STOP_RECORD_FILE}.*"))


@node
@pytest.mark.parametrize("value", [0, -1, 1.5, "2"])
def test_the_cap_needs_a_positive_integer(value):
    script = "const { callCap } = await import(process.argv[1]); callCap(JSON.parse(process.argv[2]), '/nowhere');"
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script, LAUNCHER.as_uri(), json.dumps(value)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode != 0 and "max_turns must be a positive integer" in result.stderr


@node
def test_the_launcher_refuses_max_turns_without_the_forwarder(tmp_path):
    params = {"directory": str(tmp_path), "cwd": str(tmp_path), "env": {}, "command": ["true"], "max_turns": 2}
    (tmp_path / "input.json").write_text(json.dumps(params))
    result = subprocess.run(["node", str(LAUNCHER), str(tmp_path / "input.json")], capture_output=True, text=True)
    assert result.returncode != 0 and "max_turns needs model_base_url" in result.stderr


def pinned_runtime() -> Path:
    runtime = os.environ.get("NEMO_GYM_TEST_CODEX_RUNTIME")
    if not runtime:
        pytest.skip("Set NEMO_GYM_TEST_CODEX_RUNTIME to a Codex 0.144.4 runtime directory (install_codex_runtime.sh)")
    runtime = Path(runtime)
    version = subprocess.run(
        [runtime / "node/bin/node", runtime / "codex/node_modules/@openai/codex/bin/codex.js", "--version"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if version.stdout.strip() != "codex-cli 0.144.4":
        pytest.skip("This boundary check targets Codex 0.144.4")
    return runtime


def test_pinned_codex_stops_at_max_turns(tmp_path, setup):
    """The pinned Codex behind the real launcher, against a model that always runs a command: the model server gets
    exactly max_turns calls, Codex ends its turn on the cap's 400 without a retry and exits 1, and the adapter reads
    the events it printed as a capped run."""
    runtime = pinned_runtime()
    agent, sandbox = setup
    home = tmp_path / "home/.codex"
    home.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    shutil.copyfile(LAUNCHER, tmp_path / LAUNCHER_FILE)
    with responses_server(exec_command_reply) as (upstream, requests):
        (home / "config.toml").write_text(toml_dumps(agent._build_config(upstream)))
        command = agent._build_command("-", str(work))
        command.remove("--ephemeral")
        command[0:1] = [str(runtime / "node/bin/node"), str(runtime / "codex/node_modules/@openai/codex/bin/codex.js")]
        params = {
            "directory": str(tmp_path),
            "command": command,
            "model_base_url": upstream,
            "invocation_id": "codex-smoke-a2",
            "timeout": 120,
            "cwd": str(work),
            "env": {"CODEX_HOME": str(home), "OPENAI_API_KEY": "unused"},  # pragma: allowlist secret
            "max_turns": 2,
        }
        (tmp_path / "input.json").write_text(json.dumps(params))
        run = subprocess.run(
            [str(runtime / "node/bin/node"), str(tmp_path / LAUNCHER_FILE), str(tmp_path / "input.json")],
            input="Run the steps.",
            env={"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home")},
            capture_output=True,
            text=True,
            timeout=180,
        )
    assert run.returncode == 1, run.stderr[-2000:]
    assert len(requests) == 2
    assert json.loads((tmp_path / RUN_STOP_RECORD_FILE).read_text()) == CAPPED
    events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    failed = [event for event in events if event["type"] == "turn.failed"]
    assert len(failed) == 1 and REFUSAL in failed[0]["error"]["message"]
    # What the adapter reads from those events: the two turns, incomplete, max_turns.
    agent.config.max_turns = 2
    result, _ = run_capped(agent, sandbox, events, record=CAPPED)
    assert result.status_code == 200, result.text
    body = result.json()
    assert (body["status"], body["error"], body["metadata"]["stop_reason"]) == ("incomplete", None, "max_turns")
    assert [item["type"] for item in body["output"]].count("function_call") == 2
