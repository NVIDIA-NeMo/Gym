# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""With pin_task_date, the launcher's forwarder states the task's date where Codex states the sandbox clock's
(``<current_date>`` in the environment context of every model call): the date of the time the system text states ("It
is now <ISO 8601>"), in plain and gzip request bodies alike, and it forwards no body it cannot read."""

import base64
import gzip
import json
import shutil
import subprocess
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nemo_gym.agents import REQUEST_GZIP_SCRIPT
from responses_api_agents.codex_agent.app import _task_date
from responses_api_agents.codex_agent.sandbox import LAUNCHER_FILE
from responses_api_agents.codex_agent.tests.test_sandbox_launcher import upstream_server
from responses_api_agents.codex_agent.tests.test_sandbox_sessions import (
    close_body,
    seed,
    setup,  # noqa: F401
)


LAUNCHER = Path(__file__).parents[1] / LAUNCHER_FILE
SYSTEM = "You work at the company. It is now 2026-09-02T09:00:00Z; read times and states from the apps. Be brief."
NOW = datetime(2026, 11, 18, 23, 59, tzinfo=timezone.utc)
# Codex 0.144.4's environment context, as every model call carries it (the date from the sandbox's clock).
ENVIRONMENT = (
    "<environment_context>\n  <cwd>/app</cwd>\n  <shell>bash</shell>\n"
    "  <current_date>2026-11-18</current_date>\n  <timezone>Etc/UTC</timezone>\n</environment_context>"
)
# Text outside an environment context, which the forwarder leaves byte for byte, whatever it says.
NOTE = "A file says <current_date>2026-11-18</current_date>; the café opens at nine. " + "Work. " * 1024
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node is required for the Codex launcher")


@pytest.mark.parametrize(
    "system,date",
    [
        (SYSTEM, "2026-09-02"),
        # The task's own date at the time's offset (UTC is already Mar 15, and still Dec 31).
        ("It is now 2026-03-14T23:30:00-05:00; read times", "2026-03-14"),
        ("It is now 2027-01-01T00:00:00+14:00; read times", "2027-01-01"),
        ("It is now 2026-09-02.", "2026-09-02"),
        # No time stated, or none that parses: the activation's start.
        ("You work at the company.", "2026-11-18"),
        ("It is now mid-morning; read times", "2026-11-18"),
        ("It is now 2026-13-45T09:00:00Z; read times", "2026-11-18"),
    ],
)
def test_the_date_is_the_one_the_system_text_states(system, date):
    assert _task_date(system, NOW) == date


def request_body(environment: str = ENVIRONMENT) -> bytes:
    """A Responses request as Codex sends it: the environment context, then the task."""
    items = [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": environment}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": NOTE}]},
    ]
    return json.dumps({"model": "m", "input": items, "stream": True}, ensure_ascii=False).encode()


def launch(tmp_path: Path, body: bytes, *, headers: dict | None = None, task_date=None, gzip_enabled=False):
    """Run the launcher with a fake Codex that sends ``body`` once; return the launch and what the model server got."""
    requests = []
    launcher = shutil.copyfile(LAUNCHER, tmp_path / LAUNCHER.name)
    shutil.copyfile(REQUEST_GZIP_SCRIPT, tmp_path / REQUEST_GZIP_SCRIPT.name)

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            requests.append(
                (self.headers.get("Content-Encoding"), self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"done")

    fake = tmp_path / "fake_codex.mjs"
    fake.write_text(
        "const [flag, setting] = process.argv.slice(2);\n"
        "if (flag !== '-c') process.exit(2);\n"
        "const url = JSON.parse(setting.split('=').slice(1).join('='));\n"
        f"const body = Buffer.from({json.dumps(base64.b64encode(body).decode())}, 'base64');\n"
        f"const headers = {json.dumps(headers or {})};\n"
        "const response = await fetch(`${url}/responses`, { method: 'POST', body, headers });\n"
        "console.log(JSON.stringify({ status: response.status, result: await response.text() }));\n"
    )
    with upstream_server(Upstream) as upstream:
        params = {
            "directory": str(tmp_path),
            "cwd": str(tmp_path),
            "env": {},
            "command": [shutil.which("node"), str(fake)],
            "timeout": 5,
            "model_base_url": f"{upstream}/v1",
            "invocation_id": "launcher-invocation",
            "gzip_requests_enabled": gzip_enabled,
            **({"task_date": task_date} if task_date is not None else {}),
        }
        (tmp_path / "input.json").write_text(json.dumps(params))
        launched = subprocess.run(
            ["node", str(launcher), str(tmp_path / "input.json")], capture_output=True, text=True, timeout=15
        )
    return launched, requests


def attempts(tmp_path: Path) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / "model_attempts.jsonl").read_text().splitlines()]


@needs_node
@pytest.mark.parametrize(
    "codex_encoding,gzip_enabled,forwarded_encoding",
    [(None, False, None), (None, True, "gzip"), ("gzip", False, "gzip"), ("gzip", True, "gzip")],
    ids=["plain", "forwarder-gzip", "codex-gzip", "codex-and-forwarder-gzip"],
)
def test_every_request_states_the_task_date(tmp_path, codex_encoding, gzip_enabled, forwarded_encoding):
    body = request_body()
    sent = gzip.compress(body) if codex_encoding else body
    headers = {"content-encoding": codex_encoding} if codex_encoding else {}
    launched, requests = launch(tmp_path, sent, headers=headers, task_date="2026-09-02", gzip_enabled=gzip_enabled)
    assert launched.returncode == 0, launched.stderr
    assert json.loads(launched.stdout) == {"status": 200, "result": "done"}
    [(encoding, forwarded)] = requests
    assert encoding == forwarded_encoding
    stated = gzip.decompress(forwarded) if encoding else forwarded
    # Only the environment context's date changes: its time zone, the note's look-alike and every other byte stay.
    assert stated == request_body(ENVIRONMENT.replace("2026-11-18", "2026-09-02"))
    assert [attempt["status"] for attempt in attempts(tmp_path)] == [200]


@needs_node
def test_without_a_task_date_the_body_is_forwarded_as_codex_sent_it(tmp_path):
    launched, [(encoding, forwarded)] = launch(tmp_path, request_body())
    assert launched.returncode == 0, launched.stderr
    assert (encoding, forwarded) == (None, request_body())


@needs_node
@pytest.mark.parametrize(
    "headers,sent",
    [({"content-encoding": "br"}, b"\x1b\x00"), ({"content-encoding": "gzip"}, b"not gzip")],
    ids=["unknown-encoding", "broken-gzip"],
)
def test_a_body_the_forwarder_cannot_read_never_reaches_the_model(tmp_path, headers, sent):
    launched, requests = launch(tmp_path, sent, headers=headers, task_date="2026-09-02")
    assert launched.returncode == 0, launched.stderr
    assert json.loads(launched.stdout)["status"] == 400
    assert requests == []
    [attempt] = attempts(tmp_path)
    assert attempt["status"] is None and attempt["error"].startswith("task date not stated: ")


@needs_node
@pytest.mark.parametrize("task_date", ["Wed Sep 02 2026", "2026-9-2", 20260902])
def test_the_launcher_refuses_a_malformed_task_date_before_codex_starts(tmp_path, task_date):
    launched, requests = launch(tmp_path, request_body(), task_date=task_date)
    assert launched.returncode != 0
    assert "task_date must be a date as YYYY-MM-DD" in launched.stderr
    assert launched.stdout == "" and requests == []


@pytest.mark.parametrize("pinned", [False, True])
def test_the_session_hands_the_launcher_the_task_date_only_when_pinned(setup, pinned):
    agent, sandbox = setup
    agent.config.pin_task_date = pinned
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        body = {"input": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Fix the code"}]}
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json=body)
        assert result.status_code == 200, result.text
        payload = json.loads(sandbox.files[f"{sandbox.directory}/input.json"])
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()
    assert payload.get("task_date") == ("2026-09-02" if pinned else None)


def test_a_local_run_refuses_the_setting(setup):
    agent, sandbox = setup
    agent.config.pin_task_date = True
    agent.config.resources_server = {"type": "resources_servers", "name": "resources"}
    detail = "Codex states the task's date only in agent sessions. Set pin_task_date=false to run locally."
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/responses", json={"input": "task"})
        assert (response.status_code, response.json()["detail"]) == (422, detail)
        run = client.post("/run", json={"responses_create_params": {"input": "task"}})
        assert (run.status_code, run.json()["detail"]) == (422, detail)
    agent.server_client.post.assert_not_called()
    sandbox.exec.assert_not_awaited()
