# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The tool host's command line, as the Resources Server runs it in a tool sidecar: serve, probe and finish."""

import http.server
import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import uvicorn
from fastapi.testclient import TestClient

from nemo_gym.environment import tool_sidecar_host
from tests.unit_tests.environment.fixtures.tool_server.app import LedgerConfig


class _ToolHostStandIn(http.server.ThreadingHTTPServer):
    """Local stand-in for the HTTP readiness route."""

    ready_status = 200


class _Handler(http.server.BaseHTTPRequestHandler):
    server: _ToolHostStandIn

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.send_response(self.server.ready_status if self.path == tool_sidecar_host.READY_PATH else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture
def stand_in() -> Iterator[_ToolHostStandIn]:
    server = _ToolHostStandIn(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _port(server: _ToolHostStandIn) -> str:
    return str(server.server_address[1])


def _closed_port() -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return str(probe.getsockname()[1])


def test_the_probe_passes_only_once_the_tool_host_answers_ready(stand_in: _ToolHostStandIn, tmp_path: Path) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"resources_session_id": "one"}))
    args = ["tool_sidecar_host.py", "--ready", _port(stand_in), str(spec), "one"]
    assert tool_sidecar_host.main(args) == 0
    assert tool_sidecar_host.main([*args[:-1], "two"]) == 65
    stand_in.ready_status = 503
    assert tool_sidecar_host.main(args) == 1
    args[2] = _closed_port()
    assert tool_sidecar_host.main(args) == 1
    (tmp_path / "finish").touch()
    assert tool_sidecar_host.main(args) == 65


def test_finish_after_host_exit_reuses_the_snapshot_only_for_its_session(tmp_path: Path) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"resources_session_id": "one"}))
    snapshot = tmp_path / "state.json"
    snapshot.write_text(json.dumps({"resources_session_id": "one", "state": {"total": 12}}))
    args = ["tool_sidecar_host.py", "--finish", str(spec)]

    with pytest.raises(ValueError, match="different resources session"):
        tool_sidecar_host.main([*args, "two"])
    assert tool_sidecar_host.main([*args, "one"]) == 0
    assert json.loads(snapshot.read_text()) == {"resources_session_id": "one", "state": {"total": 12}}


@pytest.fixture
def recorded_host(tmp_path: Path) -> Iterator[tuple[Path, subprocess.Popen[bytes]]]:
    if not hasattr(os, "pidfd_open"):
        pytest.skip("the tool host runs on Linux with pidfds")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"resources_session_id": "one"}))
    # A disposable host that exits on SIGTERM without publishing a snapshot.
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(spec)]) as process:
        (tmp_path / "tool.pid").write_text(str(process.pid))
        try:
            yield spec, process
        finally:
            process.kill()


def test_finish_timeout_never_acknowledges_unpublished_state(
    recorded_host: tuple[Path, subprocess.Popen[bytes]], monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, process = recorded_host
    # Stop the host so the real pidfd cannot become readable before this bounded poll.
    os.kill(process.pid, signal.SIGSTOP)
    os.waitpid(process.pid, os.WUNTRACED)
    real_poll = select.poll()
    immediate_poll = Mock(wraps=real_poll)
    immediate_poll.poll.side_effect = lambda _timeout: real_poll.poll(0)
    with monkeypatch.context() as m:
        m.setattr(select, "poll", lambda: immediate_poll)
        with pytest.raises(TimeoutError, match="waiting for the tool host"):
            tool_sidecar_host.finish(str(spec), "one")
    assert process.poll() is None
    assert not (spec.parent / "state.json").exists()

    os.kill(process.pid, signal.SIGCONT)
    assert process.wait(timeout=10) == -signal.SIGTERM
    with pytest.raises(ProcessLookupError):
        tool_sidecar_host.finish(str(spec), "one")


def test_finish_refuses_an_exited_host_that_published_no_snapshot(
    recorded_host: tuple[Path, subprocess.Popen[bytes]],
) -> None:
    spec, process = recorded_host
    with pytest.raises(RuntimeError, match="without publishing its final state"):
        tool_sidecar_host.finish(str(spec), "one")
    assert process.wait(timeout=10) == -signal.SIGTERM
    assert not (spec.parent / "state.json").exists()


@pytest.mark.parametrize("published", [False, True])
def test_finish_never_signals_a_different_process_at_the_recorded_pid(
    recorded_host: tuple[Path, subprocess.Popen[bytes]], monkeypatch: pytest.MonkeyPatch, published: bool
) -> None:
    spec, process = recorded_host
    other = spec.with_name("other.json")
    other.write_bytes(spec.read_bytes())
    snapshot = spec.parent / "state.json"
    pidfd_open = os.pidfd_open

    def pin(pid: int) -> int:
        if published:
            snapshot.write_text('{"resources_session_id":"one","state":{"total":12}}')
        return pidfd_open(pid)

    monkeypatch.setattr(os, "pidfd_open", pin)
    if published:
        assert tool_sidecar_host.finish(str(other), "one") == 0
    else:
        with pytest.raises(RuntimeError, match="process is no longer running"):
            tool_sidecar_host.finish(str(other), "one")
    assert process.poll() is None
    assert not (spec.parent / "finish").exists()


@pytest.mark.parametrize(
    ("operation", "published"),
    [("os.pidfd_open", True), ("signal.pidfd_send_signal", True), ("signal.pidfd_send_signal", False)],
)
def test_finish_that_races_with_host_exit_only_acknowledges_a_published_snapshot(
    recorded_host: tuple[Path, subprocess.Popen[bytes]],
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    published: bool,
) -> None:
    spec, _ = recorded_host
    snapshot = spec.parent / "state.json"

    def host_exited(*args: object) -> None:
        if published:
            snapshot.write_text('{"resources_session_id":"one","state":{"total":12}}')
        raise ProcessLookupError

    monkeypatch.setattr(operation, host_exited)
    if published:
        assert tool_sidecar_host.finish(str(spec), "one") == 0
        assert json.loads(snapshot.read_text())["state"] == {"total": 12}
    else:
        with pytest.raises(ProcessLookupError):
            tool_sidecar_host.finish(str(spec), "one")
        assert not snapshot.exists()


def test_serve_runs_the_spec_files_server_on_every_address(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    served: dict[str, Any] = {}

    def run(app: Any, **kwargs: Any) -> None:
        served.update(kwargs, app=app)

    monkeypatch.setattr(uvicorn, "run", run)
    config = LedgerConfig.model_validate(
        {"name": "ledger", "host": "127.0.0.1", "port": 9999, "entrypoint": "app.py"}
    ).model_dump(mode="json")
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "module": "tests.unit_tests.environment.fixtures.tool_server.app",
                "class": "LedgerResourcesServer",
                "config": config,
                "port": 8123,
                "resources_session_id": "session-1",
                "task_data": {"opening": "hi"},
            }
        )
    )

    assert tool_sidecar_host.main(["tool_sidecar_host.py", str(spec)]) == 0

    assert (served["host"], served["port"]) == ("0.0.0.0", 8123)
    with TestClient(served["app"]) as client:
        assert client.get(tool_sidecar_host.READY_PATH).json() == {"ready": True}
    assert not (tmp_path / "state.json").exists()
