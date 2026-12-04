# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tool host's command line, as the Resources Server runs it in a tool sidecar: serve, probe and finish."""

import http.server
import json
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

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
