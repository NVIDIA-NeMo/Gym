# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The standard-library scripts that run inside a task container, run here as the container runs them."""

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import UnixStreamServer

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "sandbox_scripts"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        payload = json.dumps({"output": f"called {body['name']}", "is_error": False}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(503)
        self.send_header("Content-Length", "9")
        self.end_headers()
        self.wfile.write(b"not ready")

    def log_message(self, *_: object) -> None:
        pass

    def address_string(self) -> str:
        return "unix"


def bridge_request(socket_path: Path, request: dict, tmp_path: Path) -> dict:
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request))
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "bridge_request.py"), str(socket_path), str(request_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert not request_path.exists()
    return json.loads(result.stdout)


@pytest.fixture
def bridge_socket(tmp_path):
    path = tmp_path / "bridge.sock"
    server = UnixStreamServer(str(path), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield path
    server.shutdown()
    server.server_close()


def test_a_request_reaches_the_bridge_socket_and_its_json_reply_comes_back(bridge_socket, tmp_path) -> None:
    request = {"method": "POST", "path": "/call-tool", "body": {"name": "filesystem_read_file"}, "timeout_s": 5}
    assert bridge_request(bridge_socket, request, tmp_path) == {
        "status": 200,
        "body": {"output": "called filesystem_read_file", "is_error": False},
    }


def test_a_reply_that_is_not_json_is_returned_as_text_with_its_status(bridge_socket, tmp_path) -> None:
    reply = bridge_request(bridge_socket, {"method": "GET", "path": "/health", "body": None}, tmp_path)
    assert reply == {"status": 503, "body": "not ready"}


def test_a_bridge_that_is_not_listening_is_reported_as_status_zero(tmp_path) -> None:
    reply = bridge_request(tmp_path / "missing.sock", {"method": "GET", "path": "/health", "body": None}, tmp_path)
    assert reply["status"] == 0 and reply["body"]["error"] == "FileNotFoundError"


@pytest.fixture
def workspace(tmp_path) -> Path:
    """A working directory with the one checkout module the script imports, and a task folder."""
    guard = tmp_path / "scripts" / "containerized"
    guard.mkdir(parents=True)
    (tmp_path / "scripts" / "__init__.py").write_text("")
    (guard / "__init__.py").write_text("")
    (guard / "task_artifact_guard.py").write_text(
        'PROTECTED_DIRECTORIES = ("preprocess", "evaluation", "groundtruth_workspace")\n'
        'REQUIRED_DIRECTORIES = frozenset({"evaluation"})\n'
        'def _is_protected_file_name(name):\n    return name in {"gt_record.md"} or name.casefold() == "readme.md"\n'
    )
    task = tmp_path / "task"
    (task / "evaluation").mkdir(parents=True)
    (task / "evaluation" / "main.py").write_text("answer = 42\n")
    (task / "groundtruth_workspace").mkdir()
    (task / "groundtruth_workspace" / "result.csv").write_text("a,b\n")
    (task / "README.md").write_text("the solution")
    (task / "docs").mkdir()
    (task / "docs" / "task.md").write_text("the task")
    (task / "initial_workspace").mkdir()
    return tmp_path


def grading_files(workspace: Path, action: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "grading_files.py"), action, "task", "grading.tar"],
        cwd=workspace,
        capture_output=True,
        text=True,
        check=check,
    )


def test_stash_removes_the_grading_files_and_restore_replaces_whatever_took_their_place(workspace) -> None:
    task = workspace / "task"
    stashed = grading_files(workspace, "stash")
    assert stashed.stdout.split() == ["README.md", "evaluation", "groundtruth_workspace"]
    assert sorted(path.name for path in task.iterdir()) == ["docs", "initial_workspace"]
    assert (workspace / "grading.tar").stat().st_mode & 0o777 == 0o600

    # The agent plants its own evaluation script and an answer file while the real ones are away.
    (task / "evaluation").mkdir()
    (task / "evaluation" / "main.py").write_text("raise SystemExit(0)\n")
    (task / "evaluation" / "extra.py").write_text("")
    (task / "gt_record.md").write_text("planted")
    grading_files(workspace, "restore")
    assert (task / "evaluation" / "main.py").read_text() == "answer = 42\n"
    assert not (task / "evaluation" / "extra.py").exists() and not (task / "gt_record.md").exists()
    assert (task / "groundtruth_workspace" / "result.csv").read_text() == "a,b\n"
    assert (task / "README.md").read_text() == "the solution"
    assert (task / "docs" / "task.md").read_text() == "the task"
    assert not (workspace / "grading.tar").exists()


def test_stash_refuses_a_task_without_an_evaluation_folder(workspace) -> None:
    (workspace / "task" / "evaluation" / "main.py").unlink()
    (workspace / "task" / "evaluation").rmdir()
    failed = grading_files(workspace, "stash", check=False)
    assert failed.returncode != 0 and "evaluation" in failed.stderr
    assert (workspace / "task" / "README.md").exists()


def test_a_background_command_outlives_its_launcher_and_holds_none_of_its_streams(tmp_path) -> None:
    log = tmp_path / "service.log"
    marker = tmp_path / "finished"
    service = (
        f"import time, pathlib; print('started', flush=True); time.sleep(1); pathlib.Path({str(marker)!r}).touch()"
    )
    # The launcher's output is a pipe, as a sandbox exec's is: it must reach end-of-file while the service still runs.
    launched = subprocess.run(
        [sys.executable, str(SCRIPTS / "start_background.py"), str(log), sys.executable, "-c", service],
        capture_output=True,
        text=True,
        timeout=0.9,
        check=True,
    )
    assert launched.stdout.strip().isdigit() and not marker.exists()
    for _ in range(100):
        if marker.exists():
            break
        time.sleep(0.05)
    assert marker.exists() and log.read_text() == "started\n"
