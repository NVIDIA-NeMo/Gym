from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path


SPEC = {
    "files": [],
    "checks": [
        {
            "name": "browser form verification",
            "command": "node verify_form.cjs http://127.0.0.1:{form_app_port}/",
            "cwd": ".",
            "env": {"NODE_PATH": "{openclaw_node_path}:{benchmark_node_path}"},
            "timeout_seconds": 60,
            "shell": True,
            "expected_exit_code": 0,
            "stdout_contains": [],
            "stdout_not_contains": [],
            "stderr_contains": [],
            "stdout_matches": None,
            "stderr_matches": None,
            "expected_stdout": None,
            "expected_stdout_file": None,
            "expected_json": None,
            "expected_json_file": None,
        }
    ],
    "services": [
        {
            "name": "form_app",
            "command": "python3 serve.py",
            "cwd": ".",
            "env": {},
            "port": None,
            "port_env": "PORT",
            "url_template": "http://127.0.0.1:{port}",
            "ready_path": "/health",
            "ready_status": 200,
            "ready_contains": None,
            "ready_file": None,
            "startup_timeout_seconds": 20,
        }
    ],
}
WORKSPACE = Path(os.environ.get("WORKSPACE_DIR", "/app"))
TESTS = Path(os.environ.get("TESTS_DIR", Path(__file__).resolve().parent))
# Grader-owned copies of the files that the checks run or compare against. The task does not ask for
# changes to them, so a change fails test_check_files_unchanged, and the checks run on these copies.
# Keep them identical to the files in environment/.
CHECK_FILES = json.loads((TESTS / "check_files.json").read_text(encoding="utf-8"))


def _changed_check_files() -> list[str]:
    changed = []
    for name, text in CHECK_FILES.items():
        path = WORKSPACE / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != text.encode("utf-8"):
            changed.append(name)
    return changed


def restore_check_files() -> None:
    for name, text in CHECK_FILES.items():
        path = WORKSPACE / name
        if path.is_symlink():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


def expand(value: str) -> str:
    return re.sub(r"\{[a-zA-Z0-9_]*_port\}", "8000", value)


def test_required_files():
    for item in SPEC["files"]:
        path = WORKSPACE / item["path"]
        if item.get("exists", True):
            assert path.is_file(), f"missing required file: {item['path']}"
        if path.exists():
            text = path.read_text(encoding="utf-8")
            for needle in item.get("content_contains", []):
                assert needle in text, f"{item['path']} does not contain {needle!r}"
            for needle in item.get("content_not_contains", []):
                assert needle not in text, f"{item['path']} unexpectedly contains {needle!r}"


def test_original_execution_checks():
    restore_check_files()
    processes = []
    try:
        for service in SPEC["services"]:
            env = dict(os.environ, **service.get("env", {}), PORT="8000")
            processes.append(
                subprocess.Popen(
                    expand(service["command"]),
                    cwd=WORKSPACE / service.get("cwd", "."),
                    env=env,
                    shell=True,
                    start_new_session=True,
                )
            )
        if processes:
            deadline = time.time() + 20
            while time.time() < deadline:
                try:
                    urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1)
                    break
                except Exception:
                    time.sleep(0.2)
        for check in SPEC["checks"]:
            # Code under test runs inside each check; restore the copies before every check.
            restore_check_files()
            command = expand(check["command"])
            if command == "python3 -I -m clawbench.task_verifiers research":
                command = "python3 .shellbench_task_verifiers.py research"
            env = dict(os.environ, **{k: expand(v) for k, v in check.get("env", {}).items()})
            env["PYTHONPATH"] = str(WORKSPACE) + os.pathsep + env.get("PYTHONPATH", "")
            # Grade against the task's own checks only: ignore a pytest conftest.py, config, or
            # plugins the agent may have left in the workspace. Without this, a planted
            # /app/conftest.py (for example one whose pytest_sessionfinish sets the exit status to 0)
            # could make a pytest check report success while the code under test is still wrong.
            env["PYTEST_ADDOPTS"] = "-p no:cacheprovider -p no:randomly --noconftest " + env.get("PYTEST_ADDOPTS", "")
            env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
            result = subprocess.run(
                command,
                cwd=WORKSPACE / check.get("cwd", "."),
                env=env,
                shell=True,
                text=True,
                capture_output=True,
                timeout=check.get("timeout_seconds", 60),
            )
            changed = _changed_check_files()
            assert not changed, f"check files changed while {command} ran: {changed}"
            assert result.returncode == check.get("expected_exit_code", 0), (
                f"{command} failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
            for needle in check.get("stdout_contains", []):
                assert needle in result.stdout
            for needle in check.get("stdout_not_contains", []):
                assert needle not in result.stdout
            for needle in check.get("stderr_contains", []):
                assert needle in result.stderr
            if check.get("expected_stdout") is not None:
                assert result.stdout.strip() == check["expected_stdout"].strip()
            if check.get("expected_stdout_file"):
                expected = CHECK_FILES[check["expected_stdout_file"]]
                assert result.stdout.strip() == expected.strip(), (
                    f"{command} stdout mismatch\nexpected:\n{expected}\nactual:\n{result.stdout}"
                )
            if check.get("stdout_matches"):
                assert re.search(check["stdout_matches"], result.stdout, re.MULTILINE | re.DOTALL)
            if check.get("stderr_matches"):
                assert re.search(check["stderr_matches"], result.stderr, re.MULTILINE | re.DOTALL)
    finally:
        for process in processes:
            try:
                os.killpg(process.pid, 15)
                process.wait(timeout=3)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, 9)
