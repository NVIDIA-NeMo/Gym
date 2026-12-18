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
"""Run the staged OpenCode activation through the bash runner and supervisor, and export its SQLite store."""

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_gym.agents import HARNESS_RUNNER_FILE, HARNESS_RUNNER_SCRIPT, SUPERVISOR_SCRIPT
from nemo_gym.sandbox import SandboxAccess
from responses_api_agents.opencode_agent.app import REPROMPT_SCRIPT
from responses_api_agents.opencode_agent.sandbox import OpenCodeSandboxSession
from responses_api_agents.opencode_agent.snapshot import snapshot


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision required")
PRIVATE_KEYS = ("HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME")


class LocalSandbox:
    """File transfer onto this machine, where the staged runner then executes."""

    async def upload(self, source, destination):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


async def stage(
    tmp_path: Path,
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    sandbox_access: SandboxAccess | None = None,
    **options,
) -> list[str]:
    """Stage an activation with the adapter, then return its argv with the runner it uploaded at seed time."""
    shutil.copyfile(HARNESS_RUNNER_SCRIPT, tmp_path / HARNESS_RUNNER_FILE)
    state = SimpleNamespace(
        request=SimpleNamespace(sandbox_access=sandbox_access),
        session=SimpleNamespace(sandbox=LocalSandbox(), session_dir=str(tmp_path)),
        persistent_directory=str(tmp_path),
        is_continuation=False,
    )
    payload = {
        "instructions": "",
        "cwd": str(tmp_path),
        "command": command,
        "prompt": "task input",
        "env": {key: str(tmp_path / "private" / key) for key in PRIVATE_KEYS} | (env or {}),
    } | options
    return (await OpenCodeSandboxSession.stage_activation(state, payload)).argv


def lent_sandbox(tmp_path: Path, env: dict[str, str]) -> SandboxAccess:
    """Access to a lent sandbox whose owner states ``env`` for the harness."""
    connection = {"kind": "direct", "provider_config_ref": "sandbox", "descriptor": {}}
    return SandboxAccess(connection=connection, workdir=str(tmp_path), env=env)


# Generous enough for a loaded runner to start the harness chain; a test that needs the deadline fires it on
# purpose through the expire file after the harness is ready, rather than racing the harness start.
SUPERVISOR_TIMEOUT_SECONDS = 60
CLEANUP_TIMEOUT_SECONDS = 5


def wait_for(path):
    deadline = time.monotonic() + 30
    while not path.exists():
        if time.monotonic() > deadline:
            raise AssertionError(f"{path} never appeared")
        time.sleep(0.01)


def supervise(tmp_path: Path, argv: list[str], *, timeout: float = SUPERVISOR_TIMEOUT_SECONDS) -> subprocess.Popen:
    return subprocess.Popen(
        ["bash", str(SUPERVISOR_SCRIPT), "--timeout", str(timeout), "--cleanup-timeout", str(CLEANUP_TIMEOUT_SECONDS)]
        + ["--receipt", str(tmp_path / "cleanup.json"), "--stop-file", str(tmp_path / "stop.request")]
        + ["--expire-file", str(tmp_path / "expire.request"), "--", *argv],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def result(tmp_path, process):
    try:
        stdout, stderr = process.communicate(timeout=SUPERVISOR_TIMEOUT_SECONDS)
        assert process.returncode == 0, (stdout, stderr)
        return json.loads((tmp_path / "cleanup.json").read_text())
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def stop(tmp_path, process):
    """Stop a supervisor whose test failed before reading its result, so it cannot outlive the test."""
    if process is None or process.poll() is not None:
        return
    (tmp_path / "stop.request").touch()
    try:
        process.wait(timeout=CLEANUP_TIMEOUT_SECONDS + 10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


async def test_runner_records_task_directories_before_private_overrides(tmp_path):
    task_home = tmp_path / 'task "home" \\ dir'
    (tmp_path / "task-environment.ready").write_text("ready\n")
    argv = await stage(
        tmp_path,
        ["bash", "-c", 'cat; printf "|%s|%s|%s" "$HOME" "$HARNESS_INHERITED" "$HARNESS_OVERRIDE"'],
        env={"HARNESS_OVERRIDE": "new"},
    )
    inherited = {key: value for key, value in os.environ.items() if not key.startswith("XDG_")}
    env = inherited | {
        "HOME": f"{task_home}/",
        "XDG_CONFIG_HOME": "/task/config",
        "XDG_CACHE_HOME": "",
        "HARNESS_INHERITED": "kept",
        "HARNESS_OVERRIDE": "old",
    }
    completed = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr
    private = tmp_path / "private"
    assert (tmp_path / "stdout.jsonl").read_text() == f"task input|{private / 'HOME'}|kept|new"
    assert json.loads((tmp_path / "task-env.json").read_text()) == {
        "HOME": f"{task_home}/",
        "XDG_DATA_HOME": f"{task_home}/.local/share",
        "XDG_CONFIG_HOME": "/task/config",
        "XDG_CACHE_HOME": f"{task_home}/.cache",
        "XDG_STATE_HOME": f"{task_home}/.local/state",
    }
    # Never accept a receipt left by an earlier invocation.
    assert not (tmp_path / "task-environment.ready").exists()
    assert all((private / key).is_dir() for key in PRIVATE_KEYS)
    assert set(json.loads((tmp_path / "runtime.json").read_text())) == {"hostname", "pid"}


async def test_sandbox_access_env_reaches_opencode(tmp_path):
    access = lent_sandbox(
        tmp_path,
        {
            "TASK_API_TOKEN": "task value",
            "LANG": "C",
            "PATH": f"/task-bin:{os.environ['PATH']}",
            "HOME": "/task-home",
            "XDG_CONFIG_HOME": "/task-config",
        },
    )
    names = ("HOME", "TASK_API_TOKEN", "LANG", "PATH")
    report = "".join(f'printf "%s|" "${{{name}-unset}}"; ' for name in names)
    argv = await stage(tmp_path, ["bash", "-c", report], sandbox_access=access, path_prefix=["/opt/tools/bin"])
    # Staging puts the PATH prefix before a copy of the entry, so the session's request keeps the owner's value.
    assert access.env["PATH"] == f"/task-bin:{os.environ['PATH']}"
    # The sandbox's own environment.
    env = {key: value for key, value in os.environ.items() if key not in access.env and not key.startswith("XDG_")}
    env |= {"HOME": "/sandbox-home", "LANG": "C.UTF-8", "PATH": os.environ["PATH"]}
    completed = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr
    # OpenCode keeps its private HOME and the configured PATH prefix; an entry replaces the sandbox's value of the
    # same name.
    private_home = tmp_path / "private" / "HOME"
    path = f"/opt/tools/bin:/task-bin:{os.environ['PATH']}"
    assert (tmp_path / "stdout.jsonl").read_text() == f"{private_home}|task value|C|{path}|"
    # Tool shells get the task's directories, which the entries name.
    assert json.loads((tmp_path / "task-env.json").read_text()) == {
        "HOME": "/task-home",
        "XDG_DATA_HOME": "/task-home/.local/share",
        "XDG_CONFIG_HOME": "/task-config",
        "XDG_CACHE_HOME": "/task-home/.cache",
        "XDG_STATE_HOME": "/task-home/.local/state",
    }


@pytest.mark.parametrize("name", ["command", "cwd", "env", "stdout"])
async def test_sandbox_access_env_entry_named_like_a_runner_parameter_reaches_opencode_only(tmp_path, name):
    value = str(tmp_path / "elsewhere")
    access = lent_sandbox(tmp_path, {name: value})
    argv = await stage(tmp_path, ["bash", "-c", f'printf "%s|" "$PWD" "$HOME" "${name}"'], sandbox_access=access)
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr
    # The runner started the staged command in its working directory, with the private HOME and the staged output file.
    assert (tmp_path / "stdout.jsonl").read_text() == f"{tmp_path}|{tmp_path / 'private' / 'HOME'}|{value}|"


async def test_sandbox_access_env_pwd_entry_leaves_pwd_at_the_workdir(tmp_path):
    # printenv shows the variable as OpenCode receives it; a shell would set PWD again when it starts.
    argv = await stage(tmp_path, ["printenv", "PWD"], sandbox_access=lent_sandbox(tmp_path, {"PWD": "/nowhere"}))
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "stdout.jsonl").read_text() == f"{tmp_path}\n"


async def test_sandbox_access_env_task_only_path_reaches_opencode_and_not_the_setup(tmp_path):
    # The task's PATH holds neither the setup's rm and mkdir nor printenv, which is staged by its absolute path.
    access = lent_sandbox(tmp_path, {"PATH": "/task-tools/bin"})
    argv = await stage(tmp_path, [shutil.which("printenv"), "PATH"], sandbox_access=access)
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "stdout.jsonl").read_text() == "/task-tools/bin\n"


# Stands in for ``opencode serve``: prints its PATH and its parent's command line, then answers each POST with
# HTTP 200.
OPENCODE_SERVER = """
import http.server, os

class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()

print(os.environ["PATH"])
print(open(f"/proc/{os.getppid()}/cmdline").read().replace(chr(0), " "))
server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
print(f"opencode server listening on http://127.0.0.1:{server.server_address[1]}", flush=True)
server.serve_forever()
"""


@pytest.mark.skipif(sys.platform != "linux", reason="/proc is required")
async def test_sandbox_access_env_task_only_path_reaches_opencode_serve_and_not_the_reprompt_script(tmp_path):
    opencode = tmp_path / "opencode"
    opencode.write_text(f"#!{sys.executable}{OPENCODE_SERVER}")
    opencode.chmod(0o755)
    # The task's PATH holds neither bash nor the script's own tools, such as seq, sleep and base64.
    access = lent_sandbox(tmp_path, {"PATH": "/task-tools/bin"})
    command = ["bash", str(REPROMPT_SCRIPT), str(opencode), "ses_1", str(tmp_path / "reprompt.json")]
    argv = await stage(tmp_path, command, sandbox_access=access, reprompt={})
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    # Exit status 0: the script found its tools, saw the server start and got HTTP 200 for the reprompt request.
    log = tmp_path / "stderr.log"
    assert completed.returncode == 0, (completed.stderr, log.read_text() if log.exists() else None)
    server_path, script_command = (tmp_path / "reprompt-server.log").read_text().splitlines()[:2]
    assert server_path == "/task-tools/bin"
    # The script runs for the whole turn, and every process in the sandbox can read its command line.
    assert script_command.startswith(" ".join(command)) and "/task-tools/bin" not in script_command


async def test_sandbox_access_env_entries_keep_a_failed_setup_from_starting_opencode(tmp_path):
    # The setup cannot record the task's directories in a folder.
    (tmp_path / "task-env.json").mkdir()
    access = lent_sandbox(tmp_path, {"HOME": "/task-home"})
    argv = await stage(tmp_path, ["true"], sandbox_access=access, path_prefix=["/opt/tools/bin"])
    assert subprocess.run(argv, capture_output=True, text=True, timeout=10).returncode == 125


async def test_unset_home_falls_back_to_the_account_home(tmp_path):
    argv = await stage(tmp_path, ["true"])
    env = {key: value for key, value in os.environ.items() if key != "HOME" and not key.startswith("XDG_")}
    completed = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=10)
    assert completed.returncode == 0, completed.stderr
    home = os.path.expanduser("~")
    assert json.loads((tmp_path / "task-env.json").read_text())["XDG_STATE_HOME"] == f"{home}/.local/state"


@linux_only
@pytest.mark.parametrize("ending", ["natural", "timeout", "cancel"])
async def test_task_descendants_survive_until_owner_teardown(tmp_path, ending):
    process = None
    try:
        # A completed tool leaves its detached service adopted before close.
        tool = (
            "import pathlib,subprocess,sys; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],"
            "start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
            "pathlib.Path('child.pid').write_text(str(p.pid))"
        )
        code = (
            "import subprocess,sys,time,pathlib; "
            f"subprocess.run([sys.executable,'-c',{tool!r}],check=True); "
            "pathlib.Path('ready').touch(); " + ("time.sleep(60)" if ending != "natural" else "pass")
        )
        process = supervise(tmp_path, await stage(tmp_path, [sys.executable, "-c", code]))
        if ending != "natural":
            wait_for(tmp_path / "ready")
            (tmp_path / ("stop.request" if ending == "cancel" else "expire.request")).touch()
        summary = result(tmp_path, process)
        assert summary["cleanup_confirmed"] is True
        assert summary["timed_out"] is (ending == "timeout")
        assert set(summary) == {"return_code", "timed_out", "cleanup_confirmed", "error", "stopped"}
        assert summary["stopped"] is (ending == "cancel")
        pid = int((tmp_path / "child.pid").read_text())
        assert Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    finally:
        stop(tmp_path, process)
        if (tmp_path / "child.pid").exists():
            try:
                os.kill(int((tmp_path / "child.pid").read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


@linux_only
async def test_cli_failure_is_reported_in_the_receipt(tmp_path):
    summary = result(
        tmp_path, supervise(tmp_path, await stage(tmp_path, [sys.executable, "-c", "raise SystemExit(3)"]))
    )
    assert summary["cleanup_confirmed"] is True
    assert summary["return_code"] == 3


@linux_only
async def test_stop_marker_fences_launch_without_inventing_worker_identity(tmp_path):
    (tmp_path / "stop.request").touch()
    argv = await stage(tmp_path, [sys.executable, "-c", "open('unexpected', 'w').close()"])
    summary = result(tmp_path, supervise(tmp_path, argv))
    assert summary["cleanup_confirmed"] is True
    assert summary["return_code"] is None
    assert not (tmp_path / "runtime.json").exists()
    assert not (tmp_path / "unexpected").exists()


def session_store(database: Path) -> sqlite3.Connection:
    database.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(database)
    con.execute("pragma journal_mode=wal")
    con.executescript("""
        create table session(id text, parent_id text, time_created integer);
        create table message(id text, session_id text, data text, time_created integer);
        create table part(id text, message_id text, session_id text, data text, time_created integer);
        insert into session values('root', null, 0), ('child', 'root', 1);
    """)
    for index, session_id in enumerate(("root", "child")):
        con.execute(
            "insert into message values(?, ?, ?, ?)",
            (str(index), session_id, json.dumps({"role": "assistant", "tokens": {"input": index + 1}}), index),
        )
        con.execute(
            "insert into part values(?, ?, ?, ?, ?)",
            (str(index), str(index), session_id, json.dumps({"type": "text", "text": session_id}), index),
        )
    con.commit()
    return con


@pytest.mark.parametrize(
    "copied", [("opencode.db", "opencode.db-wal"), ("opencode.db", "opencode.db-wal", "opencode.db-shm")]
)
def test_snapshot_of_a_copied_store_keeps_root_output_and_child_usage(tmp_path, copied):
    sandbox = tmp_path / "sandbox"
    con = session_store(sandbox / "opencode.db")
    # The CLI was stopped without a checkpoint: its latest messages are only in the write-ahead log.
    assert (sandbox / "opencode.db-wal").stat().st_size > 0
    local = tmp_path / "local"
    local.mkdir()
    for name in copied:
        shutil.copyfile(sandbox / name, local / name)
    con.close()
    snapshot(local / "opencode.db", local, harness_session_id=None, previous_message_ids=[])
    export = json.loads((local / "export.json").read_text())
    assert export["session_id"] == "root"
    assert export["message_ids"] == export["activation_message_ids"] == ["0", "1"]
    assert len(export["messages"]) == 1
    assert export["messages"][0]["parts"][0]["text"] == "root"
    assert [info["tokens"]["input"] for info in export["usage_messages"]] == [1, 2]
    with sqlite3.connect(local / "observations.db") as copy:
        assert copy.execute("select count(*) from session").fetchone()[0] == 2


def test_failed_observation_copy_keeps_the_export(tmp_path):
    con = session_store(tmp_path / "opencode.db")
    (tmp_path / "observations.db").mkdir()  # SQLite cannot open the destination
    snapshot(tmp_path / "opencode.db", tmp_path, harness_session_id=None, previous_message_ids=[])
    con.close()
    assert json.loads((tmp_path / "export.json").read_text())["session_id"] == "root"
