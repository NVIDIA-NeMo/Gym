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
"""The steps ``TaskSandbox`` runs in a task container, against a sandbox that records them."""

import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from nemo_gym.sandbox import SandboxExecResult
from resources_servers.toolathlon_verified import sandbox as sandbox_module
from resources_servers.toolathlon_verified.sandbox import (
    BRIDGE_SOCKET,
    EVAL_RESULT,
    SCRIPTS_DIR,
    TRAJECTORY_LOG,
    TaskSandbox,
    TaskSandboxError,
    sandbox_script_files,
    task_sandbox_spec,
)


OK = SandboxExecResult(stdout="", stderr="", return_code=0)


class RecordingSandbox:
    """Keeps uploaded files by remote path and answers each command from the first matching rule."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.commands: list[str] = []
        self.options: list[dict[str, Any]] = []
        self.rules: list[tuple[str, Any]] = []
        self.bridge_replies: list[dict[str, Any]] = []
        self.bridge_requests: list[dict[str, Any]] = []

    def on(self, fragment: str, result: Any) -> None:
        self.rules.insert(0, (fragment, result))

    async def exec(self, command: str, **options: Any) -> SandboxExecResult:
        self.commands.append(command)
        self.options.append(options)
        if "bridge_request.py" in command:
            request_path = shlex.split(command)[-1]
            self.bridge_requests.append(json.loads(self.files.pop(request_path)))
            return SandboxExecResult(stdout=json.dumps(self.bridge_replies.pop(0)), stderr="", return_code=0)
        for fragment, result in self.rules:
            if fragment in command:
                return result(command) if callable(result) else result
        return OK

    async def upload(self, local_path: Path, remote_path: str) -> None:
        self.files[remote_path] = Path(local_path).read_bytes()

    async def download(self, remote_path: str, local_path: Path) -> None:
        Path(local_path).write_bytes(self.files[remote_path])


@pytest.fixture
def box(tmp_path, monkeypatch) -> TaskSandbox:
    monkeypatch.setattr(sandbox_module, "POLL_INTERVAL_S", 0)
    return TaskSandbox(sandbox=RecordingSandbox(), task="tidy-desk", scratch=tmp_path)


def remote_bundle(command: str) -> str:
    arguments = shlex.split(command.split(" > ")[0])
    return arguments[arguments.index("--bundle_file") + 1]


@pytest.mark.asyncio
async def test_preprocess_runs_the_checkouts_script_and_keeps_the_bundle_only_on_the_host(box: TaskSandbox) -> None:
    sandbox = box.sandbox

    def preprocess(command: str) -> SandboxExecResult:
        sandbox.files[remote_bundle(command)] = b'{"task_dir": "finalpool/tidy-desk"}'
        return OK

    sandbox.on("scripts.decoupled.container_preprocess", preprocess)
    await box.preprocess(max_steps=100, timeout_s=60)
    command = sandbox.commands[0]
    assert "--task_dir finalpool/tidy-desk" in command and "--max_steps_under_single_turn_mode 100" in command
    assert sandbox.options[0]["cwd"] == "/workspace"
    assert json.loads(box.bundle.read_text()) == {"task_dir": "finalpool/tidy-desk"}
    assert box.bundle.stat().st_mode & 0o777 == 0o600
    assert sandbox.commands[-1] == f"rm -f {remote_bundle(command)}"


@pytest.mark.asyncio
async def test_a_failed_preprocess_reports_its_exit_code_and_log_tail(box: TaskSandbox) -> None:
    box.sandbox.on(
        "scripts.decoupled.container_preprocess",
        SandboxExecResult(stdout="PreProcess command failed! returncode: 1", stderr="", return_code=1),
    )
    with pytest.raises(TaskSandboxError) as failed:
        await box.preprocess(max_steps=100, timeout_s=60)
    assert failed.value.kind == "preprocess_failed"
    assert "exit 1" in failed.value.detail and "PreProcess command failed" in failed.value.detail
    assert box.bundle is None


@pytest.mark.asyncio
async def test_a_step_the_sandbox_could_not_run_reports_the_sandbox_error(box: TaskSandbox) -> None:
    box.sandbox.on("tar -xf", SandboxExecResult(stdout=None, stderr="timed out", return_code=-1, error_type="timeout"))
    archive = box.scratch / "archive.tar"
    archive.write_bytes(b"tar")
    with pytest.raises(TaskSandboxError) as failed:
        await box.copy_checkout(archive, archive, timeout_s=60)
    assert failed.value.kind == "sandbox_setup_failed" and "timeout" in failed.value.detail


@pytest.mark.asyncio
async def test_copying_the_checkout_replaces_the_images_own_copy_of_the_task(box: TaskSandbox) -> None:
    archive = box.scratch / "archive.tar"
    archive.write_bytes(b"tar")
    await box.copy_checkout(archive, archive, timeout_s=60)
    command = box.sandbox.commands[0]
    assert "rm -rf /workspace/tasks/finalpool/tidy-desk" in command
    assert command.index("rm -rf /workspace/tasks") < command.index("tar -xf /tmp/toolathlon-task.tar")
    assert "rm -f /tmp/toolathlon-project.tar /tmp/toolathlon-task.tar" in command
    # The checkout's Notion schema replaces the image's only after the checkout's configs/ is in place.
    overlay = "cp configs/notion-mcp-patches/notion-openapi.json node_modules/@notionhq/notion-mcp-server/scripts/"
    assert command.index("tar -xf /tmp/toolathlon-project.tar") < command.index(overlay)


@pytest.mark.asyncio
async def test_grading_files_leave_the_container_and_return_only_for_the_evaluation(box: TaskSandbox) -> None:
    sandbox = box.sandbox

    def stash(command: str) -> SandboxExecResult:
        sandbox.files[shlex.split(command)[-1]] = b"grading archive"
        return OK

    sandbox.on("grading_files.py stash", stash)
    await box.stash_grading_files(timeout_s=60)
    assert box.grading_files.read_bytes() == b"grading archive"
    # The script imports a checkout module, so it runs with the checkout's interpreter, not the image's python3.
    stashed = next(command for command in sandbox.commands if "grading_files.py stash" in command)
    assert stashed.startswith(f"uv run python {SCRIPTS_DIR}/grading_files.py stash ")
    assert sandbox.commands[-1].startswith("rm -f /var/lib/nemo-gym-toolathlon/grading-")

    box.bundle = box.scratch / "bundle.json"
    box.bundle.write_text("{}")
    sandbox.files.clear()

    def evaluate(command: str) -> SandboxExecResult:
        assert sandbox.files[remote_bundle(command)] == b"{}"
        sandbox.files[EVAL_RESULT] = b'{"pass": false, "failure": "missing file"}'
        return SandboxExecResult(stdout="", stderr="", return_code=1)

    sandbox.on("scripts.decoupled.container_eval", evaluate)
    result = await box.evaluate({"status": "success", "messages": []}, agent_succeeded=True, timeout_s=60)
    assert result == {"pass": False, "failure": "missing file"}
    restore = next(command for command in sandbox.commands if " restore " in command)
    # The restore script is the host's copy, uploaded for this evaluation, not the one the agent could reach.
    assert shlex.split(restore)[:3] == ["uv", "run", "python"]
    script = shlex.split(restore.split(" && ")[0])[3]
    assert (
        script.startswith("/var/lib/nemo-gym-toolathlon/grading_files-")
        and script != f"{SCRIPTS_DIR}/grading_files.py"
    )
    clear = next(command for command in sandbox.commands if command.startswith("rm -rf"))
    evaluation = next(command for command in sandbox.commands if "container_eval" in command)
    # The agent cannot plant a trajectory or a result: both paths are cleared before the trusted copies arrive.
    assert clear == f"rm -rf {TRAJECTORY_LOG} {EVAL_RESULT}"
    assert sandbox.commands.index(restore) < sandbox.commands.index(clear) < sandbox.commands.index(evaluation)
    assert json.loads(sandbox.files[TRAJECTORY_LOG]) == {"status": "success", "messages": []}
    assert "--agent_exit_code 0" in evaluation and "--require_resolved_task_config" in evaluation


@pytest.mark.asyncio
async def test_the_evaluation_runs_the_hosts_copy_of_the_harness_code_and_task_folder(box: TaskSandbox) -> None:
    for name in ("project", "task", "code"):
        (box.scratch / f"{name}.tar").write_bytes(name.encode())
    await box.copy_checkout(
        box.scratch / "project.tar", box.scratch / "task.tar", code_archive=box.scratch / "code.tar", timeout_s=60
    )
    box.bundle, box.grading_files = box.scratch / "bundle.json", box.scratch / "grading.tar"
    box.bundle.write_text("{}")
    box.grading_files.write_bytes(b"grading")
    sandbox = box.sandbox
    uploaded: dict[str, bytes] = {}

    def restore(command: str) -> SandboxExecResult:
        uploaded.update(sandbox.files)
        return OK

    sandbox.on(" restore ", restore)
    sandbox.on("container_eval", lambda _: sandbox.files.__setitem__(EVAL_RESULT, b'{"pass": true}') or OK)
    assert await box.evaluate({"status": "success"}, agent_succeeded=True, timeout_s=60) == {"pass": True}
    command = next(command for command in sandbox.commands if " restore " in command)
    unpack_code, _, restore_task, _ = command.split(" && ")
    code = shlex.split(unpack_code)[2]
    assert unpack_code == f"tar -xf {code} -C /workspace" and uploaded[code] == b"code"
    script, action, task_path, grading, task = shlex.split(restore_task)[3:]
    assert (action, task_path) == ("restore", "/workspace/tasks/finalpool/tidy-desk")
    assert (uploaded[grading], uploaded[task]) == (b"grading", b"task")
    assert b"def restore_missing" in uploaded[script]
    evaluation = next(command for command in sandbox.commands if "container_eval" in command)
    assert sandbox.commands.index(command) < sandbox.commands.index(evaluation)


@pytest.mark.asyncio
async def test_an_evaluation_that_leaves_no_result_is_an_environment_failure(box: TaskSandbox) -> None:
    box.bundle = box.scratch / "bundle.json"
    box.bundle.write_text("{}")
    box.grading_files = box.scratch / "grading.tar"
    box.grading_files.write_bytes(b"x")
    box.sandbox.on("tail -c", SandboxExecResult(stdout="Traceback: evaluator crashed", stderr="", return_code=0))
    with pytest.raises(TaskSandboxError) as failed:
        await box.evaluate({"status": "success"}, agent_succeeded=True, timeout_s=60)
    assert failed.value.kind == "evaluation_failed" and "evaluator crashed" in failed.value.detail


@pytest.mark.asyncio
async def test_the_bridge_is_polled_until_ready_and_its_tools_are_listed(box: TaskSandbox) -> None:
    sandbox = box.sandbox
    box.bundle = box.scratch / "bundle.json"
    box.bundle.write_text("{}")
    sandbox.on("start_background.py", SandboxExecResult(stdout="4242\n", stderr="", return_code=0))
    sandbox.bridge_replies = [
        {"status": 0, "body": {"error": "FileNotFoundError"}},
        {"status": 503, "body": {"ready": False}},
        {"status": 200, "body": {"ready": True}},
        {"status": 200, "body": {"tools": [{"name": "filesystem_read_file"}]}},
    ]
    await box.start_bridge(timeout_s=60)
    assert box.tools == [{"name": "filesystem_read_file"}]
    launch = next(command for command in sandbox.commands if "start_background.py" in command)
    assert f"{SCRIPTS_DIR}/bridge.py" in launch and f"--socket {BRIDGE_SOCKET}" in launch
    assert sandbox.options[sandbox.commands.index(launch)]["preserve_background_services"] is True
    assert [request["path"] for request in sandbox.bridge_requests] == ["/health"] * 3 + ["/list-tools"]
    assert sandbox.commands.count("kill -0 4242") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "alive", "expected"),
    [
        (
            {"status": 500, "body": {"ready": False, "error": "ValueError: Only 1 servers connected"}},
            0,
            "Only 1 servers",
        ),
        ({"status": 0, "body": {"error": "FileNotFoundError"}}, 1, "the bridge exited"),
    ],
)
async def test_a_bridge_that_cannot_serve_the_tasks_tools_fails_at_once_with_its_log(
    box: TaskSandbox, reply, alive, expected
) -> None:
    sandbox = box.sandbox
    box.bundle = box.scratch / "bundle.json"
    box.bundle.write_text("{}")
    sandbox.on("start_background.py", SandboxExecResult(stdout="4242\n", stderr="", return_code=0))
    sandbox.on("kill -0", SandboxExecResult(stdout="", stderr="", return_code=alive))
    sandbox.on("tail -c", SandboxExecResult(stdout="github: 401 Bad credentials", stderr="", return_code=0))
    sandbox.bridge_replies = [reply]
    with pytest.raises(TaskSandboxError) as failed:
        await box.start_bridge(timeout_s=60)
    assert failed.value.kind == "tools_unavailable"
    assert expected in failed.value.detail and "401 Bad credentials" in failed.value.detail


@pytest.mark.asyncio
async def test_a_tool_call_returns_the_tools_output_and_whether_it_failed(box: TaskSandbox) -> None:
    box.sandbox.bridge_replies = [{"status": 200, "body": {"output": "42", "is_error": False}}]
    result = await box.call_tool("local_python_execute", {"code": "print(42)"}, timeout_s=30)
    assert (result.output, result.is_error) == ("42", False)
    request = box.sandbox.bridge_requests[0]
    assert request == {
        "method": "POST",
        "path": "/call-tool",
        "body": {"name": "local_python_execute", "arguments": {"code": "print(42)"}},
        "timeout_s": 30,
    }
    assert not list(box.scratch.glob("request-*"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply", [{"status": 0, "body": {"error": "ConnectionRefusedError"}}, {"status": 404, "body": {}}]
)
async def test_a_bridge_that_does_not_answer_a_tool_call_is_an_environment_failure(box: TaskSandbox, reply) -> None:
    box.sandbox.bridge_replies = [reply]
    with pytest.raises(TaskSandboxError) as failed:
        await box.call_tool("filesystem_read_file", {}, timeout_s=30)
    assert failed.value.kind == "sandbox_unreachable"


@pytest.mark.asyncio
async def test_every_command_in_the_container_runs_at_utc_offset_zero(box: TaskSandbox) -> None:
    sandbox = box.sandbox
    sandbox.on(
        "scripts.decoupled.container_preprocess",
        lambda command: sandbox.files.update({remote_bundle(command): b"{}"}) or OK,
    )
    sandbox.on("grading_files.py stash", lambda command: sandbox.files.update({shlex.split(command)[-1]: b"x"}) or OK)
    sandbox.on("start_background.py", SandboxExecResult(stdout="4242\n", stderr="", return_code=0))
    sandbox.on("container_eval", lambda command: sandbox.files.update({EVAL_RESULT: b'{"pass": true}'}) or OK)
    sandbox.bridge_replies = [
        {"status": 200, "body": {"ready": True}},
        {"status": 200, "body": {"tools": []}},
        {"status": 200, "body": {"output": "ok", "is_error": False}},
    ]
    await box.preprocess(max_steps=100, timeout_s=60)
    await box.stash_grading_files(timeout_s=60)
    await box.start_bridge(timeout_s=60)
    await box.call_tool("terminal_run_command", {"command": "date"}, timeout_s=30)
    await box.evaluate({"status": "success"}, agent_succeeded=True, timeout_s=60)
    # The launch time preprocess records and the time the evaluation reads it in must be the same zone, and
    # the upstream cloud-log checkers are only right when that zone has no offset from UTC.
    assert sandbox.commands and all(options["env"]["TZ"] == "Etc/GMT" for options in sandbox.options)


def test_the_container_time_zone_cannot_be_overridden_by_configuration() -> None:
    spec = task_sandbox_spec(
        image="task.sqsh", ttl_s=100, ready_timeout_s=10, env={"TZ": "America/Los_Angeles", "A": "b"}
    )
    assert spec.env == {"TZ": "Etc/GMT", "A": "b"}
    assert task_sandbox_spec(image="task.sqsh", ttl_s=100, ready_timeout_s=10).env == {"TZ": "Etc/GMT"}


def test_the_sandbox_spec_carries_the_scripts_and_keeps_the_container_alive() -> None:
    spec = task_sandbox_spec(image="task.sqsh", ttl_s=100, ready_timeout_s=10, metadata={"a": "b"})
    assert spec.image == "task.sqsh" and spec.workdir == "/workspace" and spec.metadata == {"a": "b"}
    assert spec.entrypoint == ["/bin/bash", "-c", "exec sleep infinity"]
    assert set(spec.files) == set(sandbox_script_files())
    assert f"{SCRIPTS_DIR}/bridge.py" in spec.files and "MCPServerManager" in spec.files[f"{SCRIPTS_DIR}/bridge.py"]
