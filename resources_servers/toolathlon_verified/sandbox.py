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
"""One Toolathlon task container per rollout, driven through the sandbox API.

The steps are those of the Toolathlon checkout's decoupled runner (``scripts/run_single_decoupled.sh``), with
a Gym agent in place of its host loop:

1. Copy the harness code, the account set and the task folder into ``/workspace``.
2. Run the checkout's preprocess, which builds the workspace, resets the task's external state and writes
   the task bundle.
3. Take the bundle and the task's grading files out of the container.
4. Start the tool bridge and wait until every MCP server of the task is connected.
5. Relay the agent's tool calls to the bridge.
6. Put the grading files and the bundle back, write the trajectory log and run the checkout's evaluation.

Every command reaches the container through ``exec``, so no port is opened and any sandbox provider that
runs the task image works.
"""

import asyncio
import json
import logging
import posixpath
import shlex
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any

from nemo_gym.sandbox import AsyncSandbox, SandboxExecResult, SandboxSpec
from resources_servers.toolathlon_verified.checkout import TASK_COLLECTION


LOGGER = logging.getLogger(__name__)

WORKSPACE = "/workspace"
SCRIPTS_DIR = "/opt/nemo-gym-toolathlon"
STATE_DIR = "/var/lib/nemo-gym-toolathlon"
BRIDGE_SOCKET = f"{STATE_DIR}/bridge.sock"
BRIDGE_LOG = f"{STATE_DIR}/bridge.log"
PREPROCESS_LOG = f"{STATE_DIR}/preprocess.log"
EVAL_LOG = f"{STATE_DIR}/eval.log"
# Where the checkout's own task config puts a rollout's files (dump_path ./dumps, direct_to_dumps).
TASK_ROOT = f"{WORKSPACE}/dumps"
AGENT_WORKSPACE = f"{TASK_ROOT}/workspace"
TRAJECTORY_LOG = f"{TASK_ROOT}/traj_log.json"
EVAL_RESULT = f"{TASK_ROOT}/eval_res.json"
SCRIPT_NAMES = ("bridge.py", "bridge_request.py", "grading_files.py", "list_server_tools.py", "start_background.py")
POLL_INTERVAL_S = 2.0
# The interpreter of the checkout's own environment, as its runners use. A script that imports the checkout's
# modules needs it: the image's bare python3 can be older than those modules support (3.10 in the upstream
# amd64 image, where the checkout's artifact guard needs 3.11).
CHECKOUT_PYTHON = ("uv", "run", "python")
# The checkout's harness needs a model endpoint in its environment to build its config, and never calls it.
HARNESS_ENV = {"TOOLATHLON_OPENAI_BASE_URL": "http://127.0.0.1:9/v1", "TOOLATHLON_OPENAI_API_KEY": "unused"}
# The harness records a task's launch time as a clock reading without a zone, and three evaluation scripts at
# the pinned commit (live-transactions, ab-testing, academic-warning) label that reading as UTC when they
# filter the task's cloud logs. In any other zone the filter misses the rollout's own log entries and a correct
# rollout is graded as a failure. So every command, the tool bridge and the MCP servers it starts run at UTC
# offset zero, as the upstream reference image does.
#
# The zone is named Etc/GMT, not UTC, on purpose. The image's /etc/localtime points at the Etc/UTC zone file,
# and a provider that gives the container the host's zone (enroot) mounts the host's zone file over that
# target. "UTC" then reads as the host's zone. Etc/GMT has the same offset and a zone file of its own.
CONTAINER_ENV = {"TZ": "Etc/GMT"}
# The checkout's containerized runner overlays its Notion API schema on the one the image's Notion MCP server
# ships, which changes that server's tool schemas.
NOTION_SCHEMA_PATCH = "configs/notion-mcp-patches/notion-openapi.json"
NOTION_SCHEMA = "node_modules/@notionhq/notion-mcp-server/scripts/notion-openapi.json"
# The harness's Google MCP servers read their OAuth files from the home directory.
SETUP_COMMAND = """
set -e
mkdir -p {state} {workspace}/tasks/{collection}
chmod 700 {state}
tar -xf {project} -C {workspace}
rm -rf {workspace}/tasks/{collection}/{task}
tar -xf {task_archive} -C {workspace}
rm -f {project} {task_archive}
cd {workspace}
if [ -f configs/gcp-oauth.keys.json ] && [ -f configs/google_credentials.json ]; then
  for dir in ~/.gmail-mcp ~/.calendar-mcp; do
    mkdir -p "$dir"
    cp configs/gcp-oauth.keys.json "$dir/"
    cp configs/google_credentials.json "$dir/credentials.json"
  done
fi
if [ -f {notion_patch} ] && [ -d "$(dirname {notion_schema})" ]; then
  cp {notion_patch} {notion_schema}
fi
"""


class TaskSandboxError(RuntimeError):
    """A step of the task container failed for a reason the policy did not cause.

    ``kind`` is the suffix of the row's ``failure_kind`` (``toolathlon_verified:<kind>``).
    """

    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


@dataclass
class ToolResult:
    output: str
    is_error: bool


@dataclass
class TaskSandbox:
    """The container of one rollout and what was taken out of it for grading."""

    sandbox: AsyncSandbox
    task: str
    scratch: Path
    bundle: Path | None = None
    grading_files: Path | None = None
    # The host's copies of the task folder and the harness code, which replace the container's before grading.
    task_archive: Path | None = None
    code_archive: Path | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=monotonic)

    def _fail(self, kind: str, step: str, result: SandboxExecResult) -> TaskSandboxError:
        output = ((result.stderr or "") + (result.stdout or ""))[-2000:]
        return TaskSandboxError(kind, f"{step}: {result.error_type or f'exit {result.return_code}'}: {output}")

    async def _exec(
        self, command: str, *, timeout_s: float, cwd: str = WORKSPACE, **options: Any
    ) -> SandboxExecResult:
        return await self.sandbox.exec(
            command, cwd=cwd, timeout_s=timeout_s, env=HARNESS_ENV | CONTAINER_ENV, **options
        )

    async def _checked(self, kind: str, step: str, command: str, *, timeout_s: float, cwd: str = WORKSPACE) -> str:
        result = await self._exec(command, timeout_s=timeout_s, cwd=cwd)
        if result.error_type or result.return_code != 0:
            raise self._fail(kind, step, result)
        return result.stdout or ""

    async def copy_checkout(
        self, project_archive: Path, task_archive: Path, *, timeout_s: float, code_archive: Path | None = None
    ) -> None:
        self.task_archive, self.code_archive = task_archive, code_archive
        remote_project, remote_task = "/tmp/toolathlon-project.tar", "/tmp/toolathlon-task.tar"
        await self.sandbox.upload(project_archive, remote_project)
        await self.sandbox.upload(task_archive, remote_task)
        command = SETUP_COMMAND.format(
            state=STATE_DIR,
            workspace=WORKSPACE,
            collection=TASK_COLLECTION,
            task=shlex.quote(self.task),
            project=remote_project,
            task_archive=remote_task,
            notion_patch=NOTION_SCHEMA_PATCH,
            notion_schema=NOTION_SCHEMA,
        )
        await self._checked("sandbox_setup_failed", "copy checkout", command, timeout_s=timeout_s, cwd="/")

    async def preprocess(self, *, max_steps: int, timeout_s: float) -> None:
        """Build the workspace and reset the task's external state; keep the bundle outside the container."""
        remote_bundle = f"{STATE_DIR}/bundle-{uuid.uuid4().hex}.json"
        command = shlex.join(
            [
                "uv",
                "run",
                "python",
                "-m",
                "scripts.decoupled.container_preprocess",
                "--eval_config",
                "scripts/formal_run_v0.json",
                "--task_dir",
                f"{TASK_COLLECTION}/{self.task}",
                "--max_steps_under_single_turn_mode",
                str(max_steps),
                "--model_short_name",
                "nemo-gym",
                "--provider",
                "unified",
                "--bundle_file",
                remote_bundle,
                "--debug",
            ]
        )
        await self._checked(
            "preprocess_failed",
            "preprocess",
            f"{command} > {PREPROCESS_LOG} 2>&1 || {{ tail -c 4000 {PREPROCESS_LOG}; exit 1; }}",
            timeout_s=timeout_s,
        )
        self.bundle = self.scratch / "bundle.json"
        await self.sandbox.download(remote_bundle, self.bundle)
        self.bundle.chmod(0o600)
        await self._checked("sandbox_setup_failed", "remove bundle", f"rm -f {remote_bundle}", timeout_s=60)

    async def stash_grading_files(self, *, timeout_s: float) -> None:
        remote_archive = f"{STATE_DIR}/grading-{uuid.uuid4().hex}.tar"
        task_path = f"{WORKSPACE}/tasks/{TASK_COLLECTION}/{self.task}"
        await self._checked(
            "sandbox_setup_failed",
            "stash grading files",
            shlex.join([*CHECKOUT_PYTHON, f"{SCRIPTS_DIR}/grading_files.py", "stash", task_path, remote_archive]),
            timeout_s=timeout_s,
        )
        self.grading_files = self.scratch / "grading.tar"
        await self.sandbox.download(remote_archive, self.grading_files)
        self.grading_files.chmod(0o600)
        await self._checked("sandbox_setup_failed", "remove grading archive", f"rm -f {remote_archive}", timeout_s=60)

    async def _upload_bundle(self) -> str:
        assert self.bundle is not None
        remote_bundle = f"{STATE_DIR}/bundle-{uuid.uuid4().hex}.json"
        await self.sandbox.upload(self.bundle, remote_bundle)
        await self._checked("sandbox_setup_failed", "protect bundle", f"chmod 600 {remote_bundle}", timeout_s=60)
        return remote_bundle

    async def _request(self, method: str, path: str, body: Any, *, timeout_s: float) -> tuple[int, Any]:
        """One request to the bridge. Status 0 means the bridge did not answer."""
        remote_request = f"{STATE_DIR}/request-{uuid.uuid4().hex}.json"
        local_request = self.scratch / f"request-{uuid.uuid4().hex}.json"
        local_request.write_text(json.dumps({"method": method, "path": path, "body": body, "timeout_s": timeout_s}))
        try:
            await self.sandbox.upload(local_request, remote_request)
        finally:
            local_request.unlink(missing_ok=True)
        result = await self._exec(
            shlex.join(["python3", f"{SCRIPTS_DIR}/bridge_request.py", BRIDGE_SOCKET, remote_request]),
            timeout_s=timeout_s + 30,
        )
        if result.error_type or result.return_code != 0:
            raise self._fail("sandbox_unreachable", f"{method} {path}", result)
        try:
            reply = json.loads(result.stdout or "")
        except ValueError as error:
            raise TaskSandboxError("sandbox_unreachable", f"{method} {path}: unreadable reply") from error
        return reply["status"], reply["body"]

    async def start_bridge(self, *, timeout_s: float) -> None:
        """Start the tool bridge and wait for the task's MCP servers; a server that fails to connect fails this."""
        remote_bundle = await self._upload_bundle()
        launch = shlex.join(
            [
                "python3",
                f"{SCRIPTS_DIR}/start_background.py",
                BRIDGE_LOG,
                "uv",
                "run",
                "python",
                f"{SCRIPTS_DIR}/bridge.py",
                "--bundle_file",
                remote_bundle,
                "--socket",
                BRIDGE_SOCKET,
            ]
        )
        started = await self._exec(launch, timeout_s=120, preserve_background_services=True)
        bridge_pid = (started.stdout or "").strip()
        if started.error_type or started.return_code != 0 or not bridge_pid.isdigit():
            raise self._fail("tools_unavailable", "start bridge", started)
        deadline = monotonic() + timeout_s
        while True:
            status, body = await self._request("GET", "/health", None, timeout_s=30)
            if status == 200:
                break
            alive = await self._exec(f"kill -0 {bridge_pid}", timeout_s=60)
            if status == 500 or alive.return_code != 0 or monotonic() >= deadline:
                log = await self._exec(f"tail -c 3000 {BRIDGE_LOG}", timeout_s=60)
                reason = body.get("error") if status == 500 and isinstance(body, dict) else None
                reason = reason or (
                    "the bridge exited" if alive.return_code != 0 else "the bridge did not become ready"
                )
                raise TaskSandboxError("tools_unavailable", f"{reason}\n{log.stdout or ''}")
            await asyncio.sleep(POLL_INTERVAL_S)
        status, body = await self._request("POST", "/list-tools", {}, timeout_s=60)
        if status != 200:
            raise TaskSandboxError("tools_unavailable", f"list-tools answered {status}")
        self.tools = body["tools"]

    async def call_tool(self, name: str, arguments: dict[str, Any], *, timeout_s: float) -> ToolResult:
        status, body = await self._request(
            "POST", "/call-tool", {"name": name, "arguments": arguments}, timeout_s=timeout_s
        )
        if status != 200 or not isinstance(body, dict) or "output" not in body:
            raise TaskSandboxError("sandbox_unreachable", f"call-tool {name} answered {status}: {str(body)[:500]}")
        return ToolResult(output=body["output"], is_error=bool(body.get("is_error")))

    async def evaluate(self, trajectory: dict[str, Any], *, agent_succeeded: bool, timeout_s: float) -> dict[str, Any]:
        """Run the task's own evaluation. Returns the checkout's ``eval_res.json``."""
        assert self.grading_files is not None
        task_path = f"{WORKSPACE}/tasks/{TASK_COLLECTION}/{self.task}"
        # The agent's tools run as root in this container, so what the evaluation runs is replaced with the
        # host's copies first: the harness code, this server's restore script, the task folder's missing files
        # and the grading files. The interpreter and its installed packages are the container's own.
        token = uuid.uuid4().hex
        remote_archive = f"{STATE_DIR}/grading-{token}.tar"
        remote_script = f"{STATE_DIR}/grading_files-{token}.py"
        await self.sandbox.upload(self.grading_files, remote_archive)
        await self.sandbox.upload(Path(__file__).parent / "sandbox_scripts" / "grading_files.py", remote_script)
        restore = [*CHECKOUT_PYTHON, remote_script, "restore", task_path, remote_archive]
        commands = []
        if self.code_archive is not None:
            remote_code = f"{STATE_DIR}/code-{token}.tar"
            await self.sandbox.upload(self.code_archive, remote_code)
            commands.append(f"tar -xf {remote_code} -C {WORKSPACE} && rm -f {remote_code}")
        if self.task_archive is not None:
            remote_task = f"{STATE_DIR}/task-{token}.tar"
            await self.sandbox.upload(self.task_archive, remote_task)
            restore.append(remote_task)
        commands.append(shlex.join(restore))
        commands.append(f"rm -f {remote_script}")
        await self._checked("evaluation_failed", "restore grading files", " && ".join(commands), timeout_s=300)
        local_trajectory = self.scratch / "traj_log.json"
        local_trajectory.write_text(json.dumps(trajectory, ensure_ascii=False))
        # Whatever the agent left at these paths must not stand in for the trajectory or the result.
        await self._checked(
            "evaluation_failed", "clear result paths", f"rm -rf {TRAJECTORY_LOG} {EVAL_RESULT}", timeout_s=60
        )
        await self.sandbox.upload(local_trajectory, TRAJECTORY_LOG)
        remote_bundle = await self._upload_bundle()
        command = shlex.join(
            [
                "uv",
                "run",
                "python",
                "-m",
                "scripts.decoupled.container_eval",
                "--bundle_file",
                remote_bundle,
                "--require_resolved_task_config",
                "--consume_bundle",
                "--agent_exit_code",
                "0" if agent_succeeded else "1",
            ]
        )
        # The evaluation exits non-zero for a failed task, so only its result file says whether it ran.
        result = await self._exec(f"{command} > {EVAL_LOG} 2>&1", timeout_s=timeout_s)
        if result.error_type:
            raise self._fail("evaluation_failed", "evaluation", result)
        local_result = self.scratch / "eval_res.json"
        try:
            await self.sandbox.download(EVAL_RESULT, local_result)
            return json.loads(local_result.read_text())
        except Exception as error:
            log = await self._exec(f"tail -c 3000 {EVAL_LOG}", timeout_s=60)
            raise TaskSandboxError("evaluation_failed", f"no evaluation result: {log.stdout or ''}") from error

    async def list_server_tools(self, *, timeout_s: float) -> dict[str, Any]:
        """The tools of every MCP server and local tool of the checkout, for the dataset's tool catalog."""
        remote_catalog, remote_log = f"{STATE_DIR}/tool-catalog.json", f"{STATE_DIR}/tool-catalog.log"
        command = shlex.join(
            ["uv", "run", "python", f"{SCRIPTS_DIR}/list_server_tools.py", AGENT_WORKSPACE, remote_catalog]
        )
        await self._checked(
            "tools_unavailable",
            "list server tools",
            f"{command} > {remote_log} 2>&1 || {{ tail -c 4000 {remote_log}; exit 1; }}",
            timeout_s=timeout_s,
        )
        local_catalog = self.scratch / "tool-catalog.json"
        await self.sandbox.download(remote_catalog, local_catalog)
        return json.loads(local_catalog.read_text())

    async def log_tail(self, path: str, *, limit: int = 20000) -> str:
        result = await self._exec(f"tail -c {limit} {shlex.quote(path)} 2>/dev/null || true", timeout_s=60)
        return result.stdout or ""


def sandbox_script_files() -> dict[str, str]:
    """The scripts every task container gets, keyed by their path in the container."""
    source = Path(__file__).parent / "sandbox_scripts"
    return {posixpath.join(SCRIPTS_DIR, name): (source / name).read_text() for name in SCRIPT_NAMES}


def task_sandbox_spec(
    *, image: str, ttl_s: float, ready_timeout_s: float, env: dict[str, str] | None = None, **options: Any
) -> SandboxSpec:
    return SandboxSpec(
        # The time zone is not the operator's to choose: grading depends on it.
        env=(env or {}) | CONTAINER_ENV,
        image=image,
        workdir=WORKSPACE,
        entrypoint=["/bin/bash", "-c", "exec sleep infinity"],
        files=sandbox_script_files(),
        ttl_s=ttl_s,
        ready_timeout_s=ready_timeout_s,
        **options,
    )


def new_scratch_dir() -> Path:
    """A private host folder for one rollout's bundle and grading files."""
    return Path(tempfile.mkdtemp(prefix="nemo-gym-toolathlon-"))
