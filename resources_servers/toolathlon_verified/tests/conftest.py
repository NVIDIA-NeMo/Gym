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
"""A stand-in Toolathlon checkout and task container for tests that start no sandbox."""

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from resources_servers.toolathlon_verified import app as app_module
from resources_servers.toolathlon_verified.app import (
    ToolathlonVerifiedResourcesServer,
    ToolathlonVerifiedResourcesServerConfig,
)
from resources_servers.toolathlon_verified.sandbox import TaskSandboxError, ToolResult


TASK = "tidy-desk"
TOOLS = ["filesystem_read_file", "local_claim_done"]


def make_checkout(root: Path, tasks: tuple[str, ...] = (TASK,)) -> Path:
    (root / "configs" / "mcp_servers").mkdir(parents=True)
    (root / "configs" / "token_key_session.py").write_text("all_token_key_session = {}\n")
    (root / "configs" / "global_configs.py").write_text("global_configs = {}\n")
    (root / "configs" / ".mcp-auth").mkdir()
    (root / "configs" / ".mcp-auth" / "tokens.json").write_text("{}")
    (root / "scripts").mkdir()
    (root / "scripts" / "runner.sh").write_text("#!/bin/sh\n")
    (root / "utils").mkdir()
    (root / "utils" / "helper.py").write_text("")
    (root / "main.py").write_text("")
    for task in tasks:
        task_dir = root / "tasks" / "finalpool" / task
        (task_dir / "docs").mkdir(parents=True)
        (task_dir / "evaluation").mkdir()
        (task_dir / "evaluation" / "main.py").write_text("raise SystemExit(0)\n")
        (task_dir / "docs" / "task.md").write_text(f"Do {task}.")
        (task_dir / "docs" / "agent_system_prompt.md").write_text(
            "Workspace: !!<<<<||||workspace_dir||||>>>>!!\nCall `local-claim_done` when finished."
        )
        (task_dir / "task_config.json").write_text(
            json.dumps({"needed_mcp_servers": ["filesystem"], "needed_local_tools": ["claim_done", "history"]})
        )
    return root


class FakeSandbox:
    """Counts the start and stop of one task container."""

    def __init__(self, world: "World") -> None:
        self.world = world
        self.created = False

    async def start(self, spec: Any) -> None:
        self.world.specs.append(spec)
        if self.world.failing_starts:
            self.world.failing_starts -= 1
            if self.world.failed_starts_leave_a_container:
                self._create()
            raise RuntimeError("enroot create failed: Too many open files in system")
        self._create()

    def _create(self) -> None:
        self.created = True
        self.world.running += 1
        self.world.peak_running = max(self.world.peak_running, self.world.running)

    async def stop(self, **_: Any) -> None:
        if self.world.stop_error is not None:
            raise self.world.stop_error
        if self.created:
            self.created = False
            self.world.running -= 1
            self.world.stopped += 1


class FakeBox:
    """A task container whose steps succeed unless the test's world says otherwise."""

    def __init__(self, *, sandbox: FakeSandbox, task: str, scratch: Path) -> None:
        self.sandbox, self.task, self.scratch = sandbox, task, scratch
        self.world = sandbox.world
        self.tools: list[dict[str, Any]] = []

    def _step(self, name: str) -> None:
        self.world.steps.append(name)
        if name in self.world.failing_steps:
            raise TaskSandboxError(*self.world.failing_steps[name])

    async def copy_checkout(self, project: Path, task_archive: Path, **_: Any) -> None:
        self.world.archives.append((project, task_archive.exists()))
        self._step("copy_checkout")

    async def preprocess(self, **_: Any) -> None:
        self._step("preprocess")

    async def stash_grading_files(self, **_: Any) -> None:
        self._step("stash_grading_files")

    async def start_bridge(self, **_: Any) -> None:
        self._step("start_bridge")
        self.tools = [{"name": name} for name in self.world.served_tools]

    async def call_tool(self, name: str, arguments: dict[str, Any], **_: Any) -> ToolResult:
        self.world.tool_calls.append((name, arguments))
        if self.world.tool_gate is not None:
            await self.world.tool_gate.wait()
        self._step("call_tool")
        return self.world.tool_results.get(name, ToolResult(f"{name} ok", False))

    async def evaluate(self, trajectory: dict[str, Any], **_: Any) -> dict[str, Any]:
        self.world.trajectories.append(trajectory)
        self._step("evaluate")
        return self.world.evaluation_queue.pop(0) if self.world.evaluation_queue else self.world.evaluation

    async def log_tail(self, path: str, **_: Any) -> str:
        return self.world.logs.get(path, "")


class World:
    def __init__(self) -> None:
        self.server: ToolathlonVerifiedResourcesServer
        self.specs: list[Any] = []
        self.steps: list[str] = []
        self.archives: list[tuple[Path, bool]] = []
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []
        self.trajectories: list[dict[str, Any]] = []
        self.failing_steps: dict[str, tuple[str, str]] = {}
        self.tool_results: dict[str, ToolResult] = {}
        self.logs: dict[str, str] = {}
        self.served_tools: list[str] = list(TOOLS)
        self.evaluation: dict[str, Any] = {"pass": True, "details": "All evaluation checks passed"}
        # Results of the next evaluations, before `evaluation` applies.
        self.evaluation_queue: list[dict[str, Any]] = []
        self.stop_error: Exception | None = None
        self.failing_starts = 0
        self.failed_starts_leave_a_container = False
        self.tool_gate: asyncio.Event | None = None
        self.running = 0
        self.peak_running = 0
        self.stopped = 0


@pytest.fixture
def world(tmp_path, monkeypatch) -> World:
    result = World()
    checkout = make_checkout(tmp_path / "Toolathlon")
    monkeypatch.setattr(app_module, "resolve_provider_config", lambda *_: {"fake": {}})
    monkeypatch.setattr(app_module, "resolve_provider_metadata", lambda *_: {"sandbox-api": "fake"})
    monkeypatch.setattr(app_module, "create_provider", lambda _config: None)
    monkeypatch.setattr(app_module, "AsyncSandbox", lambda _provider: FakeSandbox(result))
    monkeypatch.setattr(app_module, "TaskSandbox", FakeBox)
    config = ToolathlonVerifiedResourcesServerConfig(
        host="127.0.0.1",
        port=9000,
        name="toolathlon_verified",
        entrypoint="app.py",
        toolathlon_checkout=str(checkout),
        task_image="toolathlon-task-image.sqsh",
        require_pinned_commit=False,
        max_active_sandboxes=2,
        sandbox_start_retry_delay_s=0,
        account_lock_dir=str(tmp_path / "locks"),
        evaluation_rate_limit_backoff_s=[],
    )
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {}
    result.server = ToolathlonVerifiedResourcesServer(config=config, server_client=client)
    return result
