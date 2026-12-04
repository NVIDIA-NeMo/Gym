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
"""Episode sessions and the agent-run seed, through the server's HTTP routes with a fake sandbox."""

import asyncio
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from pytest import MonkeyPatch

from environment_servers.swe_repository import r2e_gym as r2e_gym_app
from environment_servers.swe_repository.r2e_gym import R2EGymWorkspaceConfig, R2EGymWorkspaces
from nemo_gym.client import ServerClient
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.sandbox import SandboxExecResult, SandboxHandle
from nemo_gym.server_runtime import ResourcesSeedSessionRequest, check_resources_session_contract
from resources_servers.r2e_gym.verification import VerificationResult
from resources_servers.swebench.patch_capture import PatchCapture


_ROW = {
    "instance_id": "namanjain12__pillow_final__6e97dd5c",
    "repo_name": "pillow",
    "image_name": "namanjain12/pillow_final:6e97dd5cecc074a0d8622e4aa5658b4263324760",
    "expected_output_json": '{"test_a": "PASSED"}',
}
_RESPONSE = {
    "output": [],
    "id": "",
    "created_at": 0,
    "model": "",
    "object": "response",
    "parallel_tool_calls": False,
    "tool_choice": "auto",
    "tools": [],
}
_VERIFY = _ROW | {"responses_create_params": {"input": "Fix it"}, "response": _RESPONSE}
# What `git rev-parse HEAD` prints in the task sandbox.
_BASE_COMMIT = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"  # pragma: allowlist secret


def _server(monkeypatch: MonkeyPatch) -> tuple[R2EGymWorkspaces, list[MagicMock]]:
    """A server whose sandboxes are fakes, with the agent's patch capture and the grading run stubbed."""
    sandboxes: list[MagicMock] = []

    async def create_sandbox(self, body, files=None, *, session_id=None, verifier_session_id=None) -> MagicMock:
        sandbox = MagicMock()
        sandbox._handle = SandboxHandle(sandbox_id=f"sb-{len(sandboxes) + 1}", provider_name="test", raw=None)
        sandbox.exec = AsyncMock(
            side_effect=lambda command, **kwargs: SandboxExecResult(
                return_code=0, stdout=f"{_BASE_COMMIT}\n" if command.endswith("rev-parse HEAD") else "", stderr=""
            )
        )
        sandbox.sandbox_id = sandbox._handle.sandbox_id
        sandbox.serialize = AsyncMock(return_value={"sandbox_id": sandbox._handle.sandbox_id})
        sandbox.stop = AsyncMock()
        sandbox.initial_files = files or {}
        sandboxes.append(sandbox)
        if session_id is not None:
            self._session_id_to_sandbox[session_id] = sandbox
        if verifier_session_id is not None:
            self._verifier_sandboxes[verifier_session_id] = sandbox
        return sandbox

    monkeypatch.setattr(R2EGymWorkspaces, "_create_sandbox", create_sandbox)
    monkeypatch.setattr(r2e_gym_app, "prepare_git_for_commits", AsyncMock())
    monkeypatch.setattr(
        r2e_gym_app,
        "capture_model_patch",
        AsyncMock(return_value=PatchCapture.static("diff --git a/x b/x\n", "worktree", "worktree")),
    )
    monkeypatch.setattr(
        r2e_gym_app, "run_verification", AsyncMock(return_value=VerificationResult(True, True, True, {}, "ok"))
    )
    config = R2EGymWorkspaceConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="r2e_gym",
        sandbox_provider="docker",
        sandbox_config={},
        apply_anti_cheating=False,
    )
    return R2EGymWorkspaces(config=config, server_client=MagicMock(spec=ServerClient)), sandboxes


def _seed(session_id: str = "resources-session") -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(rollout_id="rollout"),
        task_id=TaskId(taskset="r2e_gym", task_id=_ROW["instance_id"]),
        task_data=_ROW | {"responses_create_params": {"input": "Fix it"}},
    )


def test_episode_session_hands_over_the_task_sandbox_grades_it_and_closes(monkeypatch: MonkeyPatch) -> None:
    server, sandboxes = _server(monkeypatch)
    seed = _seed().model_dump(mode="json")
    close = {"resources_session_id": "resources-session", "episode_id": {"rollout_id": "rollout"}}

    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        seeded = client.post("/seed_session", json=seed)
        assert seeded.status_code == 200, seeded.text
        assert seeded.json()["sandbox_access"] == {
            "connection": {"kind": "direct", "provider_config_ref": "docker", "descriptor": {"sandbox_id": "sb-1"}},
            "workdir": "/testbed",
        }

        verified = client.post("/verify", json=_VERIFY)
        assert verified.status_code == 200, verified.text
        assert verified.json()["reward"] == 1.0
        assert verified.json()["model_patch"] == "diff --git a/x b/x\n"
        sandboxes[0].stop.assert_awaited_once()
        repeated = client.post("/verify", json=_VERIFY)
        assert repeated.status_code == 200 and repeated.json()["model_patch"] == verified.json()["model_patch"]
        assert len(sandboxes) == 2, "an identical retry must reuse the verdict"

        assert client.post("/close_session", json=close).status_code == 200
        assert client.post("/seed_session", json=seed).status_code == 409

    sandboxes[0].stop.assert_awaited_once()
    assert server._session_id_to_sandbox == {} and server._session_id_to_pristine_untracked == {}


def test_agent_run_seed_still_returns_the_sandbox_handle(monkeypatch: MonkeyPatch) -> None:
    server, sandboxes = _server(monkeypatch)
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        seeded = client.post("/seed_session", json=_ROW)
        assert seeded.status_code == 200, seeded.text
        assert seeded.json() == {
            "sandbox_handle": "sb-1",
            "workdir": "/testbed",
            "sandbox_descriptor": {"sandbox_id": "sb-1"},
        }
        verified = client.post("/verify", json=_VERIFY)
        assert verified.status_code == 200, verified.text
        assert verified.json()["reward"] == 1.0
    sandboxes[0].stop.assert_awaited_once()


def test_session_conformance(monkeypatch: MonkeyPatch) -> None:
    server, _ = _server(monkeypatch)
    check_resources_session_contract(server.setup_webserver(), _seed("conformance-session"), keeps_state=True)


async def test_a_test_scrub_without_an_exit_status_says_why(monkeypatch: MonkeyPatch) -> None:
    """A command that ran out of time has no exit status or output; its error type is the reason."""
    timed_out = SandboxExecResult(stdout=None, stderr=None, return_code=-1, error_type="timeout")
    monkeypatch.setattr(r2e_gym_app, "exec_idempotent", AsyncMock(return_value=timed_out))
    with pytest.raises(RuntimeError, match=r"could not remove hidden-test artifacts \(timeout\)"):
        await R2EGymWorkspaces._hide_tests_from_agent(MagicMock(), MagicMock(), "task")


class _LocalShell:
    """A task sandbox whose commands run in a local shell, so the patch capture runs real git."""

    async def exec(self, command: str, **kwargs) -> SandboxExecResult:
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        return SandboxExecResult(
            return_code=process.returncode,
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
        )


@pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash")
async def test_a_fix_the_agent_committed_is_captured(tmp_path: Path) -> None:
    """The patch is taken against the commit the agent started from, so committing the fix does not hide it."""

    def git(*args: str) -> str:
        identity = ["-c", "user.name=agent", "-c", "user.email=agent@example.com"]
        return subprocess.run(["git", "-C", str(tmp_path), *identity, *args], check=True, capture_output=True).stdout

    git("init", "-q")
    (tmp_path / "src.py").write_text("bug\n")
    git("add", "src.py")
    git("commit", "-q", "-m", "task")
    base = git("rev-parse", "HEAD").decode().strip()
    # The agent fixes the bug and commits its fix, which moves HEAD.
    (tmp_path / "src.py").write_text("fix\n")
    git("commit", "-q", "-am", "fix")

    server = SimpleNamespace(
        _session_id_to_sandbox={"rs": _LocalShell()},
        _session_id_to_base_commit={"rs": base},
        _session_id_to_pristine_untracked={},
        config=SimpleNamespace(patch_capture_mode="worktree"),
    )
    capture = await R2EGymWorkspaces._extract_model_patch(server, "rs", str(tmp_path))

    assert "-bug" in capture.patch and "+fix" in capture.patch


def test_a_failed_test_scrub_refuses_the_seed_and_stops_the_sandbox(monkeypatch: MonkeyPatch) -> None:
    server, sandboxes = _server(monkeypatch)
    monkeypatch.setattr(
        R2EGymWorkspaces, "_hide_tests_from_agent", AsyncMock(side_effect=RuntimeError("scrub failed"))
    )
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=_seed().model_dump(mode="json")).status_code == 500
        assert client.post("/seed_session", json=_ROW).status_code == 500
    assert [sandbox.stop.await_count for sandbox in sandboxes] == [1, 1]
    assert server._session_id_to_sandbox == {}
