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
"""The r2e_gym entry through its own app, with fake sandboxes: seed, tool route, verify, close, and two sessions."""

import asyncio
import dataclasses
import importlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from pytest import MonkeyPatch

from nemo_gym.client import ServerClient
from nemo_gym.sandbox import SandboxExecResult, SandboxHandle
from nemo_gym.server_runtime import TOOL_ERROR_HEADER
from resources_servers.r2e_gym import app as r2e_gym_app
from resources_servers.r2e_gym.app import R2EGymResourcesServer
from resources_servers.r2e_gym.verification import VerificationResult
from resources_servers.scale_swe import app as scale_swe_app
from resources_servers.swe_rebench import app as swe_rebench_app
from resources_servers.swe_toolswap import app as toolswap_app
from resources_servers.swe_toolswap import r2e_gym as toolswap_r2e_gym
from resources_servers.swe_toolswap import scale_swe as toolswap_scale_swe
from resources_servers.swe_toolswap import swe_rebench as toolswap_swe_rebench
from resources_servers.swe_toolswap import swemer_oml as toolswap_swemer_oml
from resources_servers.swe_toolswap import swemer_v1 as toolswap_swemer_v1
from resources_servers.swe_toolswap import swemer_v2 as toolswap_swemer_v2
from resources_servers.swe_toolswap.r2e_gym import SweToolswapR2EGymConfig, SweToolswapR2EGymResourcesServer
from resources_servers.swebench.patch_capture import PatchCapture
from resources_servers.swemer_oml import app as swemer_oml_app
from resources_servers.swemer_v1 import app as swemer_v1_app
from resources_servers.swemer_v2 import app as swemer_v2_app


_BASE_COMMIT = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"  # pragma: allowlist secret
_TASK = {
    "instance_id": "pillow__6e97dd5c",
    "repo_name": "pillow",
    "image_name": "namanjain12/pillow_final:6e97dd5cecc074a0d8622e4aa5658b4263324760",
    "expected_output_json": '{"test_save": "PASSED"}',
}
_TOOLS = {
    "claude_code": [
        {"type": "function", "name": "Bash", "strict": False,
         "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    ],
    "codex": [
        {"type": "function", "name": "exec_command", "strict": False,
         "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}},
    ],
}  # fmt: skip


def _row(profile_b: str, *, replay: bool = False) -> dict:
    history = [
        {"type": "function_call", "name": "bash", "arguments": '{"command": "touch notes.txt"}', "call_id": "h1"},
        {"type": "function_call_output", "call_id": "h1", "output": json.dumps({"returncode": 0, "output": ""})},
    ]
    return _TASK | {
        "responses_create_params": {
            "input": [{"role": "system", "content": "B system"}, {"role": "user", "content": "Fix it."}, *history],
            "tools": _TOOLS[profile_b],
            "metadata": {"toolswap": json.dumps({"profile_a": "mini_swe", "profile_b": profile_b, "replay": replay})},
        }
    }


def _server(
    monkeypatch: MonkeyPatch, *, resolved: bool | None = True
) -> tuple[SweToolswapR2EGymResourcesServer, list]:
    """The tool-swap r2e_gym server with fake sandboxes, the patch capture and the grading run stubbed.

    ``resolved=None``: the grading run gives no verdict."""
    sandboxes: list[MagicMock] = []

    async def create_sandbox(self, body, files=None, *, session_id=None, verifier_session_id=None) -> MagicMock:
        sandbox = MagicMock()
        sandbox._handle = SandboxHandle(sandbox_id=f"sb-{len(sandboxes) + 1}", provider_name="test", raw=None)
        sandbox.exec = AsyncMock(
            side_effect=lambda command, **kwargs: SandboxExecResult(
                return_code=0, stdout=f"{_BASE_COMMIT}\n" if command.endswith("rev-parse HEAD") else "ran\n", stderr=""
            )
        )
        sandbox.stop = AsyncMock()
        sandboxes.append(sandbox)
        if session_id is not None:
            self._session_id_to_sandbox[session_id] = sandbox
        if verifier_session_id is not None:
            self._verifier_sandboxes[verifier_session_id] = sandbox
        return sandbox

    monkeypatch.setattr(R2EGymResourcesServer, "_create_sandbox", create_sandbox)
    monkeypatch.setattr(r2e_gym_app, "prepare_git_for_commits", AsyncMock())
    monkeypatch.setattr(
        r2e_gym_app,
        "capture_model_patch",
        AsyncMock(return_value=PatchCapture.static("diff --git a/x b/x\n", "worktree", "worktree")),
    )
    if resolved is None:
        verdict = VerificationResult(False, False, False, None, "", "no verdict")
    else:
        verdict = VerificationResult(True, resolved, True, {}, "ok")
    monkeypatch.setattr(r2e_gym_app, "run_verification", AsyncMock(return_value=verdict))
    config = SweToolswapR2EGymConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="swe_toolswap",
        sandbox_provider="docker",
        sandbox_config={},
        apply_anti_cheating=False,
        inconclusive_verification_retries=0,
    )
    return SweToolswapR2EGymResourcesServer(config=config, server_client=MagicMock(spec=ServerClient)), sandboxes


def _commands(sandbox: MagicMock) -> list[str]:
    return [call.args[0] for call in sandbox.exec.await_args_list]


def _verify_body(row: dict, names: list[str]) -> dict:
    output = [
        {"type": "function_call", "id": f"fc_{i}", "call_id": f"c{i}", "name": name, "arguments": "{}"}
        for i, name in enumerate(names)
    ]
    response = {"id": "resp", "created_at": 0, "model": "", "object": "response", "output": output,
                "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}  # fmt: skip
    return row | {"response": response}


def test_agent_run_episode_runs_b_tools_keeps_the_grade_and_stops_the_sandbox(monkeypatch: MonkeyPatch) -> None:
    server, sandboxes = _server(monkeypatch)
    row = _row("claude_code")
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=row).status_code == 200
        ran = client.post("/Bash", json={"command": "echo hi"})
        assert ran.status_code == 200 and ran.text == "ran\n" and "echo hi" in _commands(sandboxes[0])[-1]
        assert TOOL_ERROR_HEADER.lower() not in ran.headers
        unknown = client.post("/exec_command", json={"cmd": "ls"})
        assert unknown.text == "<tool_use_error>Error: No such tool available: exec_command</tool_use_error>"
        assert unknown.headers[TOOL_ERROR_HEADER] == "true"
        verified = client.post("/verify", json=_verify_body(row, ["Bash", "exec_command", "Bash"]))
        assert verified.status_code == 200, verified.text
        result = verified.json()
        assert (result["reward"], result["resolved"], result["mask_sample"]) == (1.0, True, False)
        assert (result["tool_calls_total"], result["unknown_tool_calls_total"]) == (3, 1)
        sandboxes[0].stop.assert_awaited_once()
        assert client.post("/Bash", json={"command": "ls"}).status_code == 404  # the session ended at verify
    assert server._toolswap_sessions == {} and server._session_id_to_sandbox == {}


def test_a_masked_grade_stays_masked_and_still_reports_the_calls(monkeypatch: MonkeyPatch) -> None:
    server, _ = _server(monkeypatch, resolved=None)  # the grading run gives no verdict
    row = _row("claude_code")
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=row).status_code == 200
        result = client.post("/verify", json=_verify_body(row, ["exec_command"])).json()
    assert (result["reward"], result["mask_sample"], result["failure_kind"]) == (0.0, True, "verifier_error")
    assert result["unknown_tool_calls_total"] == 1


def test_a_seed_that_fails_after_the_sandbox_started_stops_it(monkeypatch: MonkeyPatch) -> None:
    server, sandboxes = _server(monkeypatch)
    monkeypatch.setattr(R2EGymResourcesServer, "_hide_tests_from_agent", AsyncMock(side_effect=RuntimeError("leak")))
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=_row("claude_code", replay=True)).status_code == 500
        assert client.post("/Bash", json={"command": "ls"}).status_code == 404
    assert [sandbox.stop.await_count for sandbox in sandboxes] == [1]
    assert server._toolswap_sessions == {} and server._session_id_to_sandbox == {}


def test_a_replay_that_crashes_masks_the_rollout_and_never_fails_the_run(monkeypatch: MonkeyPatch) -> None:
    """Through the app's own routes: the seed succeeds, the tools work, and the graded verify is masked."""
    server, sandboxes = _server(monkeypatch)
    monkeypatch.setattr(toolswap_app, "replay", AsyncMock(side_effect=RuntimeError("replay crashed")))
    row = _row("claude_code", replay=True)
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=row).status_code == 200
        assert client.post("/Bash", json={"command": "ls"}).status_code == 200
        result = client.post("/verify", json=_verify_body(row, ["Bash"])).json()
    assert (result["reward"], result["resolved"], result["mask_sample"]) == (1.0, True, True)
    assert (result["failure_kind"], result["failure_reason"]) == (
        "swe_toolswap:replay_mismatch",
        "replaying harness A's calls failed: RuntimeError",
    )
    sandboxes[0].stop.assert_awaited_once()


def test_close_stops_the_sandbox_and_forgets_the_session(monkeypatch: MonkeyPatch) -> None:
    server, sandboxes = _server(monkeypatch)
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=_row("claude_code")).status_code == 200
        (session_id,) = server._toolswap_sessions
        close = {"resources_session_id": session_id, "episode_id": {"rollout_id": "rollout"}}
        assert client.post("/close_session", json=close).status_code == 200
        assert client.post("/Bash", json={"command": "ls"}).status_code == 404
    sandboxes[0].stop.assert_awaited_once()
    assert server._toolswap_sessions == {} and server._session_id_to_sandbox == {}


def test_a_tool_call_named_close_session_is_answered_as_a_tool_and_closes_nothing(monkeypatch: MonkeyPatch) -> None:
    """simple_agent posts the model's `close_session` call with `{}` to /close_session, where it would be the cookie
    close: it gets B's unknown-tool reply instead, the sandbox keeps running, and the agent's own close still works."""
    server, sandboxes = _server(monkeypatch)
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=_row("claude_code")).status_code == 200
        (session_id,) = server._toolswap_sessions
        reply = client.post("/close_session", json={})
        assert (reply.status_code, reply.headers[TOOL_ERROR_HEADER]) == (409, "true")
        assert reply.text == "<tool_use_error>Error: No such tool available: close_session</tool_use_error>"
        assert client.post("/Bash", json={"command": "ls"}).text == "ran\n"
        sandboxes[0].stop.assert_not_awaited()
        close = {"resources_session_id": session_id, "episode_id": {"rollout_id": "rollout"}}
        assert client.post("/close_session", json=close).status_code == 200
    sandboxes[0].stop.assert_awaited_once()
    assert server._toolswap_sessions == {}


def test_two_sessions_keep_their_own_sandbox_and_profile(monkeypatch: MonkeyPatch) -> None:
    server, sandboxes = _server(monkeypatch)
    app = server.setup_webserver()
    with TestClient(app) as claude, TestClient(app) as codex:
        assert claude.post("/seed_session", json=_row("claude_code")).status_code == 200
        assert codex.post("/seed_session", json=_row("codex")).status_code == 200
        assert claude.post("/Bash", json={"command": "echo one"}).text == "ran\n"
        assert "Process exited with code 0" in codex.post("/exec_command", json={"cmd": "echo two"}).text
        assert codex.post("/Bash", json={"command": "echo three"}).text == "unsupported call: Bash"
    one, two = _commands(sandboxes[0]), _commands(sandboxes[1])
    assert any("echo one" in c for c in one) and not any("echo two" in c for c in one)
    assert any("echo two" in c for c in two) and not any("echo one" in c for c in two)
    assert not any("echo three" in c for c in one + two)


class LocalGitSandbox:
    """An ``AsyncSandbox`` stand-in that runs commands with a local bash in a git checkout, with the task's workdir
    (``remote``) mapped onto it, so the real seed, patch capture and verify of each SWE server run against real git."""

    def __init__(self, root: Path, remote: str) -> None:
        self.root, self.remote, self.commands = root, remote, []
        self._handle = SandboxHandle(sandbox_id="local", provider_name="test", raw=None)
        self.sandbox_id = "local"
        self.stop = AsyncMock()

    def _local(self, text: str) -> str:
        return text.replace(self.remote, str(self.root))

    async def exec(self, command, *, cwd=None, env=None, timeout_s=None, **kwargs) -> SandboxExecResult:
        self.commands.append(command)
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", self._local(command), cwd=self._local(cwd) if cwd else str(self.root),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )  # fmt: skip
        out, err = await proc.communicate()
        return SandboxExecResult(stdout=out.decode(), stderr=err.decode(), return_code=proc.returncode)

    async def download(self, remote: str, local: Path) -> None:
        shutil.copyfile(self._local(remote), local)

    async def upload(self, local: Path, remote: str) -> None:
        Path(self._local(remote)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, self._local(remote))


GIT_DATASETS = {  # dataset: (base module, base server name, entry module, entry name, task workdir, task fields)
    "r2e_gym": (r2e_gym_app, "R2EGym", toolswap_r2e_gym, "R2EGym", "/testbed",
                lambda head: {"repo_name": "pillow", "image_name": "image", "expected_output_json": '{"t": "PASSED"}'}),
    "swemer_v1": (swemer_v1_app, "SwemerV1", toolswap_swemer_v1, "SwemerV1", "/workspace/repo",
                  lambda head: {"image_ref": "image", "test_framework": "pytest", "test_command": "pytest",
                                "FAIL_TO_PASS": ["t"], "workdir": "/workspace/repo"}),
    "swe_rebench": (swe_rebench_app, "SWERebench", toolswap_swe_rebench, "SweRebench", "/calc",
                    lambda head: {"repo": "owner/calc", "base_commit": head, "image_name": "image",
                                  "FAIL_TO_PASS": ["t"], "install_config": {"test_cmd": "pytest", "log_parser": "parse_log_pytest"}}),
    "swemer_v2": (swemer_v2_app, "SwemerV2", toolswap_swemer_v2, "SwemerV2", "/workspace/repo",
                  lambda head: {"image_ref": "image", "test_framework": "pytest", "test_command": "pytest",
                                "FAIL_TO_PASS": ["t"], "workdir": "/workspace/repo"}),
    "swemer_oml": (swemer_oml_app, "SwemerOml", toolswap_swemer_oml, "SwemerOml", "/workspace/repo",
                   lambda head: {"image_ref": "image", "test_framework": "pytest", "base_commit": head,
                                 "FAIL_TO_PASS": ["t"], "workdir": "/workspace/repo", "test_sh": "", "config_json": "{}",
                                 "grade_py": ""}),
    "scale_swe": (scale_swe_app, "ScaleSWE", toolswap_scale_swe, "ScaleSWE", "/workspace/repo",
                  lambda head: {"image_url": "image", "FAIL_TO_PASS": ["t"], "workdir": "/workspace/repo"}),
}  # fmt: skip


def _verdict(module, resolved: bool):
    """The base module's own VerificationResult of a completed run (with the marker of tests that started)."""
    marker = getattr(
        importlib.import_module(module.__name__.replace(".app", ".verification")), "TEST_OUTPUT_BEGIN", ""
    )
    given = {"completed": True, "resolved": resolved, "patch_applied": True, "test_results": {},
             "test_output": f"{marker}\nok", "error": None}  # fmt: skip
    required = {
        f.name: None
        for f in dataclasses.fields(module.VerificationResult)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    return module.VerificationResult(**(required | given))


def _git_server(monkeypatch: MonkeyPatch, dataset: str, root: Path) -> tuple[Any, list[str]]:
    """The dataset's entry with its real seed, patch capture and verify; only the task image and the grading run are
    local. Returns the server and the patches the grading run was given."""
    module, base_name, entry_module, entry_name, remote, _ = GIT_DATASETS[dataset]
    base = getattr(module, f"{base_name}ResourcesServer")
    graded: list[str] = []
    sandbox = LocalGitSandbox(root, remote)

    async def create_sandbox(self, body, files=None, **kwargs):
        if kwargs.get("session_id") is not None or kwargs.get("for_agent"):
            if kwargs.get("session_id") is not None:
                self._session_id_to_sandbox[kwargs["session_id"]] = sandbox
            return sandbox
        verifier = MagicMock()
        verifier.stop = AsyncMock()
        if kwargs.get("verifier_session_id") is not None:
            self._verifier_sandboxes[kwargs["verifier_session_id"]] = verifier
        return verifier

    async def grade(**kwargs):
        graded.append(kwargs["inputs"].patch)
        return _verdict(module, "a + b" in kwargs["inputs"].patch)

    monkeypatch.setattr(base, "_create_sandbox", create_sandbox)
    if hasattr(base, "_hide_tests_from_agent"):
        monkeypatch.setattr(base, "_hide_tests_from_agent", AsyncMock())
    monkeypatch.setattr(module, "prepare_git_for_commits", AsyncMock())  # it sets a global git identity
    monkeypatch.setattr(module, "run_verification", grade)
    monkeypatch.setattr(module, "get_global_config_dict", dict)
    config_model = getattr(entry_module, f"SweToolswap{entry_name}Config")
    settings = {"apply_anti_cheating": False, "inconclusive_verification_retries": 0}
    config = config_model(
        host="0.0.0.0", port=8080, entrypoint="", name="swe_toolswap", sandbox_provider="docker", sandbox_config={},
        **{key: value for key, value in settings.items() if key in config_model.model_fields},
    )  # fmt: skip
    server_model = getattr(entry_module, f"SweToolswap{entry_name}ResourcesServer")
    return server_model(config=config, server_client=MagicMock(spec=ServerClient)), graded


def _history_row(dataset: str, head: str, history: list[tuple[str, str]]) -> dict:
    items = []
    for n, (command, output) in enumerate(history):
        items += [
            {
                "type": "function_call",
                "name": "Bash",
                "arguments": json.dumps({"command": command}),
                "call_id": f"h{n}",
            },
            {"type": "function_call_output", "call_id": f"h{n}", "output": output},
        ]
    return (
        {"instance_id": f"{dataset}__1"}
        | GIT_DATASETS[dataset][5](head)
        | {
            "responses_create_params": {
                "input": [{"role": "system", "content": "B system"}, {"role": "user", "content": "Fix it."}, *items],
                "tools": _TOOLS["claude_code"],
                "metadata": {
                    "toolswap": json.dumps({"profile_a": "claude_code", "profile_b": "claude_code", "replay": True})
                },
            }
        }
    )


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    if shutil.which("git") is None or shutil.which("bash") is None:
        pytest.skip("needs git and bash")
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    subprocess.run(
        "git init -q && git add -A && git -c user.email=a@b -c user.name=a commit -qm init", shell=True, cwd=tmp_path,
        check=True,
    )  # fmt: skip
    return tmp_path


def _head(checkout: Path) -> str:
    return subprocess.run(
        "git rev-parse HEAD", shell=True, cwd=checkout, capture_output=True, text=True
    ).stdout.strip()


COMMITTED_FIX = [
    ("sed -i 's/a - b/a + b/' calc.py", "(Bash completed with no output)"),
    ("git -c user.email=a@b -c user.name=a commit -qam fix", "(Bash completed with no output)"),
]


@pytest.mark.parametrize("dataset", sorted(GIT_DATASETS))
def test_a_commit_in_a_history_stays_in_the_graded_patch(monkeypatch: MonkeyPatch, checkout: Path, dataset) -> None:
    """Each dataset entry through its own app: A's replayed `git commit` moves HEAD, yet the graded patch still holds
    A's change (an r2e_gym that diffs against HEAD would otherwise grade without it)."""
    server, graded = _git_server(monkeypatch, dataset, checkout)
    row = _history_row(dataset, _head(checkout), COMMITTED_FIX)
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        seeded = client.post("/seed_session", json=row)
        assert seeded.status_code == 200, seeded.text
        log = subprocess.run("git log --format=%s", shell=True, cwd=checkout, capture_output=True, text=True).stdout
        assert log == "init\n"  # the commit was undone softly, its change kept in the index and working tree
        assert client.post("/Bash", json={"command": "pwd"}).text.startswith(str(checkout))
        result = client.post("/verify", json=_verify_body(row, ["Bash", "exec_command"])).json()
    assert (result["reward"], result["resolved"], result["mask_sample"]) == (1.0, True, False), result
    assert (result["tool_calls_total"], result["unknown_tool_calls_total"]) == (2, 1)
    assert len(graded) == 1 and "-    return a - b\n+    return a + b" in graded[0]
    assert server._toolswap_sessions == {}


def test_without_moving_head_back_a_committed_fix_would_not_be_graded(checkout: Path) -> None:
    """The control for the test above: the commit alone leaves nothing for a diff against HEAD."""
    for command, _ in COMMITTED_FIX:
        subprocess.run(command, shell=True, cwd=checkout, check=True)
    diff = subprocess.run("git diff HEAD", shell=True, cwd=checkout, capture_output=True, text=True).stdout
    assert diff == ""


@pytest.mark.parametrize("dataset", sorted(GIT_DATASETS))
def test_a_replay_mismatch_masks_the_graded_rollout_through_the_real_lifecycle(
    monkeypatch: MonkeyPatch, checkout: Path, dataset
) -> None:
    """A's history says `sed -i` on a file succeeded; this task's checkout has no such file, so the replay fails."""
    server, graded = _git_server(monkeypatch, dataset, checkout)
    row = _history_row(dataset, _head(checkout), [("sed -i 's/x/y/' missing.py", "(Bash completed with no output)")])
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=row).status_code == 200
        assert client.post("/Bash", json={"command": "sed -i 's/a - b/a + b/' calc.py"}).status_code == 200
        result = client.post("/verify", json=_verify_body(row, ["Bash"])).json()
    assert (result["reward"], result["resolved"], result["mask_sample"]) == (1.0, True, True), result
    assert result["failure_kind"] == "swe_toolswap:replay_mismatch"
    assert result["failure_reason"].endswith("first at call 0 (Bash: status)") and len(graded) == 1
