# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The r2e_gym entry through its own app, with fake sandboxes: seed, tool route, verify, close, and two sessions."""

import json
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
from pytest import MonkeyPatch

from nemo_gym.client import ServerClient
from nemo_gym.sandbox import SandboxExecResult, SandboxHandle
from resources_servers.r2e_gym import app as r2e_gym_app
from resources_servers.r2e_gym.app import R2EGymResourcesServer
from resources_servers.r2e_gym.verification import VerificationResult
from resources_servers.swe_toolswap import app as toolswap_app
from resources_servers.swe_toolswap.r2e_gym import SweToolswapR2EGymConfig, SweToolswapR2EGymResourcesServer
from resources_servers.swebench.patch_capture import PatchCapture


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
        unoffered = client.post("/exec_command", json={"cmd": "ls"})
        assert unoffered.text == "<tool_use_error>Error: No such tool available: exec_command</tool_use_error>"
        verified = client.post("/verify", json=_verify_body(row, ["Bash", "exec_command", "Bash"]))
        assert verified.status_code == 200, verified.text
        result = verified.json()
        assert (result["reward"], result["resolved"], result["mask_sample"]) == (1.0, True, False)
        assert (result["tool_call_count"], result["tool_not_offered_count"]) == (3, 1)
        assert [(c["output_index"], c["call_id"]) for c in result["unoffered_tool_calls"]] == [(1, "c1")]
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
    assert result["tool_not_offered_count"] == 1


def test_a_seed_that_fails_after_the_sandbox_started_stops_it(monkeypatch: MonkeyPatch) -> None:
    server, sandboxes = _server(monkeypatch)
    monkeypatch.setattr(toolswap_app, "replay", AsyncMock(side_effect=RuntimeError("replay crashed")))
    with TestClient(server.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/seed_session", json=_row("claude_code", replay=True)).status_code == 500
        assert client.post("/Bash", json={"command": "ls"}).status_code == 404
    assert [sandbox.stop.await_count for sandbox in sandboxes] == [1]
    assert server._toolswap_sessions == {} and server._session_id_to_sandbox == {}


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
