# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import http.server
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import cadquery as cq
import pytest
from pydantic import ValidationError

from nemo_gym.core import PROVIDER_UNAVAILABLE, VERIFIER_ERROR
from nemo_gym.sandbox.providers.base import SandboxExecResult
from nemo_gym.server_runtime.base_server import ServerClient
from resources_servers.deepcad.app import (
    EXEC_SERVICE_PORT,
    EXEC_SERVICE_PROBE,
    DeepCADResourcesServer,
    DeepCADResourcesServerConfig,
    DeepCADVerifyRequest,
    assistant_text,
    extract_code,
)
from resources_servers.deepcad.geometry import load_solid, score


ROOT_CHECK = 'test "$(id -u)" -eq 0'


def request(text: str) -> DeepCADVerifyRequest:
    return DeepCADVerifyRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "three views"}]},
            "verifier_metadata": {"task_id": "box", "reference_step": "box.step"},
            "response": {
                "id": "resp_test",
                "created_at": 0,
                "model": "test",
                "object": "response",
                "output": [
                    {
                        "id": "msg",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                ],
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
            },
        }
    )


async def write_sealed_step(source: str, destination: Path) -> None:
    # A stand-in for the download of the sealed copy. The host checks the size of the file before it scores it.
    Path(destination).write_bytes(b"ISO-10303-21;\n")


@pytest.fixture
def server(tmp_path: Path) -> DeepCADResourcesServer:
    cq.exporters.export(cq.Workplane("XY").box(1, 2, 3), str(tmp_path / "box.step"))
    config = DeepCADResourcesServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="app.py",
        name="deepcad",
        reference_root=str(tmp_path),
        sandbox_provider={"docker": {}},
        voxel_resolution=64,
    )
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {}
    return DeepCADResourcesServer(config=config, server_client=client)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("result = cq.Workplane('XY').box(1,2,3)", "result = cq.Workplane('XY').box(1,2,3)"),
        ("prose\n```python\nresult = 1\n```", "result = 1"),
        ("```py\nresult = 1\n```\n```python\nresult = 2\n```", "result = 2"),
        ("<think>```python\nbad\n```</think>\n```python\ngood\n```", "good"),
        ("hidden reasoning</thinking>\n```\ngood\n```", "good"),
        ("<thinking>secret</thinking>good", "good"),
        ("", ""),
    ],
)
def test_extract_code(text: str, expected: str) -> None:
    assert extract_code(text) == expected


def test_last_assistant_message() -> None:
    body = request("first")
    second = body.response.output[0].model_copy(deep=True)
    second.content[0].text = "last"
    body.response.output.append(second)
    assert assistant_text(body) == "last"
    body.response.output.clear()
    assert assistant_text(body) == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, kind", [("", "code"), ("if:", "syntax"), ("x" * 65537, "code")], ids=["empty", "syntax", "oversized"]
)
async def test_invalid_code_zero(server: DeepCADResourcesServer, text: str, kind: str) -> None:
    response = await server.verify(request(text))
    assert response.reward == 0 and not response.mask_sample
    assert response.failure_kind == f"deepcad:{kind}"
    assert set(response.reward_components) == {"voxel_iou"}
    assert sum(response.reward_components.values()) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RecursionError, MemoryError])
async def test_compile_resource_errors_are_unmasked_zero(server, error):
    server._evaluate = AsyncMock()
    with patch("resources_servers.deepcad.app.compile", side_effect=error("compile failed"), create=True):
        result = await server.verify(request("result = 1"))
    assert result.reward == 0 and not result.mask_sample
    assert result.failure_kind == "deepcad:syntax"
    assert result.failure_reason == "compile failed"
    server._evaluate.assert_not_awaited()


@pytest.mark.parametrize("mixed_iou", [None, {}])
def test_geometry_requires_positive_weight_even_with_unused_mixed_config(mixed_iou):
    with pytest.raises(ValueError, match="Geometry scoring requires at least one positive reward weight"):
        DeepCADResourcesServerConfig(
            host="127.0.0.1",
            port=8080,
            entrypoint="app.py",
            name="deepcad",
            mixed_iou=mixed_iou,
            reward_weights={"voxel_iou": 0},
        )


@pytest.mark.asyncio
async def test_continuous_reward(server: DeepCADResourcesServer) -> None:
    with patch.object(DeepCADResourcesServer, "_evaluate", AsyncMock(return_value={"reward": 0.37})):
        assert (await server.verify(request("result = 1"))).reward == 0.37


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", ["missing.step", "../outside.step"])
async def test_reference_mask(server: DeepCADResourcesServer, reference: str) -> None:
    result = await server._evaluate("result=1", reference)
    assert result["mask_sample"] and result["reward"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("bonus_enabled", [False, True])
@pytest.mark.parametrize(
    "probe, execution, check, kind, mask",
    [
        (SandboxExecResult("", "", 1), None, None, "infrastructure", True),
        (SandboxExecResult("", "", 0), SandboxExecResult("", "", 1), None, "execution", False),
        (SandboxExecResult("", "", 0), SandboxExecResult("", "", 124, "timeout"), None, "execution", False),
        (SandboxExecResult("", "", 0), SandboxExecResult("", "", 125, "runtime"), None, "infrastructure", True),
        (SandboxExecResult("", "", 0), SandboxExecResult("", "", 0), SandboxExecResult("0", "", 0), "artifact", False),
        (
            SandboxExecResult("", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("huge", "", 0),
            "artifact",
            False,
        ),
        (
            SandboxExecResult("", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("999999999", "", 0),
            "artifact",
            False,
        ),
        (
            SandboxExecResult("", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("100", "", 1),
            "artifact",
            False,
        ),
        (
            SandboxExecResult("", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("100", "", 0, "timeout"),
            "infrastructure",
            True,
        ),
        (SandboxExecResult("", "", 0), SandboxExecResult("", "", 0), SandboxExecResult("100", "", 0), None, False),
    ],
)
async def test_sandbox_outcomes(
    server: DeepCADResourcesServer, probe, execution, check, kind, mask, bonus_enabled, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.config.inconclusive_verification_retries = 0
    server.config.operation_bonus.enabled = bonus_enabled
    monkeypatch.setenv("BASH_FUNC_exit-dramatically%%", "() { exit 1; }")
    sandbox = AsyncMock()
    sandbox.download.side_effect = write_sealed_step
    sandbox.exec.side_effect = [
        probe,
        execution,
        check,
        SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0),
    ]
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=sandbox)
    context.__aexit__ = AsyncMock(return_value=False)
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context) as factory:
        with patch.object(DeepCADResourcesServer, "_score", AsyncMock(return_value={"reward": 0.82})):
            result = await server._evaluate("result=1", "box.step")
    assert result.get("mask_sample", False) is mask
    if kind:
        assert result["reward"] == 0 and result["failure_kind"] == (
            PROVIDER_UNAVAILABLE if kind == "infrastructure" else f"deepcad:{kind}"
        )
    else:
        assert result["reward"] == 0.82
        sandbox.download.assert_awaited_once()
        assert sandbox.exec.await_count == 4
        seal = sandbox.exec.call_args_list[-1]
        assert " -I -c " in seal.args[0]
        assert seal.kwargs["user"] == "root" and seal.kwargs["env"] == {"HOME": "/root"}
        assert 0 < seal.kwargs["timeout_s"] <= server.config.execution_timeout_s
        assert sandbox.download.await_args.args[0] == "/tmp/deepcad-sealed-test/prediction.step"
    assert "--trace-operations" not in str(sandbox.exec.call_args_list)
    spec = factory.call_args.args[1]
    assert set(spec.files) == {"/sandbox/model.py", "/sandbox/runner.py"}
    assert "box.step" not in str(spec.files)
    assert spec.env.get("NEMO_GYM_CONFIG_DICT", "") == ""
    assert "BASH_FUNC_exit-dramatically%%" not in spec.env
    assert all(
        not spec.env.get(key, "")
        for key in os.environ
        if key not in {"PATH", "HOME", "LANG", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ENROOT_MOUNT_HOME"}
    )


@pytest.mark.asyncio
async def test_opensandbox_grading_runs_code_unprivileged_without_egress(server: DeepCADResourcesServer) -> None:
    server.config.inconclusive_verification_retries = 0
    server.config.sandbox_provider = {"opensandbox": {}}
    server.config.sandbox_user = "cad"
    sandbox = AsyncMock()
    sandbox.download.side_effect = write_sealed_step
    sandbox.exec.side_effect = [
        SandboxExecResult("", "", 0),
        SandboxExecResult('{"status": 401}', "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("100", "", 0),
        SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0),
    ]
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=sandbox)
    context.__aexit__ = AsyncMock(return_value=False)
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context) as factory:
        with patch.object(DeepCADResourcesServer, "_score", AsyncMock(return_value={"reward": 0.82})):
            result = await server._evaluate("result=1", "box.step")
    assert result["reward"] == 0.82
    assert factory.call_args.args[1].provider_options == {"network_policy": {"defaultAction": "deny", "egress": []}}
    probe, service, switch, execution, check, seal = sandbox.exec.call_args_list
    assert switch.args[0] == ROOT_CHECK and switch.kwargs["user"] == "root"
    assert probe.kwargs["user"] == service.kwargs["user"] == execution.kwargs["user"] == check.kwargs["user"] == "cad"
    assert service.args[0].endswith(f" {EXEC_SERVICE_PORT}") and " -I -c " in service.args[0]
    assert seal.kwargs["user"] == "root"


@pytest.mark.asyncio
async def test_opensandbox_grading_needs_an_unprivileged_user(server: DeepCADResourcesServer) -> None:
    # Retries stay on. A configuration error is the same on every attempt, so it gets no retry delay.
    assert server.config.inconclusive_verification_retries > 0
    server.config.sandbox_provider = {"opensandbox": {}}
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox") as factory,
        patch("resources_servers.deepcad.app.asyncio.sleep", new_callable=AsyncMock) as sleep,
    ):
        result = await server._evaluate("result=1", "box.step")
    assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
    assert result["evaluation_completed"] is False
    assert "sandbox_user" in result["failure_reason"]
    factory.assert_not_called()
    sleep.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("by_name", [False, True], ids=["inline", "named"])
async def test_opensandbox_grading_needs_network_policy_enforcement(server: DeepCADResourcesServer, by_name) -> None:
    assert server.config.inconclusive_verification_retries > 0
    block = {"opensandbox": {"networking": {"enforces_network_policy": False}}}
    if by_name:
        server.server_client.global_config_dict = {"sandbox": block}
    server.config.sandbox_provider = "sandbox" if by_name else block
    server.config.sandbox_user = "cad"
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox") as factory,
        patch("resources_servers.deepcad.app.asyncio.sleep", new_callable=AsyncMock) as sleep,
    ):
        result = await server._evaluate("result=1", "box.step")
    assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
    assert result["evaluation_completed"] is False
    assert "enforces_network_policy" in result["failure_reason"]
    factory.assert_not_called()
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_opensandbox_grading_by_name_runs_code_as_the_configured_user(server: DeepCADResourcesServer) -> None:
    # The provider must come from the named block, and the account from the config, not a fixed name.
    server.config.inconclusive_verification_retries = 0
    server.server_client.global_config_dict = {"sandbox": {"opensandbox": {}}}
    server.config.sandbox_provider = "sandbox"
    server.config.sandbox_user = "builder"
    sandbox = AsyncMock()
    sandbox.download.side_effect = write_sealed_step
    sandbox.exec.side_effect = [
        SandboxExecResult("", "", 0),
        SandboxExecResult('{"status": 401}', "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("100", "", 0),
        SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0),
    ]
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=sandbox)
    context.__aexit__ = AsyncMock(return_value=False)
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context) as factory:
        with patch.object(DeepCADResourcesServer, "_score", AsyncMock(return_value={"reward": 0.82})):
            result = await server._evaluate("result=1", "box.step")
    assert result["reward"] == 0.82
    assert factory.call_args.args[1].provider_options == {"network_policy": {"defaultAction": "deny", "egress": []}}
    probe, service, switch, execution, check, seal = sandbox.exec.call_args_list
    assert switch.args[0] == ROOT_CHECK and switch.kwargs["user"] == "root"
    assert probe.kwargs["user"] == service.kwargs["user"] == execution.kwargs["user"] == "builder"
    assert check.kwargs["user"] == "builder"
    assert seal.kwargs["user"] == "root"
    assert 'test "$(id -u)" -ne 0' in probe.args[0] and ": > /sandbox/run.log" in probe.args[0]
    assert "test ! -e /sandbox/prediction.step && test ! -L /sandbox/prediction.step" in probe.args[0]


def test_sandbox_user_cannot_be_root(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="sandbox_user must not be root"):
        DeepCADResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="app.py",
            name="deepcad",
            reference_root=str(tmp_path),
            sandbox_provider={"opensandbox": {}},
            sandbox_user="root",
        )


def _can_map_root() -> bool:
    try:
        return subprocess.run(["unshare", "--user", "--map-root-user", "true"], timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _run_locally(workspace: Path, command: str, prefix: tuple[str, ...] = ()) -> SandboxExecResult:
    # Run a sandbox command with /sandbox mapped to a local folder. The folder is quoted, because a pytest base
    # folder can contain spaces.
    local = re.sub(r"(?<![\w/.-])/sandbox", lambda match: shlex.quote(str(workspace)), command)
    done = subprocess.run([*prefix, "sh", "-c", local], capture_output=True, text=True, timeout=120)
    return SandboxExecResult(done.stdout, done.stderr, done.returncode)


def _read_only_workspace(workspace: Path) -> None:
    # A writable log stays, so this case still fails if the probe stops checking the directory.
    (workspace / "run.log").touch()
    workspace.chmod(0o555)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prepare, as_root, masked",
    [
        (lambda workspace: None, False, False),
        (_read_only_workspace, False, True),
        (lambda workspace: (workspace / "run.log").touch(mode=0o444), False, True),
        (lambda workspace: (workspace / "model.py").chmod(0), False, True),
        (lambda workspace: (workspace / "prediction.step").touch(mode=0o444), False, True),
        (lambda workspace: None, True, True),
    ],
    ids=["usable", "read-only-workspace", "read-only-log", "unreadable-program", "old-output", "user-id-0"],
)
async def test_sandbox_user_setup_errors_are_masked_not_scored(
    server: DeepCADResourcesServer, tmp_path: Path, prepare, as_root, masked
) -> None:
    # The probe and the program's shell run for real here, with /sandbox mapped to a local folder. A setup error
    # must mask the sample. In the program's shell, it counts as a wrong answer.
    if os.geteuid() == 0:
        # Root ignores file modes, so the file cases run as user ID 65534. The user ID 0 case runs as root.
        if not as_root and shutil.which("setpriv") is None:
            pytest.skip("Needs setpriv to run as another user")
        prefix = () if as_root else ("setpriv", "--reuid=65534", "--regid=65534", "--clear-groups")
        # The pytest folder is private to root, so the other user gets a folder of its own.
        base = Path(tempfile.mkdtemp(prefix="deepcad-probe-"))
        base.chmod(0o755)
    else:
        # A user namespace maps this user to user ID 0, like a sandbox_user that names root under another name.
        if as_root and not _can_map_root():
            pytest.skip("Needs an unprivileged user namespace")
        prefix = ("unshare", "--user", "--map-root-user") if as_root else ()
        base = tmp_path
    # A stand-in for Python, so that the run needs no access to the test environment.
    python = base / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    workspace = base / "sandbox"
    workspace.mkdir()
    (workspace / "model.py").write_text("result = 1\n")
    (workspace / "runner.py").write_text("")
    prepare(workspace)
    if os.geteuid() == 0 and not as_root:
        for path in [workspace, *workspace.iterdir()]:
            os.chown(path, 65534, 65534)
    server.config.inconclusive_verification_retries = 0
    server.config.sandbox_provider = {"opensandbox": {}}
    server.config.sandbox_user = "cad"
    server.config.sandbox_python = str(python)
    # The probe and the program run for real. The command service check, the switch to root, the artifact check and
    # the seal are canned.
    canned = [
        None,
        SandboxExecResult('{"status": 401}', "", 0),
        SandboxExecResult("", "", 0),
        None,
        SandboxExecResult("100", "", 0),
        SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0),
    ]

    async def run(command: str, **kwargs) -> SandboxExecResult:
        if canned[sandbox.exec.await_count - 1] is not None:
            return canned[sandbox.exec.await_count - 1]
        return _run_locally(workspace, command, prefix)

    sandbox = AsyncMock()
    sandbox.exec.side_effect = run
    sandbox.download.side_effect = write_sealed_step
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=sandbox)
    context.__aexit__ = AsyncMock(return_value=False)
    try:
        with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context):
            with patch.object(DeepCADResourcesServer, "_score", AsyncMock(return_value={"reward": 0.82})):
                result = await server._evaluate("result = 1", "box.step")
    finally:
        workspace.chmod(0o755)
        if base != tmp_path:
            shutil.rmtree(base)
    if masked:
        assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
        assert "Sandbox user cad" in result["failure_reason"]
        # The program never ran.
        assert sandbox.exec.await_count == 1
    else:
        assert result["reward"] == 0.82 and not result.get("mask_sample", False)
        assert sandbox.exec.await_count == 6


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "program, old_output, reward",
    [
        ((1, 2, 3), None, 1.0),
        ((1, 1, 1), None, 2 / 9),
        ((1, 1, 1), (1, 2, 3), None),
        ((1, 2, 3), (1, 1, 1), None),
        ((1, 1, 1), "link", None),
    ],
    ids=["right-box", "wrong-cube", "wrong-cube-over-old-right-box", "right-box-over-old-cube", "old-link"],
)
async def test_an_old_output_in_the_image_is_masked_not_graded(
    server: DeepCADResourcesServer, tmp_path: Path, program, old_output, reward
) -> None:
    # The probe, the program and the size check run for real, with /sandbox mapped to a local folder, and the host
    # scores the downloaded file. The root seal step is canned and passes the program's file through. The reference
    # is a 1 x 2 x 3 box. A file that the program cannot replace stays in place, and CadQuery does not report it.
    workspace = tmp_path / "sandbox"
    workspace.mkdir()
    code = f"import cadquery as cq\nresult = cq.Workplane('XY').box{program}\n"
    (workspace / "model.py").write_text(code)
    runner = (Path(__file__).resolve().parents[1] / "runner.py").read_text()
    (workspace / "runner.py").write_text(runner.replace("/sandbox", str(workspace)))
    output = workspace / "prediction.step"
    if old_output == "link":
        output.symlink_to(tmp_path / "missing.step")
    elif old_output:
        cq.exporters.export(cq.Workplane("XY").box(*old_output), str(output))
        output.chmod(0o444)
    server.config.inconclusive_verification_retries = 0
    server.config.sandbox_python = sys.executable

    async def run(command: str, **kwargs) -> SandboxExecResult:
        if kwargs.get("user") == "root":
            return SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0)
        return _run_locally(workspace, command)

    sandbox = AsyncMock()
    sandbox.exec.side_effect = run
    sandbox.download.side_effect = lambda source, destination: shutil.copyfile(output, destination)
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=sandbox)
    context.__aexit__ = AsyncMock(return_value=False)
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context):
        result = await server._evaluate(code, "box.step")
    if reward is None:
        assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
        assert "already has /sandbox/prediction.step" in result["failure_reason"]
        # The program never ran.
        assert sandbox.exec.await_count == 1
    else:
        assert result["reward"] == pytest.approx(reward, abs=1e-4) and not result.get("mask_sample", False)
        assert sandbox.exec.await_count == 4


@pytest.mark.asyncio
async def test_local_grading_keeps_provider_defaults(server: DeepCADResourcesServer) -> None:
    server.config.inconclusive_verification_retries = 0
    sandbox = AsyncMock()
    sandbox.exec.side_effect = [SandboxExecResult("", "", 0), SandboxExecResult("", "", 1)]
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=sandbox)
    context.__aexit__ = AsyncMock(return_value=False)
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context) as factory:
        await server._evaluate("result=1", "box.step")
    assert factory.call_args.args[1].provider_options == {}
    assert all("user" not in call.kwargs for call in sandbox.exec.call_args_list)


def test_identical_translated_scaled_and_wrong_orientation() -> None:
    reference = cq.Workplane("XY").box(1, 2, 3).val()
    result = score(reference, reference)
    assert result["reward"] == pytest.approx(1)
    assert result["scoring_method"] == "brep_iou" and result["iou_backend"] == "brep"
    assert result["volume_iou"] == result["reward"]
    moved = reference.scale(2.5).translate((9, -4, 3))
    assert score(moved, reference)["reward"] == pytest.approx(1)
    rotated = reference.rotate((0, 0, 0), (0, 0, 1), 90)
    assert 0.25 < score(rotated, reference)["reward"] < 0.45
    wrong = cq.Workplane("XY").sphere(1).val()
    assert 0 < score(wrong, reference)["reward"] < 0.85


def test_load_solid_rejects_shell(tmp_path: Path) -> None:
    path = tmp_path / "face.step"
    cq.exporters.export(cq.Workplane("XY").rect(1, 1).wire().val(), str(path))
    with pytest.raises(ValueError, match="solids"):
        load_solid(path)


@pytest.mark.asyncio
async def test_real_worker(server: DeepCADResourcesServer) -> None:
    path = Path(server.config.reference_root) / "box.step"
    assert (await server._score(path, path))["reward"] == pytest.approx(1)
    assert (await server._score(path, path.parent / "missing.step"))["mask_sample"]
    result = await server._score(path.parent / "missing.step", path)
    assert result["reward"] == 0 and not result.get("mask_sample", False)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["timeout", "crash", "cancel", "bad_json"])
async def test_worker_cleanup(server: DeepCADResourcesServer, outcome: str) -> None:
    process = MagicMock()
    process.returncode = 1 if outcome == "crash" else 0
    process.communicate = AsyncMock()
    if outcome == "timeout":
        process.communicate.side_effect = [TimeoutError(), (b"", b"")]
        expected = TimeoutError
    elif outcome == "cancel":
        process.communicate.side_effect = [asyncio.CancelledError(), (b"", b"")]
        expected = asyncio.CancelledError
    else:
        process.communicate.return_value = (b"not-json", b"failed\xff")
        expected = RuntimeError if outcome == "crash" else json.JSONDecodeError
    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)):
        with pytest.raises(expected):
            await server._score(Path("a"), Path("b"))
    if outcome in ("timeout", "cancel"):
        process.kill.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "deepcad:execution", "deepcad:infrastructure"])
@pytest.mark.parametrize("reference, expected_bonus", [(["fillet", "loft"], 0.02), (["fillet"], 0.04), ([], 0.0)])
@pytest.mark.parametrize("metric", ["geometry"])
@pytest.mark.parametrize("masked", [False, True])
async def test_operation_bonus_composition_and_failure_gates(
    server, failure, reference, expected_bonus, metric, masked
):
    from resources_servers.deepcad.app import OperationBonusConfig

    server.config.verification_metric = metric
    server.config.operation_bonus = OperationBonusConfig(enabled=True)
    scored = {
        "reward": 0.4,
        "volume_iou": 0.3,
    }
    if failure:
        scored["failure_kind"] = failure
    scored["mask_sample"] = masked or failure == "deepcad:infrastructure"
    server._evaluate = AsyncMock(return_value=scored)
    body = request("import cadquery as cq\nresult = cq.Workplane('XY').box(4,4,4).edges().fillet(.2)")
    body.verifier_metadata.reference_operations = reference
    result = await server.verify(body)
    bonus = 0 if failure or masked else expected_bonus
    assert result.source_operations == ([] if failure or masked else ["box", "fillet"])
    assert result.operation_bonus == pytest.approx(bonus)
    assert result.reward == pytest.approx(0.4 + bonus)
    assert result.reward_components["voxel_iou"] == 0.4
    assert result.reward_components["operation_bonus"] == pytest.approx(bonus)
    assert result.raw_metrics["volume_iou"] == 0.3
    assert result.raw_metrics["operation_matched_count"] == (0 if failure or masked or not reference else 1)
    assert result.raw_metrics["operation_reference_count"] == len(set(reference))
    assert result.raw_metrics["operation_recall"] == (
        0 if failure or masked or not reference else 1 / len(set(reference))
    )


@pytest.mark.asyncio
async def test_operation_bonus_ignores_forged_trace_and_uses_extracted_source(server):
    server.config.operation_bonus.enabled = True
    server._evaluate = AsyncMock(return_value={"reward": 0.4})
    code = """import cadquery as cq
from pathlib import Path
Path("/sandbox/operations.json").write_text('["loft", "fillet"]')
result = cq.Workplane().box(1, 2, 3)
"""
    body = request(f"```python\n{code}```")
    body.verifier_metadata.reference_operations = ["box", "loft", "fillet"]
    result = await server.verify(body)
    assert server._evaluate.call_args.args[0] == code.strip()
    assert result.source_operations == ["box"]
    assert result.matched_operations == ["box"]
    assert result.operation_bonus == pytest.approx(0.4 * 0.1 / 3)
    assert result.reward == pytest.approx(0.4 + result.operation_bonus)
    assert sum(result.reward_components.values()) == pytest.approx(result.reward)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [SyntaxError, RecursionError, MemoryError])
async def test_operation_source_parse_failure_keeps_geometry_reward(server, error):
    server.config.operation_bonus.enabled = True
    server._evaluate = AsyncMock(return_value={"reward": 0.4})
    body = request("result = 1")
    body.verifier_metadata.reference_operations = ["box"]
    with patch("resources_servers.deepcad.app.extract_operation_candidates", side_effect=error):
        result = await server.verify(body)
    assert result.reward == 0.4 and not result.mask_sample
    assert result.operation_bonus == 0
    assert result.source_operations == result.matched_operations == []


def test_operation_bonus_config_rejects_removed_calibration_fields():
    from resources_servers.deepcad.app import OperationBonusConfig

    assert OperationBonusConfig(enabled=True).max_fraction == 0.10
    for obsolete in ({"mean_reference_operations": 5}, {"target_fraction": 0.02}):
        with pytest.raises(ValueError):
            OperationBonusConfig(enabled=True, **obsolete)


@pytest.mark.asyncio
@pytest.mark.parametrize("preload", [False, True])
async def test_preload_cq_reaches_sandbox_runner(server, preload):
    assert server.config.preload_cq is False
    server.config.preload_cq = preload
    sandbox = AsyncMock()
    sandbox.exec.side_effect = [SandboxExecResult("", "", 0), SandboxExecResult("", "", 1)]
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=sandbox)
    context.__aexit__ = AsyncMock(return_value=False)
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context):
        result = await server._evaluate("result=cq.Workplane().box(1,2,3)", "box.step")
    command = sandbox.exec.call_args_list[1].args[0]
    assert ("--preload-cq" in command) is preload
    assert result["failure_kind"] == "deepcad:execution"


def test_brep_operation_bonus_config_is_supported():
    cfg = DeepCADResourcesServerConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="app.py",
        name="deepcad",
        verification_metric="geometry",
        iou_backend="brep",
        operation_bonus={"enabled": True, "max_fraction": 0.1},
    )
    assert cfg.operation_bonus.enabled
    assert not cfg.preload_cq


@pytest.mark.asyncio
async def test_geometry_library_dirs_reach_worker(server, monkeypatch):
    server.config.geometry_library_dirs = ["/cad/native", "/cad/extra"]
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/cuda")
    process = AsyncMock()
    process.returncode = 0
    process.communicate.return_value = (b'{"volume_iou": 1.0}', b"")
    with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=process)) as spawn:
        scored = await server._score_geometry(Path("pred.step"), Path("ref.step"))
    assert scored["volume_iou"] == 1.0
    env = spawn.call_args.kwargs["env"]
    assert env["LD_LIBRARY_PATH"] == "/cad/native:/cad/extra:/existing/cuda"
    assert os.environ["LD_LIBRARY_PATH"] == "/existing/cuda"


@pytest.mark.parametrize("external_libraries", [False, True])
@pytest.mark.parametrize("metric", ["geometry", "mixed_iou"])
def test_geometry_preflight_rejects_broken_runtime(server, tmp_path, external_libraries, metric):
    server.config.geometry_library_dirs = [str(tmp_path)] if external_libraries else []
    server.config.verification_metric = metric
    process = MagicMock(returncode=1, stderr="ImportError: libGL.so.1")
    with patch("resources_servers.deepcad.app.subprocess.run", return_value=process) as probe:
        with pytest.raises(RuntimeError, match="CAD geometry runtime preflight failed:.*libGL"):
            server.setup_webserver()
    assert probe.call_args.args[0][-1] == f"import resources_servers.deepcad.{metric}"
    if external_libraries:
        assert probe.call_args.kwargs["env"]["LD_LIBRARY_PATH"].startswith(str(tmp_path))


def test_geometry_preflight_rejects_missing_library_directory(server, tmp_path):
    server.config.geometry_library_dirs = [str(tmp_path / "missing")]
    with patch("resources_servers.deepcad.app.subprocess.run") as probe:
        with pytest.raises(RuntimeError, match="CAD native library directory is missing"):
            server.setup_webserver()
    probe.assert_not_called()


def test_geometry_preflight_accepts_valid_runtime(server, tmp_path):
    server.config.geometry_library_dirs = [str(tmp_path)]
    sentinel = object()
    with (
        patch("resources_servers.deepcad.app.subprocess.run", return_value=MagicMock(returncode=0)),
        patch("resources_servers.deepcad.app.SimpleResourcesServer.setup_webserver", return_value=sentinel),
    ):
        assert server.setup_webserver() is sentinel


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_verifier_retries_same_source_in_fresh_sandbox(server, recover):
    server.config.inconclusive_verification_retries = 1
    sandboxes = [AsyncMock(), AsyncMock()]
    sandboxes[0].exec.return_value = SandboxExecResult("", "", 0, "runtime")
    sandboxes[1].download.side_effect = write_sealed_step
    sandboxes[1].exec.side_effect = (
        [
            SandboxExecResult("", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("100", "", 0),
            SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0),
        ]
        if recover
        else [SandboxExecResult("", "", 0, "runtime")]
    )
    contexts = []
    for sandbox in sandboxes:
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=sandbox)
        context.__aexit__ = AsyncMock(return_value=False)
        contexts.append(context)
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox", side_effect=contexts) as factory,
        patch("resources_servers.deepcad.app.asyncio.sleep", new_callable=AsyncMock),
        patch.object(DeepCADResourcesServer, "_score", AsyncMock(return_value={"reward": 0.82})),
    ):
        result = await server.verify(request("result=1"))
    assert factory.call_count == 2
    assert [call.args[1].files["/sandbox/model.py"] for call in factory.call_args_list] == ["result=1"] * 2
    assert all(call.args[1].ttl_s == server.config.execution_timeout_s + 300 for call in factory.call_args_list)
    for context in contexts:
        context.__aexit__.assert_awaited_once()
    assert result.evaluation_completed is recover
    assert result.mask_sample is (not recover)
    assert result.reward == (0.82 if recover else 0)
    assert result.failure_kind == (None if recover else PROVIDER_UNAVAILABLE)


@pytest.mark.asyncio
async def test_scoring_exception_exhausts_retry_with_verifier_kind(server):
    server.config.inconclusive_verification_retries = 0
    sandbox = AsyncMock()
    sandbox.download.side_effect = write_sealed_step
    sandbox.exec.side_effect = [
        SandboxExecResult("", "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("100", "", 0),
        SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0),
    ]
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=sandbox)
    context.__aexit__ = AsyncMock(return_value=False)
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context),
        patch.object(DeepCADResourcesServer, "_score", AsyncMock(side_effect=TimeoutError("scorer timeout"))),
    ):
        result = await server.verify(request("result=1"))
    assert result.mask_sample and not result.evaluation_completed
    assert result.failure_kind == VERIFIER_ERROR


@pytest.mark.asyncio
async def test_model_execution_failure_does_not_retry(server):
    sandbox = AsyncMock()
    sandbox.exec.side_effect = [SandboxExecResult("", "", 0), SandboxExecResult("", "", 124, "timeout")]
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=sandbox)
    context.__aexit__ = AsyncMock(return_value=False)
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context) as factory:
        result = await server.verify(request("result=1"))
    factory.assert_called_once()
    assert result.reward == 0 and not result.mask_sample and result.evaluation_completed
    assert result.failure_kind == "deepcad:execution"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sealed,kind,mask",
    [
        (SandboxExecResult("", "", 1), "deepcad:geometry", False),
        (SandboxExecResult("", "", 124, "timeout"), "deepcad:geometry", False),
        (SandboxExecResult("", "", 125, "runtime"), PROVIDER_UNAVAILABLE, True),
        (SandboxExecResult('{"path":"/etc/passwd"}', "", 0), PROVIDER_UNAVAILABLE, True),
    ],
)
async def test_sealing_failures_preserve_model_and_infrastructure_distinction(server, sealed, kind, mask):
    server.config.inconclusive_verification_retries = 0
    sandbox = AsyncMock()
    sandbox.exec.side_effect = [
        SandboxExecResult("", "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("100", "", 0),
        sealed,
    ]
    context = MagicMock(__aenter__=AsyncMock(return_value=sandbox), __aexit__=AsyncMock(return_value=False))
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context):
        result = await server.verify(request("result=1"))
    assert result.reward == 0 and result.mask_sample is mask
    assert result.failure_kind == kind and result.evaluation_completed is (not mask)
    sandbox.download.assert_not_awaited()


@pytest.mark.asyncio
async def test_fusion_cannot_extend_the_model_execution_budget(server):
    sandbox = AsyncMock()
    sandbox.exec.side_effect = [
        SandboxExecResult("", "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("100", "", 0),
    ]
    context = MagicMock(__aenter__=AsyncMock(return_value=sandbox), __aexit__=AsyncMock(return_value=False))
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context),
        patch("resources_servers.deepcad.app.time") as clock,
    ):
        clock.monotonic.side_effect = [0, server.config.execution_timeout_s + 1]
        result = await server.verify(request("result=1"))
    assert result.reward == 0 and not result.mask_sample
    assert result.failure_kind == "deepcad:execution"
    assert sandbox.exec.await_count == 3
    sandbox.download.assert_not_awaited()


def _sealed_sandbox(*results: SandboxExecResult) -> tuple[AsyncMock, MagicMock]:
    sandbox = AsyncMock()
    sandbox.exec.side_effect = list(results)
    context = MagicMock(__aenter__=AsyncMock(return_value=sandbox), __aexit__=AsyncMock(return_value=False))
    return sandbox, context


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sizes, scored",
    [([64], True), ([0, 64], True), ([65, 64], True), ([0, 0], False), ([65, 65], False)],
    ids=["at-limit", "empty-then-good", "over-limit-then-good", "empty-twice", "over-limit-twice"],
)
async def test_a_download_that_contradicts_the_seal_is_retried_then_masked(server, sizes, scored):
    # The seal step returns a path only for a nonempty file within the limit, so a download that disagrees is an
    # infrastructure failure. The host checks the size before it parses the file, and grades the same submission
    # again in a fresh sandbox.
    server.config.inconclusive_verification_retries = 1
    server.config.max_step_bytes = 64
    sandboxes = []
    for size in sizes:
        sandbox, context = _sealed_sandbox(
            SandboxExecResult("", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("10", "", 0),
            SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0),
        )
        sandbox.download.side_effect = lambda source, destination, size=size: Path(destination).write_bytes(
            b"x" * size
        )
        sandboxes.append((sandbox, context))
    scorer = AsyncMock(return_value={"reward": 0.82})
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox", side_effect=[context for _, context in sandboxes]),
        patch("resources_servers.deepcad.app.asyncio.sleep", new_callable=AsyncMock),
        patch.object(DeepCADResourcesServer, "_score", scorer),
    ):
        result = await server._evaluate("result=1", "box.step")
    assert all(sandbox.download.await_count == 1 for sandbox, _ in sandboxes)
    if scored:
        assert result["reward"] == 0.82 and not result.get("mask_sample", False)
        scorer.assert_awaited_once()
    else:
        assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
        assert result["evaluation_completed"] is False and result["reward"] == 0
        assert "Downloaded STEP artifact is empty or larger than max_step_bytes" in result["failure_reason"]
        scorer.assert_not_awaited()


def _as_another_user() -> tuple[str, ...]:
    # A prefix that runs a local command as a user that is not root.
    if os.geteuid() != 0:
        return ()
    if shutil.which("setpriv") is None:
        pytest.skip("Needs setpriv to run as another user")
    return ("setpriv", "--reuid=65534", "--regid=65534", "--clear-groups")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "switch",
    [
        SandboxExecResult("", "su: Authentication failure", 1),
        SandboxExecResult(None, None, -1, "user_switch_unavailable"),
        SandboxExecResult("", "", 0, "runtime"),
        None,
    ],
    ids=["refused", "switch-unavailable", "runtime", "keeps-the-default-user"],
)
async def test_a_failed_switch_to_root_masks_the_sample_before_the_program_runs(server, tmp_path, switch):
    # If only the switch to root fails, the seal step finds it only for answers that reach it. The check before the
    # program masks every row that reaches it, whatever the program does. Empty, oversized or syntactically invalid
    # code still scores zero before it. In the last case the provider accepts the user but ignores it, as OpenShell
    # does, so the check runs for real as a user that is not root.
    server.config.inconclusive_verification_retries = 0
    server.config.sandbox_provider = {"opensandbox": {}}
    server.config.sandbox_user = "cad"
    prefix = _as_another_user() if switch is None else ()
    results = [SandboxExecResult("", "", 0), SandboxExecResult('{"status": 401}', "", 0), switch]

    async def run(command: str, **kwargs) -> SandboxExecResult:
        result = results[sandbox.exec.await_count - 1]
        return result if result is not None else _run_locally(tmp_path, command, prefix)

    sandbox, context = _sealed_sandbox()
    sandbox.exec.side_effect = run
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context):
        result = await server._evaluate("result=1", "box.step")
    assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
    assert "switch to root (user ID 0)" in result["failure_reason"]
    if switch is not None and switch.stderr:
        assert result["failure_reason"].endswith(switch.stderr)
    # The program never ran.
    probe, service, root = sandbox.exec.call_args_list
    assert probe.kwargs["user"] == service.kwargs["user"] == "cad"
    assert root.args[0] == ROOT_CHECK and root.kwargs["user"] == "root"


@pytest.mark.asyncio
@pytest.mark.parametrize("user", [None, "cad"])
@pytest.mark.parametrize("background", [False, True], ids=["foreground", "background"])
async def test_a_failed_probe_reports_its_error_output(server, user, background):
    server.config.inconclusive_verification_retries = 0
    if user:
        server.config.sandbox_provider = {"opensandbox": {}}
        server.config.sandbox_user = user
    error = "Traceback (most recent call last):\n  ...\nModuleNotFoundError: No module named 'cadquery'\n"
    # A background command on OpenSandbox puts both streams in stdout, and stderr can hold only the exit status.
    probe = SandboxExecResult(error, "exit status 1", 1) if background else SandboxExecResult("", error, 1)
    sandbox, context = _sealed_sandbox(probe)
    with patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context):
        result = await server._evaluate("result=1", "box.step")
    assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
    ending = "ModuleNotFoundError: No module named 'cadquery'" + (" exit status 1" if background else "")
    assert result["failure_reason"].endswith(ending)
    assert sandbox.exec.await_count == 1


@pytest.mark.asyncio
async def test_the_seal_reply_is_read_from_the_last_line(server):
    # An image can print other lines on standard output, for example when CadQuery loads.
    server.config.inconclusive_verification_retries = 0
    sandbox, context = _sealed_sandbox(
        SandboxExecResult("", "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("10", "", 0),
        SandboxExecResult('Exporter loaded\n{"path":"/tmp/deepcad-sealed-test/prediction.step"}\n', "", 0),
    )
    sandbox.download.side_effect = write_sealed_step
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context),
        patch.object(DeepCADResourcesServer, "_score", AsyncMock(return_value={"reward": 0.82})),
    ):
        result = await server._evaluate("result=1", "box.step")
    assert result["reward"] == 0.82
    assert sandbox.download.await_args.args[0] == "/tmp/deepcad-sealed-test/prediction.step"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 202])
async def test_an_open_command_service_masks_the_sample_before_the_program_runs(server, status):
    # The command service runs commands as root. If it runs one for the grading user, the program can get root and
    # replace the sealed STEP, so the sample is masked. The answer is the same on every attempt, so there is no retry.
    assert server.config.inconclusive_verification_retries > 0
    server.config.sandbox_provider = {"opensandbox": {}}
    server.config.sandbox_user = "cad"
    sandbox, context = _sealed_sandbox(
        SandboxExecResult("", "", 0), SandboxExecResult(f'Loading\n{{"status": {status}}}\n', "", 0)
    )
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context) as factory,
        patch("resources_servers.deepcad.app.asyncio.sleep", new_callable=AsyncMock) as sleep,
    ):
        result = await server._evaluate("result=1", "box.step")
    assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
    assert result["evaluation_completed"] is False
    assert "command service" in result["failure_reason"] and "per-sandbox token" in result["failure_reason"]
    factory.assert_called_once()
    sleep.assert_not_awaited()
    # The program never ran.
    probe, service = sandbox.exec.call_args_list
    assert service.kwargs["user"] == "cad"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, status",
    [("opensandbox", 401), ("opensandbox", 403), ("docker", 401), ("docker", 403), ("docker", 0)],
    ids=[
        "opensandbox-unauthorized",
        "opensandbox-forbidden",
        "docker-unauthorized",
        "docker-forbidden",
        "docker-none",
    ],
)
async def test_a_command_service_that_refuses_or_is_absent_lets_grading_go_on(server, provider, status):
    # OpenSandbox runs the service in every sandbox, so there only a refusal lets grading go on. With another
    # provider, a refused connection (status 0) means that there is no service.
    server.config.inconclusive_verification_retries = 0
    server.config.sandbox_provider = {provider: {}}
    server.config.sandbox_user = "cad"
    sandbox, context = _sealed_sandbox(
        SandboxExecResult("", "", 0),
        SandboxExecResult(json.dumps({"status": status}), "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("", "", 0),
        SandboxExecResult("10", "", 0),
        SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0),
    )
    sandbox.download.side_effect = write_sealed_step
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox", return_value=context),
        patch.object(DeepCADResourcesServer, "_score", AsyncMock(return_value={"reward": 0.82})),
    ):
        result = await server._evaluate("result=1", "box.step")
    assert result["reward"] == 0.82 and not result.get("mask_sample", False)
    assert sandbox.exec.await_count == 6


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service, reason",
    [
        (SandboxExecResult('{"status": 404}', "", 0), "HTTP 404"),
        (SandboxExecResult('{"status": 500}', "", 0), "HTTP 500"),
        (SandboxExecResult('{"status": 302}', "", 0), "HTTP 302"),
        (
            SandboxExecResult("", "Traceback (most recent call last):\nBadStatusLine: x", 1),
            "check failed: Traceback (most recent call last): BadStatusLine: x",
        ),
        (
            SandboxExecResult(
                "", "Traceback (most recent call last):\nhttp.client.RemoteDisconnected: Remote end closed", 1
            ),
            "check failed: Traceback (most recent call last): http.client.RemoteDisconnected: Remote end closed",
        ),
        (
            SandboxExecResult("Traceback (most recent call last):\nTimeoutError: timed out\n", "exit status 1", 1),
            "check failed: Traceback (most recent call last): TimeoutError: timed out exit status 1",
        ),
        (SandboxExecResult('{"status": 0}', "", 0), "refused the connection on port 44772"),
        (SandboxExecResult("", "", 0), "gave no status: Expecting value"),
        (SandboxExecResult('{"state": "ok"}', "", 0), "gave no status: 'status'"),
        (SandboxExecResult("", "", 0, "runtime"), "command service check failed"),
    ],
    ids=[
        "not-found",
        "server-error",
        "redirect",
        "check-crashed",
        "lost-reply",
        "timed-out",
        "no-service-on-opensandbox",
        "no-output",
        "no-status",
        "runtime",
    ],
)
async def test_an_unexpected_command_service_answer_is_retried_then_masked(server, service, reason):
    # On OpenSandbox only a refusal lets grading go on. Any other answer, or no answer, is an infrastructure failure,
    # so the sample is retried and then masked, and the program never runs.
    server.config.inconclusive_verification_retries = 1
    server.config.sandbox_provider = {"opensandbox": {}}
    server.config.sandbox_user = "cad"
    sandboxes = [_sealed_sandbox(SandboxExecResult("", "", 0), service) for _ in range(2)]
    with (
        patch("resources_servers.deepcad.app.AsyncSandbox", side_effect=[context for _, context in sandboxes]),
        patch("resources_servers.deepcad.app.asyncio.sleep", new_callable=AsyncMock) as sleep,
    ):
        result = await server._evaluate("result=1", "box.step")
    assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
    assert result["evaluation_completed"] is False
    assert "command service" in result["failure_reason"] and reason in result["failure_reason"]
    sleep.assert_awaited_once()
    assert [sandbox.exec.await_count for sandbox, _ in sandboxes] == [2, 2]


class _CommandService(http.server.BaseHTTPRequestHandler):
    # A number is the status of the reply. "lost" closes the connection with no reply. "late" replies after the
    # check stops waiting. A redirect (3xx) points to /auth, which answers with the status "then".
    status: int | str = 200
    then: int | None = None
    requests: list[tuple[str, dict | None]] = []
    release = threading.Event()

    def _reply(self, status: int) -> None:
        self.send_response(status)
        if 300 <= status < 400:
            self.send_header("Location", "/auth")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        type(self).requests.append((self.path, None))
        self._reply(type(self).then)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, body))
        if self.path != "/command":
            self._reply(type(self).then)
            return
        if type(self).status == "lost":
            return
        if type(self).status == "late":
            type(self).release.wait(30)
            return
        self._reply(type(self).status)

    def log_message(self, *args) -> None:
        pass


@pytest.mark.parametrize(
    "status, then",
    [
        (200, None),
        (401, None),
        (403, None),
        (None, None),
        ("lost", None),
        ("late", None),
        (301, 401),
        (302, 401),
        (303, 403),
        (307, 401),
        (308, 403),
    ],
    ids=[
        "open",
        "unauthorized",
        "forbidden",
        "no-service",
        "lost-reply",
        "timed-out",
        "moved-then-unauthorized",
        "found-then-unauthorized",
        "see-other-then-forbidden",
        "temporary-redirect-then-unauthorized",
        "permanent-redirect-then-forbidden",
    ],
)
def test_the_command_service_check_reports_what_the_service_answers(status, then):
    # The check runs for real against a local service on a free port. Status 0 means only a refused connection. A
    # lost reply or a timeout fails the check, so the caller retries the sample. A redirect is not followed, so the
    # check reports the redirect and not the answer of the endpoint that it points to.
    if status is None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        service = None
    else:
        handler = type(
            "Handler",
            (_CommandService,),
            {"status": status, "then": then, "requests": [], "release": threading.Event()},
        )
        service = http.server.HTTPServer(("127.0.0.1", 0), handler)
        port = service.server_address[1]
        threading.Thread(target=service.serve_forever, daemon=True).start()
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", EXEC_SERVICE_PROBE, str(port)],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"},
        )
    finally:
        if service is not None:
            handler.release.set()
            service.shutdown()
            service.server_close()
    if isinstance(status, str):
        assert done.returncode != 0 and not done.stdout.strip()
        assert ("RemoteDisconnected" if status == "lost" else "TimeoutError") in done.stderr
    else:
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout.strip().splitlines()[-1]) == {"status": status or 0}
    if service is not None:
        assert handler.requests == [("/command", {"command": "true", "background": True})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, then, outcome",
    [
        (401, None, "graded"),
        (403, None, "graded"),
        (200, None, "masked at once"),
        (301, 401, "retried"),
        (302, 401, "retried"),
        (303, 403, "retried"),
        (307, 401, "retried"),
        (308, 403, "retried"),
    ],
    ids=[
        "unauthorized",
        "forbidden",
        "open",
        "moved-then-unauthorized",
        "found-then-unauthorized",
        "see-other-then-forbidden",
        "temporary-redirect-then-unauthorized",
        "permanent-redirect-then-forbidden",
    ],
)
async def test_only_a_direct_refusal_by_the_command_service_lets_grading_go_on(
    server, tmp_path, monkeypatch, status, then, outcome
):
    # The real check runs against a local service. A refusal by the endpoint that a redirect points to is not a
    # refusal by the service, so the sample is retried, then masked, and the program never runs.
    server.config.inconclusive_verification_retries = 1
    server.config.sandbox_provider = {"opensandbox": {}}
    server.config.sandbox_user = "cad"
    server.config.sandbox_python = sys.executable
    handler = type(
        "Handler", (_CommandService,), {"status": status, "then": then, "requests": [], "release": threading.Event()}
    )
    service = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=service.serve_forever, daemon=True).start()
    monkeypatch.setattr("resources_servers.deepcad.app.EXEC_SERVICE_PORT", service.server_address[1])

    def sandbox_for_one_attempt() -> tuple[AsyncMock, MagicMock]:
        sandbox, context = _sealed_sandbox()
        results = [
            SandboxExecResult("", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("10", "", 0),
            SandboxExecResult('{"path":"/tmp/deepcad-sealed-test/prediction.step"}', "", 0),
        ]

        async def run(command: str, **kwargs) -> SandboxExecResult:
            if shlex.quote(EXEC_SERVICE_PROBE) in command:
                return _run_locally(tmp_path, command)
            return results.pop(0)

        sandbox.exec.side_effect = run
        sandbox.download.side_effect = write_sealed_step
        return sandbox, context

    sandboxes = [sandbox_for_one_attempt() for _ in range(2)]
    scorer = AsyncMock(return_value={"reward": 0.82})
    try:
        with (
            patch("resources_servers.deepcad.app.AsyncSandbox", side_effect=[context for _, context in sandboxes]),
            patch("resources_servers.deepcad.app.asyncio.sleep", new_callable=AsyncMock),
            patch.object(DeepCADResourcesServer, "_score", scorer),
        ):
            result = await server._evaluate("result=1", "box.step")
    finally:
        service.shutdown()
        service.server_close()
    attempts = 2 if outcome == "retried" else 1
    assert handler.requests == [("/command", {"command": "true", "background": True})] * attempts
    if outcome == "graded":
        assert result["reward"] == 0.82 and not result.get("mask_sample", False)
        assert [sandbox.exec.await_count for sandbox, _ in sandboxes] == [6, 0]
        return
    assert result["mask_sample"] and result["failure_kind"] == PROVIDER_UNAVAILABLE
    assert result["evaluation_completed"] is False and result["reward"] == 0
    expected = "per-sandbox token" if outcome == "masked at once" else f"HTTP {status}"
    assert expected in result["failure_reason"]
    # The program never ran.
    assert [sandbox.exec.await_count for sandbox, _ in sandboxes] == [2, 2 if attempts == 2 else 0]
    scorer.assert_not_awaited()
