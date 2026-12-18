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
import asyncio
import importlib
import json
import os
from pathlib import Path

import pytest
from PIL import Image

from nemo_gym.core import PROVIDER_OOM_KILLED, PROVIDER_UNAVAILABLE, NgFailureEvent, RequestFailureLog
from nemo_gym.sandbox import SandboxExecResult


module = importlib.import_module("resources_servers.vision2code.render")


@pytest.fixture
def fake_sandbox(monkeypatch):
    instances = []

    class FakeSandbox:
        mode = "ok"
        gate = None
        stop_gate = None

        def __init__(self, provider, spec):
            self.spec = spec
            self.environment = dict(os.environ)
            self.provider = provider
            self.uploads = {}
            self.commands = []
            self.stopped = False
            self.stop_calls = 0
            self.downloaded = False
            self.entered = asyncio.Event()
            self.stop_entered = asyncio.Event()
            instances.append(self)

        async def start(self):
            if self.mode == "create_failure":
                raise RuntimeError("unpack failed")
            if self.mode == "cancel_start":
                self.entered.set()
                await self.gate.wait()

        async def upload(self, local_path, remote_path):
            self.uploads[remote_path] = Path(local_path).read_text()

        async def exec(self, command, **kwargs):
            self.commands.append(command)
            if "mountinfo" in command:
                if self.mode == "isolation_failure":
                    return SandboxExecResult("", "unshare denied", 1)
                if self.mode == "mount_failure":
                    return SandboxExecResult('{"unexpected":["/run/secrets"]}', "", 1)
                return SandboxExecResult('{"mounts":["/","/workspace"],"unexpected":[]}', "", 0)
            if "launcher.py" in command:
                self.entered.set()
                if self.mode == "cancel_exec":
                    await self.gate.wait()
                if self.mode == "timeout":
                    return SandboxExecResult("", "deadline", 125, "timeout")
                if self.mode == "code_error":
                    return SandboxExecResult("", "SyntaxError", 1)
                if self.mode == "runtime_failure":
                    return SandboxExecResult("", "lost init", 125, "sandbox")
                if self.mode == "exit_137":
                    return SandboxExecResult("", "", 137)
                if self.mode == "provider_failure_137":
                    return SandboxExecResult("", "lost init", 137, "sandbox")
                return SandboxExecResult("rendered", "", 0)
            assert kwargs["cwd"] == "/"
            if self.mode == "inspection_failure":
                return SandboxExecResult("", "inspection unavailable", 1)
            info = {
                "exists": self.mode != "missing_output",
                "regular": self.mode != "symlink",
                "readable": self.mode != "unreadable",
                "bytes": module.MAX_BYTES + 1 if self.mode == "oversized" else 100,
            }
            return SandboxExecResult(json.dumps(info), "", 0)

        async def download(self, remote_path, local_path):
            assert not self.stopped
            self.downloaded = True
            if self.mode == "download_failure":
                raise OSError("transfer error")
            if self.mode == "invalid":
                Path(local_path).write_text("bad PNG")
            else:
                Image.new("RGB", (40, 50), "white").save(local_path)
                if self.mode == "invalid_checksum":
                    data = bytearray(Path(local_path).read_bytes())
                    chunk = data.index(b"IDAT")
                    length = int.from_bytes(data[chunk - 4 : chunk], "big")
                    data[chunk + 4 + length] ^= 1  # Corrupt the CRC while keeping the image data intact.
                    Path(local_path).write_bytes(data)

        async def stop(self):
            self.stop_calls += 1
            self.stop_entered.set()
            if self.stop_gate is not None:
                await self.stop_gate.wait()
            if self.mode == "stop_failure" or (self.mode == "transient_stop_failure" and self.stop_calls == 1):
                raise RuntimeError("failed to stop")
            self.stopped = True

    monkeypatch.setattr(module, "AsyncSandbox", FakeSandbox)
    return FakeSandbox, instances


async def attempt(tmp_path, **kwargs):
    return await module.render(
        code="print('hello')",
        width=40,
        height=50,
        image="/local.sqsh",
        provider={"enroot": {}},
        artifact_dir=tmp_path,
        timeout=60,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,status",
    [
        ("ok", "ok"),
        ("code_error", "code_error"),
        ("exit_137", "code_error"),
        ("provider_failure_137", "infrastructure_failure"),
        ("timeout", "timeout"),
        ("missing_output", "missing_output"),
        ("symlink", "invalid_output"),
        ("unreadable", "invalid_output"),
        ("oversized", "invalid_output"),
        ("invalid", "invalid_output"),
        ("invalid_checksum", "invalid_output"),
        ("create_failure", "infrastructure_failure"),
        ("isolation_failure", "infrastructure_failure"),
        ("inspection_failure", "infrastructure_failure"),
        ("mount_failure", "infrastructure_failure"),
        ("runtime_failure", "infrastructure_failure"),
        ("download_failure", "infrastructure_failure"),
        ("stop_failure", "infrastructure_failure"),
    ],
)
async def test_lifecycle(fake_sandbox, tmp_path, mode, status):
    cls, instances = fake_sandbox
    cls.mode = mode
    previous = dict(os.environ)
    result = await attempt(tmp_path)
    assert dict(os.environ) == previous
    assert instances[0].environment["ENROOT_MOUNT_HOME"] == "no"
    assert instances[0].provider["enroot"]["create"]["rw"] is False
    assert instances[0].provider["enroot"]["create"]["mount_point"] == "/workspace"
    assert result.status == status
    assert instances[0].stopped == (mode != "stop_failure")
    assert json.loads((tmp_path / "execution.json").read_text())["status"] == status
    if mode != "create_failure":
        assert set(instances[0].uploads) == {"/workspace/code.py", "/workspace/launcher.py"}
        assert instances[0].commands[0].startswith("/usr/bin/env -i ")
        assert "unshare --user --map-current-user --net" in instances[0].commands[0]
    if mode in {"symlink", "unreadable", "oversized", "missing_output", "isolation_failure", "mount_failure"}:
        assert not instances[0].downloaded
    if mode in {"isolation_failure", "mount_failure"}:
        assert not any("launcher.py" in command for command in instances[0].commands)
    if mode == "ok":
        assert (result.width, result.height, result.dimension_mismatch) == (40, 50, False)
        assert (tmp_path / "output.png").exists()
    if mode in {"invalid", "invalid_checksum"}:
        assert not (tmp_path / "output.png").exists()
    if mode == "invalid_checksum":
        assert "bad header checksum" in result.diagnostics["validation_error"]
    if mode == "exit_137":
        assert result.diagnostics["execution"]["return_code"] == 137
        assert result.diagnostics["execution"]["error_type"] is None
        assert not instances[0].downloaded


@pytest.mark.asyncio
async def test_dimensions_are_diagnostics(fake_sandbox, tmp_path):
    result = await module.render(
        code="", width=80, height=90, image="/local.sqsh", provider={"enroot": {}}, artifact_dir=tmp_path, timeout=60
    )
    assert result.status == "ok"
    assert result.dimension_mismatch is True
    assert Image.open(tmp_path / "output.png").size == (40, 50)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["cancel_start", "cancel_exec"])
async def test_cancellation_waits_for_cleanup(fake_sandbox, tmp_path, stage):
    cls, instances = fake_sandbox
    cls.mode = stage
    cls.gate = asyncio.Event()
    cls.stop_gate = asyncio.Event()
    task = asyncio.create_task(attempt(tmp_path))
    while not instances:
        await asyncio.sleep(0)
    await asyncio.wait_for(instances[0].entered.wait(), timeout=5)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    cls.gate.set()
    for _ in range(10):
        await asyncio.sleep(0)
    task.cancel()  # Repeated cancellation cannot orphan the stop task.
    cls.stop_gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert instances[0].stopped
    assert json.loads((tmp_path / "execution.json").read_text())["status"] == "cancelled"


@pytest.mark.asyncio
async def test_concurrent_attempts_do_not_share_files(fake_sandbox, tmp_path):
    results = await asyncio.gather(*(attempt(tmp_path / str(i)) for i in range(4)))
    assert all(r.status == "ok" for r in results)
    assert len(fake_sandbox[1]) == 4
    assert all(s.stopped for s in fake_sandbox[1])
    assert len(list(tmp_path.glob("*/output.png"))) == 4


@pytest.mark.parametrize(
    "text",
    [
        "print(1)",
        "```python\nprint(1)\n```",
        "```py\nprint(1)\n```",
        "```PYTHON\nprint(1)\n```",
        "```\nprint(1)\n```",
        "Here is the code:\n```python\nprint(1)\n```\nThis recreates the image.",
        "<think>Consider this draft:\n```python\nprint(0)\n```</think>\nprint(1)",
        "Reasoning without an opening tag.</think>\nprint(1)",
        "<think>print(1)",
        "```python\nprint(0)\n```\nFinal program:\n```python\nprint(1)\n```",
        "```python print(1)```",
        "```python\nprint(1)\n```\n```python\nunfinished draft",
    ],
)
def test_code_normalization(text):
    assert module.normalize_code(text) == "print(1)\n"


@pytest.mark.parametrize("text", ["this is not python !", "```python\nprint(1)"])
def test_code_normalization_preserves_invalid_or_unclosed_programs(text):
    assert module.normalize_code(text) == text + "\n"


@pytest.mark.parametrize("fenced", [False, True])
@pytest.mark.parametrize("literal", ["```py```", "<think>visible</think>", "</think>", "<think>"])
def test_code_normalization_preserves_python_strings(literal: str, fenced: bool) -> None:
    code = f"label = {literal!r}\nprint(label)"
    text = f"```python\n{code}\n```" if fenced else code
    assert module.normalize_code(text) == code + "\n"


@pytest.mark.parametrize("final", ["print(1)", "this is not python !", "label = '</think>'", ""])
def test_code_normalization_ignores_reasoning_fences_and_preserves_final(final: str) -> None:
    text = (
        "<think>A draft:\n```python\nprint(0)\n```\n</think>\n"
        f"```python\nprint(2)\n```\nFinal:\n```python\n{final}\n```\n"
        "```python\nunfinished draft"
    )
    assert module.normalize_code(text) == final.strip() + "\n"


@pytest.mark.parametrize("language", ["text", "json"])
@pytest.mark.parametrize("position", ["before", "reasoning", "after"])
def test_code_normalization_skips_non_python_fences(language: str, position: str) -> None:
    notes = f"```{language}\nUse a white background.\n```"
    program = "```python\nprint(1)\n```"
    if position == "before":
        text = f"Notes:\n{notes}\n{program}"
    elif position == "reasoning":
        text = f"<think>\n{notes}\n</think>\n{program}"
    else:
        text = f"{program}\n{notes}"
    assert module.normalize_code(text) == "print(1)\n"


@pytest.mark.parametrize("kind", ["symlink", "bytes", "pixels", "corrupt"])
def test_output_limits(tmp_path, kind):
    path = tmp_path / "output.png"
    if kind == "symlink":
        target = tmp_path / "target.png"
        Image.new("RGB", (40, 40)).save(target)
        path.symlink_to(target)
    elif kind == "bytes":
        with path.open("wb") as f:
            f.truncate(module.MAX_BYTES + 1)
    elif kind == "pixels":
        Image.new("1", (5001, 5000)).save(path)
    else:
        path.write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises((ValueError, OSError)):
        module.validate_image(path)


@pytest.mark.asyncio
async def test_cancellation_during_stop_is_recorded(fake_sandbox, tmp_path):
    cls, instances = fake_sandbox
    cls.stop_gate = asyncio.Event()
    task = asyncio.create_task(attempt(tmp_path))
    while not instances:
        await asyncio.sleep(0)
    await instances[0].stop_entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    cls.stop_gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert instances[0].stopped
    assert json.loads((tmp_path / "execution.json").read_text())["status"] == "cancelled"


@pytest.mark.asyncio
async def test_transient_cleanup_failure_preserves_render(fake_sandbox, tmp_path):
    cls, instances = fake_sandbox
    cls.mode = "transient_stop_failure"
    pending = {}
    result = await attempt(tmp_path, pending_cleanup=pending)
    assert result.status == "ok" and result.diagnostics["stopped"]
    assert instances[0].stop_calls == 2 and instances[0].stopped
    assert result.diagnostics["cleanup_errors"] == ["RuntimeError: failed to stop"]
    assert not pending


@pytest.mark.asyncio
async def test_failed_cleanup_retains_same_handle_for_later_retry(fake_sandbox, tmp_path):
    cls, instances = fake_sandbox
    cls.mode = "stop_failure"
    pending = {}
    result = await attempt(tmp_path, pending_cleanup=pending)
    assert result.status == "infrastructure_failure" and not result.diagnostics["stopped"]
    assert pending == {tmp_path: instances[0]} and instances[0].stop_calls == 2
    cls.mode = "ok"
    diagnostics = {}
    assert await module.stop_sandbox(pending[tmp_path], attempts=2, diagnostics=diagnostics)
    assert instances[0].stopped and diagnostics["stopped"]


@pytest.mark.asyncio
async def test_cancellation_during_failed_cleanup_retains_handle(fake_sandbox, tmp_path):
    cls, instances = fake_sandbox
    cls.mode = "stop_failure"
    cls.stop_gate = asyncio.Event()
    pending = {}
    task = asyncio.create_task(attempt(tmp_path, pending_cleanup=pending))
    while not instances:
        await asyncio.sleep(0)
    await instances[0].stop_entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    cls.stop_gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert pending[tmp_path] is instances[0]
    saved = json.loads((tmp_path / "execution.json").read_text())
    assert saved["status"] == "cancelled" and not saved["diagnostics"]["stopped"]


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP", "GIF", "TIFF", "BMP"])
def test_output_validation_uses_contents_not_filename(tmp_path, image_format):
    path = tmp_path / "output.png"
    Image.new("RGB", (80, 60), "red").save(path, format=image_format)
    assert module.validate_image(path) == (80, 60)


@pytest.fixture
def remote_sandbox(monkeypatch):
    """A provider other than Enroot: the program runs as an unprivileged user, and a root check snapshots the output."""
    instances = []

    class RemoteSandbox:
        snapshot = "/tmp/vision2code-output-abc_123/output.png"
        chown_code = 0
        output = None
        program_error = None

        def __init__(self, provider, spec):
            self.provider, self.spec = provider, spec
            self.calls, self.downloads = [], []
            instances.append(self)

        async def start(self):
            pass

        async def upload(self, local_path, remote_path):
            pass

        async def exec(self, command, **kwargs):
            self.calls.append((command, kwargs))
            if command.startswith("chown"):
                return SandboxExecResult("", "", self.chown_code)
            if "launcher.py" in command:
                if self.program_error:
                    raise self.program_error
                return SandboxExecResult("rendered", "", 0)
            info = {"exists": True, "regular": True, "readable": True, "bytes": 100, "path": self.snapshot}
            return SandboxExecResult(json.dumps(self.output or info), "", 0)

        async def download(self, remote_path, local_path):
            self.downloads.append(remote_path)
            Image.new("RGB", (40, 50), "white").save(local_path)

        async def stop(self):
            pass

    monkeypatch.setattr(module, "AsyncSandbox", RemoteSandbox)
    return RemoteSandbox, instances


async def remote_attempt(tmp_path):
    return await module.render(
        code="print('hello')",
        width=40,
        height=50,
        image="registry.example/vision2code-render:1",
        provider={"opensandbox": {"connection": {"domain": "https://sandbox.example"}}},
        artifact_dir=tmp_path,
        timeout=60,
        resources=module.SandboxResources(cpu=2, memory_mib=2048),
        metadata={"team": "rl"},
    )


@pytest.mark.asyncio
async def test_remote_render_runs_program_unprivileged_without_egress(remote_sandbox, tmp_path):
    _, instances = remote_sandbox
    result = await remote_attempt(tmp_path)
    assert result.status == "ok" and (result.width, result.height) == (40, 50)
    (sandbox,) = instances
    assert sandbox.spec.image == "registry.example/vision2code-render:1"
    assert sandbox.spec.provider_options == {"network_policy": {"defaultAction": "deny", "egress": []}}
    assert sandbox.spec.resources == module.SandboxResources(cpu=2, memory_mib=2048)
    assert sandbox.spec.metadata == {"team": "rl"}
    (chown, _), (program, as_program), (check, as_check) = sandbox.calls
    assert chown == "chown nobody /workspace"
    assert "launcher.py" in program and as_program["user"] == "nobody"
    assert as_check == {"cwd": "/", "timeout_s": 15, "user": "root"}
    assert check.endswith(f" {module.MAX_BYTES}") and "vision2code-output-" in check
    # The mount probe and unshare belong to Enroot; the remote sandbox is the boundary.
    assert all("mountinfo" not in command and "unshare" not in command for command, _ in sandbox.calls)
    assert sandbox.downloads == ["/tmp/vision2code-output-abc_123/output.png"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot", [None, "/workspace/output.png", "/tmp/vision2code-output-x/../../etc/output.png", "/etc/passwd"]
)
async def test_remote_render_downloads_only_the_snapshot(remote_sandbox, tmp_path, snapshot):
    cls, instances = remote_sandbox
    cls.snapshot = snapshot
    result = await remote_attempt(tmp_path)
    assert result.status == "infrastructure_failure"
    assert instances[0].downloads == []


@pytest.mark.asyncio
async def test_remote_render_runs_no_code_without_its_workspace(remote_sandbox, tmp_path):
    cls, instances = remote_sandbox
    cls.chown_code = 1
    result = await remote_attempt(tmp_path)
    assert result.status == "infrastructure_failure"
    assert [command for command, _ in instances[0].calls] == ["chown nobody /workspace"]


def _snapshot(tmp_path, make, limit=module.MAX_BYTES, *, as_root=False):
    import subprocess
    import sys

    output = tmp_path / "workspace" / "output.png"
    output.parent.mkdir()
    make(output)
    script = module.SNAPSHOT_OUTPUT.replace("/workspace/output.png", str(output))
    # A user namespace maps this user to root, which can open files that their owner cannot read, as in OpenSandbox.
    prefix = ["unshare", "--user", "--map-root-user"] if as_root else []
    completed = subprocess.run(
        [*prefix, sys.executable, "-I", "-c", script, str(limit)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return json.loads(completed.stdout)


def _snapshot_with_open_error(tmp_path, code):
    import subprocess
    import sys

    # The program left a file. The open fails with the given errno, as from a symbolic link or a broken disk.
    output = tmp_path / "workspace" / "output.png"
    output.parent.mkdir()
    output.write_bytes(b"png bytes")
    inject = (
        f"import errno, os\ndef fail(*args, **kwargs):\n    raise OSError(errno.{code}, 'injected')\nos.open = fail\n"
    )
    script = inject + module.SNAPSHOT_OUTPUT.replace("/workspace/output.png", str(output))
    return subprocess.run(
        [sys.executable, "-I", "-c", script, str(module.MAX_BYTES)], capture_output=True, text=True, timeout=30
    )


@pytest.mark.parametrize("code", ["ELOOP", "ENXIO", "EACCES", "EPERM"])
def test_snapshot_counts_an_output_it_cannot_open_as_invalid(tmp_path, code):
    completed = _snapshot_with_open_error(tmp_path, code)
    assert completed.returncode == 0
    info = json.loads(completed.stdout)
    assert info["exists"] and not info["regular"] and info["path"] is None


@pytest.mark.parametrize("code", ["EIO", "ENFILE"])
def test_snapshot_fails_on_other_open_errors(tmp_path, code):
    # A failed inspection is an infrastructure failure, which verify() retries and then masks.
    completed = _snapshot_with_open_error(tmp_path, code)
    assert completed.returncode != 0 and completed.stdout == ""
    assert f"[Errno {getattr(__import__('errno'), code)}] injected" in completed.stderr


def _can_map_root() -> bool:
    import subprocess

    try:
        return subprocess.run(["unshare", "--user", "--map-root-user", "true"], timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def test_snapshot_copies_a_regular_output_into_a_private_directory(tmp_path):
    info = _snapshot(tmp_path, lambda path: path.write_bytes(b"png bytes"))
    assert module.SNAPSHOT_PATH.fullmatch(info["path"])
    snapshot = Path(info["path"])
    try:
        assert snapshot.read_bytes() == b"png bytes" and info["bytes"] == 9
        assert info["exists"] and info["regular"] and info["readable"]
        assert snapshot.parent.stat().st_mode & 0o777 == 0o700
    finally:
        snapshot.unlink()
        snapshot.parent.rmdir()


@pytest.mark.parametrize(
    "make,expected",
    [
        (lambda path: None, {"exists": False, "path": None}),
        (lambda path: path.symlink_to("/etc/hostname"), {"exists": True, "readable": False, "path": None}),
        (lambda path: os.mkfifo(path), {"exists": True, "regular": False, "path": None}),
        (lambda path: path.mkdir(), {"exists": True, "regular": False, "path": None}),
        (lambda path: path.write_bytes(b"x" * 11), {"exists": True, "regular": True, "bytes": 11, "path": None}),
    ],
    ids=["missing", "symlink", "fifo", "directory", "oversized"],
)
def test_snapshot_refuses_what_it_must_not_copy(tmp_path, make, expected):
    info = _snapshot(tmp_path, make, limit=10)
    assert {key: info[key] for key in expected} == expected


@pytest.mark.parametrize("mode,readable", [(0o000, False), (0o200, False), (0o044, False), (0o400, True)])
@pytest.mark.parametrize("as_root", [False, True], ids=["owner", "root"])
def test_snapshot_reads_an_output_only_if_its_owner_can(tmp_path, mode, readable, as_root):
    # The Enroot check runs as the owner. The OpenSandbox check runs as root, so it must not trust a successful open.
    if as_root and not _can_map_root():
        pytest.skip("Needs an unprivileged user namespace")

    def make(path):
        path.write_bytes(b"png bytes")
        path.chmod(mode)

    info = _snapshot(tmp_path, make, as_root=as_root)
    assert info["exists"] and info["readable"] is readable
    if as_root:
        # Root opened the file, so the owner bit, not a refused open, decided.
        assert info["regular"]
    if readable:
        snapshot = Path(info["path"])
        assert snapshot.read_bytes() == b"png bytes"
        snapshot.unlink()
        snapshot.parent.rmdir()
    else:
        assert info["path"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output",
    [
        {"exists": True, "regular": False, "readable": True, "bytes": 0, "path": None},
        {"exists": True, "regular": True, "readable": False, "bytes": 0, "path": None},
    ],
    ids=["directory", "unreadable"],
)
async def test_remote_render_scores_a_directory_or_unreadable_output_as_invalid(remote_sandbox, tmp_path, output):
    # The program's own output, not the infrastructure, so verify() scores it and does not mask it.
    cls, instances = remote_sandbox
    cls.output = output
    result = await remote_attempt(tmp_path)
    assert result.status == "invalid_output"
    assert instances[0].downloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [True, False], ids=["confirmed-oom", "other-failure"])
async def test_remote_render_counts_only_a_confirmed_out_of_memory_kill(remote_sandbox, tmp_path, confirmed):
    # A confirmed out-of-memory kill during the program gives code_error, which verify() scores as one unmasked zero.
    # Any other provider failure stays an infrastructure failure, which verify() retries and then masks.
    cls, instances = remote_sandbox
    cls.program_error = NgFailureEvent(
        boundary="sandbox",
        failure_kind=PROVIDER_OOM_KILLED if confirmed else PROVIDER_UNAVAILABLE,
        failure_reason="Sandbox was OOM-killed" if confirmed else "Sandbox ended for an unknown reason",
    )
    with RequestFailureLog.capture() as log:
        result = await remote_attempt(tmp_path)
        report = log.reply_report(None)
    (sandbox,) = instances
    assert sandbox.downloads == []
    # The output is not checked after the program fails.
    assert len(sandbox.calls) == 2
    recorded = [event.failure_kind for event in report.events.values()]
    if confirmed:
        assert result.status == "code_error"
        assert result.diagnostics["execution"]["failure_kind"] == PROVIDER_OOM_KILLED
        assert "memory limit" in result.diagnostics["execution"]["stderr"]
        assert recorded == [PROVIDER_OOM_KILLED]
    else:
        assert result.status == "infrastructure_failure"
        assert "unknown reason" in result.diagnostics["error"]
        assert recorded == []
