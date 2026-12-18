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
import contextlib
import logging
import os
import signal
import sys
from json import loads
from pathlib import Path
from shlex import join, quote

import pytest

from nemo_gym.agents.utils.supervisor_client import SUPERVISOR_SCRIPT, exec_timeout
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SandboxSpec, SandboxStatus
from nemo_gym.sandbox.providers.local import LocalProvider
from nemo_gym.sandbox.providers.registry import create_provider


pytestmark = pytest.mark.sandbox


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc is required")
@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("startup_delay", [0, 1.5])
async def test_supervisor_deadline_finishes_before_provider_hard_timeout(
    tmp_path: Path, detached: bool, startup_delay: float
) -> None:
    provider = LocalProvider()
    handle = await provider.create(SandboxSpec(workdir=str(tmp_path)))
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import pathlib, signal, subprocess, sys, time\n"
        f"time.sleep({startup_delay})\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        f"start_new_session={detached})\n"
        "pathlib.Path('child.pid.tmp').write_text(str(child.pid))\n"
        "pathlib.Path('child.pid.tmp').replace('child.pid')\n"
        "time.sleep(60)\n"
    )
    receipt_path = tmp_path / "cleanup.json"
    expire_path = tmp_path / "expire.request"
    child_path = tmp_path / "child.pid"
    command = (
        join(
            [
                "bash",
                str(SUPERVISOR_SCRIPT),
                "--timeout",
                "60",
                "--cleanup-timeout",
                "0.5",
                "--receipt",
                str(receipt_path),
                "--stop-file",
                str(tmp_path / "stop.request"),
                "--expire-file",
                str(expire_path),
                "--",
                sys.executable,
                "-I",
                str(worker),
            ]
        )
        + f" >{quote(str(tmp_path / 'output.log'))} 2>&1"
    )
    execution = asyncio.create_task(
        provider.exec(handle, command, timeout_s=exec_timeout(timeout=5, cleanup_timeout=0.5))
    )
    try:
        # Expire only after the worker installed SIG_IGN and spawned its child.
        # The old one-second deadline could kill a cold Python before either.
        async with asyncio.timeout(20):
            while not child_path.exists():
                assert not execution.done(), "supervisor exited before the worker was ready"
                await asyncio.sleep(0.05)
        expire_path.touch()
        # The fallback deadline exceeds the provider's hard timeout, so ignoring
        # the expiry request cannot pass through a later natural timeout.
        result = await execution
        assert result.error_type is None, result.stderr
        assert result.return_code == 0
        receipt = loads(receipt_path.read_text())
        assert receipt["cleanup_confirmed"] is True
        assert receipt["timed_out"] is True
        assert receipt["return_code"] == 128 + signal.SIGKILL
        assert receipt["error"] is None
        child_pid = int(child_path.read_text())
        # A killed tool may linger as a zombie until init reaps it; it can no longer run.
        stat = Path(f"/proc/{child_pid}/stat")
        assert not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] in "ZX", "in-flight tool survived"
    finally:
        if not execution.done():
            execution.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await execution
        if (tmp_path / "child.pid").exists():
            try:
                os.kill(int((tmp_path / "child.pid").read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        await provider.close(handle)


async def test_exec_runs_in_the_workspace_with_layered_env(tmp_path: Path) -> None:
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec(env={"FROM_SPEC": "spec", "OVERRIDDEN": "spec"}))

    result = await provider.exec(
        handle,
        "pwd && echo $FROM_SPEC $OVERRIDDEN $FROM_CALL",
        env={
            "OVERRIDDEN": "call",
            "FROM_CALL": "call",
        },
    )

    workspace, cwd, values = handle.raw["workspace"], *result.stdout.splitlines()
    assert result.return_code == 0 and result.error_type is None
    assert Path(cwd).resolve() == workspace.resolve()
    assert values.split() == ["spec", "call", "call"]
    assert workspace.parent == tmp_path


async def test_exec_runs_an_argument_list_without_the_shell(tmp_path: Path) -> None:
    # The configured shell does not exist: shell text cannot start, an argument list never needs it.
    provider = LocalProvider(workspace_root=str(tmp_path), shell=str(tmp_path / "no-such-shell"))
    assert provider.exec_takes_argv()
    handle = await provider.create(SandboxSpec(env={"FROM_SPEC": "spec"}))
    show = "import os, sys; print(os.getcwd(), os.environ['FROM_SPEC'], os.environ['FROM_CALL'], sys.argv[1:])"

    result = await provider.exec(handle, [sys.executable, "-c", show, "a;b $HOME", "*"], env={"FROM_CALL": "call"})

    workspace, spec, call, received = result.stdout.split(" ", 3)
    assert (result.return_code, result.error_type) == (0, None)
    assert Path(workspace).resolve() == handle.raw["workspace"].resolve()
    assert (spec, call) == ("spec", "call")
    assert received.strip() == "['a;b $HOME', '*']"
    with pytest.raises(FileNotFoundError):
        await provider.exec(handle, "true")


@pytest.mark.parametrize(
    "program, return_code, same_as_shell_text",
    [
        ("no-such-program", 127, True),
        ("{scratch}/missing/program", 127, True),
        ("{scratch}/data/program", 127, False),  # under a file: shells disagree on 126 or 127
        ("{scratch}/data", 126, True),  # not executable
        ("{scratch}", 126, True),  # a directory
    ],
)
async def test_an_argument_list_whose_program_cannot_start_is_a_command_failure_like_shell_text(
    tmp_path: Path, program: str, return_code: int, same_as_shell_text: bool
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "data").write_text("not a program")
    provider = LocalProvider(workspace_root=str(tmp_path / "workspaces"))
    handle = await provider.create(SandboxSpec())
    program = program.format(scratch=scratch)

    result = await provider.exec(handle, [program, "argument"])

    assert (result.return_code, result.error_type, result.stdout) == (return_code, None, None)
    assert program in result.stderr
    if same_as_shell_text:
        shell_text = await provider.exec(handle, quote(program))
        assert (shell_text.return_code, shell_text.error_type) == (return_code, None)


async def test_a_working_directory_that_cannot_be_used_raises_for_an_argument_list_too(tmp_path: Path) -> None:
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec())
    missing = str(tmp_path / "missing")

    for command in (["true"], "true"):
        with pytest.raises(FileNotFoundError) as caught:
            await provider.exec(handle, command, cwd=missing)
        assert caught.value.filename == missing


async def test_public_sandbox_api_runs_an_argument_list_literally_and_shell_text_expanded(tmp_path: Path) -> None:
    async with AsyncSandbox(create_provider({"local": {"workspace_root": str(tmp_path)}})) as sandbox:
        await sandbox.start(SandboxSpec(env={"HOME": "/home/agent"}))
        argv = await sandbox.exec(["printf", "%s", "a;b $HOME"])
        text = await sandbox.exec('printf %s "a;b $HOME"')
    assert (argv.return_code, argv.stdout) == (0, "a;b $HOME")
    assert (text.return_code, text.stdout) == (0, "a;b /home/agent")


async def test_exec_leaves_run_session_secrets_out_of_the_command_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEMO_GYM_RUN_SESSION_SECRET_0123456789ABCDEF", "secret")
    monkeypatch.setenv("KEPT", "kept")
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec())

    result = await provider.exec(handle, "echo ${NEMO_GYM_RUN_SESSION_SECRET_0123456789ABCDEF:-unset} $KEPT")

    assert result.return_code == 0 and result.error_type is None
    assert result.stdout.split() == ["unset", "kept"]
    await provider.close(handle)


async def test_exec_leaves_the_runs_token_out_of_the_command_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEMO_GYM_RUN_TOKEN", "the-token")
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec())

    result = await provider.exec(handle, "echo ${NEMO_GYM_RUN_TOKEN:-unset}")

    assert result.return_code == 0 and result.stdout.split() == ["unset"]
    await provider.close(handle)


async def test_command_failure_is_reported_not_raised(tmp_path: Path) -> None:
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec())

    result = await provider.exec(handle, "echo out && echo err >&2 && exit 7")

    assert (result.return_code, result.error_type) == (7, None)
    assert result.stdout.strip() == "out" and result.stderr.strip() == "err"


async def test_timeout_kills_the_whole_process_tree(tmp_path: Path) -> None:
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec())
    marker = tmp_path / "survived"

    result = await provider.exec(handle, f"(sleep 1 && touch {marker}) & sleep 30", timeout_s=0.2)

    assert result.return_code == 125 and result.error_type == "timeout"
    await asyncio.sleep(2)
    assert not marker.exists(), "backgrounded child outlived the timed-out command"


@pytest.mark.parametrize("shell_waits", [True, False])
@pytest.mark.parametrize("interruption", ["cancellation", "timeout"])
async def test_interrupted_command_kills_the_whole_process_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell_waits: bool, interruption: str
) -> None:
    started = asyncio.Event()
    create_subprocess_exec = asyncio.create_subprocess_exec

    async def record_process(*args, **kwargs) -> asyncio.subprocess.Process:
        process = await create_subprocess_exec(*args, **kwargs)
        # Start the provider's timeout only after the child is ready and, when
        # requested, the shell has exited while the child still holds its pipes.
        while not (tmp_path / "ready").exists() or (not shell_waits and process.returncode is None):
            await asyncio.sleep(0.01)
        started.set()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record_process)
    sandbox = AsyncSandbox(create_provider({"local": {}}))
    await sandbox.start(SandboxSpec(workdir=str(tmp_path)))
    async with sandbox:
        command = "(touch ready && while [ ! -e release ]; do sleep 0.01; done; touch survived) &"
        task = asyncio.create_task(
            sandbox.exec(
                command + (" wait" if shell_waits else ""), timeout_s=0.2 if interruption == "timeout" else None
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=5)

            assert not task.done(), "The child must still hold the command's output pipes open."
            if interruption == "cancellation":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=10)
            else:
                result = await asyncio.wait_for(task, timeout=10)
                assert result.return_code == 125 and result.error_type == "timeout"
                assert result.stdout is None and result.stderr == "local command timed out after 0.2s"

            (tmp_path / "release").touch()
            await asyncio.sleep(2)
            assert not (tmp_path / "survived").exists(), f"backgrounded child outlived {interruption}"
        finally:
            (tmp_path / "release").touch()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


async def test_timeout_returns_even_when_a_child_escapes_the_process_group(tmp_path: Path) -> None:
    # setsid/nohup/daemonized children survive killpg and hold the pipes open, so the
    # provider must never wait on output again after a timeout.
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec())

    # The escaped child outlives the provider's kill, so it exits only once the test releases it.
    release = tmp_path / "release"
    child = (
        f"import os, pathlib, time\nos.setsid()\nwhile not pathlib.Path({str(release)!r}).exists(): time.sleep(0.05)"
    )
    escaped = join(["python3", "-c", child]) + " & sleep 30"
    try:
        result = await asyncio.wait_for(provider.exec(handle, escaped, timeout_s=0.5), timeout=15)
    finally:
        release.touch()

    assert result.return_code == 125 and result.error_type == "timeout"


async def test_create_warns_about_container_fields_it_cannot_honor(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Pointing a container-shaped config at this provider must not silently drop its limits.
    provider = LocalProvider(workspace_root=str(tmp_path))

    with caplog.at_level(logging.WARNING):
        await provider.create(SandboxSpec(image="repo/img", ttl_s=18000, ready_timeout_s=1200, ports=(8080,)))

    assert "image, ttl_s, ready_timeout_s, ports" in caplog.text
    assert "resource limits" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await provider.create(SandboxSpec())
    assert caplog.text == ""


async def test_exec_rejects_running_as_another_user(tmp_path: Path) -> None:
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec())

    with pytest.raises(ValueError, match="cannot run commands as another user"):
        await provider.exec(handle, "id", user="root")


async def test_file_transfer_resolves_relative_paths_against_the_workspace(tmp_path: Path) -> None:
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec())
    workspace = handle.raw["workspace"]
    source = tmp_path / "source.txt"
    source.write_text("payload\n")

    await provider.upload_file(handle, source, "nested/in.txt")
    await provider.download_file(handle, "nested/in.txt", tmp_path / "out" / "relative.txt")
    await provider.download_file(handle, str(workspace / "nested/in.txt"), tmp_path / "out" / "absolute.txt")

    assert (workspace / "nested" / "in.txt").read_text() == "payload\n"
    assert (tmp_path / "out" / "relative.txt").read_text() == "payload\n"
    assert (tmp_path / "out" / "absolute.txt").read_text() == "payload\n"


async def test_close_removes_an_allocated_workspace_but_keeps_a_supplied_one(tmp_path: Path) -> None:
    provider = LocalProvider(workspace_root=str(tmp_path))
    supplied = tmp_path / "caller_owned"

    allocated_handle = await provider.create(SandboxSpec(image="ignored:latest"))
    supplied_handle = await provider.create(SandboxSpec(workdir=str(supplied)))
    allocated = allocated_handle.raw["workspace"]

    assert await provider.status(allocated_handle) is SandboxStatus.RUNNING
    await provider.close(allocated_handle)
    await provider.close(supplied_handle)
    await provider.aclose()

    assert not allocated.exists()
    assert await provider.status(allocated_handle) is SandboxStatus.STOPPED
    assert supplied.is_dir(), "a caller-supplied workdir must survive close"


async def test_registered_provider_drives_the_public_sandbox_api(tmp_path: Path) -> None:
    sandbox = AsyncSandbox(create_provider({"local": {"workspace_root": str(tmp_path)}}))
    await sandbox.start(SandboxSpec(image="swebench/ignored", files={"seed.txt": "seeded\n"}))
    workspace = sandbox._handle.raw["workspace"]

    result = await sandbox.exec("cat seed.txt && echo done > out.txt")
    await sandbox.download("out.txt", tmp_path / "out.txt")

    assert result.stdout.strip() == "seeded"
    assert (tmp_path / "out.txt").read_text().strip() == "done"
    assert await sandbox.status() is SandboxStatus.RUNNING
    await sandbox.stop()
    assert not workspace.exists()


@pytest.mark.parametrize("absolute_cwd", [False, True])
async def test_exec_uses_requested_sandbox_work_directory(tmp_path: Path, absolute_cwd: bool) -> None:
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec())
    work = handle.raw["workspace"] / "work"
    work.mkdir()
    (work / "marker.txt").write_text("sandbox runner directory")
    try:
        result = await provider.exec(handle, "cat marker.txt", cwd=str(work) if absolute_cwd else "work")
        assert result.return_code == 0, result.stderr
        assert result.stdout == "sandbox runner directory"
    finally:
        await provider.close(handle)


@pytest.mark.parametrize("absolute_workdir", [False, True])
@pytest.mark.parametrize("exec_cwd", [None, "nested", "absolute"])
async def test_caller_workdir_and_exec_overrides(tmp_path: Path, monkeypatch, absolute_workdir, exec_cwd) -> None:
    monkeypatch.chdir(tmp_path)
    workdir = tmp_path / "repo"
    override = tmp_path / "nested"
    override.mkdir()
    sandbox = AsyncSandbox(LocalProvider())
    await sandbox.start(SandboxSpec(workdir=str(workdir) if absolute_workdir else "repo"))
    try:
        # Caller-supplied execution overrides retain their host-relative semantics.
        cwd = str(override) if exec_cwd == "absolute" else exec_cwd
        result = await sandbox.exec("pwd", cwd=cwd)
        assert result.return_code == 0, result.stderr
        assert Path(result.stdout.strip()).resolve() == (workdir if exec_cwd is None else override).resolve()
    finally:
        await sandbox.stop()
    assert workdir.is_dir() and override.is_dir()


def test_providers_with_the_same_concurrency_share_one_exec_limit_while_alive():
    import gc

    first = LocalProvider(concurrency=3)
    second = LocalProvider(concurrency=3)
    assert first._semaphore is second._semaphore

    del first, second
    gc.collect()
    # A limit no live provider holds is dropped, so its slots are not reported next to a new limit.
    assert 3 not in LocalProvider._semaphores


async def test_a_command_that_waited_for_the_exec_limit_reports_the_limit_and_its_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("opentelemetry.sdk.metrics")
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    from nemo_gym.telemetry import concurrency, gym_metrics, observer
    from nemo_gym.telemetry import setup as telemetry_setup

    reader = InMemoryMetricReader()

    class _Handle:
        is_exporting = True
        meter = MeterProvider(metric_readers=[reader]).get_meter("test")

    monkeypatch.setattr(telemetry_setup, "_TELEMETRY_HANDLE", _Handle())
    monkeypatch.setattr(telemetry_setup, "_METRICS_EXPORTING", True)
    gym_metrics._reset_for_testing()
    provider = LocalProvider(concurrency=1)
    handle = await provider.create(SandboxSpec(workdir=str(tmp_path)))
    attributes = {concurrency.COMPONENT_ATTRIBUTE: "sandbox_provider", concurrency.LIMIT_NAME_ATTRIBUTE: "local_exec"}

    async with observer.observe_event_loop("server"):
        results = await asyncio.gather(*(provider.exec(handle, "sleep 0.05") for _ in range(2)))
        exported = {
            metric.name: list(metric.data.data_points)
            for resource_metrics in reader.get_metrics_data().resource_metrics
            for scope_metrics in resource_metrics.scope_metrics
            for metric in scope_metrics.metrics
        }

    assert [result.return_code for result in results] == [0, 0]
    assert [
        point.value for point in exported[concurrency.LIMIT_INSTRUMENT] if dict(point.attributes) == attributes
    ] == [1]
    (wait,) = [
        point
        for point in exported[gym_metrics.CONCURRENCY_QUEUE_WAIT_INSTRUMENT]
        if dict(point.attributes) == attributes
    ]
    assert wait.count == 1, "only the second command queued"
