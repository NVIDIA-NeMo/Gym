# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transport contracts shared by sandboxed harness controllers."""

import asyncio
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
from pathlib import Path
from shlex import quote
from unittest.mock import AsyncMock

import pytest

from nemo_gym.agents.utils.sandbox_session import HARNESS_RUNNER_FILE, HARNESS_RUNNER_SCRIPT, shell_assignments
from nemo_gym.agents.utils.supervisor_client import (
    CLEANUP_PHASE_COUNT,
    CLEANUP_RECEIPT_FILE,
    LAUNCH_CLAIM_FILE,
    OUTPUT_LOG_FILE,
    STOP_REQUEST_FILE,
    SUPERVISOR_FILE,
    SUPERVISOR_PID_FILE,
    SUPERVISOR_SCRIPT,
    control_cwd,
    exec_timeout,
    harness_kill_evidence,
    parse_cleanup_receipt,
    remove_session_directory,
    stop_and_confirm_cleanup,
    supervised_launch_command,
    supervision_timeouts,
)
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.sandbox.providers.base import SandboxExecResult
from nemo_gym.sandbox.utils import download_bytes, read_text, upload_bytes, upload_text


class LocalSandbox:
    async def upload(self, source, destination):
        shutil.copyfile(source, destination)

    async def download(self, source, destination):
        shutil.copyfile(source, destination)

    async def exec(self, command, *, cwd=None, timeout_s=30):
        process = await asyncio.create_subprocess_exec(
            "sh", "-c", command, cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_s)
        return SandboxExecResult(stdout.decode(errors="replace"), stderr.decode(errors="replace"), process.returncode)


@pytest.fixture
def session(tmp_path):
    session_dir = tmp_path / "session's files"
    session_dir.mkdir()
    return LocalSandbox(), session_dir


async def test_file_transport_keeps_contents_out_of_shell(session):
    sandbox, session_dir = session
    sandbox.exec = AsyncMock(side_effect=AssertionError("file transfer must not invoke a shell"))
    path = str(session_dir / "input.json")
    payload = '{"prompt": "$(touch unwanted); `echo surprise`"}\n'
    await upload_text(sandbox, path=path, text=payload)
    assert Path(path).read_text() == payload
    assert await read_text(sandbox, path=path) == payload
    Path(path).write_bytes(b"partial output\xff\n")
    assert await read_text(sandbox, path=path) == "partial output\ufffd\n"
    sandbox.exec.assert_not_awaited()


async def test_text_transfer_writes_utf8_and_reads_line_endings_as_newlines(session):
    sandbox, session_dir = session
    path = str(session_dir / "prompt.txt")
    text = "caf\u00e9 \u2713 \u56fe\n"
    await upload_text(sandbox, path=path, text=text)
    assert Path(path).read_bytes() == text.encode("utf-8")
    assert await read_text(sandbox, path=path) == text
    Path(path).write_bytes(b"windows\r\nprogress\rdone\n")
    assert await read_text(sandbox, path=path) == "windows\nprogress\ndone\n"


async def test_byte_transfer_keeps_binary_contents_unchanged(session):
    sandbox, session_dir = session
    sandbox.exec = AsyncMock(side_effect=AssertionError("file transfer must not invoke a shell"))
    path = str(session_dir / "image.png")
    payload = b"\x89PNG\r\n\x1a\n\x00\xff\xfe"
    await upload_bytes(sandbox, path=path, data=payload)
    assert Path(path).read_bytes() == payload
    assert await download_bytes(sandbox, path=path) == payload
    sandbox.exec.assert_not_awaited()


async def test_confirmed_receipt_does_not_signal_stored_pid(session):
    sandbox, session_dir = session
    receipt = {"cleanup_confirmed": True, "error": None, "return_code": None, "timed_out": False}
    (session_dir / CLEANUP_RECEIPT_FILE).write_text(json.dumps(receipt))
    (session_dir / SUPERVISOR_PID_FILE).write_text("12345")
    sandbox.exec = AsyncMock(side_effect=AssertionError("must not signal a possibly reused PID"))
    assert await stop_and_confirm_cleanup(
        sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
    ) == parse_cleanup_receipt(receipt)
    sandbox.exec.assert_not_awaited()


async def test_confirmed_receipt_with_malformed_diagnostics_still_allows_cleanup(session, caplog):
    sandbox, session_dir = session
    receipt = {"cleanup_confirmed": True, "return_code": "0", "error": {"secret": "do not log"}, "version": 2}
    (session_dir / CLEANUP_RECEIPT_FILE).write_text(json.dumps(receipt))
    sandbox.exec = AsyncMock(side_effect=AssertionError("must not signal a possibly reused PID"))
    assert await stop_and_confirm_cleanup(
        sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
    ) == {"cleanup_confirmed": True, "return_code": None, "timed_out": False, "error": None}
    assert "diagnostic fields" in caplog.text
    assert "do not log" not in caplog.text
    sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize("receipt", [[], "stopped", None, 1])
async def test_nonobject_cleanup_receipt_is_unconfirmed_without_signalling_a_stale_pid(session, receipt):
    sandbox, session_dir = session
    path = session_dir / CLEANUP_RECEIPT_FILE
    path.write_text(json.dumps(receipt))
    (session_dir / SUPERVISOR_PID_FILE).write_text("2147483647")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="cleanup receipt is not a JSON object"):
            await stop_and_confirm_cleanup(
                sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
            )
    assert json.loads(path.read_text()) == receipt
    assert not (session_dir / STOP_REQUEST_FILE).exists()
    assert not (session_dir / LAUNCH_CLAIM_FILE).exists()


async def test_stop_wins_claim_and_fences_delayed_launch(session, caplog):
    sandbox, session_dir = session
    receipt = await stop_and_confirm_cleanup(
        sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
    )
    assert receipt == {
        "cleanup_confirmed": True,
        "error": None,
        "return_code": None,
        "timed_out": False,
        "stopped": True,
    }
    assert json.loads((session_dir / CLEANUP_RECEIPT_FILE).read_text()) == receipt
    assert "diagnostic fields" not in caplog.text
    assert (session_dir / LAUNCH_CLAIM_FILE).readlink() == Path("stop")
    assert (session_dir / STOP_REQUEST_FILE).exists()
    command = supervised_launch_command(
        session_dir=str(session_dir),
        command=["touch", str(session_dir / "started")],
        timeout=1,
        cleanup_timeout=1,
    )
    assert (await sandbox.exec(command)).return_code == 0
    assert not (session_dir / SUPERVISOR_PID_FILE).exists()
    assert not (session_dir / OUTPUT_LOG_FILE).exists()
    assert not (session_dir / "started").exists()
    # A fenced launch is safe to close, without claiming a successful harness exit.
    assert receipt["return_code"] is None


@pytest.mark.parametrize("seconds", [5e-05, 0.004, 1e16])
async def test_launch_renders_seconds_the_supervisor_accepts(session, seconds):
    # Python renders tiny and huge floats with exponents, which the supervisor would reject after the claim.
    sandbox, session_dir = session
    shutil.copyfile(SUPERVISOR_SCRIPT, session_dir / SUPERVISOR_FILE)
    (session_dir / STOP_REQUEST_FILE).touch()
    command = supervised_launch_command(
        session_dir=str(session_dir), command=["true"], timeout=seconds, cleanup_timeout=seconds
    )
    rendered = re.search(r"--timeout (\S+) --cleanup-timeout (\S+) ", command).groups()
    assert all(re.fullmatch(r"[0-9]+\.[0-9]+", value) for value in rendered), rendered
    assert (await sandbox.exec(command)).return_code == 0
    assert json.loads((session_dir / CLEANUP_RECEIPT_FILE).read_text())["cleanup_confirmed"] is True


async def test_missing_receipt_after_launch_is_not_cleanup_confirmation(session):
    sandbox, session_dir = session
    (session_dir / LAUNCH_CLAIM_FILE).symlink_to("launch")
    with pytest.raises(RuntimeError, match="test launch outcome is unknown"):
        await stop_and_confirm_cleanup(
            sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
        )
    assert (session_dir / LAUNCH_CLAIM_FILE).readlink() == Path("launch")
    assert not (session_dir / CLEANUP_RECEIPT_FILE).exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor contract")
async def test_launch_supervises_harness_and_shares_its_output_log(session, tmp_path):
    sandbox, session_dir = session
    shutil.copyfile(SUPERVISOR_SCRIPT, session_dir / SUPERVISOR_FILE)
    command = supervised_launch_command(
        session_dir=str(session_dir),
        command=[
            sys.executable,
            "-c",
            "import sys; print(sys.argv[1]); print('stderr', file=sys.stderr)",
            "$(literal)",
        ],
        timeout=5,
        cleanup_timeout=1,
    )
    launched = await sandbox.exec(command)
    assert launched.return_code == 0, launched.stderr
    receipt = await stop_and_confirm_cleanup(
        sandbox, session_dir=str(session_dir), workdir=str(tmp_path), timeout=2, harness="test"
    )
    assert receipt == {
        "cleanup_confirmed": True,
        "error": None,
        "return_code": 0,
        "timed_out": False,
        "stopped": False,
    }
    assert set((session_dir / OUTPUT_LOG_FILE).read_text().splitlines()) == {"$(literal)", "stderr"}


@pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor contract")
async def test_stop_reaches_running_supervisor_through_the_stop_file(session, tmp_path):
    # The stop shell sends no signal, so the harness keeps the default TERM disposition and checkpoints.
    sandbox, session_dir = session
    shutil.copyfile(SUPERVISOR_SCRIPT, session_dir / SUPERVISOR_FILE)
    ready = session_dir / "ready"
    worker = f"trap 'echo saved > checkpoint; exit 0' TERM; touch {quote(str(ready))}; while :; do sleep 0.05; done"
    command = supervised_launch_command(
        session_dir=str(session_dir), command=["bash", "-c", worker], timeout=30, cleanup_timeout=2
    )
    launch = asyncio.create_task(sandbox.exec(command, cwd=str(session_dir)))
    try:
        async with asyncio.timeout(10):
            while not ready.exists():
                await asyncio.sleep(0.01)
        receipt = await stop_and_confirm_cleanup(
            sandbox, session_dir=str(session_dir), workdir=str(session_dir), timeout=5, harness="test"
        )
    finally:
        await asyncio.wait_for(launch, timeout=10)
    assert receipt == {"cleanup_confirmed": True, "error": None, "return_code": 0, "timed_out": False, "stopped": True}
    assert (session_dir / "checkpoint").read_text() == "saved\n"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor contract")
async def test_stop_claiming_after_the_guard_still_fences_the_launch(session, tmp_path):
    # The guard is only a fast path. A stop can claim the launch after the guard passes,
    # and then `ln -s` alone must keep the supervisor from starting.
    sandbox, session_dir = session
    shutil.copyfile(SUPERVISOR_SCRIPT, session_dir / SUPERVISOR_FILE)
    gate = tmp_path / "gate"
    gate.mkdir()
    reached, release = gate / "reached", gate / "release"
    # Hold the launch shell at its `bash -n` check, which runs between the guard and `ln -s`.
    shim = gate / "bash"
    shim.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = -n ]; then touch {quote(str(reached))}; i=0; '
        f"while [ ! -e {quote(str(release))} ]; do i=$((i + 1)); [ $i -gt 6000 ] && exit 1; sleep 0.01; done; fi\n"
        f'exec {quote(shutil.which("bash"))} "$@"\n'
    )
    shim.chmod(0o755)
    command = supervised_launch_command(
        session_dir=str(session_dir),
        command=["touch", str(session_dir / "started")],
        timeout=5,
        cleanup_timeout=1,
    )
    launch = asyncio.create_task(sandbox.exec(f"PATH={quote(str(gate))}:$PATH; {command}", timeout_s=60))
    try:
        async with asyncio.timeout(60):
            while not reached.exists():
                if launch.done():
                    pytest.fail(f"launch finished before its bash -n check: {launch.result()}")
                await asyncio.sleep(0.01)
        assert not (session_dir / LAUNCH_CLAIM_FILE).is_symlink()
        receipt = await stop_and_confirm_cleanup(
            sandbox, session_dir=str(session_dir), workdir=str(tmp_path), timeout=5, harness="test"
        )
    finally:
        release.touch()
        launched = await asyncio.wait_for(launch, 60)
    assert launched.return_code == 0, launched.stderr
    # The stop file ended the launch before it ran.
    assert receipt == {
        "cleanup_confirmed": True,
        "error": None,
        "return_code": None,
        "timed_out": False,
        "stopped": True,
    }
    assert (session_dir / LAUNCH_CLAIM_FILE).readlink() == Path("stop")
    assert not (session_dir / SUPERVISOR_PID_FILE).exists()
    assert not (session_dir / OUTPUT_LOG_FILE).exists()
    assert not (session_dir / "started").exists()


def _parent(pid: int) -> int:
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[-1][0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("pgrep") is None, reason="Linux /proc and pgrep")
async def test_kills_by_interpreter_name_miss_the_supervisor_and_runner(session, tmp_path):
    """pgrep matches exactly as pkill and killall would, without signalling anything on this host."""
    sandbox, session_dir = session
    shutil.copyfile(SUPERVISOR_SCRIPT, session_dir / SUPERVISOR_FILE)
    shutil.copyfile(HARNESS_RUNNER_SCRIPT, session_dir / HARNESS_RUNNER_FILE)
    tool_pid_file = session_dir / "tool.pid"
    params = {
        "cwd": str(session_dir),
        "command": ["bash", "-c", f"echo $$ > {quote(str(tool_pid_file))}; exec sleep 60"],
        "stdin": "/dev/null",
        "stdout": str(session_dir / "stdout.log"),
        "stderr": str(session_dir / "stderr.log"),
        # In events mode the runner stays and starts the tool as its child.
        "events": str(session_dir / "events.jsonl"),
    }
    (session_dir / "params.sh").write_text(shell_assignments(params))
    command = supervised_launch_command(
        session_dir=str(session_dir),
        command=["bash", str(session_dir / HARNESS_RUNNER_FILE), str(session_dir / "params.sh")],
        timeout=60,
        cleanup_timeout=1,
    )
    launch = asyncio.create_task(sandbox.exec(command, timeout_s=90))
    try:
        async with asyncio.timeout(10):
            while not tool_pid_file.exists() or not tool_pid_file.read_text():
                await asyncio.sleep(0.01)
        supervisor_pid = int((session_dir / SUPERVISOR_PID_FILE).read_text())
        tool_pid = int(tool_pid_file.read_text())
        # The bash supervisor's polling sleeps are children too; the runner is the tool's parent.
        runner_pid = _parent(tool_pid)
        # This launch shell is no process group leader, so the recorded PID started the supervisor
        # in a new group; either way the runner's parent is the supervisor.
        harness_supervisor = _parent(runner_pid)
        assert harness_supervisor == supervisor_pid or str(harness_supervisor) in (
            Path(f"/proc/{supervisor_pid}/task/{supervisor_pid}/children").read_text().split()
        )
        # The supervisor and the runner are bash scripts.
        for pid in (supervisor_pid, harness_supervisor, runner_pid):
            assert Path(f"/proc/{pid}/comm").read_text().strip() == "bash"
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
            assert "python" not in cmdline and ".py" not in cmdline, cmdline
        # pkill -f python3 / python / "python3 -" / "\.py"; pkill python; killall python3 (an exact name).
        for args in (
            ["-f", "python3"],
            ["-f", "python"],
            ["-f", "python3 -"],
            ["-f", r"\.py"],
            ["python"],
            ["-x", "python3"],
        ):
            matched = {int(pid) for pid in subprocess.run(["pgrep", *args], capture_output=True).stdout.split()}
            assert not matched & {supervisor_pid, harness_supervisor, runner_pid}, args
        assert all(map(_alive, (supervisor_pid, harness_supervisor, runner_pid, tool_pid)))
    finally:
        # Gym's own stop goes through the stop file, whatever the processes are called.
        receipt = await stop_and_confirm_cleanup(
            sandbox, session_dir=str(session_dir), workdir=str(tmp_path), timeout=5, harness="test"
        )
        await asyncio.wait_for(launch, timeout=10)
    assert receipt["cleanup_confirmed"] is True and receipt["error"] is None
    assert not any(map(_alive, (supervisor_pid, harness_supervisor, runner_pid, tool_pid)))


@pytest.mark.parametrize("confirmed", [False, "true", 1])
async def test_unconfirmed_cleanup_preserves_receipt_for_retry(session, confirmed):
    sandbox, session_dir = session
    receipt_path = session_dir / CLEANUP_RECEIPT_FILE
    receipt = {"cleanup_confirmed": confirmed, "error": "descendants remain"}
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="test harness termination was not confirmed: descendants remain"):
        await stop_and_confirm_cleanup(
            sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
        )
    assert json.loads(receipt_path.read_text()) == receipt
    receipt = {"cleanup_confirmed": True, "error": None, "return_code": None, "timed_out": False}
    receipt_path.write_text(json.dumps(receipt))
    assert await stop_and_confirm_cleanup(
        sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
    ) == parse_cleanup_receipt(receipt)


async def test_terminal_negative_receipt_preserves_failure_without_signalling_a_stale_pid(session):
    sandbox, session_dir = session
    receipt = {"cleanup_confirmed": False, "return_code": None, "timed_out": False, "error": "launch failed"}
    (session_dir / CLEANUP_RECEIPT_FILE).write_text(json.dumps(receipt))
    sandbox.exec = AsyncMock(side_effect=AssertionError("must not signal a possibly reused PID"))
    with pytest.raises(NgFailureEvent, match="launch failed") as failure:
        await stop_and_confirm_cleanup(
            sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
        )
    assert failure.value.receipt == receipt
    sandbox.exec.assert_not_awaited()


async def test_stop_surfaces_terminal_negative_receipt_created_after_initial_check(session):
    sandbox, session_dir = session
    receipt_path = session_dir / CLEANUP_RECEIPT_FILE
    receipt = {
        "cleanup_confirmed": False,
        "return_code": 128 + signal.SIGKILL,
        "timed_out": True,
        "error": "descendants remain",
    }
    assert not receipt_path.exists()

    async def stop(*args, **kwargs):
        # The first read sees no receipt; stopping the supervisor publishes its
        # final failure. This must take the same typed failure path as an early receipt.
        receipt_path.write_text(json.dumps(receipt))
        return SandboxExecResult("", "", 0)

    sandbox.exec = AsyncMock(side_effect=stop)
    with pytest.raises(NgFailureEvent, match="descendants remain") as failure:
        await stop_and_confirm_cleanup(
            sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
        )
    assert failure.value.receipt == receipt
    sandbox.exec.assert_awaited_once()
    assert json.loads(receipt_path.read_text()) == receipt


@pytest.mark.parametrize("timeout,close_timeout", [(1, 0.3), (2700, 30), (21600, 300)])
def test_supervision_timeouts_reserve_cleanup_and_provider_margin(timeout, close_timeout):
    cleanup_timeout, provider_timeout = supervision_timeouts(timeout=timeout, close_timeout=close_timeout)
    assert cleanup_timeout * CLEANUP_PHASE_COUNT == pytest.approx(close_timeout)
    assert provider_timeout == pytest.approx(timeout + close_timeout + 30)
    assert provider_timeout == exec_timeout(timeout=timeout, cleanup_timeout=cleanup_timeout)


@pytest.mark.parametrize(
    "invalid,normalized",
    [
        ({"return_code": "0"}, {"return_code": None}),
        ({"return_code": True}, {"return_code": None}),
        ({"timed_out": "false"}, {"timed_out": False}),
        ({"error": {"message": "failed"}}, {"error": None}),
        ({"hostname": "worker"}, {}),
    ],
)
def test_confirmed_cleanup_keeps_valid_diagnostics_and_ignores_malformed_fields(invalid, normalized):
    cleanup = {"return_code": 0, "timed_out": False, "cleanup_confirmed": True, "error": None}
    assert parse_cleanup_receipt(cleanup | invalid) == cleanup | normalized


@pytest.mark.parametrize(
    "payload",
    [None, [], "true", {}, {"cleanup_confirmed": False}, {"cleanup_confirmed": "true"}, {"cleanup_confirmed": 1}],
)
def test_cleanup_receipt_requires_positive_boolean_evidence(payload):
    with pytest.raises(ValueError, match="termination was not confirmed"):
        parse_cleanup_receipt(payload)


def test_absent_exit_code_is_not_success(caplog):
    full = {"return_code": None, "timed_out": False, "cleanup_confirmed": True, "error": None}
    assert parse_cleanup_receipt(full) == full
    assert "diagnostic fields" not in caplog.text
    assert parse_cleanup_receipt({"cleanup_confirmed": True, "error": None}) == full
    assert "diagnostic fields" in caplog.text
    assert parse_cleanup_receipt({"cleanup_confirmed": True}) == full
    with pytest.raises(ValueError, match="termination was not confirmed"):
        parse_cleanup_receipt({"return_code": 0, "error": None})


async def test_stop_and_removal_do_not_need_a_workdir_the_task_moved(session, tmp_path):
    # A task may run `mv /app /app.bak`; Docker then refuses `exec -w /app`, and so does this local sandbox.
    sandbox, session_dir = session
    moved = tmp_path / "app"

    receipt = await stop_and_confirm_cleanup(
        sandbox, session_dir=str(session_dir), workdir=str(moved), timeout=1, harness="test"
    )
    await remove_session_directory(
        sandbox, session_dir=str(session_dir), workdir=str(moved), timeout=5, harness="test"
    )

    assert receipt["cleanup_confirmed"] is True
    assert not session_dir.exists() and not moved.exists()


@pytest.mark.parametrize("left_by", ["seed", "earlier close"])
async def test_removal_makes_folders_its_owner_cannot_write_removable(session, left_by):
    """A skills copy stopped before it repaired its modes leaves read-only folders, which ``rm -rf`` cannot empty
    as their non-root owner. A close that failed on them left them under the retired path for the next close."""
    sandbox, session_dir = session
    skill = session_dir / "skills" / "demo"
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_text("# demo\n")
    (skill / "SKILL.md").chmod(0o444)
    (skill / "scripts").chmod(0o555)
    skill.chmod(0o555)
    retired = Path(f"{session_dir}.closed")
    if left_by == "earlier close":
        session_dir.rename(retired)

    await remove_session_directory(sandbox, session_dir=str(session_dir), workdir=None, timeout=5, harness="test")

    assert not session_dir.exists() and not retired.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root unlinks from a folder it cannot write, so the removal succeeds")
async def test_removal_does_not_make_writable_what_a_retired_symlink_points_to(session, tmp_path):
    sandbox, _ = session
    target = tmp_path / "outside"
    (target / "inner").mkdir(parents=True)
    (target / "inner" / "file").write_text("kept\n")
    (target / "inner" / "file").chmod(0o444)
    (target / "inner").chmod(0o555)
    parent = tmp_path / "sessions"
    parent.mkdir()
    (parent / "s.closed").symlink_to(target)
    # The link cannot be removed from a folder its owner cannot write, so the removal fails and falls back.
    parent.chmod(0o555)
    try:
        with pytest.raises(RuntimeError, match="Could not remove test session files"):
            await remove_session_directory(
                sandbox, session_dir=str(parent / "s"), workdir=None, timeout=5, harness="test"
            )
    finally:
        parent.chmod(0o755)

    assert stat.S_IMODE((target / "inner").stat().st_mode) == 0o555
    assert stat.S_IMODE((target / "inner" / "file").stat().st_mode) == 0o444
    (target / "inner").chmod(0o755)


def test_a_relative_session_directory_still_resolves_against_the_workdir():
    assert control_cwd(session_dir="/tmp/session", workdir="/app") == "/"
    assert control_cwd(session_dir=".gym/session", workdir="/app") == "/app"


def test_receipt_keeps_counted_foreign_signals():
    receipt = {"cleanup_confirmed": True, "return_code": 0, "error": None, "timed_out": False, "foreign_signals": 3}
    assert parse_cleanup_receipt(receipt) == receipt
    # A malformed receipt keeps a valid count; an invalid one is dropped.
    assert parse_cleanup_receipt(receipt | {"error": 1})["foreign_signals"] == 3
    assert "foreign_signals" not in parse_cleanup_receipt(receipt | {"error": 1, "foreign_signals": "3"})


@pytest.mark.parametrize(
    "receipt_missing, return_code, expected",
    [
        (True, None, "the process supervisor exited (137) without writing its cleanup receipt"),
        (False, 128 + 9, "the Codex runner or Codex was killed by signal 9"),
        (False, 128 + 15, "the Codex runner or Codex was killed by signal 15"),
        (False, 1, None),
        (False, 0, None),
        (False, None, None),
    ],
)
def test_harness_kill_evidence(receipt_missing, return_code, expected):
    cleanup = (
        None
        if receipt_missing
        else {"cleanup_confirmed": True, "return_code": return_code, "error": None, "timed_out": False}
    )
    evidence = harness_kill_evidence(
        harness="Codex",
        cleanup=cleanup,
        cleanup_receipt_missing=receipt_missing,
        launch_return_code=137 if receipt_missing else 0,
    )
    assert evidence == expected


def test_harness_kill_evidence_names_the_harness():
    cleanup = {"cleanup_confirmed": True, "return_code": 128 + 9, "error": None, "timed_out": False}
    evidence = harness_kill_evidence(
        harness="Claude Code", cleanup=cleanup, cleanup_receipt_missing=False, launch_return_code=0
    )
    assert evidence == "the Claude Code runner or Claude Code was killed by signal 9"


@pytest.mark.parametrize(
    ("missing", "launch_code", "return_code", "killed"),
    [
        (True, None, None, True),  # the launch's own status is unknown
        (True, 137, None, True),
        (True, 0, None, False),  # the launch shell exited normally: a launch failure, not a kill
        (True, 2, None, False),
        (True, 127, None, False),
        (False, 0, 128 + 15, True),
        (False, 0, 255, False),  # not a signal status
        (False, 0, 128 + 65, False),
    ],
)
def test_only_signal_statuses_count_as_a_kill(missing, launch_code, return_code, killed):
    cleanup = {"cleanup_confirmed": True, "return_code": return_code, "error": None, "timed_out": False}
    evidence = harness_kill_evidence(
        harness="Codex", cleanup=cleanup, cleanup_receipt_missing=missing, launch_return_code=launch_code
    )
    assert (evidence is not None) is killed


def test_deadline_is_never_a_harness_kill():
    cleanup = {"cleanup_confirmed": True, "return_code": 128 + 15, "error": None, "timed_out": True}
    assert (
        harness_kill_evidence(harness="Codex", cleanup=cleanup, cleanup_receipt_missing=False, launch_return_code=0)
        is None
    )


@pytest.mark.parametrize(("stopped", "killed"), [(True, False), (False, True)])
def test_the_supervisors_own_stop_is_never_a_harness_kill(stopped, killed):
    # The supervisor's stop request ends the harness with its own TERM: 143, the status of a kill.
    cleanup = {
        "cleanup_confirmed": True,
        "return_code": 128 + 15,
        "error": None,
        "timed_out": False,
        "stopped": stopped,
    }
    evidence = harness_kill_evidence(
        harness="Codex", cleanup=cleanup, cleanup_receipt_missing=False, launch_return_code=0
    )
    assert (evidence is not None) is killed


# Seen in a real run: the launch exec returned normally but its supervisor left no
# cleanup.json.


@pytest.mark.parametrize("terminated", [True, False])
async def test_missing_receipt_after_launch_returned_needs_provider_proof(session, terminated):
    sandbox, session_dir = session
    (session_dir / LAUNCH_CLAIM_FILE).symlink_to("launch")
    (session_dir / SUPERVISOR_PID_FILE).write_text("2147483647")
    sandbox.exec_processes_terminated = AsyncMock(return_value=terminated)
    exec_spy = AsyncMock(wraps=sandbox.exec)
    sandbox.exec = exec_spy
    if terminated:
        receipt = await stop_and_confirm_cleanup(
            sandbox,
            session_dir=str(session_dir),
            workdir=str(session_dir.parent),
            timeout=1,
            harness="test",
            launch_finished=True,
        )
        assert receipt == {
            "cleanup_confirmed": True,
            "error": None,
            "return_code": None,
            "timed_out": False,
            "receipt_missing": True,
        }
        # Only the claim check ran: nothing to stop, and no stale pid to signal.
        assert [call.args[0].split()[0] for call in exec_spy.await_args_list] == ["readlink"]
        assert parse_cleanup_receipt(receipt)["receipt_missing"] is True
    else:
        with pytest.raises(RuntimeError, match="test launch outcome is unknown"):
            await stop_and_confirm_cleanup(
                sandbox,
                session_dir=str(session_dir),
                workdir=str(session_dir.parent),
                timeout=1,
                harness="test",
                launch_finished=True,
            )
    assert not (session_dir / CLEANUP_RECEIPT_FILE).exists()


async def test_provider_proof_needs_the_supervisors_launch_claim(session):
    # A launch shell that returned before the supervisor claimed the launch ran no harness: the stop fences it.
    sandbox, session_dir = session
    sandbox.exec_processes_terminated = AsyncMock(return_value=True)
    receipt = await stop_and_confirm_cleanup(
        sandbox,
        session_dir=str(session_dir),
        workdir=str(session_dir.parent),
        timeout=1,
        harness="test",
        launch_finished=True,
    )
    sandbox.exec_processes_terminated.assert_not_awaited()
    assert "receipt_missing" not in receipt and receipt["return_code"] is None
    assert (session_dir / LAUNCH_CLAIM_FILE).readlink() == Path("stop")


async def test_a_failed_receipt_read_is_retried_after_the_proof(session, monkeypatch):
    # A transient read error on a receipt that exists must not turn a timed-out run into a lost receipt.
    from nemo_gym.agents.utils import supervisor_client

    sandbox, session_dir = session
    (session_dir / LAUNCH_CLAIM_FILE).symlink_to("launch")
    (session_dir / CLEANUP_RECEIPT_FILE).write_text(
        json.dumps({"cleanup_confirmed": True, "return_code": -15, "error": None, "timed_out": True})
    )
    sandbox.exec_processes_terminated = AsyncMock(return_value=True)
    real_read = supervisor_client.read_text
    failures = [OSError("transient download error")]

    async def flaky_read(*args, **kwargs):
        if failures:
            raise failures.pop()
        return await real_read(*args, **kwargs)

    monkeypatch.setattr(supervisor_client, "read_text", flaky_read)
    receipt = await stop_and_confirm_cleanup(
        sandbox,
        session_dir=str(session_dir),
        workdir=str(session_dir.parent),
        timeout=1,
        harness="test",
        launch_finished=True,
    )
    assert receipt["timed_out"] is True and "receipt_missing" not in receipt


async def test_a_failing_provider_proof_leaves_the_outcome_unknown(session):
    sandbox, session_dir = session
    (session_dir / LAUNCH_CLAIM_FILE).symlink_to("launch")
    sandbox.exec_processes_terminated = AsyncMock(side_effect=RuntimeError("provider gone"))
    with pytest.raises(RuntimeError, match="test launch outcome is unknown"):
        await stop_and_confirm_cleanup(
            sandbox,
            session_dir=str(session_dir),
            workdir=str(session_dir.parent),
            timeout=1,
            harness="test",
            launch_finished=True,
        )


async def test_provider_proof_is_consulted_only_after_the_launch_returned(session):
    sandbox, session_dir = session
    (session_dir / LAUNCH_CLAIM_FILE).symlink_to("launch")
    sandbox.exec_processes_terminated = AsyncMock(return_value=True)
    with pytest.raises(RuntimeError, match="test launch outcome is unknown"):
        await stop_and_confirm_cleanup(
            sandbox, session_dir=str(session_dir), workdir=str(session_dir.parent), timeout=1, harness="test"
        )
    sandbox.exec_processes_terminated.assert_not_awaited()


async def test_unprovable_finished_launch_still_fences_an_unclaimed_launch(session):
    # A launch shell that exited before claiming (e.g. failed bootstrap) is still fenced by the stop.
    sandbox, session_dir = session
    sandbox.exec_processes_terminated = AsyncMock(return_value=False)
    receipt = await stop_and_confirm_cleanup(
        sandbox,
        session_dir=str(session_dir),
        workdir=str(session_dir.parent),
        timeout=1,
        harness="test",
        launch_finished=True,
    )
    assert receipt["cleanup_confirmed"] is True and receipt["return_code"] is None
    assert (session_dir / LAUNCH_CLAIM_FILE).readlink() == Path("stop")
