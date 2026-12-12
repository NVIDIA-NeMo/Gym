# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import os
import shutil
import subprocess

import pytest
from pydantic import BaseModel, ValidationError

from nemo_gym.agents.utils import sandbox_logs
from nemo_gym.agents.utils.sandbox_logs import SandboxLogsDir, copy_sandbox_directory
from nemo_gym.sandbox.providers.base import SandboxExecResult


class Settings(BaseModel):
    sandbox_logs_dir: SandboxLogsDir | None = None


@pytest.mark.parametrize(
    ("value", "normalized"), [(None, None), ("/logs/agent", "/logs/agent"), ("/logs/agent/", "/logs/agent")]
)
def test_setting_is_an_absolute_directory_without_a_trailing_slash(value, normalized):
    assert Settings(sandbox_logs_dir=value).sandbox_logs_dir == normalized


@pytest.mark.parametrize("value", ["/", "relative", "/logs/../tmp", ""])
def test_setting_refuses_the_root_a_relative_path_and_a_parent_part(value):
    with pytest.raises(ValidationError, match="sandbox_logs_dir must be an absolute sandbox directory other than /"):
        Settings(sandbox_logs_dir=value)


class LocalSandbox:
    """A sandbox whose commands are local processes.

    A process goes on when the wait for it is cancelled, as with a provider that ends only its client. A command that
    holds a word of ``slow`` does not end, and takes ``cancel_s`` seconds to end when it is cancelled, as a provider
    that ends its command first does.
    """

    def __init__(self, *, slow=(), cancel_s=0.0):
        self.slow, self.cancel_s = slow, cancel_s
        self.commands, self.timeouts, self.processes = [], [], []

    async def exec(self, command, *, cwd, timeout_s):
        self.commands.append(command)
        self.timeouts.append(timeout_s)
        if any(word in command for word in self.slow):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.sleep(self.cancel_s)
                raise
        process = await asyncio.create_subprocess_exec(
            "/bin/sh", "-c", command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self.processes.append(process)
        stdout, stderr = await process.communicate()
        return SandboxExecResult(stdout.decode(), stderr.decode(), process.returncode)


NAME = "Harness records"


def logged(caplog):
    """The level, the text and the presence of a traceback of each line that the copy logged."""
    return [
        (record.levelname, record.getMessage(), record.exc_info is not None)
        for record in caplog.records
        if record.name == sandbox_logs.LOG.name
    ]


@pytest.fixture
def source(tmp_path):
    """A directory with a file and a subdirectory, under a name that a shell would split."""
    directory = tmp_path / "session dir" / "sessions"
    (directory / "2026").mkdir(parents=True)
    (directory / "first.jsonl").write_text('{"type":"user"}\n')
    (directory / "2026" / "second.jsonl").write_text('{"type":"assistant"}\n')
    return directory


# The copy runs under timeout(1), which the commands of ``LocalSandbox`` take from the host, unless a test puts a
# stand-in for it first on PATH.
requires_timeout = pytest.mark.skipif(shutil.which("timeout") is None, reason="timeout is required")


@requires_timeout
async def test_directory_is_copied_into_a_target_that_the_copy_creates(tmp_path, source, caplog):
    sandbox, target = LocalSandbox(), tmp_path / "logs" / "agent's" / "sessions"
    await copy_sandbox_directory(sandbox, str(source), str(target), time_left_s=None, name=NAME)
    assert (target / "first.jsonl").read_text() == '{"type":"user"}\n'
    assert (target / "2026" / "second.jsonl").read_text() == '{"type":"assistant"}\n'
    assert len(sandbox.commands) == 1 and not logged(caplog)


@requires_timeout
async def test_missing_source_creates_nothing_and_logs_nothing(tmp_path, caplog):
    sandbox, target = LocalSandbox(), tmp_path / "logs"
    await copy_sandbox_directory(sandbox, str(tmp_path / "absent"), str(target), time_left_s=None, name=NAME)
    assert len(sandbox.commands) == 1 and not target.exists() and not logged(caplog)


@requires_timeout
@pytest.mark.parametrize(
    ("time_left_s", "limit"),
    [(None, 120), (500, 120), (60, 58), (10.7, 8), (3, 1)],
    ids=["unlimited", "above the longest copy", "60", "10.7", "3"],
)
async def test_limit_is_the_time_left_less_both_reserves_in_whole_seconds(tmp_path, time_left_s, limit):
    sandbox, absent = LocalSandbox(), str(tmp_path / "absent")
    await copy_sandbox_directory(sandbox, absent, "/target", time_left_s=time_left_s, name=NAME)
    (command,) = sandbox.commands
    assert command.startswith(f"timeout -s KILL {limit} sh -c ") and command.endswith(f" {absent} /target {limit}")
    # The agent server waits one reserve longer than the limit that the copy has in the sandbox.
    assert sandbox.timeouts == [limit + 1.0]


@pytest.mark.parametrize("time_left_s", [2.9, 0, -5])
async def test_no_copy_starts_without_time_for_it(time_left_s, caplog):
    sandbox = LocalSandbox()
    await copy_sandbox_directory(sandbox, "/source", "/target", time_left_s=time_left_s, name=NAME)
    assert not sandbox.commands
    assert logged(caplog) == [("WARNING", "Harness records not copied: no capture time left", False)]


@requires_timeout
async def test_failed_copy_logs_one_warning_with_its_exit_status(tmp_path, source, caplog):
    # mkdir cannot create a directory below a regular file.
    (tmp_path / "logs").write_text("")
    target = tmp_path / "logs" / "sessions"
    await copy_sandbox_directory(LocalSandbox(), str(source), str(target), time_left_s=None, name=NAME)
    ((level, text, traceback),) = logged(caplog)
    assert (level, traceback) == ("WARNING", False)
    assert text.startswith("Harness records not copied (exit status 1): mkdir: ")


async def test_sandbox_without_timeout_loses_the_copy_with_one_warning(tmp_path, source, monkeypatch, caplog):
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in ("sh", "mkdir", "cp"):
        (tools / tool).symlink_to(shutil.which(tool))
    monkeypatch.setenv("PATH", str(tools))
    target = tmp_path / "logs"
    await copy_sandbox_directory(LocalSandbox(), str(source), str(target), time_left_s=None, name=NAME)
    ((level, text, traceback),) = logged(caplog)
    assert (level, traceback) == ("WARNING", False)
    assert text.startswith("Harness records not copied (exit status 127): ") and "timeout" in text
    assert not target.exists()


async def test_command_that_cannot_be_sent_is_logged_and_not_raised(caplog):
    class Unreachable:
        async def exec(self, command, **kwargs):
            raise ConnectionError("sandbox unreachable")

    await copy_sandbox_directory(Unreachable(), "/source", "/target", time_left_s=None, name=NAME)
    assert logged(caplog) == [("ERROR", "Harness records not copied", True)]
    assert "ConnectionError: sandbox unreachable" in caplog.text


async def test_copy_without_a_result_returns_after_its_limit_with_one_warning(tmp_path, monkeypatch, caplog):
    target = tmp_path / "logs"
    # The cancelled command takes longer to end than the caller has left.
    sandbox = LocalSandbox(slow=("cp -R",), cancel_s=3)
    monkeypatch.setattr(sandbox_logs, "_COPY_TIMEOUT_S", 1)
    monkeypatch.setattr(sandbox_logs, "_COPY_RESERVE_S", 0.2)
    async with asyncio.timeout(3):
        await copy_sandbox_directory(sandbox, "/source", str(target), time_left_s=3, name=NAME)
    assert len(sandbox.commands) == 1 and not target.exists()
    assert logged(caplog) == [("WARNING", "Harness records not copied: no result within 1.2s", False)]


# A timeout(1) that signals only the process that it starts, as BusyBox's does, and uutils' with -s KILL.
CHILD_ONLY_TIMEOUT = """#!/bin/sh
[ "$1" = -s ] && { signal=$2; shift 2; }
limit=$1; shift
"$@" & child=$!
(sleep "$limit"; kill -s "${signal:-TERM}" "$child") >/dev/null 2>&1 & watcher=$!
wait "$child"; status=$?
kill "$watcher" 2>/dev/null
exit "$status"
"""


@requires_timeout
@pytest.mark.parametrize("implementation", ["host", "child_only"])
@pytest.mark.parametrize("tool", ["mkdir", "find", "cp"])
async def test_copy_ends_in_the_sandbox_at_its_limit(tmp_path, source, monkeypatch, caplog, tool, implementation):
    # A mkdir or a cp that is still running at the limit, and that would write after it.
    late, pid = tmp_path / "late", tmp_path / "pid"
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / tool).write_text(f'#!/bin/sh\necho $$ > "{pid}"\nsleep 3\ntouch "{late}"\n')
    if implementation == "child_only":
        (tools / "timeout").write_text(CHILD_ONLY_TIMEOUT)
    for path in tools.iterdir():
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(sandbox_logs, "_COPY_TIMEOUT_S", 1)
    sandbox = LocalSandbox()
    await copy_sandbox_directory(sandbox, str(source), str(tmp_path / "logs"), time_left_s=None, name=NAME)
    # The copy's command has ended in the sandbox when the function returns, and it wrote nothing after its limit.
    (process,) = sandbox.processes
    assert process.returncode is not None
    # The slow tool ends at the limit, or, when the limit missed it, after its late write.
    for _ in range(80):
        try:
            os.kill(int(pid.read_text()), 0)
        except (FileNotFoundError, ProcessLookupError):
            break
        await asyncio.sleep(0.05)
    assert not late.exists()
    ((level, _, traceback),) = logged(caplog)
    assert (level, traceback) == ("WARNING", False)


@requires_timeout
@pytest.mark.parametrize("location", ["target", "parent"])
async def test_copy_refuses_destination_symlinks(tmp_path, source, caplog, location):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "second.jsonl").write_text("keep")
    root = tmp_path / "logs"
    root.mkdir()
    target = root / "sessions"
    if location == "target":
        target.symlink_to(outside, target_is_directory=True)
    elif location == "parent":
        root.rmdir()
        root.symlink_to(outside, target_is_directory=True)
    await copy_sandbox_directory(LocalSandbox(), str(source), str(target), time_left_s=None, name=NAME)
    assert (outside / "second.jsonl").read_text() == "keep"
    assert not (outside / "first.jsonl").exists()
    assert logged(caplog)[0][0] == "WARNING"


@requires_timeout
async def test_copy_preserves_source_links_without_reading_their_targets(tmp_path, source, caplog):
    secret = tmp_path / "secret"
    secret.write_text("not a transcript")
    (source / "link").symlink_to(secret)
    target = tmp_path / "logs"
    await copy_sandbox_directory(LocalSandbox(), str(source), str(target), time_left_s=None, name=NAME)
    assert (target / "link").is_symlink()
    assert os.readlink(target / "link") == str(secret)
    assert (target / "first.jsonl").is_file()
    assert not logged(caplog)


@requires_timeout
async def test_repeated_capture_replaces_destination_links_without_following_them(tmp_path, source, caplog):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "first.jsonl").write_text("keep")
    (source / "link").symlink_to(outside, target_is_directory=True)
    target = tmp_path / "logs"
    sandbox = LocalSandbox()
    await copy_sandbox_directory(sandbox, str(source), str(target), time_left_s=None, name=NAME)
    (source / "later.jsonl").write_text("next transcript")
    # A pre-existing destination directory link must be unlinked, not traversed by cp.
    shutil.rmtree(target / "2026")
    (target / "2026").symlink_to(outside, target_is_directory=True)
    await copy_sandbox_directory(sandbox, str(source), str(target), time_left_s=None, name=NAME)
    assert (target / "later.jsonl").read_text() == "next transcript"
    assert (target / "2026" / "second.jsonl").is_file()
    assert (outside / "first.jsonl").read_text() == "keep"
    assert not (outside / "second.jsonl").exists()
    assert (target / "link").is_symlink()
    assert not logged(caplog)
