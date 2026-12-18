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
"""Replay of harness A's recorded calls against a local shell standing in for a fresh task sandbox."""

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from resources_servers.swe_toolswap.harness_tools import ExecOutcome
from resources_servers.swe_toolswap.replay import (
    NO_STATE,
    READ_ONLY,
    TESTS,
    RecordedCall,
    _cd_command,
    _only,
    calls_from_items,
    replay,
    shell_status,
)


pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash, git")


class LocalSandbox:
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def run(self, command, *, cwd, timeout_s):
        """A command that runs past ``timeout_s`` is killed and reported as the sandbox does: no exit code."""
        self.commands.append(command)
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout_s)
        except TimeoutError:
            os.killpg(proc.pid, 9)
            await proc.wait()
            return ExecOutcome("", "", None, "timeout")
        return ExecOutcome(out.decode(errors="replace"), err.decode(errors="replace"), proc.returncode)

    async def read_bytes(self, path):
        return Path(path).read_bytes() if Path(path).is_file() else None

    async def write_bytes(self, path, data):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    subprocess.run("git init -q && git add -A && git -c user.email=a@b -c user.name=a commit -qm init", shell=True,
                   cwd=tmp_path, check=True)  # fmt: skip
    return tmp_path


def call(name, args, output):
    return RecordedCall(name, json.dumps(args), output)


def run(calls, profile, repo, **kwargs):
    sandbox = LocalSandbox()
    return asyncio.run(replay(sandbox, profile, calls, str(repo), timeout_s=30, **kwargs)), sandbox


FIXED = "def add(a, b):\n    return a + b\n"


def test_claude_code_edit_write_read_check_and_cwd(repo):
    """A's recorded outputs are Claude Code's own text, which replay still reads as A's results."""
    calc = f"{repo}/src/calc.py"
    calls = [
        call("Read", {"file_path": calc}, "WRONG BUT NOT CHECKED: before any edit"),
        call("Bash", {"command": "cd src"}, "(Bash completed with no output)"),
        call("Bash", {"command": "echo hi > note.txt"}, "(Bash completed with no output)"),  # lands in src/
        call("Edit", {"file_path": calc, "old_string": "a - b", "new_string": "a + b"}, f"The file {calc} has been updated successfully."),
        call("Write", {"file_path": f"{repo}/README", "content": "x\n"}, f"File created successfully at: {repo}/README"),
        call("Read", {"file_path": calc}, "     1\tdef add(a, b):\n     2\t    return a + b\n<system-reminder>x</system-reminder>"),
        call("Bash", {"command": "cat note.txt"}, "hi"),
        call("Bash", {"command": "python3 -c 'import sys; sys.exit(3)'"}, "Exit code 3\n"),
    ]  # fmt: skip
    report, _ = run(calls, "claude_code", repo)
    assert report.ok, report.mismatches
    assert (repo / "src" / "calc.py").read_text() == FIXED and (repo / "src" / "note.txt").read_text() == "hi\n"
    assert (report.n_replayed, report.n_checks) == (4, 2)
    assert [step[1] for step in report.steps] == ["cd", "run", "run", "run", "check", "check", "run"]
    # the exit status is compared: the same failing command recorded as a success mismatches
    for recorded in ("(Bash completed with no output)", "done"):
        other = calls[:-1] + [call("Bash", {"command": "python3 -c 'import sys; sys.exit(3)'"}, recorded)]
        subprocess.run("git checkout -q -- . && git clean -qfd", shell=True, cwd=repo, check=True)
        report, _ = run(other, "claude_code", repo)
        assert [m["kind"] for m in report.mismatches] == ["status"], recorded


@pytest.mark.parametrize(
    ("profile", "tool", "recorded"),
    [
        ("claude_code", "Bash", "(Bash completed with no output)"),
        ("claude_code", "Bash", ""),
        ("pi", "bash", "(no output)"),
        ("pi", "bash", "edited"),
        ("mini_swe", "bash", json.dumps({"returncode": 0, "output": ""}, indent=2)),
        ("hermes", "terminal", json.dumps({"output": "", "exit_code": 0, "error": None})),
        (
            "codex",
            "exec_command",
            "Chunk ID: 1\nWall time: 0.1 seconds\nProcess exited with code 0\nOriginal token count: 1\nOutput:\n",
        ),
    ],
)
def test_a_recorded_success_whose_replay_fails_is_a_mismatch(repo, profile, tool, recorded):
    """The review's probe: A's `sed -i` on a file the sandbox does not have succeeded for A (no exit code printed for
    Claude Code and Pi), but fails here."""
    arg = "cmd" if tool == "exec_command" else "command"
    report, _ = run([call(tool, {arg: "sed -i 's/a/b/' missing.txt"}, recorded)], profile, repo)
    assert [m["kind"] for m in report.mismatches] == ["status"]
    failed = {
        "claude_code": "Exit code 2\nsed: can't read missing.txt: No such file or directory",
        "pi": "sed: can't read missing.txt: No such file or directory\n\n\nCommand exited with code 2",
        "mini_swe": json.dumps({"returncode": 2, "output": "sed: can't read missing.txt"}),
        "hermes": json.dumps({"output": "sed: can't read missing.txt", "exit_code": 2, "error": None}),
        "codex": "Chunk ID: 1\nWall time: 0.1 seconds\nProcess exited with code 2\nOriginal token count: 1\nOutput:\n",
    }[profile]
    report, _ = run([call(tool, {arg: "sed -i 's/a/b/' missing.txt"}, failed)], profile, repo)
    assert report.ok, report.mismatches  # recorded as a failure, fails here too


def test_opencode_shell_status_without_an_exit_code(repo):
    """OpenCode prints no exit code: a replay failure matches only when it prints what A recorded."""
    write = "sed -i 's/a/b/' missing.txt"
    error = "sed: can't read missing.txt: No such file or directory\n"
    for recorded, kinds in [("", ["status_unknown"]), ("done", ["status_unknown"]), (error, [])]:
        report, _ = run([call("bash", {"command": write}, recorded)], "kilocode", repo)
        assert [m["kind"] for m in report.mismatches] == kinds, recorded
    report, _ = run([call("bash", {"command": "touch made.txt"}, "anything")], "opencode", repo)
    assert report.ok and (repo / "made.txt").exists()  # a success is taken as A's


@pytest.mark.parametrize(
    ("profile", "tool", "recorded"),
    [
        ("claude_code", "Bash", "Exit code 143\nCommand timed out after 2m 0s"),
        ("pi", "bash", "partial\n\nCommand timed out after 120 seconds"),
        ("kilocode", "bash", "(no output)\n\n<shell_metadata>\nshell tool terminated command after exceeding timeout 120000 ms. If this command is expected to take longer and is not waiting for interactive input, retry with a larger timeout value in milliseconds.\n</shell_metadata>"),
        ("mini_swe", "bash", json.dumps({"returncode": -1, "output": "timed out after 600 seconds"})),
        ("hermes", "terminal", json.dumps({"output": "x\n[Command timed out after 180s]", "exit_code": 124, "error": None})),
    ],
)  # fmt: skip
def test_a_command_that_timed_out_for_a_is_a_mismatch_and_does_not_run(repo, profile, tool, recorded):
    report, sandbox = run([call(tool, {"command": "touch made.txt"}, recorded)], profile, repo)
    assert [m["kind"] for m in report.mismatches] == ["timeout"] and sandbox.commands == []
    assert not (repo / "made.txt").exists()


class FailingSandbox(LocalSandbox):
    async def run(self, command, *, cwd, timeout_s):
        if "printf expected" in command:
            raise RuntimeError("sandbox exec failed")
        return await super().run(command, cwd=cwd, timeout_s=timeout_s)


@pytest.mark.parametrize("sandbox", [LocalSandbox, FailingSandbox])
def test_a_replayed_command_that_times_out_or_reports_no_status_is_a_mismatch(repo, sandbox):
    """The review's probe: A's command failed (exit 2) after writing marker. Here it times out (or the sandbox
    fails) before the write, which must not count as the same failure."""
    calls = [call("Bash", {"command": "sleep 2; printf expected > marker; exit 2"}, "Exit code 2\n")]
    report = asyncio.run(replay(sandbox(), "claude_code", calls, str(repo), timeout_s=0.5))
    assert [m["kind"] for m in report.mismatches] == ["replay_error"] and not (repo / "marker").exists()


@pytest.mark.parametrize(
    ("profile", "tool", "recorded"),
    [
        ("claude_code", "Bash", "<tool_use_error>Error: permission to use Bash was denied</tool_use_error>"),
        ("codex", "exec_command", 'exec_command failed: CreateProcess { message: "Codex(Sandbox(Denied))" }'),
        ("codex", "exec_command", "failed to parse function arguments: missing field `cmd`"),
        ("kilocode", "bash", "The bash tool was called with invalid arguments: SchemaError(...)"),
        ("mini_swe", "bash", "Tool call error:\n\n<error>\nbad\n</error>"),
        ("hermes", "terminal", json.dumps({"error": "workdir does not exist"})),
    ],
)
def test_a_shell_call_a_harness_refused_is_not_run(repo, profile, tool, recorded):
    """`rm -rf src && make` that A's harness refused ran nothing; running it here would delete src and still match
    as a failure."""
    arg = "cmd" if tool == "exec_command" else "command"
    report, sandbox = run([call(tool, {arg: "rm -rf src && make"}, recorded)], profile, repo)
    assert report.ok and sandbox.commands == [] and (repo / "src" / "calc.py").exists()


@pytest.mark.parametrize("recorded", ["aborted", 'exec_command failed: SandboxDenied { message: "denied" }'])
def test_a_codex_error_after_the_command_may_have_run_is_replayed(repo, recorded):
    """The review's probe: the edit ran before Codex aborted the call (or denied a later step), so skipping it would
    leave the sandbox without it."""
    command = "sed -i 's/a - b/a + b/' src/calc.py && exit 3"
    report, _ = run([call("exec_command", {"cmd": command}, recorded)], "codex", repo)
    assert shell_status("codex", recorded) == "fail"
    assert report.ok and "a + b" in (repo / "src" / "calc.py").read_text()


def test_a_skipped_command_whose_cd_may_not_have_run_is_a_mismatch(repo):
    """The review's probe: the condition is false, so A's shell stayed in the project and the write landed there."""
    calls = [
        call("Bash", {"command": "if test -d absent; then cd src; fi"}, ""),
        call("Bash", {"command": "printf root > marker"}, ""),
    ]
    report, _ = run(calls, "claude_code", repo)
    assert [m["kind"] for m in report.mismatches] == ["conditional_cd"] and not (repo / "src" / "marker").exists()
    for command in ("test -d absent && cd src", "ls absent || cd src", "cd src | cat", "for d in src; do cd $d; done"):
        assert _cd_command(command) == "", command
    assert _cd_command("cd src && cd .. && rg x; cd src") == "cd src && cd .. && cd src"
    assert _cd_command("echo cd") is None


def test_codex_calls_while_an_earlier_command_still_runs_are_a_mismatch(repo):
    """The review's probe: the first command was still running (it wrote last) when A's next call wrote the same
    file; replay runs commands one after the other, so it cannot keep that order."""
    frame = "Chunk ID: 1\nWall time: 0.1 seconds\nProcess {}\nOriginal token count: 1\nOutput:\n"
    calls = [
        call("exec_command", {"cmd": "sleep 0.3; printf early > f"}, frame.format("running with session ID 5")),
        call("exec_command", {"cmd": "printf late > f"}, frame.format("exited with code 0")),
        call("write_stdin", {"session_id": 5, "chars": ""}, frame.format("exited with code 0")),
    ]
    report, _ = run(calls, "codex", repo)
    assert [m["kind"] for m in report.mismatches] == ["overlapping"]
    # a read in between changes nothing: no mismatch
    calls[1] = call("exec_command", {"cmd": "cat f"}, frame.format("exited with code 1"))
    report, _ = run(calls, "codex", repo, checks=False)
    assert report.ok, report.mismatches


def test_an_exec_command_call_of_another_profile_is_unsupported_not_raised(repo):
    report, sandbox = run([call("exec_command", {"cmd": "touch x"}, "done")], "pi", repo)
    assert [m["kind"] for m in report.mismatches] == ["unsupported"] and not (repo / "x").exists()


def test_a_sed_script_that_runs_a_command_is_replayed(repo):
    """The review's probe: GNU sed's `e` command ran `touch marker` for A."""
    (repo / "input").write_text("x\n")
    report, _ = run([call("Bash", {"command": "sed 'e touch marker' input"}, "x\n")], "claude_code", repo)
    assert report.ok and report.n_replayed == 1 and (repo / "marker").exists()


@pytest.mark.parametrize(
    "command",
    [
        "mvn -q spotless:apply test",
        "./gradlew spotlessApply test",
        "npx jest -u",
        "npx jest --updateSnapshot src",
        "pytest --snapshot-update tests",
        "go test ./... -update",
        "go test ./pkg -args -update",
        "UPDATE_EXPECT=1 cargo test",
        "INSTA_UPDATE=always cargo test",
        "TRYBUILD=overwrite cargo test",
        "cargo test -- --bless",
        "pytest --inline-snapshot=fix",
        "pytest --regen-all",
    ],
)
def test_test_commands_that_rewrite_files_are_replayed(repo, command):
    _, sandbox = run([call("Bash", {"command": command}, "")], "claude_code", repo, skip_tests=True)
    assert command in sandbox.commands[0]
    _, sandbox = run([call("Bash", {"command": "npx jest src"}, "")], "claude_code", repo, skip_tests=True)
    assert sandbox.commands == []


def test_codex_apply_patch_heredoc_workdir_and_unintercepted_patch(repo):
    patch = "*** Begin Patch\n*** Update File: src/calc.py\n@@\n-    return a - b\n+    return a + b\n*** End Patch"
    not_run = "*** Begin Patch\n*** Add File: other.py\n+x = 1\n*** End Patch"
    diff = subprocess.run("git diff", shell=True, cwd=repo, capture_output=True, text=True).stdout
    frame = "Chunk ID: 1\nWall time: 0.1 seconds\nProcess exited with code {}\nOriginal token count: 1\nOutput:\n{}"
    calls = [
        call("exec_command", {"cmd": "rg -n add src", "workdir": str(repo)}, frame.format(0, "src/calc.py:1:def add")),
        call("exec_command", {"cmd": f"apply_patch <<'PATCH'\n{patch}\nPATCH\n", "workdir": str(repo)},
             "Wall time: 0.0 seconds\nOutput:\nExit code: 0\nOutput:\nSuccess. Updated the following files:\nM src/calc.py\n"),
        call("exec_command", {"cmd": f"apply_patch <<'P'\n{not_run}\nP\npwd", "workdir": f"{repo}/src"},
             frame.format(0, f"/bin/bash: line 1: apply_patch: command not found\n{repo}/src")),
        call("update_plan", {"plan": []}, "Plan updated"),
        call("exec_command", {"cmd": "git diff", "workdir": str(repo)}, frame.format(0, "PLACEHOLDER")),
    ]  # fmt: skip
    subprocess.run("sed -i 's/a - b/a + b/' src/calc.py", shell=True, cwd=repo, check=True)
    calls[-1].output = frame.format(
        0, subprocess.run("git diff", shell=True, cwd=repo, capture_output=True, text=True).stdout
    )
    subprocess.run("git checkout -q -- .", shell=True, cwd=repo, check=True)
    assert diff == ""
    report, _ = run(calls, "codex", repo)
    assert report.ok, report.mismatches
    assert (repo / "src" / "calc.py").read_text() == FIXED and not (repo / "other.py").exists()
    assert (report.n_replayed, report.n_checks) == (2, 1)


def test_codex_write_stdin_is_not_replayed(repo):
    """Every replayed command ran to the end, so A's polls of a running session have nothing to reach."""
    frame = "Chunk ID: 1\nWall time: 0.1 seconds\nProcess {}\nOriginal token count: 1\nOutput:\n{}"
    calls = [
        call("exec_command", {"cmd": "touch made.txt", "workdir": str(repo)}, frame.format("exited with code 0", "")),
        call(
            "exec_command",
            {"cmd": "touch later.txt", "workdir": str(repo)},
            frame.format("running with session ID 3", ""),
        ),
        call("write_stdin", {"session_id": 3, "chars": ""}, frame.format("running with session ID 3", "")),
        call("write_stdin", {"session_id": 3, "chars": ""}, frame.format("exited with code 0", "answered")),
    ]
    report, sandbox = run(calls, "codex", repo)
    assert report.ok, report.mismatches
    assert (repo / "made.txt").exists() and (repo / "later.txt").exists()
    assert report.n_replayed == 2 and len(sandbox.commands) == 2


def test_codex_session_fed_input_or_never_finished_is_a_mismatch(repo):
    frame = "Chunk ID: 1\nWall time: 0.1 seconds\nProcess {}\nOriginal token count: 1\nOutput:\n"
    running = frame.format("running with session ID 7")
    fed = [
        call("exec_command", {"cmd": "python3 setup.py"}, running),
        call("write_stdin", {"session_id": 7, "chars": "y\n"}, frame.format("exited with code 0")),
    ]
    report, sandbox = run(fed, "codex", repo)
    assert [m["kind"] for m in report.mismatches] == ["interactive"] and sandbox.commands == []
    report, sandbox = run(fed[:1], "codex", repo)
    assert [m["kind"] for m in report.mismatches] == ["unfinished"] and sandbox.commands == []
    # a read-only command interrupted with Ctrl-C was skipped anyway
    report, _ = run([call("exec_command", {"cmd": "rg -n x ."}, running), call("write_stdin", {"session_id": 7, "chars": "\u0003"}, frame.format("exited with code 130"))], "codex", repo)  # fmt: skip
    assert report.ok


def test_opencode_edit_write_and_read_check(repo):
    calc = f"{repo}/src/calc.py"
    calls = [
        call("bash", {"command": "git checkout -b fix", "workdir": str(repo)}, "Switched to a new branch 'fix'\n"),
        call("edit", {"filePath": calc, "oldString": "a - b", "newString": "a + b"}, "Edit applied successfully."),
        call("write", {"filePath": f"{repo}/t.py", "content": "x\n"}, "Wrote file successfully."),
        call("todowrite", {"todos": []}, "[]"),
        call("read", {"filePath": calc}, f"<path>{calc}</path>\n<type>file</type>\n<content>\n1: def add(a, b):\n2:     return a + b\n\n(End of file - total 2 lines)\n</content>"),
    ]  # fmt: skip
    report, _ = run(calls, "kilocode", repo)
    assert report.ok, report.mismatches
    assert (
        subprocess.run("git branch --show-current", shell=True, cwd=repo, capture_output=True, text=True).stdout
        == "fix\n"
    )
    assert (report.n_replayed, report.n_checks) == (3, 1)


def test_pi_edits_and_write_with_cat_check(repo):
    calls = [
        call("edit", {"path": "src/calc.py", "edits": [{"oldText": "a - b", "newText": "a + b"}]}, "Successfully replaced 1 block(s) in src/calc.py."),
        call("write", {"path": "tests/test_calc.py", "content": "from src.calc import add\n"}, "Successfully wrote 25 bytes to tests/test_calc.py"),
        call("bash", {"command": "cat src/calc.py && head -1 tests/test_calc.py"}, FIXED + "from src.calc import add\n"),
        call("bash", {"command": "touch /nonexistent/x"}, "touch: cannot touch\n\nCommand exited with code 1"),
    ]  # fmt: skip
    report, _ = run(calls, "pi", repo)
    assert report.ok, report.mismatches
    assert (report.n_replayed, report.n_checks) == (3, 1)


def test_mini_swe_and_hermes_shell_writes(repo):
    mini = [
        call("bash", {"command": "ls src"}, json.dumps({"returncode": 0, "output": "calc.py\n"}, indent=2)),
        call("bash", {"command": "cat > fix.sh <<'EOF'\nsed -i 's/a - b/a + b/' src/calc.py\nEOF\nbash fix.sh"},
             json.dumps({"returncode": 0, "output": ""}, indent=2)),
        call("bash", {"command": "cat src/calc.py"}, json.dumps({"returncode": 0, "output": FIXED}, indent=2)),
        call("bash", {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}, ""),
    ]  # fmt: skip
    report, sandbox = run(mini, "mini_swe", repo)
    assert report.ok, report.mismatches
    assert (repo / "src" / "calc.py").read_text() == FIXED and (report.n_replayed, report.n_checks) == (1, 1)
    assert not any(c.startswith("ls ") for c in sandbox.commands)
    hermes = [
        call("terminal", {"command": "touch made.txt && exit 2", "workdir": f"{repo}/src"},
             json.dumps({"output": "", "exit_code": 2, "error": None})),
        call("process", {"action": "poll", "session_id": "p1"}, json.dumps({"status": "done"})),
    ]  # fmt: skip
    report, _ = run(hermes, "hermes", repo)
    assert report.ok, report.mismatches
    assert (repo / "src" / "made.txt").exists() and report.n_replayed == 1


def test_mismatches_are_reported(repo):
    calc = f"{repo}/src/calc.py"
    calls = [
        call("Edit", {"file_path": calc, "old_string": "a * b", "new_string": "a + b"}, f"The file {calc} has been updated successfully."),
        call("Edit", {"file_path": calc, "old_string": "a - b", "new_string": "a + b"}, f"The file {calc} has been updated successfully."),
        call("Bash", {"command": "cat src/calc.py"}, "def add(a, b):\n    return a * b\n"),
    ]  # fmt: skip
    report, _ = run(calls, "claude_code", repo)
    assert not report.ok and report.n_mismatch == 2
    assert report.first_mismatch["index"] == 0 and report.first_mismatch["kind"] == "status"
    assert "not found" in report.first_mismatch["replayed"]
    assert [m["kind"] for m in report.mismatches] == ["status", "check"]


def test_calls_from_items_reads_both_formats():
    responses = [
        {"role": "user", "content": "task"},
        {"type": "function_call", "name": "Bash", "arguments": '{"command": "ls"}', "call_id": "c1"},
        {"type": "function_call_output", "call_id": "c1", "output": "a.py"},
    ]
    chat = [
        {"role": "assistant", "tool_calls": [{"id": "t1", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "out"}]},
    ]
    assert calls_from_items(responses) == [RecordedCall("Bash", '{"command": "ls"}', "a.py")]
    assert calls_from_items(chat) == [RecordedCall("bash", "{}", "out")]


def test_items_input_skip_tests_and_status_only(repo):
    calc = f"{repo}/src/calc.py"
    items = [
        {"role": "system", "content": "B system"},
        {"role": "user", "content": "task"},
        {"type": "function_call", "name": "Edit", "call_id": "c1",
         "arguments": json.dumps({"file_path": calc, "old_string": "a - b", "new_string": "a + b"})},
        {"type": "function_call_output", "call_id": "c1", "output": f"The file {calc} has been updated successfully."},
        {"type": "function_call", "name": "Bash", "call_id": "c2",
         "arguments": json.dumps({"command": "cd /tmp && python -m pytest -q tests 2>&1 | tail -3"})},
        {"type": "function_call_output", "call_id": "c2", "output": "1 passed\nShell cwd was reset to /repo"},
        {"type": "function_call", "name": "Bash", "call_id": "c4", "arguments": json.dumps({"command": "touch made"})},
        {"type": "function_call_output", "call_id": "c4", "output": "(Bash completed with no output)"},
        {"type": "function_call", "name": "Bash", "call_id": "c3", "arguments": json.dumps({"command": "cat src/calc.py"})},
        {"type": "function_call_output", "call_id": "c3", "output": "stale text A never saw"},
    ]  # fmt: skip
    full, sandbox = run(items, "claude_code", repo, skip_tests=True)
    assert not any("-m pytest" in c for c in sandbox.commands) and (repo / "made").exists()
    assert full.n_replayed == 2 and full.n_checks == 1 and [m["kind"] for m in full.mismatches] == ["check"]
    status_only, _ = run(items[:2] + items[2:4], "claude_code", repo, checks=False)  # edit again: old text gone now
    assert status_only.n_checks == 0 and status_only.first_mismatch["kind"] == "status"
    assert [step[1] for step in full.steps] == ["run", "cd", "run", "check"]


def test_a_skipped_test_command_keeps_its_cd_where_the_shell_keeps_its_directory(repo):
    """`cd src && pytest` is skipped, but the shell stays in src/, so A's next relative write lands there."""
    for profile, tool in (("claude_code", "Bash"), ("hermes", "terminal")):
        calls = [
            call(tool, {"command": "cd src && python -m pytest -q"}, "1 passed"),
            call(tool, {"command": "touch here.txt"}, "(Bash completed with no output)" if profile == "claude_code"
                 else json.dumps({"output": "", "exit_code": 0, "error": None})),
        ]  # fmt: skip
        report, sandbox = run(calls, profile, repo, skip_tests=True)
        assert report.ok, report.mismatches
        assert (repo / "src" / "here.txt").exists() and not any("-m pytest" in c for c in sandbox.commands), profile
        (repo / "src" / "here.txt").unlink()
    # where each call starts in the workdir (pi), the cd is not run and the write lands in the workdir
    report, sandbox = run([call("bash", {"command": "cd src && pytest"}, "ok"), call("bash", {"command": "touch here.txt"}, "")], "pi", repo, skip_tests=True)  # fmt: skip
    assert report.ok and (repo / "here.txt").exists() and len(sandbox.commands) == 1


@pytest.mark.parametrize(
    ("profile", "name", "arguments", "kind"),
    [
        ("claude_code", "Bash", '{"command": "touch x', "bad_arguments"),  # truncated JSON
        ("claude_code", "Bash", '["touch", "x"]', "bad_arguments"),  # a list, not an object
        ("claude_code", "Bash", '{"command": ["touch", "x"]}', "bad_arguments"),  # command as a list
        ("codex", "exec_command", '{"cmd": 5}', "bad_arguments"),
        ("claude_code", "WebFetchLater", '{"url": "x"}', "unsupported"),  # a tool A's profile cannot run
        ("hermes", "process", '{"action": "kill", "session_id": "p1"}', "unsupported"),
        ("claude_code", "Bash", '{"command": "touch x", "run_in_background": true}', "background"),
        ("hermes", "terminal", '{"command": "touch x", "background": true}', "background"),
    ],
)
def test_history_replay_cannot_reproduce_is_a_mismatch_that_runs_nothing(repo, profile, name, arguments, kind):
    report, sandbox = run([RecordedCall(name, arguments, "done")], profile, repo)
    assert [m["kind"] for m in report.mismatches] == [kind] and not (repo / "x").exists()
    assert sandbox.commands == [] or kind == "unsupported"


def test_items_replay_cannot_read_are_mismatches(repo):
    items = [
        {"type": "custom_tool_call", "name": "apply_patch", "call_id": "p1", "input": "*** Begin Patch"},
        {"type": "custom_tool_call_output", "call_id": "p1", "output": "Success."},
        {"type": "function_call", "name": "Bash", "call_id": "c1", "arguments": {"command": "touch y"}},
        {"type": "function_call_output", "call_id": "c1", "output": ""},
        {"type": "function_call", "name": "Bash", "call_id": "c2", "arguments": 7},
        {"type": "function_call_output", "call_id": "c2", "output": ""},
        {"role": "assistant", "tool_calls": ["not a call"]},
    ]
    report, _ = run(items, "claude_code", repo)
    assert [m["kind"] for m in report.mismatches] == ["unsupported_item", "bad_arguments", "bad_item"]
    assert (repo / "y").exists()  # an object instead of a JSON string is still the call's arguments
    unknown, _ = run([RecordedCall("Bash", "{}", "")], "vim", repo)
    assert [m["kind"] for m in unknown.mismatches] == ["unknown_profile"]


def test_tools_that_change_nothing_are_skipped_for_every_profile(repo):
    for profile, names in NO_STATE.items():
        report, sandbox = run(
            [RecordedCall(name, '{"todos": [], "path": "x"}', "done") for name in sorted(names)], profile, repo
        )
        assert report.ok and sandbox.commands == [], (profile, report.mismatches)
    report, _ = run([RecordedCall("process", '{"action": "poll"}', "{}"), RecordedCall("process_manage", '{"action": "list"}', "{}")], "hermes", repo)  # fmt: skip
    assert report.ok
    # A's harness answered a tool it does not have: nothing ran, so nothing replays
    unknown = "<tool_use_error>Error: No such tool available: apply_patch</tool_use_error>"
    assert run([RecordedCall("apply_patch", '{"input": "x"}', unknown)], "claude_code", repo)[0].ok


@pytest.mark.parametrize(
    ("command", "read_only"),
    [
        ('rg -n "<NA>|x" a.py && sed -n 1,5p b', True),
        ("git diff 2>&1 | head -50", True),
        ("printf '%s\\n' 'a>b'", True),
        ("echo hi > f", False),
        ("cat <<'EOF' > f\nx\nEOF", False),
        ('grep "$(rm -rf x)" f', False),
        ("sed -i 's/a/b/' f", False),
        ("cat a | tee b", False),
        ("python x.py", False),
        ("git checkout -b fix", False),
        ("find . -name '*.pyc' -delete", False),
        ("awk '{print > \"out.txt\"}' a", False),
        ("awk '{print $1}' a | sort | uniq -c", True),
        ("cat a 1> f", False),
        ("cat a &> f", False),
        ("cat a 2>/dev/null >/dev/null", True),
        ("sort -o out.txt a", False),
        ("uniq in.txt out.txt", False),
        ("sed -n '1w out.txt' a", False),
        ("sed -n '/while/p' a", True),
        ("sed -ni 's/a/b/' f", False),
        ("find . -name x -fprint out.txt", False),
        ("git diff --output=p.diff", False),
        ("tree -o t.txt", False),
        ("cat a | grep -c b", True),
        ("git status --short && git branch --show-current && rg -n x web", True),
        ("git -C repo status", True),
        ("git branch -D old", False),
        ("git stash list", True),
        ("git stash", False),
        ("for f in a b; do echo $f; rg -n x $f; done", True),
        ("for f in *.py; do sed -i 's/a/b/' $f; done", False),
        ("while read l; do echo $l; done < f", True),
        ("while read l; do echo $l >> out; done < f", False),
        ("if [ -f x ]; then cat x; fi", True),
        ("(cd sub && cat x)", True),
        ("for f in $(ls); do cat $f; done", False),
        ("sed 'e touch marker' input", False),
        ("sed -n 's/a/b/e' f", False),
        ("sed 's/a/b/gw out' f", False),
        ("sed -f script.sed f", False),
        ("sed -n '/def test_/,/^def /p' f", True),
        ("diff <(rm -rf x) f", False),
        ("rg --pre ./run.sh x", False),
        ("# look\ncat foo.py\n# fix\nsed -i 's/a/b/' foo.py", False),
        ("cat f # show\nrm -rf build", False),
        ("cat f # rm -rf x", True),
        ("echo a#b; grep -c '#' f", True),
        ("cd /testbed && { sed -i 's/a/b/' f.py; }", False),
        ("{ cat a; cat b; } | head", True),
        ("echo $'it\\'s # x'; rm -rf src", False),
        ("ls my\\ #dir; rm -rf src", False),
        ("echo $'a\\'b' > f; echo 'c'", False),
    ],
)
def test_read_only_classifier(command, read_only):
    assert _only(command, READ_ONLY) is read_only


@pytest.mark.parametrize(
    "command",
    [
        "python -m pytest -q tests/x.py",
        "yarn unit-tests src/a.spec.tsx --runInBand",
        "./gradlew :core:test --tests 'a.B'",
        "./mvnw -q -pl core test",
        "npx jest src",
        "cd build && ctest --output-on-failure",
        "PYTHONPATH=src pytest -x 2>&1 | tail -20",
    ],
)
def test_test_and_build_commands_are_recognised(command):
    assert TESTS.search(command) and _only(command, READ_ONLY, TESTS) is not _only(command, READ_ONLY)


def test_the_cd_of_a_skipped_command_follows_the_shell(repo):
    """The review's probes: a `(` in a comment or escaped, a list that ran in the background, and an all-`&&` list
    that exited 0."""
    assert _cd_command("cd src  # the package (relative paths below)\nls") == "cd src"
    assert _cd_command("cd src && find . \\( -name '*.py' -o -name '*.pyx' \\)") == "cd src"
    assert _cd_command("cd $(git rev-parse --show-toplevel)/src") == ""
    assert _cd_command("(cd a && ls) && cd src") == ""
    assert _cd_command("cd src && sleep 0.1 &") == "" and _cd_command("cd a && ls & cd b") == ""
    assert _cd_command("ls & cd b") == "cd b"
    assert _cd_command("pwd && cd src && ls", ok=True) == "cd src" and _cd_command("pwd && cd src && ls") == ""
    assert _cd_command("grep -q x f && cd src; ls", ok=True) == ""  # exit 0 is the last list's
    assert _cd_command("if grep -q cd Makefile; then echo yes; fi") is None
    calls = [
        call("Bash", {"command": "cd src  # the package (relative paths below)\nls"}, "calc.py\n"),
        call("Bash", {"command": "printf 'y = 2\\n' > helper.py"}, ""),
    ]
    report, _ = run(calls, "claude_code", repo)
    assert report.ok and (repo / "src" / "helper.py").exists() and not (repo / "helper.py").exists()
    calls[0] = call("Bash", {"command": "cd src && sleep 0.1 &"}, "")
    report, _ = run(calls, "claude_code", repo)
    assert [m["kind"] for m in report.mismatches] == ["conditional_cd"]


def test_the_cd_of_a_skipped_command_but_not_of_a_subshell():
    assert _cd_command("cd src && python -m pytest -q") == "cd src"
    assert _cd_command("cd 'my dir' && ls; cd sub") == "cd 'my dir' && cd sub"
    assert _cd_command("(cd src && pytest)") is None and _cd_command("pytest -q") is None


def test_recorded_wording_and_codex_truncation_header(repo):
    calc = f"{repo}/src/calc.py"
    (repo / "src" / "calc.py").write_text("x = 1\nx = 1\n")
    calls = [
        call("edit", {"path": calc, "edits": [{"oldText": "x = 1", "newText": "x = 2"}]},
             "Found 2 occurrences of the text in src/calc.py. The text must be unique. Please provide more context."),
        call("bash", {"command": "echo y >> src/calc.py"}, ""),
        call("bash", {"command": "cat src/calc.py"}, "x = 1\nx = 1\ny\n"),
    ]  # fmt: skip
    report, _ = run(calls, "pi", repo)
    assert report.ok and report.n_checks == 1, report.mismatches
    frame = "Chunk ID: 1\nWall time: 0 seconds\nProcess exited with code 0\nOriginal token count: 9\nOutput:\n"
    long = "".join(f"line {i}\n" for i in range(300))
    (repo / "big.txt").write_text(long)
    calls = [
        call("exec_command", {"cmd": "touch big.txt"}, frame),
        call("exec_command", {"cmd": "cat big.txt"},
             frame + "Warning: truncated output (original token count: 9)\nTotal output lines: 300\n\n" + long[:900]
             + "\n…120 tokens truncated…\n" + long[-900:]),
    ]  # fmt: skip
    report, _ = run(calls, "codex", repo)
    assert report.ok and report.n_checks == 1, report.mismatches


def test_check_accepts_reordered_lines(repo):
    (repo / "a.txt").write_text("x\n")
    calls = [
        call("bash", {"command": "echo y > b.txt"}, ""),
        call("bash", {"command": "grep -rn . a.txt b.txt"}, "b.txt:1:y\na.txt:1:x\n"),
    ]
    report, _ = run(calls, "pi", repo)
    assert report.ok and report.n_checks == 1, report.mismatches
