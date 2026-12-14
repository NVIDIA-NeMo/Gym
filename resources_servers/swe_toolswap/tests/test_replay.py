# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay of harness A's recorded calls against a local shell standing in for a fresh task sandbox."""

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from resources_servers.swe_toolswap.harness_tools import ExecOutcome
from resources_servers.swe_toolswap.replay import READ_ONLY, RecordedCall, _only, calls_from_items, replay


pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


class LocalSandbox:
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def run(self, command, *, cwd, timeout_s):
        self.commands.append(command)
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        out, err = await asyncio.wait_for(proc.communicate(), timeout_s)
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
    assert (report.n_replayed, report.n_checks) == (5, 2)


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
    """Every replayed command ran to the end, so A's writes to a running session have nothing to reach."""
    frame = "Chunk ID: 1\nWall time: 0.1 seconds\nProcess exited with code {}\nOriginal token count: 1\nOutput:\n{}"
    calls = [
        call("exec_command", {"cmd": "touch made.txt", "workdir": str(repo)}, frame.format(0, "")),
        call("write_stdin", {"session_id": 3, "chars": "y\n"}, frame.format(0, "answered")),
        call("write_stdin", {"session_id": 3, "chars": ""}, frame.format(0, "")),
    ]
    report, sandbox = run(calls, "codex", repo)
    assert report.ok, report.mismatches
    assert (repo / "made.txt").exists() and report.n_replayed == 1 and len(sandbox.commands) == 1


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
        call("bash", {"command": "false"}, "\n\nCommand exited with code 1"),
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
         "arguments": json.dumps({"command": "cd /nowhere && python -m pytest -q tests 2>&1 | tail -3"})},
        {"type": "function_call_output", "call_id": "c2", "output": "1 passed"},
        {"type": "function_call", "name": "Bash", "call_id": "c4", "arguments": json.dumps({"command": "touch made"})},
        {"type": "function_call_output", "call_id": "c4", "output": "(Bash completed with no output)"},
        {"type": "function_call", "name": "Bash", "call_id": "c3", "arguments": json.dumps({"command": "cat src/calc.py"})},
        {"type": "function_call_output", "call_id": "c3", "output": "stale text A never saw"},
    ]  # fmt: skip
    full, sandbox = run(items, "claude_code", repo, skip_tests=True)
    assert not any("pytest" in c for c in sandbox.commands) and (repo / "made").exists()
    assert full.n_replayed == 2 and full.n_checks == 1 and [m["kind"] for m in full.mismatches] == ["check"]
    status_only, _ = run(items[:2] + items[2:4], "claude_code", repo, checks=False)  # edit again: old text gone now
    assert status_only.n_checks == 0 and status_only.first_mismatch["kind"] == "status"
    assert [step[1] for step in full.steps] == ["run", "run", "check"]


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
    ],
)
def test_read_only_classifier(command, read_only):
    assert _only(command, READ_ONLY) is read_only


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
