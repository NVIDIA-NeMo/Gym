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
"""Each profile's executors against a local shell standing in for the task sandbox: file effects and output text."""

import asyncio
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from resources_servers.swe_toolswap.harness_tools import (
    GLOB_LIMIT,
    PROFILES,
    ExecOutcome,
    Workspace,
    undeclared_arguments,
)
from resources_servers.swe_toolswap.tests.test_replay import LocalSandbox


pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    return Workspace(LocalSandbox(), str(tmp_path), command_timeout_s=30)


def run(ws: Workspace, profile: str, name: str, args: dict, offered: list[str] | None = None) -> tuple[str, str]:
    offered = list(PROFILES[profile].handlers) if offered is None else offered
    return asyncio.run(PROFILES[profile].call(ws, name, json.dumps(args), offered))


def test_claude_code_tools(ws, tmp_path):
    """Claude Code's tool names and its error wrapper; the success text is this module's own wording."""
    assert run(ws, "claude_code", "Read", {"file_path": "src/calc.py"}) == (
        "1\tdef add(a, b):\n2\t    return a - b",
        "ok",
    )
    edit = {"file_path": "src/calc.py", "old_string": "a - b", "new_string": "a + b"}
    assert run(ws, "claude_code", "Edit", edit) == (f"Updated {tmp_path}/src/calc.py.", "ok")
    assert run(ws, "claude_code", "Edit", edit) == (
        f"<tool_use_error>old_string not found in {tmp_path}/src/calc.py</tool_use_error>",
        "error",
    )
    assert run(ws, "claude_code", "Write", {"file_path": "notes.txt", "content": "x\n"}) == (
        f"Wrote {tmp_path}/notes.txt.",
        "ok",
    )
    assert (tmp_path / "notes.txt").read_text() == "x\n" and "a + b" in (tmp_path / "src" / "calc.py").read_text()
    assert run(ws, "claude_code", "Glob", {"pattern": "**/*.py"})[0] == f"{tmp_path}/src/calc.py"
    assert run(ws, "claude_code", "Grep", {"pattern": "a \\+ b"})[0] == f"Found 1 files\n{tmp_path}/src/calc.py"
    content = run(ws, "claude_code", "Grep", {"pattern": "return", "output_mode": "content"})[0]
    assert content == f"{tmp_path}/src/calc.py:2:    return a + b"
    assert run(ws, "claude_code", "Bash", {"command": "true"})[0] == "(no output)"
    assert run(ws, "claude_code", "Bash", {"command": "echo out; exit 3"})[0] == "Exit code 3\nout\n"
    assert run(ws, "claude_code", "Bash", {"command": 1})[0] == (
        "<tool_use_error>parameter 'command' must be string, got integer</tool_use_error>"
    )


def test_claude_code_edit_duplicates_replace_all_and_no_change(ws, tmp_path):
    (tmp_path / "dup.py").write_text("x = 1\nx = 1\n")
    dup = {"file_path": "dup.py", "old_string": "x = 1", "new_string": "x = 2"}
    assert run(ws, "claude_code", "Edit", dup) == (
        f"<tool_use_error>old_string matches 2 times in {tmp_path}/dup.py; give more context or set replace_all"
        "</tool_use_error>",
        "error",
    )
    assert (tmp_path / "dup.py").read_text() == "x = 1\nx = 1\n"
    assert run(ws, "claude_code", "Edit", dup | {"replace_all": True})[1] == "ok"
    assert (tmp_path / "dup.py").read_text() == "x = 2\nx = 2\n"
    same = run(ws, "claude_code", "Edit", dup | {"new_string": "x = 1"})[0]
    assert same == "<tool_use_error>old_string and new_string are the same</tool_use_error>"


def test_claude_code_bash_keeps_its_directory_inside_the_project_and_resets_outside(ws, tmp_path):
    assert run(ws, "claude_code", "Bash", {"command": "cd src"})[0] == "(no output)"
    assert run(ws, "claude_code", "Bash", {"command": "pwd"})[0] == f"{tmp_path}/src\n"
    assert run(ws, "claude_code", "Bash", {"command": "cd / && pwd"})[0] == f"/\n[shell directory reset to {tmp_path}]"
    assert run(ws, "claude_code", "Bash", {"command": "pwd"})[0] == f"{tmp_path}\n"
    (tmp_path / "gone").mkdir()
    run(ws, "claude_code", "Bash", {"command": "cd gone"})
    (tmp_path / "gone").rmdir()  # the shell's directory disappears: the next call starts over in the project
    assert (
        run(ws, "claude_code", "Bash", {"command": "pwd"})[0] == f"{tmp_path}\n[shell directory reset to {tmp_path}]"
    )


def test_claude_code_read_limits_lines_instead_of_cutting_the_middle(ws, tmp_path):
    (tmp_path / "long.py").write_text("".join(f"line {i} " + "x" * 2100 + "\n" for i in range(1, 3001)))
    text, status = run(ws, "claude_code", "Read", {"file_path": "long.py", "offset": 2990})
    assert status == "ok" and text.splitlines()[0].startswith("2990\tline 2990 ") and text.count("\n") == 10
    assert max(len(line) for line in text.splitlines()) <= len("3000\t") + 2000 and "truncated" not in text
    too_big = run(ws, "claude_code", "Read", {"file_path": "long.py"})
    assert too_big[1] == "error" and "read part of the file with offset and limit" in too_big[0]
    assert run(ws, "claude_code", "Read", {"file_path": "long.py", "offset": 4000})[0] == (
        "<tool_use_error>offset 4000 is past the end of the file (3000 lines)</tool_use_error>"
    )


def test_claude_code_grep_on_one_file_and_its_options(ws, tmp_path):
    (tmp_path / "src" / "other.ts").write_text("const A = 1;\nconst a = 2;\n")
    calc = f"{tmp_path}/src/calc.py"
    assert run(ws, "claude_code", "Grep", {"pattern": "return", "path": calc})[0] == f"Found 1 files\n{calc}"
    content = run(ws, "claude_code", "Grep", {"pattern": "return", "path": calc, "output_mode": "content", "-B": 1})
    assert content[0] == f"{calc}-1-def add(a, b):\n{calc}:2:    return a - b"
    insensitive = {"pattern": "const a", "output_mode": "count", "-i": True, "type": "ts"}
    assert run(ws, "claude_code", "Grep", insensitive)[0] == f"{tmp_path}/src/other.ts:2"
    assert run(ws, "claude_code", "Grep", {"pattern": "const", "glob": "*.{py,js}"})[0] == "No files found"
    limited = run(ws, "claude_code", "Grep", {"pattern": "a", "output_mode": "content", "head_limit": 1})[0]
    assert len(limited.splitlines()) == 1
    assert run(ws, "claude_code", "Grep", {"pattern": "x", "type": "nope"})[0] == (
        "<tool_use_error>unrecognized file type: nope</tool_use_error>"
    )
    bad = run(ws, "claude_code", "Grep", {"pattern": "a(b"})  # the words of grep -P, grep -E or ripgrep
    assert bad[1] == "error" and any(w in bad[0] for w in ("missing closing parenthesis", "Unmatched", "regex parse"))


def test_glob_star_stays_in_one_directory_except_ripgrep_globs(ws, tmp_path):
    (tmp_path / "top.py").write_text("")
    assert run(ws, "claude_code", "Glob", {"pattern": "*.py"})[0] == f"{tmp_path}/top.py"
    assert run(ws, "claude_code", "Glob", {"pattern": "src/*.py"})[0] == f"{tmp_path}/src/calc.py"
    assert run(ws, "claude_code", "Glob", {"pattern": "*.{py,md}", "path": "src"})[0] == f"{tmp_path}/src/calc.py"
    # OpenCode's glob is ripgrep's --glob: a pattern without a slash matches a file name at any depth
    assert run(ws, "opencode", "glob", {"pattern": "*.py"})[0] == f"{tmp_path}/src/calc.py\n{tmp_path}/top.py"
    assert run(ws, "opencode", "glob", {"pattern": "src/*.py"})[0] == f"{tmp_path}/src/calc.py"
    assert run(ws, "opencode", "glob", {"pattern": "*", "path": "top.py"})[0] == (
        f"glob path must be a directory: {tmp_path}/top.py"
    )


def test_opencode_and_kilocode_tools(ws, tmp_path):
    for profile in ("opencode", "kilocode"):
        (tmp_path / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
        assert run(ws, profile, "read", {"filePath": "src/calc.py"})[0] == (
            f"<path>{tmp_path}/src/calc.py</path>\n<type>file</type>\n<content>\n1: def add(a, b):\n"
            "2:     return a - b\n\n(End of file - total 2 lines)\n</content>"
        )
        assert run(ws, profile, "read", {"filePath": "src/calc.py", "limit": 1})[0].endswith(
            "1: def add(a, b):\n\n(Showing lines 1-1 of 2. Use offset=2 to continue.)\n</content>"
        )
        edit = {"filePath": "src/calc.py", "oldString": "a - b", "newString": "a + b"}
        assert run(ws, profile, "edit", edit)[0] == "Edit applied successfully."
        assert run(ws, profile, "edit", edit)[0].startswith("Could not find oldString in the file.")
        assert run(ws, profile, "write", {"filePath": "t.py", "content": "y = 1\n"})[0] == "Wrote file successfully."
        grep = run(ws, profile, "grep", {"pattern": "a \\+ b", "include": "*.py"})[0]
        assert grep == f"Found 1 matches\n{tmp_path}/src/calc.py:\n  Line 2:     return a + b\n"
        # a path that is a file searches its directory, as OpenCode does
        assert run(ws, profile, "grep", {"pattern": "y = 1", "path": "src/calc.py"})[0] == "No files found"
        assert run(ws, profile, "glob", {"pattern": "*.md"})[0] == "No files found"
        assert run(ws, profile, "todowrite", {"todos": [{"content": "fix"}]})[0] == json.dumps(
            [{"content": "fix"}], indent=2
        )
        assert run(ws, profile, "bash", {"command": "pwd", "workdir": "src"})[0] == f"{tmp_path}/src\n"
        assert run(ws, profile, "bash", {"command": "true"})[0] == "(no output)"
        assert run(ws, profile, "edit", {"filePath": "src/calc.py"})[0] == (
            'The edit tool was called with invalid arguments: SchemaError(Missing key\n  at ["oldString"]).\n'
            "Please rewrite the input so it satisfies the expected schema."
        )


def test_pi_tools(ws, tmp_path):
    assert run(ws, "pi", "read", {"path": "src/calc.py", "offset": 2})[0] == "    return a - b\n"
    assert run(ws, "pi", "read", {"path": "src/calc.py", "limit": 1})[0] == (
        "def add(a, b):\n\n[2 more lines in file. Use offset=2 to continue.]"
    )
    assert (
        run(ws, "pi", "read", {"path": "src/calc.py", "offset": 9})[0]
        == "Offset 9 is beyond end of file (3 lines total)"
    )
    edits = {
        "path": "src/calc.py",
        "edits": [{"oldText": "a - b", "newText": "a + b"}, {"oldText": "add", "newText": "plus"}],
    }
    assert run(ws, "pi", "edit", edits)[0] == "Successfully replaced 2 block(s) in src/calc.py."
    assert (tmp_path / "src" / "calc.py").read_text() == "def plus(a, b):\n    return a + b\n"
    assert (
        run(ws, "pi", "write", {"path": "\u00e9.txt", "content": "\u00e9\n"})[0]
        == "Successfully wrote 3 bytes to \u00e9.txt"
    )
    assert run(ws, "pi", "bash", {"command": "echo hi; exit 2"})[0] == "hi\n\n\nCommand exited with code 2"
    assert run(ws, "pi", "bash", {"command": "exit 2"})[0] == "(no output)\n\nCommand exited with code 2"
    assert run(ws, "pi", "bash", {"command": "true"})[0] == "(no output)"


def test_pi_edits_are_all_or_nothing_and_match_the_original_text(ws, tmp_path):
    calc = tmp_path / "src" / "calc.py"
    before = calc.read_text()
    second_missing = {"path": "src/calc.py", "edits": [{"oldText": "a - b", "newText": "a + b"}, {"oldText": "zzz", "newText": "y"}]}  # fmt: skip
    assert run(ws, "pi", "edit", second_missing) == (
        "Could not find edits[1] in src/calc.py. The oldText must match exactly including all whitespace and newlines.",
        "error",
    )
    assert calc.read_text() == before  # the first edit was not written
    overlap = {"path": "src/calc.py", "edits": [{"oldText": "return a", "newText": "x"}, {"oldText": "a - b", "newText": "y"}]}  # fmt: skip
    assert run(ws, "pi", "edit", overlap)[0].startswith("edits[0] and edits[1] overlap in src/calc.py.")
    # matched in the original text: the second edit's old text only exists before the first edit is applied
    chained = {"path": "src/calc.py", "edits": [{"oldText": "a - b", "newText": "c"}, {"oldText": "def add", "newText": "def sub"}]}  # fmt: skip
    assert run(ws, "pi", "edit", chained)[1] == "ok" and calc.read_text() == "def sub(a, b):\n    return c\n"
    # trailing spaces and typographic quotes match loosely; untouched lines keep their bytes
    calc.write_text("keep  \ns = \u201chi\u201d  \n")
    assert (
        run(ws, "pi", "edit", {"path": "src/calc.py", "edits": [{"oldText": 's = "hi"', "newText": "s = 1"}]})[1]
        == "ok"
    )
    assert calc.read_text() == "keep  \ns = 1\n"
    calc.write_text("a\r\nb\r\n")
    assert run(ws, "pi", "edit", {"path": "src/calc.py", "edits": [{"oldText": "a\nb", "newText": "c\nd"}]})[1] == "ok"
    assert calc.read_bytes() == b"c\r\nd\r\n"


def test_mini_swe_and_hermes_shells(ws, tmp_path):
    assert json.loads(run(ws, "mini_swe", "bash", {"command": "echo hi; exit 4"})[0]) == {
        "returncode": 4,
        "output": "hi\n",
    }
    hermes = json.loads(run(ws, "hermes", "terminal", {"command": "pwd", "workdir": "src"})[0])
    assert hermes == {"output": f"{tmp_path}/src", "exit_code": 0, "error": None}


def test_hermes_keeps_the_directory_unless_a_call_names_its_workdir(ws, tmp_path):
    def terminal(args: dict) -> dict:
        return json.loads(run(ws, "hermes", "terminal", args)[0])

    assert terminal({"command": "cd src"}) == {"output": "", "exit_code": 0, "error": None, "cwd": f"{tmp_path}/src"}
    assert terminal({"command": "pwd"})["output"] == f"{tmp_path}/src"
    assert terminal({"command": "cd ..", "workdir": "src"})["output"] == ""  # a cd under workdir is not kept
    assert terminal({"command": "pwd"})["output"] == f"{tmp_path}/src"
    (tmp_path / "src" / "calc.py").unlink()
    (tmp_path / "src").rmdir()
    assert terminal({"command": "pwd"}) == {
        "output": "",
        "exit_code": -1,
        "error": f"Command execution failed: FileNotFoundError: [Errno 2] No such file or directory: '{tmp_path}/src'",
    }


def test_long_output_keeps_each_harness_format(ws):
    big = "head -c 60000 /dev/zero | tr '\\0' a"
    mini = json.loads(run(ws, "mini_swe", "bash", {"command": big})[0])
    assert mini == {
        "returncode": 0,
        "output_head": "a" * 5000,
        "output_tail": "a" * 5000,
        "elided_chars": 50_000,
        "warning": "The output of your last command was too long.",
    }
    hermes = json.loads(run(ws, "hermes", "terminal", {"command": big})[0])
    assert (
        hermes["exit_code"] == 0
        and "[OUTPUT TRUNCATED - 10,000 chars omitted out of 60,000 total]" in hermes["output"]
    )
    assert "characters truncated" in run(ws, "claude_code", "Bash", {"command": big})[0]


def test_codex_patch_adds_moves_and_deletes_files(ws, tmp_path):
    patch = (
        "*** Begin Patch\n*** Add File: docs/new.md\n+hello\n*** Update File: src/calc.py\n*** Move to: src/math.py\n"
        "@@\n-    return a - b\n+    return a + b\n*** End Patch"
    )
    text, status = run(ws, "codex", "exec_command", {"cmd": f"apply_patch <<'EOF'\n{patch}\nEOF"})
    assert status == "ok" and "Success. Updated the following files:\nA docs/new.md\nM src/math.py\n" in text
    assert (tmp_path / "docs" / "new.md").read_text() == "hello\n" and not (tmp_path / "src" / "calc.py").exists()
    delete = "*** Begin Patch\n*** Delete File: docs/new.md\n*** End Patch"
    assert "D docs/new.md" in run(ws, "codex", "exec_command", {"cmd": f"apply_patch <<'EOF'\n{delete}\nEOF"})[0]
    missing = "*** Begin Patch\n*** Update File: src/math.py\n@@\n-nothing like this\n+x\n*** End Patch"
    assert run(ws, "codex", "exec_command", {"cmd": f"apply_patch <<'EOF'\n{missing}\nEOF"}) == (
        f"apply_patch verification failed: Failed to find expected lines in {tmp_path}/src/math.py:\nnothing like this",
        "error",
    )
    assert run(ws, "codex", "update_plan", {"plan": [{"step": "fix", "status": "completed"}]})[0] == "Plan updated"


TWO_FUNCTIONS = "def first():\n    x = 1\n    return x\n\n\ndef second():\n    x = 1\n    return x\n"


def codex_patch(ws: Workspace, body: str) -> tuple[str, str]:
    return run(ws, "codex", "exec_command", {"cmd": f"apply_patch <<'EOF'\n*** Begin Patch\n{body}*** End Patch\nEOF"})


def test_codex_patch_locates_a_hunk_after_its_context_line(ws, tmp_path):
    (tmp_path / "two.py").write_text(TWO_FUNCTIONS)
    text, status = codex_patch(ws, "*** Update File: two.py\n@@ def second():\n-    x = 1\n+    x = 2\n")
    assert status == "ok", text
    assert (tmp_path / "two.py").read_text() == TWO_FUNCTIONS.replace("second():\n    x = 1", "second():\n    x = 2")
    # hunks are searched forward only: a second hunk cannot go back above the first one
    (tmp_path / "two.py").write_text(TWO_FUNCTIONS)
    backwards = "*** Update File: two.py\n@@ def second():\n-    x = 1\n+    x = 2\n@@\n-def first():\n+def one():\n"
    text, status = codex_patch(ws, backwards)
    assert status == "error" and text.startswith("apply_patch verification failed: Failed to find expected lines")
    missing_context = "*** Update File: two.py\n@@ def third():\n-    x = 1\n+    x = 2\n"
    assert codex_patch(ws, missing_context)[0] == (
        f"apply_patch verification failed: Failed to find context 'def third():' in {tmp_path}/two.py"
    )
    # context lines keep the file's own text when the match needed loose whitespace
    (tmp_path / "pad.py").write_text("a = 1   \nb = 2\n")
    assert codex_patch(ws, "*** Update File: pad.py\n@@\n a = 1\n-b = 2\n+b = 3\n")[1] == "ok"
    assert (tmp_path / "pad.py").read_text() == "a = 1   \nb = 3\n"
    (tmp_path / "crlf.py").write_bytes(b"a = 1\r\nb = 2")
    assert codex_patch(ws, "*** Update File: crlf.py\n@@\n-b = 2\n+b = 3\n")[1] == "ok"
    assert (tmp_path / "crlf.py").read_bytes() == b"a = 1\r\nb = 3\r\n"


def test_codex_patch_changes_nothing_when_any_hunk_fails(ws, tmp_path):
    (tmp_path / "two.py").write_text(TWO_FUNCTIONS)
    calc = (tmp_path / "src" / "calc.py").read_text()
    body = (
        "*** Add File: added.txt\n+new\n*** Update File: src/calc.py\n@@\n-    return a - b\n+    return a + b\n"
        "*** Update File: two.py\n@@\n-no such line\n+x\n"
    )
    text, status = codex_patch(ws, body)
    assert status == "error" and "Failed to find expected lines in" in text
    assert not (tmp_path / "added.txt").exists() and (tmp_path / "src" / "calc.py").read_text() == calc
    assert codex_patch(ws, "*** Update File: two.py\n*** Update File: two.py\n@@\n-x\n+y\n")[0].startswith(
        "apply_patch verification failed: invalid hunk at line 2, Update file hunk for path 'two.py' is empty"
    )
    assert codex_patch(ws, "*** Delete File: no.txt\n")[0].startswith(
        "apply_patch verification failed: Failed to read"
    )
    assert codex_patch(ws, "garbage\n")[0] == (
        "apply_patch verification failed: invalid hunk at line 2, 'garbage' is not a valid hunk header. Valid hunk "
        "headers: '*** Add File: {path}', '*** Delete File: {path}', '*** Update File: {path}'"
    )


@pytest.mark.parametrize(
    ("profile", "name", "args", "error"),
    [
        ("claude_code", "Read", {"file_path": "src/calc.py", "offset": "abc"}, "'offset' must be integer, got string"),
        ("claude_code", "Bash", {"command": "ls", "timeout": True}, "'timeout' must be number, got boolean"),
        ("claude_code", "Read", {"file_path": 5}, "<tool_use_error>parameter 'file_path' must be string"),
        ("opencode", "bash", {"command": "ls", "workdir": 5}, 'Expected string, got integer\n  at ["workdir"]'),
        ("opencode", "read", {"filePath": "src/calc.py", "limit": [1]}, "Expected integer, got array"),
        ("pi", "bash", {"command": "ls", "timeout": "abc"}, "parameter 'timeout' must be number, got string"),
        ("hermes", "terminal", {"command": "ls", "timeout": "abc"}, "parameter 'timeout' must be number"),
        ("hermes", "terminal", {"command": "ls", "workdir": 5}, "parameter 'workdir' must be string"),
        ("codex", "exec_command", {"cmd": ["ls"]}, "parameter 'cmd' must be string, got array"),
        ("mini_swe", "bash", {"command": None}, "Tool call error:\n\n<error>\nparameter 'command' must be string"),
    ],
)
def test_bad_argument_types_get_the_harness_error_and_run_nothing(ws, profile, name, args, error):
    text, status = run(ws, profile, name, args)
    assert status == "error" and error in text and "Traceback" not in text
    assert ws.sandbox.commands == []


def test_a_failing_sandbox_operation_is_a_tool_error_not_an_exception(ws):
    class Broken(LocalSandbox):
        async def run(self, command, *, cwd, timeout_s):
            raise ConnectionError("sandbox gone")

    broken = Workspace(Broken(), ws.workdir)
    for profile, name, args in [("claude_code", "Bash", {"command": "ls"}), ("hermes", "terminal", {"command": "ls"})]:
        text, status = run(broken, profile, name, args)
        assert status == "error" and "tool execution failed (ConnectionError)" in text


def test_model_timeouts_are_clamped_to_the_tool_ceiling(tmp_path):
    seen = []

    class Recording(LocalSandbox):
        async def run(self, command, *, cwd, timeout_s):
            seen.append(timeout_s)
            return ExecOutcome("", "", 0)

    ws = Workspace(Recording(), str(tmp_path), command_timeout_s=30)
    for profile, name, args in [
        ("claude_code", "Bash", {"command": "ls", "timeout": 10**9}),
        ("claude_code", "Bash", {"command": "ls", "timeout": 0}),
        ("opencode", "bash", {"command": "ls", "timeout": 10**9}),
        ("pi", "bash", {"command": "ls", "timeout": 10**9}),
        ("hermes", "terminal", {"command": "ls", "timeout": 10**9}),
        ("codex", "exec_command", {"cmd": "ls"}),
    ]:
        assert run(ws, profile, name, args)[1] == "ok"
    assert seen == [30, 30, 30, 30, 30, 30]
    assert run(ws, "claude_code", "Bash", {"command": "ls", "timeout": 5000})[1] == "ok" and seen[-1] == 5
    assert (
        run(ws, "pi", "bash", {"command": "ls", "timeout": -1})[0]
        == "Invalid timeout: must be a finite number of seconds"
    )
    assert run(ws, "opencode", "bash", {"command": "ls", "timeout": -1})[0].startswith("Invalid timeout value: -1.")


def test_executor_refuses_an_undeclared_argument_under_additional_properties_false(ws):
    no_properties = {"type": "object", "properties": {}, "additionalProperties": False}
    assert undeclared_arguments({"x": 1}, no_properties) == ["x"] and undeclared_arguments({"x": 1}, {}) == []
    text, status = asyncio.run(
        PROFILES["codex"].call(ws, "update_plan", '{"x": 1}', ["update_plan"], {"update_plan": no_properties})
    )
    assert status == "error" and text == "unexpected parameter 'x'"


def test_offered_tool_without_an_executor(ws):
    assert run(ws, "claude_code", "WebFetch", {"url": "x"}, offered=["WebFetch"]) == (
        "<tool_use_error>tool 'WebFetch' is not available in this environment</tool_use_error>",
        "unsupported",
    )
    assert run(ws, "claude_code", "Bash", {"command": "sleep 100", "run_in_background": True})[0] == (
        "<tool_use_error>run_in_background is not available in this environment</tool_use_error>"
    )


@pytest.mark.parametrize("command", ["false \\", "cat > x.py <<'EOF'\nprint(1)\n  EOF", 'echo "abc', "cd src; exit 4"])
def test_tracked_shell_keeps_what_bash_gives_the_command_alone(ws, tmp_path, command):
    """The review's probes: a trailing backslash, a heredoc whose delimiter is indented (it runs to the end of the
    text) and an unterminated quote cannot take in the lines that report the exit status and the directory."""
    alone = tmp_path / "alone"
    alone.mkdir()
    (alone / "src").mkdir()
    direct = subprocess.run(["bash", "-c", command], cwd=alone, capture_output=True)
    out, _ = asyncio.run(ws.tracked_shell(command))
    assert out.return_code == direct.returncode
    if (alone / "x.py").exists():
        assert (tmp_path / "x.py").read_text() == (alone / "x.py").read_text() == "print(1)\n  EOF\n"
    assert asyncio.run(ws.tracked_shell("cd src"))[1] == f"{tmp_path}/src"


def test_type_checking_harnesses_refuse_an_argument_type_the_schema_does_not_allow(ws, tmp_path):
    """The review's probe: Claude Code's Edit with ``replace_all: null`` against the example row's boolean schema."""
    row = json.loads((Path(__file__).parents[1] / "data" / "example.jsonl").read_text().splitlines()[0])
    schemas = {tool["name"]: tool["parameters"] for tool in row["responses_create_params"]["tools"]}
    edit = {"file_path": "src/calc.py", "old_string": "a - b", "new_string": "a + b", "replace_all": None}
    text, status = asyncio.run(PROFILES["claude_code"].call(ws, "Edit", json.dumps(edit), ["Edit"], schemas))
    assert text == "<tool_use_error>parameter 'replace_all' must be boolean, got null</tool_use_error>"
    assert status == "error" and "a - b" in (tmp_path / "src" / "calc.py").read_text()

    def call(profile: str, name: str, arguments: dict, properties: dict) -> tuple[str, str]:
        schema = {name: {"type": "object", "properties": properties}}
        return asyncio.run(PROFILES[profile].call(ws, name, json.dumps(arguments), [name], schema))

    limit = {"filePath": {"type": "string"}, "limit": {"type": "integer"}}
    assert call("opencode", "read", {"filePath": "src/calc.py", "limit": None}, limit)[0] == (
        'The read tool was called with invalid arguments: SchemaError(Expected integer, got null\n  at ["limit"]).\n'
        "Please rewrite the input so it satisfies the expected schema."
    )
    assert call("opencode", "read", {"filePath": "src/calc.py", "limit": 1.0}, limit)[1] == "ok"  # integral
    nullable = {"filePath": {"type": "string"}, "limit": {"type": ["integer", "null"]}}
    assert call("opencode", "read", {"filePath": "src/calc.py", "limit": None}, nullable)[1] == "ok"
    # Codex reads null for an optional argument as absent (serde), so its executor takes the call
    workdir = {"cmd": {"type": "string"}, "workdir": {"type": "string"}}
    assert call("codex", "exec_command", {"cmd": "true", "workdir": None}, workdir)[1] == "ok"


def test_codex_patch_refuses_a_file_that_is_not_utf8_and_changes_nothing(ws, tmp_path):
    """Codex reads a file it updates as UTF-8 text and stops on other bytes; the Node harnesses read U+FFFD."""
    data = b"x = 1\nname = '\xff'\n"
    (tmp_path / "latin.py").write_bytes(data)
    text, status = codex_patch(ws, "*** Update File: latin.py\n@@\n-x = 1\n+x = 2\n")
    assert status == "error" and text == (
        f"apply_patch verification failed: Failed to read file to update {tmp_path}/latin.py: invalid utf-8 sequence "
        f"of 1 bytes from index {data.index(255)}"
    )
    assert (tmp_path / "latin.py").read_bytes() == data


class NoRipgrep(LocalSandbox):
    """A sandbox without ripgrep on its PATH: the grep fallback."""

    async def run(self, command, *, cwd, timeout_s):
        path = ":".join(d for d in os.environ["PATH"].split(":") if not os.path.exists(os.path.join(d, "rg")))
        return await super().run(f"PATH={shlex.quote(path)}\n{command}", cwd=cwd, timeout_s=timeout_s)


@pytest.mark.parametrize(
    "sandbox",
    [
        NoRipgrep,
        pytest.param(LocalSandbox, marks=pytest.mark.skipif(shutil.which("rg") is None, reason="needs ripgrep")),
    ],
)
def test_grep_reads_ripgrep_classes_and_path_globs(tmp_path, sandbox):
    """Grep and grep take ripgrep's patterns (``\\d``) and its globs, whose ``/`` matches the path from the search
    directory, not the file name."""
    (tmp_path / "src" / "deep").mkdir(parents=True)
    (tmp_path / "src" / "deep" / "a.py").write_text("x1 = 2\n")
    (tmp_path / "top.py").write_text("x2 = 3\n")
    ws = Workspace(sandbox(), str(tmp_path), command_timeout_s=30)
    assert run(ws, "claude_code", "Grep", {"pattern": "x\\d = \\d"})[0] == (
        f"Found 2 files\n{tmp_path}/src/deep/a.py\n{tmp_path}/top.py"
    )
    path_glob = {"pattern": "x\\d", "glob": "src/**/*.py", "output_mode": "content"}
    assert run(ws, "claude_code", "Grep", path_glob)[0] == f"{tmp_path}/src/deep/a.py:1:x1 = 2"
    assert run(ws, "opencode", "grep", {"pattern": "x\\d", "include": "*.py", "path": "src"})[0] == (
        f"Found 1 matches\n{tmp_path}/src/deep/a.py:\n  Line 1: x1 = 2\n"
    )


def test_glob_listing_is_cut_in_the_sandbox(tmp_path):
    outputs = []

    class Recording(LocalSandbox):
        async def run(self, command, *, cwd, timeout_s):
            out = await super().run(command, cwd=cwd, timeout_s=timeout_s)
            outputs.append(out.stdout)
            return out

    for i in range(250):
        (tmp_path / f"f{i:03}.py").write_text("")
    ws = Workspace(Recording(), str(tmp_path), command_timeout_s=30)
    text = run(ws, "claude_code", "Glob", {"pattern": "*.py"})[0].splitlines()
    assert text[:2] == [f"{tmp_path}/f000.py", f"{tmp_path}/f001.py"] and text[100:] == ["[150 more files not shown]"]
    assert run(ws, "opencode", "glob", {"pattern": "*.py"})[0].endswith(
        "Consider using a more specific path or pattern.)"
    )
    assert max(len(out.splitlines()) for out in outputs) == GLOB_LIMIT + 2  # the first 101 paths and the count
