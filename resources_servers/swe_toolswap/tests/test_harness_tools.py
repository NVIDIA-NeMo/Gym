# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each profile's executors against a local shell standing in for the task sandbox: file effects and output text."""

import asyncio
import json
import shutil

import pytest

from resources_servers.swe_toolswap.harness_tools import MAX_OUTPUT_CHARS, PROFILES, Workspace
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
    assert run(ws, "claude_code", "Read", {"file_path": "src/calc.py"}) == (
        "1\tdef add(a, b):\n2\t    return a - b",
        "ok",
    )
    edit = {"file_path": "src/calc.py", "old_string": "a - b", "new_string": "a + b"}
    assert run(ws, "claude_code", "Edit", edit)[0] == f"The file {tmp_path}/src/calc.py has been updated successfully."
    assert run(ws, "claude_code", "Edit", edit) == (
        f"<tool_use_error>old string not found in {tmp_path}/src/calc.py</tool_use_error>",
        "error",
    )
    assert run(ws, "claude_code", "Write", {"file_path": "notes.txt", "content": "x\n"})[0].startswith(
        "File created successfully at:"
    )
    assert (tmp_path / "notes.txt").read_text() == "x\n" and "a + b" in (tmp_path / "src" / "calc.py").read_text()
    assert run(ws, "claude_code", "Glob", {"pattern": "**/*.py"})[0] == f"{tmp_path}/src/calc.py"
    assert run(ws, "claude_code", "Grep", {"pattern": "a \\+ b"})[0] == f"Found 1 files\n{tmp_path}/src/calc.py"
    content = run(ws, "claude_code", "Grep", {"pattern": "return", "output_mode": "content"})[0]
    assert content == f"{tmp_path}/src/calc.py:2:    return a + b"
    assert run(ws, "claude_code", "Bash", {"command": "true"})[0] == "(Bash completed with no output)"
    assert run(ws, "claude_code", "Bash", {"command": "echo out; exit 3"})[0] == "Exit code 3\nout\n"
    assert (
        run(ws, "claude_code", "Bash", {"command": 1})[0]
        == "<tool_use_error>parameter 'command' must be str</tool_use_error>"
    )


def test_opencode_and_kilocode_tools(ws, tmp_path):
    for profile in ("opencode", "kilocode"):
        (tmp_path / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n")
        assert run(ws, profile, "read", {"filePath": "src/calc.py"})[0] == (
            f"<path>{tmp_path}/src/calc.py</path>\n<type>file</type>\n<content>\n1: def add(a, b):\n"
            "2:     return a - b\n\n(End of file - total 2 lines)\n</content>"
        )
        edit = {"filePath": "src/calc.py", "oldString": "a - b", "newString": "a + b"}
        assert run(ws, profile, "edit", edit)[0] == "Edit applied successfully."
        assert run(ws, profile, "write", {"filePath": "t.py", "content": "y = 1\n"})[0] == "Wrote file successfully."
        grep = run(ws, profile, "grep", {"pattern": "a \\+ b", "include": "*.py"})[0]
        assert grep == f"Found 1 matches\n\n{tmp_path}/src/calc.py:\n  Line 2:     return a + b"
        assert run(ws, profile, "glob", {"pattern": "*.md"})[0] == "No files found"
        assert run(ws, profile, "todowrite", {"todos": [{"content": "fix"}]})[0] == json.dumps(
            [{"content": "fix"}], indent=2
        )
        assert run(ws, profile, "bash", {"command": "pwd", "workdir": "src"})[0] == f"{tmp_path}/src\n"
        assert (
            run(ws, profile, "edit", {"filePath": "src/calc.py"})[0] == "Error: missing required parameter 'oldString'"
        )


def test_pi_tools(ws, tmp_path):
    assert run(ws, "pi", "read", {"path": "src/calc.py", "offset": 2})[0] == "    return a - b\n"
    edits = {
        "path": "src/calc.py",
        "edits": [{"oldText": "a - b", "newText": "a + b"}, {"oldText": "add", "newText": "plus"}],
    }
    assert run(ws, "pi", "edit", edits)[0] == "Successfully replaced 2 block(s) in src/calc.py."
    assert (tmp_path / "src" / "calc.py").read_text() == "def plus(a, b):\n    return a + b\n"
    assert run(ws, "pi", "write", {"path": "é.txt", "content": "é\n"})[0] == "Successfully wrote 3 bytes to é.txt"
    assert run(ws, "pi", "bash", {"command": "echo hi; exit 2"})[0] == "hi\n\n\nCommand exited with code 2"
    assert run(ws, "pi", "bash", {"command": "true"})[0] == "(no output)"


def test_mini_swe_and_hermes_shells(ws, tmp_path):
    assert json.loads(run(ws, "mini_swe", "bash", {"command": "echo hi; exit 4"})[0]) == {
        "returncode": 4,
        "output": "hi\n",
    }
    hermes = json.loads(run(ws, "hermes", "terminal", {"command": "pwd", "workdir": "src"})[0])
    assert hermes == {"output": f"{tmp_path}/src\n", "exit_code": 0, "error": None}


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
    assert run(ws, "codex", "exec_command", {"cmd": f"apply_patch <<'EOF'\n{missing}\nEOF"})[0].startswith(
        "Failed to find expected lines in src/math.py"
    )
    assert run(ws, "codex", "update_plan", {"plan": [{"step": "fix", "status": "completed"}]})[0] == "Plan updated"


def test_offered_tool_without_an_executor_and_long_output(ws):
    assert run(ws, "claude_code", "WebFetch", {"url": "x"}, offered=["WebFetch"]) == (
        "<tool_use_error>tool 'WebFetch' is not available in this environment</tool_use_error>",
        "unsupported",
    )
    long = run(ws, "mini_swe", "bash", {"command": f"head -c {MAX_OUTPUT_CHARS + 5000} /dev/zero | tr '\\\\0' a"})[0]
    assert len(long) < MAX_OUTPUT_CHARS + 200 and "characters truncated" in long
