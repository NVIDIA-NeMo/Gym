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
"""The executors' edge cases: apply_patch grammar errors, each harness's read limits and continuation notes, Pi's
edit forms, timeouts, and argument errors, against a local shell."""

import asyncio
import json
import shutil

import pytest

from resources_servers.swe_toolswap.harness_tools import PROFILES, ExecOutcome, Workspace
from resources_servers.swe_toolswap.tests.test_harness_tools import run
from resources_servers.swe_toolswap.tests.test_replay import LocalSandbox


pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "a.py").write_text("one\ntwo\nthree\n")
    return Workspace(LocalSandbox(), str(tmp_path), command_timeout_s=30)


def patch(ws: Workspace, text: str) -> tuple[str, str]:
    return run(ws, "codex", "exec_command", {"cmd": f"apply_patch <<'EOF'\n{text}\nEOF"})


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("*** Update File: a.py\n@@\n-one\n+1\n*** End Patch", "The first line of the patch must be '*** Begin Patch'"),
        ("*** Begin Patch\n*** Update File: a.py\n@@\n-one\n+1", "The last line of the patch must be '*** End Patch'"),
        ("*** Begin Patch\n*** Update File: a.py\n@@\n*** End Patch", "line 4, Update hunk does not contain any lines"),
        ("*** Begin Patch\n*** Update File: a.py\n@@\n@@\n-one\n*** End Patch", "line 4, Unexpected line found in update hunk: '@@'"),
        ("*** Begin Patch\n*** Update File: a.py\n@@\n-one\nbad\n*** End Patch", "line 5, Expected update hunk to start with a @@ context marker, got: 'bad'"),
        ("*** Begin Patch\n*** Update File: a.py\nbad\n*** End Patch", "line 3, Unexpected line found in update hunk: 'bad'"),
        ("*** Begin Patch\n*** Update File: a.py\n@@\n-one\n*** End of File\nbad\n*** End Patch", "Expected update hunk to start with a @@ context marker"),
        ("*** Begin Patch\n*** Update File: a.py\n@@\n-one\n+1\n*** Update File: a.py\n@@\n-two\n+2\n*** End Patch", "multiple operations target"),
        ("*** Begin Patch\n*** Update File: a.py\n@@\n*** Update File: b.py\n@@\n-x\n*** End Patch", "Unexpected line found in update hunk: '*** Update File: b.py'"),
    ],
)  # fmt: skip
def test_patch_grammar_errors_change_nothing(ws, tmp_path, text, error):
    out, status = patch(ws, text)
    assert status == "error" and out.startswith("apply_patch verification failed: ") and error in out, out
    assert (tmp_path / "a.py").read_text() == "one\ntwo\nthree\n"


def test_patch_appends_ends_at_the_end_of_file_and_tolerates_a_trailing_blank(ws, tmp_path):
    assert patch(ws, "*** Begin Patch\n*** Update File: a.py\n@@\n+four\n*** End Patch")[1] == "ok"  # no old lines
    assert (tmp_path / "a.py").read_text() == "one\ntwo\nthree\nfour\n"
    end = "*** Begin Patch\n*** Update File: a.py\n@@\n-four\n+4\n*** End of File\n*** End Patch"
    assert patch(ws, end)[1] == "ok" and (tmp_path / "a.py").read_text() == "one\ntwo\nthree\n4\n"
    blank = "*** Begin Patch\n*** Update File: a.py\n@@\n-4\n+FOUR\n \n*** End Patch"  # matched without the blank line
    assert patch(ws, blank)[1] == "ok" and (tmp_path / "a.py").read_text().endswith("three\nFOUR\n")
    dashes = "*** Begin Patch\n*** Update File: a.py\n@@\n-two \u2013 x\n+2\n*** End Patch"
    (tmp_path / "a.py").write_text("one\ntwo - x\n")  # the patch's en dash matches the file's hyphen
    assert patch(ws, dashes)[1] == "ok" and (tmp_path / "a.py").read_text() == "one\n2\n"


def test_pi_read_notes_for_line_byte_and_long_line_limits(ws, tmp_path):
    (tmp_path / "many.txt").write_text("".join(f"{i}\n" for i in range(1, 2501)))
    text = run(ws, "pi", "read", {"path": "many.txt"})[0]
    assert text.endswith("\n\n[Showing lines 1-2000 of 2501. Use offset=2001 to continue.]") and text.startswith(
        "1\n2\n"
    )
    (tmp_path / "wide.txt").write_text("".join("x" * 100 + "\n" for _ in range(1000)))
    text = run(ws, "pi", "read", {"path": "wide.txt"})[0]
    assert text.endswith("\n\n[Showing lines 1-506 of 1001 (50.0KB limit). Use offset=507 to continue.]")
    (tmp_path / "one.txt").write_text("y" * 60000)
    assert run(ws, "pi", "read", {"path": "one.txt"})[0] == (
        "[Line 1 is 58.6KB, exceeds 50.0KB limit. Use bash: sed -n '1p' one.txt | head -c 51200]"
    )
    assert (
        run(ws, "pi", "read", {"path": "none.txt"})[0]
        == f"ENOENT: no such file or directory, access '{tmp_path}/none.txt'"
    )


def test_opencode_read_limits_and_errors(ws, tmp_path):
    (tmp_path / "wide.txt").write_text("".join("x" * 3000 + "\n" for _ in range(30)))
    text = run(ws, "opencode", "read", {"filePath": "wide.txt"})[0]
    assert "... (line truncated to 2000 chars)" in text and "(Output capped at 50 KB. Showing lines 1-25." in text
    assert (
        run(ws, "opencode", "read", {"filePath": "a.py", "offset": 9})[0]
        == "Offset 9 is out of range for this file (3 lines)"
    )
    assert run(ws, "opencode", "read", {"filePath": "none.py"})[0] == f"File not found: {tmp_path}/none.py"


def test_opencode_edit_errors_and_grep_cap(ws, tmp_path):
    same = {"filePath": "a.py", "oldString": "one", "newString": "one"}
    assert run(ws, "opencode", "edit", same)[0] == "No changes to apply: oldString and newString are identical."
    (tmp_path / "dup.py").write_text("x\nx\n")
    dup = {"filePath": "dup.py", "oldString": "x", "newString": "y"}
    assert run(ws, "opencode", "edit", dup)[0].startswith("Found multiple matches for oldString.")
    (tmp_path / "big.py").write_text("hit\n" * 150)
    grep = run(ws, "opencode", "grep", {"pattern": "hit"})[0]
    assert grep.startswith("Found 100 matches (more matches available)\n") and grep.endswith(
        "\n\n(Results truncated. Consider using a more specific path or pattern.)"
    )


def test_pi_edit_forms_and_errors(ws, tmp_path):
    legacy = {"path": "a.py", "oldText": "one", "newText": "1"}
    assert run(ws, "pi", "edit", legacy)[0] == "Successfully replaced 1 block(s) in a.py."
    as_string = {"path": "a.py", "edits": json.dumps([{"oldText": "two", "newText": "2"}])}
    assert run(ws, "pi", "edit", as_string)[0] == "Successfully replaced 1 block(s) in a.py."
    assert run(ws, "pi", "edit", {"path": "a.py", "edits": []})[0] == (
        "Edit tool input is invalid. edits must contain at least one replacement."
    )
    assert "must be array of objects" in run(ws, "pi", "edit", {"path": "a.py", "edits": ["x"]})[0]
    (tmp_path / "d.py").write_text("x = 1\nx = 1\ny = 2\n")
    many = {"path": "d.py", "edits": [{"oldText": "y = 2", "newText": "y = 3"}, {"oldText": "x = 1", "newText": "z"}]}
    assert run(ws, "pi", "edit", many)[0].startswith(
        "Found 2 occurrences of edits[1] in d.py. Each oldText must be unique."
    )
    noop = {"path": "d.py", "edits": [{"oldText": "y = 2", "newText": "y = 2"}]}
    assert run(ws, "pi", "edit", noop)[0].startswith(
        "No changes made to d.py. The replacement produced identical content."
    )
    assert run(ws, "pi", "edit", {"path": "d.py", "edits": [{"oldText": "", "newText": "q"}]})[0] == (
        "oldText must not be empty in d.py."
    )
    assert run(ws, "pi", "edit", {"path": "no.py", "edits": [{"oldText": "a", "newText": "b"}]})[0] == (
        "Could not edit file: no.py. Error code: ENOENT."
    )
    # loose matches: the lines they touch come from the normalized text, every other line keeps its bytes
    (tmp_path / "q.py").write_text("a = \u201cx\u201d  \nmid  \nb = \u201cy\u201d  \ntail  \n")
    loose = {"path": "q.py", "edits": [{"oldText": 'a = "x"', "newText": "A"}, {"oldText": '"y"', "newText": "Y"}]}
    assert run(ws, "pi", "edit", loose)[1] == "ok"
    assert (tmp_path / "q.py").read_text() == "A\nmid  \nb = Y\ntail  \n"
    # matches on neighbouring lines form one group
    (tmp_path / "r.py").write_text("a = \u201cx\u201d  \nkeep  \nb = \u201cy\u201d  \n")
    spanning = {
        "path": "r.py",
        "edits": [{"oldText": 'a = "x"\nkeep\nb', "newText": "A"}, {"oldText": '"y"', "newText": "Y"}],
    }
    assert run(ws, "pi", "edit", spanning)[1] == "ok" and (tmp_path / "r.py").read_text() == "A = Y\n"


class Hung(LocalSandbox):
    async def run(self, command, *, cwd, timeout_s):
        self.commands.append(command)
        return ExecOutcome("partial\n", "", None, "timeout")


def test_each_shell_answers_a_command_that_did_not_finish(tmp_path):
    ws = Workspace(Hung(), str(tmp_path), command_timeout_s=30)
    assert run(ws, "opencode", "bash", {"command": "sleep 99", "timeout": 5000})[0].endswith(
        "shell tool terminated command after exceeding timeout 5000 ms. If this command is expected to take longer "
        "and is not waiting for interactive input, retry with a larger timeout value in milliseconds.\n</shell_metadata>"
    )
    assert (
        run(ws, "pi", "bash", {"command": "sleep 99", "timeout": 5})[0]
        == "partial\n\n\nCommand timed out after 5 seconds"
    )
    assert json.loads(run(ws, "hermes", "terminal", {"command": "sleep 99", "timeout": 5})[0]) == {
        "output": "partial\n[Command timed out after 5s]",
        "exit_code": 124,
        "error": None,
    }
    assert run(ws, "claude_code", "Bash", {"command": "sleep 99"})[0].startswith("Exit code 143\npartial\n")
    assert "Process did not finish" in run(ws, "codex", "exec_command", {"cmd": "sleep 99"})[0]
    assert json.loads(run(ws, "mini_swe", "bash", {"command": "sleep 99"})[0])["returncode"] == -1


def test_argument_errors_before_anything_runs(ws):
    assert run(ws, "hermes", "terminal", {"command": "ls", "timeout": 0})[0] == json.dumps(
        {"error": "timeout must be a positive number of seconds (got 0)."}
    )
    assert (
        "background processes are not available"
        in run(ws, "hermes", "terminal", {"command": "ls", "background": True})[0]
    )
    assert "multiline is not available" in run(ws, "claude_code", "Grep", {"pattern": "x", "multiline": True})[0]
    assert "must be one of content" in run(ws, "claude_code", "Grep", {"pattern": "x", "output_mode": "lines"})[0]
    assert run(ws, "claude_code", "Glob", {"pattern": "*.md"})[0] == "No files found"
    text, status = asyncio.run(PROFILES["pi"].call(ws, "bash", "[1, 2]", ["bash"]))
    assert (text, status) == ("arguments must be a JSON object", "error")
    text, status = asyncio.run(PROFILES["pi"].call(ws, "bash", '{"command": "ls"', ["bash"]))
    assert status == "error" and text.startswith("invalid JSON arguments:")
    schema = {"bash": {"type": "object", "properties": {"command": {}}, "required": ["command"]}}
    assert asyncio.run(PROFILES["pi"].call(ws, "bash", "{}", ["bash"], schema)) == (
        "missing required parameter 'command'",
        "error",
    )
    assert run(ws, "claude_code", "Read", {"file_path": "a.py", "limit": 2.0})[0] == "1\tone\n2\ttwo"  # 2.0 is 2
