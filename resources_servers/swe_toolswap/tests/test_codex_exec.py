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
"""Codex exec_command / write_stdin as the Codex CLI answers them: apply_patch is intercepted only as a whole-command
heredoc, everything else runs in a shell without apply_patch; commands run to completion, so no session is left."""

import asyncio
import json

from resources_servers.swe_toolswap.harness_tools import PROFILES, ExecOutcome, Workspace


class FakeShell:
    """In-memory files; a bash that has no apply_patch and runs everything else."""

    def __init__(self) -> None:
        self.files = {"/repo/calc.py": b"def add(a, b):\n    return a - b\n"}
        self.runs: list[tuple[str, float]] = []

    async def run(self, command: str, *, cwd: str | None, timeout_s: float) -> ExecOutcome:
        self.runs.append((command, timeout_s))
        if "apply_patch" in command:
            return ExecOutcome("", "bash: line 1: apply_patch: command not found\n", 127)
        return ExecOutcome("", "", 3) if command.startswith("exit 3") else ExecOutcome("ran\n", "", 0)

    async def read_bytes(self, path: str) -> bytes | None:
        return self.files.get(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        self.files[path] = data


PATCH = "*** Begin Patch\n*** Update File: calc.py\n@@\n def add(a, b):\n-    return a - b\n+    return a + b\n*** End Patch"
HEREDOC = f"apply_patch <<'PATCH'\n{PATCH}\nPATCH"
CODEX_TOOLS = ["exec_command", "write_stdin", "update_plan"]


def codex(ws: Workspace, name: str, args: dict) -> str:
    text, _ = asyncio.run(PROFILES["codex"].call(ws, name, json.dumps(args), CODEX_TOOLS))
    return text


def test_whole_command_heredoc_is_applied_without_a_shell():
    shell = FakeShell()
    text = codex(Workspace(shell, "/repo"), "exec_command", {"cmd": HEREDOC + "\n"})
    assert "Exit code: 0" in text and "Success. Updated the following files:\nM calc.py" in text
    assert shell.files["/repo/calc.py"] == b"def add(a, b):\n    return a + b\n" and shell.runs == []


def test_other_apply_patch_forms_go_to_the_shell_and_change_nothing():
    for cmd in (
        HEREDOC + " && pytest -q",  # apply_patch followed by more shell
        HEREDOC + "\n" + HEREDOC,  # two patches in one command
        "cd /repo\n" + HEREDOC,  # a patch inside a longer script
    ):
        shell = FakeShell()
        text = codex(Workspace(shell, "/repo"), "exec_command", {"cmd": cmd})
        assert "Process exited with code 127" in text and "apply_patch: command not found" in text, cmd
        assert shell.files["/repo/calc.py"] == b"def add(a, b):\n    return a - b\n" and shell.runs[0][0] == cmd


def test_exec_runs_to_completion_and_write_stdin_finds_no_session():
    shell = FakeShell()
    ws = Workspace(shell, "/repo", command_timeout_s=600)
    text = codex(ws, "exec_command", {"cmd": "exit 3", "yield_time_ms": 1000})
    assert "Process exited with code 3" in text and shell.runs[-1][1] == 600  # yield_time_ms does not cut it short
    assert codex(ws, "write_stdin", {"session_id": 7, "chars": "y\n"}) == "write_stdin failed: Unknown process id 7"
    shell_tool, status = asyncio.run(PROFILES["codex"].call(ws, "shell", '{"command": ["ls"]}', ["shell"]))
    assert status == "unsupported" and "not available" in shell_tool and len(shell.runs) == 1


def test_a_heredoc_after_one_cd_is_intercepted_in_that_directory():
    shell = FakeShell()
    shell.files = {"/repo/src/calc.py": b"def add(a, b):\n    return a - b\n"}
    for cmd in ("cd src && " + HEREDOC, "cd 'src' && " + HEREDOC.replace("apply_patch", "applypatch")):
        shell.files["/repo/src/calc.py"] = b"def add(a, b):\n    return a - b\n"
        text = codex(Workspace(shell, "/repo"), "exec_command", {"cmd": cmd})
        assert "Success. Updated the following files:\nM calc.py" in text, cmd
        assert shell.files["/repo/src/calc.py"] == b"def add(a, b):\n    return a + b\n" and shell.runs == []
