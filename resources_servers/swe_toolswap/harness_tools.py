# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The profiles imitate the tool interfaces (tool and argument names) and the tool-output text of these harnesses. The
# code is an independent implementation; no upstream code is copied. Text sources:
#   Codex CLI         https://github.com/openai/codex d9658ce5b515569638b8188af654f99de1939d6a (Apache-2.0)
#   OpenCode          https://github.com/anomalyco/opencode v1.19.6 f4e363c8295fa90a03dddc451882fffe8fbce357 (MIT)
#   Vercel AI SDK     https://github.com/vercel/ai ai@6.0.168 c38119a2e3df201a95a9979580f2c7a3c1b319ab (Apache-2.0),
#                     the error text inside OpenCode's unknown-tool reply
#   Kilo Code CLI     https://github.com/Kilo-Org/kilocode e967b0f46e394a3be2601e5396eb751927cdfc20 (MIT)
#   Pi coding agent   https://github.com/earendil-works/pi v0.84.4 b79e4cc834970cca69daebffab7df1da7d1e52c4 (MIT)
#   mini-SWE-agent    https://github.com/SWE-agent/mini-swe-agent 04d809ceab9df28f9adaed044884180159172930 (MIT)
#   Hermes Agent      https://github.com/NousResearch/hermes-agent e39b831343cd1828848ba7df15e64415e855a161 (MIT)
#   Claude Code       Anthropic, proprietary: tool and argument names as its public documentation lists them,
#                     output text as the CLI shows it
"""Run the coding tools of several CLI harnesses in a task sandbox, from the agent host.

Each profile maps the tool names and argument names of one harness (as its own CLI declares them) onto a few
operations: run a shell command, read a file, write a file. The tool output follows the harness's own text, so a
policy that switches harness mid-episode sees what that harness would show; where an operation has no counterpart in
the harness (a command that did not finish), the wording is this module's own. The tool list and system prompt the
model is offered come from the dataset row, not from here; a profile only says how to execute and what to answer.

A call whose name is not offered gets the harness's unknown-tool error and runs nothing (except the OpenCode case
repair, which the OpenCode CLI applies too); the verify response reports it as an unoffered tool call either way.
"""

from __future__ import annotations

import fnmatch
import json
import posixpath
import re
import shlex
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol


MAX_OUTPUT_CHARS = 30_000


@dataclass(frozen=True)
class ExecOutcome:
    stdout: str
    stderr: str
    return_code: int | None  # None: the sandbox reported no exit code (timeout or runtime error)
    error_type: str | None = None


class SandboxOps(Protocol):
    """The three sandbox operations the tools need; the agent adapts ``nemo_gym.sandbox.AsyncSandbox`` to it."""

    async def run(self, command: str, *, cwd: str | None, timeout_s: float) -> ExecOutcome: ...

    async def read_bytes(self, path: str) -> bytes | None: ...  # None when the file does not exist

    async def write_bytes(self, path: str, data: bytes) -> None: ...


class ToolError(Exception):
    """A tool failure the model sees as the tool's output."""


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2 :]
    return f"{head}\n... [{len(text) - limit} characters truncated] ...\n{tail}"


def _args_object(arguments: str) -> dict[str, Any]:
    args = json.loads(arguments) if arguments and arguments.strip() else {}
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")
    return args


def _require(args: dict[str, Any], key: str, kind: type = str) -> Any:
    if key not in args:
        raise ToolError(f"missing required parameter '{key}'")
    value = args[key]
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ToolError(f"parameter '{key}' must be {kind.__name__}")
    return value


class Workspace:
    """Operations shared by every profile, rooted at the task's working directory."""

    def __init__(self, sandbox: SandboxOps, workdir: str, *, command_timeout_s: float = 600.0) -> None:
        self.sandbox = sandbox
        self.workdir = workdir
        self.command_timeout_s = command_timeout_s

    def path(self, value: str) -> str:
        return posixpath.normpath(value if posixpath.isabs(value) else posixpath.join(self.workdir, value))

    async def shell(self, command: str, *, cwd: str | None = None, timeout_s: float | None = None) -> ExecOutcome:
        return await self.sandbox.run(
            command, cwd=self.path(cwd) if cwd else self.workdir, timeout_s=timeout_s or self.command_timeout_s
        )

    async def read_text(self, path: str) -> str:
        data = await self.sandbox.read_bytes(self.path(path))
        if data is None:
            raise ToolError(f"File not found: {self.path(path)}")
        return data.decode(errors="replace")

    async def write_text(self, path: str, text: str) -> None:
        await self.sandbox.write_bytes(self.path(path), text.encode())

    async def replace(self, path: str, old: str, new: str, *, replace_all: bool = False) -> int:
        text = await self.read_text(path)
        count = text.count(old) if old else 0
        if count == 0:
            raise ToolError(f"old string not found in {self.path(path)}")
        if count > 1 and not replace_all:
            raise ToolError(f"old string matches {count} times in {self.path(path)}; give more context or replace all")
        await self.write_text(path, text.replace(old, new) if replace_all else text.replace(old, new, 1))
        return count if replace_all else 1

    async def files(self, root: str) -> list[str]:
        out = await self.shell(
            f"find {shlex.quote(self.path(root))} -type f -not -path '*/.git/*' 2>/dev/null | head -n 50000"
        )
        return [line for line in out.stdout.splitlines() if line]

    async def glob(self, pattern: str, root: str | None = None) -> list[str]:
        base = self.path(root or ".")
        pattern = pattern if posixpath.isabs(pattern) else posixpath.join(base, pattern)
        matches = [f for f in await self.files(base) if fnmatch.fnmatch(f, pattern)]
        if "**/" in pattern:  # `**/x` also matches x directly under the base
            matches += [f for f in await self.files(base) if fnmatch.fnmatch(f, pattern.replace("**/", "", 1))]
        return sorted(set(matches))

    async def grep(
        self, pattern: str, root: str | None = None, include: str | None = None
    ) -> list[tuple[str, int, str]]:
        include_arg = f" --include={shlex.quote(include)}" if include else ""
        command = (
            f"grep -rnIE{include_arg} --exclude-dir=.git -e {shlex.quote(pattern)} "
            f"{shlex.quote(self.path(root or '.'))} 2>/dev/null | head -n 500"
        )
        out = await self.shell(command)
        hits = []
        for line in out.stdout.splitlines():
            file, _, rest = line.partition(":")
            number, _, text = rest.partition(":")
            if number.isdigit():
                hits.append((file, int(number), text))
        return hits

    async def apply_codex_patch(self, patch: str) -> list[str]:
        """Apply a ``*** Begin Patch`` envelope (Add/Delete/Update File, ``@@`` hunks); return ``A|D|M path`` lines."""
        lines = patch.strip("\n").splitlines()
        if not lines or lines[0].strip() != "*** Begin Patch" or lines[-1].strip() != "*** End Patch":
            raise ToolError("invalid patch: must start with '*** Begin Patch' and end with '*** End Patch'")
        changed: list[str] = []
        i = 1
        while i < len(lines) - 1:
            header = lines[i]
            i += 1
            if header.startswith("*** Add File: "):
                path = header[len("*** Add File: ") :].strip()
                body = []
                while i < len(lines) - 1 and not lines[i].startswith("*** "):
                    if not lines[i].startswith("+"):
                        raise ToolError(f"invalid add-file line: {lines[i]!r}")
                    body.append(lines[i][1:])
                    i += 1
                await self.write_text(path, "\n".join(body) + "\n")
                changed.append(f"A {path}")
            elif header.startswith("*** Delete File: "):
                path = header[len("*** Delete File: ") :].strip()
                await self.read_text(path)
                out = await self.shell(f"rm -f -- {shlex.quote(self.path(path))}")
                if out.return_code != 0:
                    raise ToolError(f"could not delete {path}: {out.stderr}")
                changed.append(f"D {path}")
            elif header.startswith("*** Update File: "):
                path = header[len("*** Update File: ") :].strip()
                move_to = None
                if i < len(lines) - 1 and lines[i].startswith("*** Move to: "):
                    move_to = lines[i][len("*** Move to: ") :].strip()
                    i += 1
                text = await self.read_text(path)
                hunks: list[list[str]] = []
                while i < len(lines) - 1:
                    line = lines[i]
                    if line.startswith("*** ") and line.strip() != "*** End of File":
                        break
                    i += 1
                    if line.startswith("@@"):
                        hunks.append([])
                        continue
                    if line.strip() == "*** End of File":
                        continue
                    if not hunks:
                        hunks.append([])
                    hunks[-1].append(line)
                text = _apply_hunks(text, hunks, path)
                if move_to:
                    await self.write_text(move_to, text)
                    await self.shell(f"rm -f -- {shlex.quote(self.path(path))}")
                    changed.append(f"M {move_to}")
                else:
                    await self.write_text(path, text)
                    changed.append(f"M {path}")
            elif header.strip():
                raise ToolError(f"invalid patch line: {header!r}")
        if not changed:
            raise ToolError("empty patch")
        return changed


def _apply_hunks(text: str, hunks: list[list[str]], path: str) -> str:
    lines = text.split("\n")
    cursor = 0
    for hunk in hunks:
        old = [line[1:] if line[:1] in (" ", "-") else line for line in hunk if line[:1] != "+"]
        new = [line[1:] if line[:1] in (" ", "+") else line for line in hunk if line[:1] != "-"]
        if not old:
            lines[len(lines) - 1 : len(lines) - 1] = new
            continue
        found = _find_block(lines, old, cursor)
        if found is None:
            found = _find_block([line.rstrip() for line in lines], [line.rstrip() for line in old], cursor)
        if found is None:
            raise ToolError(f"Failed to find expected lines in {path}:\n" + "\n".join(old))
        lines[found : found + len(old)] = new
        cursor = found + len(new)
    return "\n".join(lines)


def _find_block(lines: list[str], block: list[str], start: int) -> int | None:
    for begin in (start, 0):
        for index in range(begin, len(lines) - len(block) + 1):
            if lines[index : index + len(block)] == block:
                return index
    return None


Handler = Callable[[Workspace, dict[str, Any]], Awaitable[str]]


@dataclass(frozen=True)
class HarnessProfile:
    """How one harness executes its tools and words its errors."""

    name: str
    handlers: dict[str, Handler]
    unknown_tool: Callable[[str, list[str]], str]
    tool_error: Callable[[str, str], str]  # (tool name, message) -> model-visible output
    case_repair: bool = False  # OpenCode lowercases an unknown tool name when that name is offered

    async def call(
        self,
        workspace: Workspace,
        name: str,
        arguments: str,
        offered: list[str],
        schemas: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[str, str]:
        """Execute one call; return ``(output, status)`` with status ``ok``, ``error``, ``unknown_tool`` or
        ``unsupported`` (offered, but this environment cannot run it).

        ``schemas`` (name -> JSON schema of the offered tools) rejects, before running anything, a call that misses a
        required parameter or, where the schema sets ``additionalProperties: false``, passes one it does not declare,
        as harnesses with strict input validation (Claude Code) do."""
        if name not in offered:
            if self.case_repair and name.lower() in offered and name.lower() != name:
                name = name.lower()
            else:
                return self.unknown_tool(name, offered), "unknown_tool"
        handler = self.handlers.get(name)
        if handler is None:
            return self.tool_error(name, f"tool '{name}' is not available in this environment"), "unsupported"
        try:
            args = _args_object(arguments)
            _check_schema(args, (schemas or {}).get(name))
            return _truncate(await handler(workspace, args)), "ok"
        except json.JSONDecodeError as error:
            return self.tool_error(name, f"invalid JSON arguments: {error}"), "error"
        except ToolError as error:
            return self.tool_error(name, str(error)), "error"


def _check_schema(args: dict[str, Any], schema: dict[str, Any] | None) -> None:
    if not isinstance(schema, dict):
        return
    missing = [key for key in schema.get("required") or [] if key not in args]
    if missing:
        raise ToolError(f"missing required parameter '{missing[0]}'")
    props = schema.get("properties") or {}
    extra = sorted(key for key in args if props and key not in props)
    if extra and schema.get("additionalProperties") is False:
        raise ToolError(f"An unexpected parameter `{extra[0]}` was provided")


# ---- shared formatting ---------------------------------------------------------------------------------------------


def _combined(out: ExecOutcome) -> str:
    text = out.stdout + (
        ("\n" if out.stdout and not out.stdout.endswith("\n") else "") + out.stderr if out.stderr else ""
    )
    if out.return_code is None:
        text += f"\n[command did not finish: {out.error_type or 'timeout'}]"
    return text


def _numbered(text: str, offset: int, limit: int | None, fmt: str) -> str:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    start = max(offset, 1)
    chosen = lines[start - 1 : start - 1 + limit] if limit else lines[start - 1 :]
    return "\n".join(fmt.format(n=start + k, line=line) for k, line in enumerate(chosen))


# ---- Claude Code: Bash / Read / Edit / Write / Glob / Grep ---------------------------------------------------------


async def _cc_bash(ws: Workspace, a: dict[str, Any]) -> str:
    timeout_ms = a.get("timeout") if isinstance(a.get("timeout"), int) else 120_000
    out = await ws.shell(_require(a, "command"), timeout_s=min(timeout_ms, 600_000) / 1000)
    text = _combined(out)
    if out.return_code not in (0, None):
        text = f"Exit code {out.return_code}\n{text}"
    return text or "(Bash completed with no output)"


async def _cc_read(ws: Workspace, a: dict[str, Any]) -> str:
    text = await ws.read_text(_require(a, "file_path"))
    return _numbered(text, int(a.get("offset") or 1), int(a.get("limit") or 2000), "{n}\t{line}")


async def _cc_edit(ws: Workspace, a: dict[str, Any]) -> str:
    path = _require(a, "file_path")
    await ws.replace(
        path, _require(a, "old_string"), _require(a, "new_string"), replace_all=bool(a.get("replace_all"))
    )
    return f"The file {ws.path(path)} has been updated successfully."


async def _cc_write(ws: Workspace, a: dict[str, Any]) -> str:
    path = _require(a, "file_path")
    await ws.write_text(path, _require(a, "content"))
    return f"File created successfully at: {ws.path(path)}"


async def _cc_glob(ws: Workspace, a: dict[str, Any]) -> str:
    return "\n".join(await ws.glob(_require(a, "pattern"), a.get("path"))) or "No files found"


async def _cc_grep(ws: Workspace, a: dict[str, Any]) -> str:
    hits = await ws.grep(_require(a, "pattern"), a.get("path"), a.get("glob"))
    if a.get("output_mode") == "content":
        return "\n".join(f"{f}:{n}:{t}" for f, n, t in hits) or "No matches found"
    files = sorted({f for f, _, _ in hits})
    return f"Found {len(files)} files\n" + "\n".join(files) if files else "No files found"


CLAUDE_CODE = HarnessProfile(
    name="claude_code",
    handlers={
        "Bash": _cc_bash,
        "Read": _cc_read,
        "Edit": _cc_edit,
        "Write": _cc_write,
        "Glob": _cc_glob,
        "Grep": _cc_grep,
    },
    unknown_tool=lambda name, offered: f"<tool_use_error>Error: No such tool available: {name}</tool_use_error>",
    tool_error=lambda name, message: f"<tool_use_error>{message}</tool_use_error>",
)


# ---- Codex: exec_command (with apply_patch) / update_plan / write_stdin ----------------------------------------------


def _codex_frame(out_text: str, code: int | None, seconds: float) -> str:
    tokens = max(1, len(out_text) // 4)
    status = f"Process exited with code {code}" if code is not None else "Process did not finish"
    return (
        f"Chunk ID: {uuid.uuid4().hex[:6]}\nWall time: {seconds:.4f} seconds\n{status}\n"
        f"Original token count: {tokens}\nOutput:\n{out_text}"
    )


_PATCH_HEREDOC = re.compile(
    r"apply_patch\s*<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1[ \t]*\n(.*)\n[ \t]*\2[ \t]*", re.S
)


def _heredoc_patch(cmd: str) -> str | None:
    """The patch when the whole command is one ``apply_patch <<'EOF' ... EOF`` heredoc, the only form Codex
    intercepts. Any other command (apply_patch followed by ``&& pytest``, two patches, a patch inside a script) runs in
    the shell, where ``apply_patch`` does not exist."""
    match = _PATCH_HEREDOC.fullmatch(cmd.strip())
    if match is None or re.search(rf"^[ \t]*{match.group(2)}[ \t]*$", match.group(3), re.M):
        return None  # a delimiter line inside the body: more than one heredoc
    return match.group(3)


async def _codex_exec(ws: Workspace, a: dict[str, Any]) -> str:
    """Run to completion (no background session: ``yield_time_ms`` is not honored) and report the exit code."""
    cmd = _require(a, "cmd")
    started = time.monotonic()
    patch = _heredoc_patch(cmd)
    if patch is not None:
        changed = await ws.apply_codex_patch(patch)
        body = "Success. Updated the following files:\n" + "\n".join(changed) + "\n"
        return _codex_frame(body, 0, time.monotonic() - started)
    out = await ws.shell(cmd, cwd=a.get("workdir"), timeout_s=ws.command_timeout_s)
    return _codex_frame(_combined(out), out.return_code, time.monotonic() - started)


async def _codex_plan(ws: Workspace, a: dict[str, Any]) -> str:
    _require(a, "plan", list)
    return "Plan updated"


async def _codex_write_stdin(ws: Workspace, a: dict[str, Any]) -> str:
    """Every exec_command runs to completion, and Codex releases the id of a process that has finished, so there is
    never a session to write to."""
    raise ToolError(f"write_stdin failed: Unknown process id {a.get('session_id')}")


CODEX = HarnessProfile(
    name="codex",
    handlers={
        "exec_command": _codex_exec,
        "update_plan": _codex_plan,
        "write_stdin": _codex_write_stdin,
    },
    unknown_tool=lambda name, offered: f"unsupported call: {name}",
    tool_error=lambda name, message: message,
)


# ---- OpenCode / Kilo Code: bash / read / edit / write / glob / grep / todowrite --------------------------------------


async def _oc_bash(ws: Workspace, a: dict[str, Any]) -> str:
    timeout_ms = a.get("timeout") if isinstance(a.get("timeout"), int) else 120_000
    out = await ws.shell(_require(a, "command"), cwd=a.get("workdir"), timeout_s=timeout_ms / 1000)
    return _combined(out)


async def _oc_read(ws: Workspace, a: dict[str, Any]) -> str:
    path = _require(a, "filePath")
    text = await ws.read_text(path)
    total = text.count("\n") + (0 if text.endswith("\n") else 1)
    body = _numbered(text, int(a.get("offset") or 1), int(a.get("limit") or 2000), "{n}: {line}")
    return (
        f"<path>{ws.path(path)}</path>\n<type>file</type>\n<content>\n{body}\n\n"
        f"(End of file - total {total} lines)\n</content>"
    )


async def _oc_edit(ws: Workspace, a: dict[str, Any]) -> str:
    await ws.replace(
        _require(a, "filePath"),
        _require(a, "oldString"),
        _require(a, "newString"),
        replace_all=bool(a.get("replaceAll")),
    )
    return "Edit applied successfully."


async def _oc_write(ws: Workspace, a: dict[str, Any]) -> str:
    await ws.write_text(_require(a, "filePath"), _require(a, "content"))
    return "Wrote file successfully."


async def _oc_glob(ws: Workspace, a: dict[str, Any]) -> str:
    return "\n".join(await ws.glob(_require(a, "pattern"), a.get("path"))) or "No files found"


async def _oc_grep(ws: Workspace, a: dict[str, Any]) -> str:
    hits = await ws.grep(_require(a, "pattern"), a.get("path"), a.get("include"))
    if not hits:
        return "No files found"
    out = [f"Found {len(hits)} matches"]
    last = None
    for file, number, text in hits[:100]:
        if file != last:
            out.append(f"\n{file}:")
            last = file
        out.append(f"  Line {number}: {text}")
    return "\n".join(out)


async def _oc_todo(ws: Workspace, a: dict[str, Any]) -> str:
    return json.dumps(_require(a, "todos", list), indent=2)


def _opencode_unknown(name: str, offered: list[str]) -> str:
    return (
        "The arguments provided to the tool are invalid: "
        f"Model tried to call unavailable tool '{name}'. Available tools: {', '.join(offered)}."
    )


OPENCODE = HarnessProfile(
    name="opencode",
    handlers={
        "bash": _oc_bash,
        "read": _oc_read,
        "edit": _oc_edit,
        "write": _oc_write,
        "glob": _oc_glob,
        "grep": _oc_grep,
        "todowrite": _oc_todo,
    },
    unknown_tool=_opencode_unknown,
    tool_error=lambda name, message: f"Error: {message}",
    case_repair=True,
)


# ---- Pi: read / bash / edit (edits[]) / write ------------------------------------------------------------------------


async def _pi_read(ws: Workspace, a: dict[str, Any]) -> str:
    text = await ws.read_text(_require(a, "path"))
    lines = text.split("\n")
    start = max(int(a.get("offset") or 1), 1)
    limit = int(a.get("limit") or 2000)
    return "\n".join(lines[start - 1 : start - 1 + limit])


async def _pi_bash(ws: Workspace, a: dict[str, Any]) -> str:
    timeout_s = float(a.get("timeout") or ws.command_timeout_s)
    out = await ws.shell(_require(a, "command"), timeout_s=timeout_s)
    text = _combined(out)
    if out.return_code not in (0, None):
        text += f"\n\nCommand exited with code {out.return_code}"
    return text or "(no output)"


async def _pi_edit(ws: Workspace, a: dict[str, Any]) -> str:
    path = _require(a, "path")
    edits = _require(a, "edits", list)
    for edit in edits:
        if not isinstance(edit, dict):
            raise ToolError("each edit must be an object with oldText and newText")
        await ws.replace(path, _require(edit, "oldText"), _require(edit, "newText"))
    return f"Successfully replaced {len(edits)} block(s) in {path}."


async def _pi_write(ws: Workspace, a: dict[str, Any]) -> str:
    content = _require(a, "content")
    await ws.write_text(_require(a, "path"), content)
    return f"Successfully wrote {len(content.encode())} bytes to {a['path']}"


PI = HarnessProfile(
    name="pi",
    handlers={"read": _pi_read, "bash": _pi_bash, "edit": _pi_edit, "write": _pi_write},
    unknown_tool=lambda name, offered: f"Tool {name} not found",
    tool_error=lambda name, message: message,
)


# ---- mini-SWE-agent: bash only (JSON observation) --------------------------------------------------------------------


async def _mini_bash(ws: Workspace, a: dict[str, Any]) -> str:
    out = await ws.shell(_require(a, "command"))
    return json.dumps(
        {"returncode": out.return_code if out.return_code is not None else -1, "output": _combined(out)}, indent=2
    )


MINI_SWE = HarnessProfile(
    name="mini_swe",
    handlers={"bash": _mini_bash},
    unknown_tool=lambda name, offered: f"Tool call error:\n\n<error>\nUnknown tool '{name}'.\n</error>",
    tool_error=lambda name, message: f"Error: {message}",
)


# ---- Hermes Agent: terminal (JSON) -----------------------------------------------------------------------------------


async def _hermes_terminal(ws: Workspace, a: dict[str, Any]) -> str:
    timeout_s = float(a.get("timeout") or ws.command_timeout_s)
    out = await ws.shell(_require(a, "command"), cwd=a.get("workdir"), timeout_s=timeout_s)
    return json.dumps({"output": _combined(out), "exit_code": out.return_code, "error": out.error_type})


HERMES = HarnessProfile(
    name="hermes",
    handlers={"terminal": _hermes_terminal},
    unknown_tool=lambda name, offered: f"Tool '{name}' does not exist. Available tools: {', '.join(offered)}",
    tool_error=lambda name, message: json.dumps({"error": message}),
)


PROFILES: dict[str, HarnessProfile] = {p.name: p for p in (CLAUDE_CODE, CODEX, OPENCODE, PI, MINI_SWE, HERMES)} | {
    "kilocode": OPENCODE
}
