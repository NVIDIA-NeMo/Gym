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
#
# The profiles imitate the tool interfaces (tool and argument names), the tool-output text and the edit semantics of
# these harnesses. The code is an independent implementation; no upstream code is copied. Sources:
#   Codex CLI         https://github.com/openai/codex d9658ce5b515569638b8188af654f99de1939d6a (Apache-2.0).
#                     apply_patch follows codex-rs/apply-patch (parser.rs, streaming_parser.rs, seek_sequence.rs,
#                     file_update.rs, text_file.rs) and core/src/tools/handlers/apply_patch.rs: the grammar and its
#                     error texts, `@@ <context>` lines located first, hunks searched forward only (exact, then
#                     ignoring trailing, then surrounding whitespace, then common Unicode punctuation), context lines
#                     kept from the file, the first line ending kept, every hunk verified before any file is written.
#   OpenCode          https://github.com/anomalyco/opencode v1.19.6 f4e363c8295fa90a03dddc451882fffe8fbce357 (MIT)
#   Vercel AI SDK     https://github.com/vercel/ai ai@6.0.168 c38119a2e3df201a95a9979580f2c7a3c1b319ab (Apache-2.0),
#                     the error text inside OpenCode's unknown-tool reply
#   Kilo Code CLI     https://github.com/Kilo-Org/kilocode e967b0f46e394a3be2601e5396eb751927cdfc20 (MIT)
#   Pi coding agent   https://github.com/earendil-works/pi v0.84.4 b79e4cc834970cca69daebffab7df1da7d1e52c4 (MIT).
#                     edit follows packages/coding-agent/src/core/tools/edit.ts and edit-diff.ts: every edit matched
#                     in the original text (exact, else after the same normalization), each unique, no overlaps,
#                     nothing written unless all match; read and bash follow read.ts and bash.ts.
#   mini-SWE-agent    https://github.com/SWE-agent/mini-swe-agent 04d809ceab9df28f9adaed044884180159172930 (MIT)
#   Hermes Agent      https://github.com/NousResearch/hermes-agent e39b831343cd1828848ba7df15e64415e855a161 (MIT).
#                     terminal keeps the shell's directory between calls (a call's `workdir` applies to it only).
#   Claude Code       Anthropic, proprietary: tool and argument names as its public documentation lists them; the
#                     `<tool_use_error>` wrapper, the unknown-tool text and the `Exit code N` line as the CLI shows
#                     them. Its other output text here is this module's own wording.
"""Run the coding tools of several CLI harnesses in a task sandbox, from the agent host.

Each profile maps the tool names and argument names of one harness (as its own CLI declares them) onto a few
operations: run a shell command, read a file, write a file. The tool output follows the harness's own text, so a
policy that switches harness mid-episode sees what that harness would show; where an operation has no counterpart in
the harness (a command that did not finish), the wording is this module's own. The tool list and system prompt the
model is offered come from the dataset row, not from here; a profile only says how to execute and what to answer.

A call whose name is not offered gets the harness's unknown-tool error and runs nothing (except the OpenCode case
repair, which the OpenCode CLI applies too); the verify response counts it as an unknown tool either way. A call
whose arguments do not fit the tool gets the harness's own error and runs nothing.
"""

from __future__ import annotations

import json
import logging
import posixpath
import re
import shlex
import time
import unicodedata
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


LOG = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 30_000  # shell output kept (head and tail) where the harness's own limit is not imitated
MAX_FILE_BYTES = 10 * 1024 * 1024  # a larger file is refused, not downloaded
GLOB_LIMIT = 100  # Claude Code's Glob and OpenCode's glob / grep list at most this many results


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
    """A tool failure the model sees as the tool's output: inside the profile's error wrapper, or as is (``raw``)."""

    def __init__(self, message: str, *, raw: bool = False) -> None:
        super().__init__(message)
        self.raw = raw


class ArgumentError(ToolError):
    """Arguments that do not fit the tool (missing, wrong type, undeclared): the harness's validation error."""


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2 :]
    return f"{head}\n... [{len(text) - limit} characters truncated] ...\n{tail}"


def _args_object(arguments: str) -> dict[str, Any]:
    args = json.loads(arguments) if arguments and arguments.strip() else {}
    if not isinstance(args, dict):
        raise ArgumentError("arguments must be a JSON object")
    return args


_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    for kind in (bool, int, float, str, list, dict):
        if isinstance(value, kind):
            return _JSON_TYPES[kind]
    return type(value).__name__


def _typed(key: str, value: Any, kind: type) -> Any:
    if kind is float:  # a JSON number
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif kind is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
        if not ok and isinstance(value, float) and value.is_integer():
            value, ok = int(value), True
    else:
        ok = isinstance(value, kind)
    if not ok:
        raise ArgumentError(f"parameter '{key}' must be {_JSON_TYPES[kind]}, got {_json_type(value)}")
    return value


def _require(args: dict[str, Any], key: str, kind: type = str) -> Any:
    if key not in args:
        raise ArgumentError(f"missing required parameter '{key}'")
    return _typed(key, args[key], kind)


def _optional(args: dict[str, Any], key: str, kind: type, default: Any = None) -> Any:
    value = args.get(key)
    return default if value is None else _typed(key, value, kind)


def undeclared_arguments(arguments: dict[str, Any], parameters: dict[str, Any] | None) -> list[str]:
    """The argument names a tool's JSON schema does not declare, sorted; none when it has no ``properties``."""
    declared = (parameters or {}).get("properties")
    return sorted(key for key in arguments if key not in declared) if isinstance(declared, dict) else []


def _within(path: str, root: str) -> bool:
    return (path.rstrip("/") + "/").startswith(root.rstrip("/") + "/")


class Workspace:
    """Operations shared by every profile, rooted at the task's working directory, plus the episode's shell state."""

    def __init__(self, sandbox: SandboxOps, workdir: str, *, command_timeout_s: float = 600.0) -> None:
        self.sandbox = sandbox
        self.workdir = workdir
        self.command_timeout_s = command_timeout_s
        self.shell_cwd: str | None = None  # where a harness whose shell keeps its directory left it
        self.last_exec: ExecOutcome | None = None  # the last command's outcome (replay compares its exit status)

    def path(self, value: str) -> str:
        return posixpath.normpath(value if posixpath.isabs(value) else posixpath.join(self.workdir, value))

    def timeout(self, seconds: float | None) -> float:
        """A requested timeout clamped to (0, ``command_timeout_s``]; none or not positive is the ceiling."""
        return min(seconds, self.command_timeout_s) if seconds and seconds > 0 else self.command_timeout_s

    async def shell(self, command: str, *, cwd: str | None = None, timeout_s: float | None = None) -> ExecOutcome:
        out = await self.sandbox.run(
            command, cwd=self.path(cwd) if cwd else self.workdir, timeout_s=self.timeout(timeout_s)
        )
        self.last_exec = out
        return out

    async def tracked_shell(
        self, command: str, *, cwd: str | None = None, timeout_s: float | None = None
    ) -> tuple[ExecOutcome, str | None]:
        """Run ``command`` from ``cwd`` (default the workdir); return its outcome and the directory its shell ended in
        (None when unknown). A ``cwd`` that no longer exists runs nothing: error_type ``cwd_missing``. The command runs
        through ``eval`` of one quoted word, as Claude Code runs it, so its text (a trailing backslash, an unterminated
        heredoc or quote) cannot reach the lines that report the directory and the exit status."""
        mark = f"__TOOLSWAP_CWD_{uuid.uuid4().hex[:12]}__"
        start = shlex.quote(self.path(cwd) if cwd else self.workdir)
        wrapped = (
            f"cd {start} 2>/dev/null || {{ printf '{mark}'; exit 1; }}\neval {shlex.quote(command)}\n"
            f"__toolswap_rc=$?\nprintf '\\n{mark}%s' \"$PWD\"\nexit $__toolswap_rc"
        )
        out = await self.shell(wrapped, timeout_s=timeout_s)
        if out.stdout == mark:
            self.last_exec = out = ExecOutcome("", "", None, "cwd_missing")
            return out, None
        stdout, found, rest = out.stdout.rpartition("\n" + mark)
        if not found:
            return out, None
        self.last_exec = out = ExecOutcome(stdout, out.stderr, out.return_code, out.error_type)
        return out, rest.strip() or None

    async def read_text(
        self, path: str, missing: str | None = None, *, raw: bool = False, strict: bool = False
    ) -> str:
        """The file's text; ``missing`` (``{path}``: the absolute path) is the error for a file that is not there,
        shown as is with ``raw``. Bytes that are not UTF-8 become U+FFFD, as the Node harnesses read them; with
        ``strict`` they raise UnicodeDecodeError."""
        data = await self.sandbox.read_bytes(self.path(path))
        if data is None:
            raise ToolError((missing or "File not found: {path}").replace("{path}", self.path(path)), raw=raw)
        return data.decode(errors="strict" if strict else "replace")

    async def write_text(self, path: str, text: str) -> None:
        await self.sandbox.write_bytes(self.path(path), text.encode())

    async def checked(self, command: str, what: str) -> ExecOutcome:
        out = await self.shell(command, timeout_s=min(120.0, self.command_timeout_s))
        if out.error_type is not None:
            raise ToolError(f"{what} did not finish ({out.error_type})")
        return out

    async def matching_files(self, regex: str, root: str, *, limit: int) -> tuple[list[str], int]:
        """The first ``limit`` files under ``root`` (sorted by name, ``.git`` left out) whose whole path matches the
        POSIX extended ``regex``, and how many match. The sandbox cuts the listing, so at most ``limit`` paths come
        back."""
        out = await self.checked(
            f"find {shlex.quote(self.path(root))} -type f -regextype posix-extended -regex {shlex.quote(regex)} "
            f"-not -path '*/.git/*' 2>/dev/null | LC_ALL=C sort | awk -v n={limit} 'NR <= n {{ print }} END {{ print NR }}'",
            "listing files",
        )
        lines = out.stdout.splitlines()
        total = int(lines[-1]) if lines and lines[-1].isdigit() else 0
        return [line for line in lines[:-1] if line], total

    async def is_file(self, path: str) -> bool:
        return (await self.checked(f"test -f {shlex.quote(self.path(path))}", "test")).return_code == 0

    async def grep_lines(
        self, pattern: str, target: str, options: Sequence[str], *, max_lines: int, globs: Sequence[str] = ()
    ) -> list[str]:
        """The output lines of ripgrep when the sandbox has it, else of grep (``-P`` where it works, for ripgrep's
        ``\\d``-style classes, else ``-E``): each with the file name, ``.git`` left out, hidden files searched. ``globs``
        are ripgrep ``--glob`` patterns relative to ``target`` (see ``_glob_find_regex``); grep searches the files
        ``find`` matches to them. A bad pattern is reported as the tool words it."""
        regex, where = shlex.quote(pattern), shlex.quote(target)
        flags = " ".join(shlex.quote(option) for option in options)
        if globs:
            files = "|".join(_glob_find_regex(glob, target, anywhere=True) for glob in globs)
            grep = (
                f"find {where} -type f -regextype posix-extended -regex {shlex.quote(files)} -not -path '*/.git/*' "
                f"-print0 | xargs -0 -r grep -HI $m {flags} -e {regex} --"
            )
        else:
            grep = f"grep -rHI $m {flags} --exclude-dir=.git -e {regex} -- {where}"
        rg = " ".join(f"--glob={shlex.quote(glob)}" for glob in globs)
        out = await self.checked(
            f"m=; if command -v rg >/dev/null 2>&1; then err=$(printf '' | rg -e {regex} 2>&1 >/dev/null); "
            f"else m=-E; grep -qP '' /dev/null 2>/dev/null; [ $? -eq 1 ] && m=-P; "
            f"err=$(grep $m -e {regex} /dev/null 2>&1 >/dev/null); fi; "
            "[ $? -eq 2 ] && { printf '%s' \"$err\"; exit 2; }; "
            # ripgrep reads a --glob relative to the directory it runs in
            f'if [ -z "$m" ]; then cd {where} 2>/dev/null; rg -H --hidden --no-messages {flags} {rg} '
            f"--glob='!**/.git/**' -e {regex} -- {where}; else {grep}; fi 2>/dev/null | head -n {max_lines}",
            "grep",
        )
        if out.return_code == 2:
            raise ToolError(out.stdout.strip() or "invalid regular expression")
        return [line for line in out.stdout.splitlines() if line]

    async def grep(self, pattern: str, target: str, include: str | None = None) -> list[tuple[str, int, str]]:
        """(file, line number, text) of the first 501 matches under ``target`` (a directory or one file)."""
        hits = []
        for line in await self.grep_lines(pattern, target, ["-n"], max_lines=501, globs=[include] if include else []):
            match = re.match(r"(.*?):(\d+):(.*)", line, re.S)
            if match:
                hits.append((match.group(1), int(match.group(2)), match.group(3)))
        return hits

    async def apply_codex_patch(self, patch: str, root: str) -> list[str]:
        """Apply an ``*** Begin Patch`` envelope as Codex does; return its ``A|M|D path`` summary lines.

        Every hunk is checked (each file read, each change located) before any file is written, so a patch that does
        not apply changes nothing. Paths are relative to ``root``. Errors are ToolError with Codex's text."""
        hunks = _parse_codex_patch(patch)
        changes: list[tuple[_PatchHunk, str, str | None]] = []  # (hunk, absolute path, new text or None to delete)
        seen = set()
        for hunk in hunks:
            target = posixpath.normpath(posixpath.join(root, hunk.path))
            if target in seen:
                raise _patch_error(f"invalid patch: multiple operations target {target}")
            seen.add(target)
            if hunk.kind == "add":
                changes.append((hunk, target, "".join(f"{line}\n" for line in hunk.lines)))
                continue
            missing = "Failed to read file to update {path}" if hunk.kind == "update" else "Failed to read {path}"
            try:
                text = await self.read_text(
                    target, missing + ": No such file or directory (os error 2)", strict=hunk.kind == "update"
                )
            except ToolError as error:
                raise _patch_error(str(error)) from None
            except UnicodeDecodeError as error:  # Codex reads a file it updates as UTF-8 text, or stops
                at = f"from index {error.start}"
                reason = (
                    f"incomplete utf-8 byte sequence {at}"
                    if error.reason == "unexpected end of data"
                    else f"invalid utf-8 sequence of {error.end - error.start} bytes {at}"
                )
                raise _patch_error(f"{missing.replace('{path}', target)}: {reason}") from None
            changes.append((hunk, target, _codex_update(text, hunk.chunks, target) if hunk.kind == "update" else None))
        summary: dict[str, list[str]] = {"A": [], "M": [], "D": []}
        for hunk, target, text in changes:
            if hunk.kind == "delete":
                out = await self.shell(f"rm -f -- {shlex.quote(target)}")
                if out.return_code != 0:
                    raise ToolError(f"Failed to delete file {target}: {(out.stderr or out.error_type or '').strip()}")
                summary["D"].append(hunk.path)
            elif hunk.move_to:
                await self.write_text(posixpath.join(root, hunk.move_to), text or "")
                out = await self.shell(f"rm -f -- {shlex.quote(target)}")
                if out.return_code != 0:
                    raise ToolError(
                        f"Failed to remove original {target}: {(out.stderr or out.error_type or '').strip()}"
                    )
                summary["M"].append(hunk.move_to)
            else:
                await self.write_text(target, text or "")
                summary["A" if hunk.kind == "add" else "M"].append(hunk.path)
        return [f"{kind} {path}" for kind in "AMD" for path in summary[kind]]


# ---- Codex apply_patch -----------------------------------------------------------------------------------------------

_HUNK_HEADERS = {"*** Add File: ": "add", "*** Delete File: ": "delete", "*** Update File: ": "update"}
_LINE_RULE = "Every line should start with ' ' (context line), '+' (added line), or '-' (removed line)"
_NOT_A_HEADER = (
    "is not a valid hunk header. Valid hunk headers: '*** Add File: {path}', '*** Delete File: {path}', "
    "'*** Update File: {path}'"
)


def _patch_error(message: str) -> ToolError:
    return ToolError(f"apply_patch verification failed: {message}", raw=True)


@dataclass
class _PatchChunk:
    context: str | None = None  # the `@@ <context>` line, located before the chunk's lines
    old: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    kept: list[tuple[int, int]] = field(default_factory=list)  # (old, new) positions of the chunk's context lines
    end_of_file: bool = False

    def empty(self) -> bool:
        return not self.old and not self.new


@dataclass
class _PatchHunk:
    kind: str  # add | delete | update
    path: str
    header_line: int
    lines: list[str] = field(default_factory=list)  # an added file's lines
    move_to: str | None = None
    chunks: list[_PatchChunk] = field(default_factory=list)


def _parse_codex_patch(patch: str) -> list[_PatchHunk]:
    lines = [line.removesuffix("\r") for line in patch.strip().split("\n")]
    if not lines or lines[0].strip() != "*** Begin Patch":
        raise _patch_error("invalid patch: The first line of the patch must be '*** Begin Patch'")
    if lines[-1].strip() != "*** End Patch":
        raise _patch_error("invalid patch: The last line of the patch must be '*** End Patch'")
    hunks: list[_PatchHunk] = []
    mode = "patch"

    def fail(number: int, message: str) -> ToolError:
        return _patch_error(f"invalid hunk at line {number}, {message}")

    def header(text: str, number: int) -> bool:
        nonlocal mode
        is_end = text == "*** End Patch"
        kind = next((kind for marker, kind in _HUNK_HEADERS.items() if text.startswith(marker)), None)
        if not is_end and kind is None:
            return False
        last = hunks[-1] if hunks else None
        if mode == "update" and last is not None:
            if not last.chunks:
                raise fail(last.header_line, f"Update file hunk for path '{last.path}' is empty")
            if last.chunks[-1].empty():
                if is_end:
                    raise fail(number, "Update hunk does not contain any lines")
                raise fail(number, f"Unexpected line found in update hunk: '{text}'. {_LINE_RULE}")
        if is_end:
            mode = "ended"
            return True
        marker = next(marker for marker, value in _HUNK_HEADERS.items() if value == kind)
        hunks.append(_PatchHunk(kind=kind, path=text[len(marker) :], header_line=number))
        mode = kind
        return True

    for number, line in enumerate(lines[1:], start=2):
        if mode == "ended":
            if line.strip():
                raise _patch_error("invalid patch: The last line of the patch must be '*** End Patch'")
            continue
        if mode != "update":
            if header(line.strip(), number):
                continue
            if mode == "add" and line.startswith("+"):
                hunks[-1].lines.append(line[1:])
                continue
            raise fail(number, f"'{line.strip()}' {_NOT_A_HEADER}")
        text = line.rstrip()
        if header(text, number):
            continue
        hunk = hunks[-1]
        chunks = hunk.chunks
        is_context = text == "@@" or text.startswith("@@ ")
        if chunks and chunks[-1].end_of_file:
            if not text:
                continue
            if not is_context:
                raise fail(number, f"Expected update hunk to start with a @@ context marker, got: '{line}'")
        if not chunks and hunk.move_to is None and text.startswith("*** Move to: "):
            hunk.move_to = text[len("*** Move to: ") :]
            continue
        if is_context:
            if chunks and chunks[-1].empty():
                raise fail(number, f"Unexpected line found in update hunk: '{line}'. {_LINE_RULE}")
            chunks.append(_PatchChunk(context=text[3:] if text != "@@" else None))
            continue
        if text == "*** End of File":
            if chunks and chunks[-1].empty():
                raise fail(number, "Update hunk does not contain any lines")
            if chunks:
                chunks[-1].end_of_file = True
            continue
        if line == "" or line[0] in " +-":
            if not chunks:
                chunks.append(_PatchChunk())
            chunk, body = chunks[-1], line[1:]
            if line[:1] in ("", " "):
                chunk.kept.append((len(chunk.old), len(chunk.new)))
                chunk.old.append(body)
                chunk.new.append(body)
            else:
                (chunk.new if line[0] == "+" else chunk.old).append(body)
            continue
        if chunks and not chunks[-1].empty():
            raise fail(number, f"Expected update hunk to start with a @@ context marker, got: '{line}'")
        raise fail(number, f"Unexpected line found in update hunk: '{line}'. {_LINE_RULE}")
    if mode != "ended":
        raise _patch_error("invalid patch: The last line of the patch must be '*** End Patch'")
    return hunks


_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_QUOTES = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
}
_SPACES = "\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
_PUNCTUATION = str.maketrans(dict.fromkeys(_DASHES, "-") | _QUOTES | dict.fromkeys(_SPACES, " "))
_LOOSENESS: tuple[Callable[[str], str], ...] = (
    lambda s: s,
    str.rstrip,
    str.strip,
    lambda s: s.strip().translate(_PUNCTUATION),
)


def _seek(lines: list[str], pattern: list[str], start: int, end_of_file: bool) -> int | None:
    """First index at or after ``start`` where ``pattern`` matches, trying each looseness in turn."""
    if not pattern:
        return start
    if len(pattern) > len(lines):
        return None
    begin = max(len(lines) - len(pattern), start) if end_of_file else start
    for loose in _LOOSENESS:
        wanted = [loose(line) for line in pattern]
        for index in range(begin, len(lines) - len(pattern) + 1):
            if all(loose(lines[index + k]) == wanted[k] for k in range(len(pattern))):
                return index
    return None


def _codex_update(text: str, chunks: list[_PatchChunk], path: str) -> str:
    """The file's text after the update chunks, or ToolError naming the chunk that was not found."""
    parts = re.split(r"(\r\n|\r|\n)", text)
    lines = [(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)] + ([(parts[-1], "")] if parts[-1] else [])
    ending = next((end for _, end in lines if end), "\n")
    original = [line for line, _ in lines]
    replacements: list[tuple[int, int, list[str]]] = []
    index = 0
    for chunk in chunks:
        if chunk.context is not None:
            found = _seek(original, [chunk.context], index, False)
            if found is None:
                raise _patch_error(f"Failed to find context '{chunk.context}' in {path}")
            index = found + 1
        if not chunk.old:
            replacements.append((len(original), 0, list(chunk.new)))
            continue
        pattern, new = chunk.old, chunk.new
        found = _seek(original, pattern, index, chunk.end_of_file)
        if found is None and pattern[-1] == "":
            pattern = pattern[:-1]
            new = new[:-1] if new and new[-1] == "" else new
            found = _seek(original, pattern, index, chunk.end_of_file)
        if found is None:
            raise _patch_error(f"Failed to find expected lines in {path}:\n" + "\n".join(chunk.old))
        old_at = new_at = 0
        for old_kept, new_kept in chunk.kept:  # context lines stay as the file has them
            if old_kept >= len(pattern) or new_kept >= len(new):
                break
            if (old_at, new_at) != (old_kept, new_kept):
                replacements.append((found + old_at, old_kept - old_at, new[new_at:new_kept]))
            old_at, new_at = old_kept + 1, new_kept + 1
        if (old_at, new_at) != (len(pattern), len(new)):
            replacements.append((found + old_at, len(pattern) - old_at, new[new_at:]))
        index = found + len(pattern)
    result: list[tuple[str, str]] = []
    at = 0
    for start, length, new_lines in sorted(replacements, key=lambda r: r[0]):
        result += lines[at:start]
        result += [(line, ending) for line in new_lines]
        at = max(at, start + length)
    result += lines[at:]
    return "".join(line + (end or ending) for line, end in result)  # an updated file ends with a line ending


# ---- shared helpers --------------------------------------------------------------------------------------------------


def _braces(pattern: str) -> list[str]:
    """``a.{ts,tsx}`` -> ``a.ts``, ``a.tsx`` (nested groups expand in turn)."""
    match = re.search(r"\{([^{}]*,[^{}]*)\}", pattern)
    if match is None:
        return [pattern]
    return [
        expanded
        for option in match.group(1).split(",")
        for expanded in _braces(pattern[: match.start()] + option + pattern[match.end() :])
    ]


def _ere(text: str) -> str:
    """``text`` as literal characters of a POSIX extended regular expression."""
    return re.sub(r"([.^$|()\[{*+?\\])", r"\\\1", text)


def _glob_ere(pattern: str) -> str:
    """A glob as a POSIX extended regular expression over a whole path, as ``glob.translate(recursive=True,
    include_hidden=True)`` reads it: ``*`` and ``?`` stay within one path segment, ``**`` crosses any number of them."""
    parts, out = pattern.split("/"), []
    for k, part in enumerate(parts):
        last = k == len(parts) - 1
        if part == "**":
            out.append(".*" if last else "" if parts[k + 1] == "**" else "(.+/)?")
            continue
        out.append("[^/]+" if part == "*" else _segment_ere(part))
        out.append("" if last else "/")
    return "".join(out)


def _segment_ere(part: str) -> str:
    """One path segment of a glob: ``*``, ``?``, ``[...]`` (``[!...]`` negates, a leading ``]`` is a member)."""
    out, i = [], 0
    while i < len(part):
        char, i = part[i], i + 1
        start = i + (part[i : i + 1] == "!")
        end = part.find("]", start + (part[start : start + 1] == "]"))
        if char == "[" and end >= 0:
            members, negate, i = part[start:end], start > i, end + 1
            if members.startswith("^") and not negate:  # a literal ^ may not come first in a POSIX class
                members = members[1:] + "^"
            out.append(f"[{'^' if negate else ''}{members}]" if members != "^" or negate else "\\^")
        else:
            out.append("[^/]*" if char == "*" else "[^/]" if char == "?" else _ere(char))
    return "".join(out)


def _glob_find_regex(pattern: str, root: str, *, anywhere: bool) -> str:
    """A POSIX extended regular expression (``find -regex``) for the paths under ``root`` that ``pattern`` matches:
    relative to ``root``, or the absolute path for an absolute pattern. ``anywhere`` (ripgrep's ``--glob``): a pattern
    without ``/`` matches a file name at any depth, and a leading ``/`` anchors the pattern at ``root``."""
    under = _ere(root.rstrip("/")) + "/"
    options = []
    for option in _braces(pattern):
        if anywhere and "/" not in option.strip("/"):  # the file name (find lists only paths under root)
            options.append("(.*/)?" + _glob_ere(option.lstrip("/")))
        elif anywhere or not posixpath.isabs(option):
            options.append(under + _glob_ere(option.lstrip("/") if anywhere else option))
        else:
            options.append(_glob_ere(option))
    return "(" + "|".join(options) + ")"


async def _glob(ws: Workspace, pattern: str, root: str, *, anywhere: bool) -> tuple[list[str], int]:
    """The first ``GLOB_LIMIT + 1`` files under ``root`` that ``pattern`` matches (see ``_glob_find_regex``), sorted by
    name, and how many match."""
    return await ws.matching_files(_glob_find_regex(pattern, root, anywhere=anywhere), root, limit=GLOB_LIMIT + 1)


def _combined(out: ExecOutcome) -> str:
    return out.stdout + (
        ("\n" if out.stdout and not out.stdout.endswith("\n") else "") + out.stderr if out.stderr else ""
    )


def _did_not_finish(out: ExecOutcome) -> str:
    return f"\n[command did not finish: {out.error_type or 'timeout'}]" if out.return_code is None else ""


def _numbered(lines: list[str], start: int, fmt: str) -> str:
    return "\n".join(fmt.format(n=start + k, line=line) for k, line in enumerate(lines))


def _file_lines(text: str) -> list[str]:
    lines = text.split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


Handler = Callable[[Workspace, dict[str, Any]], Awaitable[str]]


@dataclass(frozen=True)
class HarnessProfile:
    """How one harness executes its tools and words its errors."""

    name: str
    handlers: dict[str, Handler]
    unknown_tool: Callable[[str, list[str]], str]
    tool_error: Callable[[str, str], str]  # (tool name, message) -> model-visible output
    argument_error: Callable[[str, str], str] | None = None  # (tool name, message); default tool_error
    case_repair: bool = False  # OpenCode lowercases an unknown tool name when that name is offered
    checks_types: bool = False  # the harness refuses an argument whose JSON type the schema does not allow

    async def call(
        self,
        workspace: Workspace,
        name: str,
        arguments: str,
        offered: list[str],
        schemas: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[str, str]:
        """Execute one call; return ``(output, status)`` with status ``ok``, ``error``, ``unknown_tool`` or
        ``unsupported`` (offered, but this environment cannot run it). Never raises for the model's input or a
        failed sandbox operation: those are the tool's error.

        ``schemas`` (name -> JSON schema of the offered tools) rejects, before running anything, a call that misses a
        required parameter or, where the schema sets ``additionalProperties: false``, passes one it does not declare,
        as harnesses with strict input validation (Claude Code) do. With ``checks_types`` it also rejects a declared
        top-level argument whose JSON type the schema's ``type`` does not allow (null only where it allows null)."""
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
            _check_schema(args, (schemas or {}).get(name), types=self.checks_types)
            return await handler(workspace, args), "ok"
        except json.JSONDecodeError as error:
            return self._error(name, ArgumentError(f"invalid JSON arguments: {error}")), "error"
        except ToolError as error:
            return self._error(name, error), "error"
        except Exception as error:  # noqa: BLE001 - a failed sandbox operation is the tool's error, not a crash
            LOG.warning("tool %s failed: %s: %s", name, type(error).__name__, error)
            return self.tool_error(name, f"tool execution failed ({type(error).__name__})"), "error"

    def _error(self, name: str, error: ToolError) -> str:
        if error.raw:
            return str(error)
        wrap = self.argument_error if isinstance(error, ArgumentError) and self.argument_error else self.tool_error
        return wrap(name, str(error))


def _check_schema(args: dict[str, Any], schema: dict[str, Any] | None, *, types: bool = False) -> None:
    if not isinstance(schema, dict):
        return
    missing = [key for key in schema.get("required") or [] if key not in args]
    if missing:
        raise ArgumentError(f"missing required parameter '{missing[0]}'")
    extra = undeclared_arguments(args, schema)
    if extra and schema.get("additionalProperties") is False:
        raise ArgumentError(f"unexpected parameter '{extra[0]}'")
    properties = schema.get("properties") if types and isinstance(schema.get("properties"), dict) else {}
    for key, value in args.items():
        declared = properties.get(key, {}).get("type") if isinstance(properties.get(key), dict) else None
        kinds = [declared] if isinstance(declared, str) else declared if isinstance(declared, list) else []
        if kinds and all(isinstance(kind, str) for kind in kinds) and not any(_is_json(value, k) for k in kinds):
            raise ArgumentError(f"parameter '{key}' must be {' or '.join(kinds)}, got {_json_type(value)}")


def _is_json(value: Any, kind: str) -> bool:
    """Whether ``value`` is of the JSON schema type ``kind`` (an integral number is an integer; unknown kinds pass)."""
    got = _json_type(value)
    if kind == "number":
        return got in ("integer", "number")
    if kind == "integer":
        return got == "integer" or (got == "number" and value.is_integer())
    return got == kind or kind not in ("string", "boolean", "array", "object", "null")


# ---- Claude Code: Bash / Read / Edit / Write / Glob / Grep ---------------------------------------------------------


async def _cc_bash(ws: Workspace, a: dict[str, Any]) -> str:
    """The shell keeps its directory between calls while it stays inside the project, as Claude Code's does."""
    command = _require(a, "command")
    _optional(a, "description", str)
    timeout_ms = _optional(a, "timeout", float)
    if _optional(a, "run_in_background", bool):
        raise ToolError("run_in_background is not available in this environment")
    timeout_s = ws.timeout(min(timeout_ms if timeout_ms and timeout_ms > 0 else 120_000, 600_000) / 1000)
    out, cwd = await ws.tracked_shell(command, cwd=ws.shell_cwd, timeout_s=timeout_s)
    missing = out.error_type == "cwd_missing"
    if missing:  # the directory the shell was in is gone: start over in the project
        out, cwd = await ws.tracked_shell(command, timeout_s=timeout_s)
    outside = cwd is not None and not _within(cwd, ws.workdir)
    if cwd is not None or missing:
        ws.shell_cwd = None if outside or cwd is None else cwd
    text = _truncate(_combined(out)) + _did_not_finish(out)
    if missing or outside:
        text += f"{chr(10) if text and not text.endswith(chr(10)) else ''}[shell directory reset to {ws.workdir}]"
    if out.return_code != 0:
        return f"Exit code {out.return_code if out.return_code is not None else 143}\n{text}"
    return text or "(no output)"


async def _cc_read(ws: Workspace, a: dict[str, Any]) -> str:
    path = _require(a, "file_path")
    offset, limit = _optional(a, "offset", int), _optional(a, "limit", int)
    _optional(a, "pages", str)
    lines = _file_lines(await ws.read_text(path))
    start = max(offset or 1, 1)
    if lines and start > len(lines):
        raise ToolError(f"offset {start} is past the end of the file ({len(lines)} lines)")
    chosen = [line[:2000] for line in lines[start - 1 : start - 1 + (limit if limit and limit > 0 else 2000)]]
    body = _numbered(chosen, start, "{n}\t{line}")
    if len(body) > 100_000:
        raise ToolError(
            f"{len(body)} characters is too much to read at once; read part of the file with offset and limit"
        )
    return body


async def _cc_edit(ws: Workspace, a: dict[str, Any]) -> str:
    path, old, new = _require(a, "file_path"), _require(a, "old_string"), _require(a, "new_string")
    replace_all = bool(_optional(a, "replace_all", bool))
    if old == new:
        raise ToolError("old_string and new_string are the same")
    text = await ws.read_text(path)
    count = text.count(old) if old else 0
    if count == 0:
        raise ToolError(f"old_string not found in {ws.path(path)}")
    if count > 1 and not replace_all:
        raise ToolError(f"old_string matches {count} times in {ws.path(path)}; give more context or set replace_all")
    await ws.write_text(path, text.replace(old, new) if replace_all else text.replace(old, new, 1))
    return f"Updated {ws.path(path)}."


async def _cc_write(ws: Workspace, a: dict[str, Any]) -> str:
    path, content = _require(a, "file_path"), _require(a, "content")
    await ws.write_text(path, content)
    return f"Wrote {ws.path(path)}."


async def _cc_glob(ws: Workspace, a: dict[str, Any]) -> str:
    pattern, root = _require(a, "pattern"), ws.path(_optional(a, "path", str) or ".")
    found, total = await _glob(ws, pattern, root, anywhere=False)
    if not found:
        return "No files found"
    more = f"\n[{total - GLOB_LIMIT} more files not shown]" if total > GLOB_LIMIT else ""
    return "\n".join(found[:GLOB_LIMIT]) + more


_RG_TYPES = {
    "c": ["*.c", "*.h"], "cpp": ["*.cpp", "*.cc", "*.cxx", "*.hpp", "*.hh", "*.hxx", "*.h"], "cs": ["*.cs"],
    "css": ["*.css"], "go": ["*.go"], "html": ["*.html", "*.htm"], "java": ["*.java"], "js": ["*.js", "*.jsx", "*.mjs",
    "*.cjs"], "json": ["*.json"], "kotlin": ["*.kt", "*.kts"], "md": ["*.md", "*.markdown"], "php": ["*.php"],
    "py": ["*.py", "*.pyi"], "rb": ["*.rb"], "ruby": ["*.rb"], "rust": ["*.rs"], "scala": ["*.scala"],
    "sh": ["*.sh", "*.bash"], "swift": ["*.swift"], "toml": ["*.toml"], "ts": ["*.ts", "*.tsx", "*.mts", "*.cts"],
    "yaml": ["*.yaml", "*.yml"],
}  # fmt: skip


async def _cc_grep(ws: Workspace, a: dict[str, Any]) -> str:
    """ripgrep's options as Claude Code's Grep declares them (``Workspace.grep_lines``): ``glob``, ``type``, ``-i``,
    ``-n`` / ``-A`` / ``-B`` / ``-C`` (content mode), ``head_limit``, and the three output modes."""
    pattern, target = _require(a, "pattern"), ws.path(_optional(a, "path", str) or ".")
    mode = _optional(a, "output_mode", str) or "files_with_matches"
    if mode not in ("content", "files_with_matches", "count"):
        raise ArgumentError(f"parameter 'output_mode' must be one of content, files_with_matches, count, got {mode}")
    if _optional(a, "multiline", bool):
        raise ToolError("multiline is not available in this environment")
    globs = [_optional(a, "glob", str)] if a.get("glob") else []
    kind = _optional(a, "type", str)
    if kind is not None and kind not in _RG_TYPES:
        raise ToolError(f"unrecognized file type: {kind}")
    globs += _RG_TYPES[kind] if kind else []
    options = ["-i"] if _optional(a, "-i", bool) else []
    head_limit = _optional(a, "head_limit", int)
    limit = head_limit if head_limit and head_limit > 0 else None
    if mode == "files_with_matches":
        files = sorted(await ws.grep_lines(pattern, target, options + ["-l"], max_lines=50_000, globs=globs))
        shown = files[:limit] if limit else files
        return f"Found {len(shown)} files\n" + "\n".join(shown) if shown else "No files found"
    if mode == "count":
        counts = [
            (file, int(n))
            for line in await ws.grep_lines(pattern, target, options + ["-c"], max_lines=50_000, globs=globs)
            for file, _, n in [line.rpartition(":")]
            if n.isdigit() and int(n) > 0
        ]
        shown = counts[:limit] if limit else counts
        return "\n".join(f"{file}:{n}" for file, n in shown) or "No matches found"
    context = [
        f"-{flag}{_typed(f'-{flag}', a[f'-{flag}'], int)}" for flag in ("A", "B", "C") if a.get(f"-{flag}") is not None
    ]
    numbers = _optional(a, "-n", bool, True)
    lines = await ws.grep_lines(
        pattern, target, options + context + (["-n"] if numbers else []), max_lines=limit or 5000, globs=globs
    )
    return _truncate("\n".join(lines)) or "No matches found"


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
    checks_types=True,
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
    r"(?:cd[ \t]+(?P<dir>[\w./@:+-]+|'[^'\n]*'|\"[^\"$`\\\n]*\")[ \t]*&&[ \t]*)?(?:apply_patch|applypatch)[ \t]*<<-?[ \t]*"
    r"(?P<q>['\"]?)(?P<tag>[A-Za-z_][A-Za-z0-9_]*)(?P=q)[ \t]*\n(?P<body>.*)\n[ \t]*(?P=tag)[ \t]*",
    re.S,
)


def _heredoc_patch(cmd: str) -> tuple[str, str | None] | None:
    """``(patch, directory)`` when the whole command is one ``apply_patch <<'EOF' ... EOF`` heredoc, optionally after a
    single ``cd <dir> &&``: the forms Codex intercepts. Any other command (apply_patch followed by ``&& pytest``, two
    patches, a patch inside a script) runs in the shell, where ``apply_patch`` does not exist."""
    match = _PATCH_HEREDOC.fullmatch(cmd.strip())
    if match is None or re.search(rf"^[ \t]*{match.group('tag')}[ \t]*$", match.group("body"), re.M):
        return None  # a delimiter line inside the body: more than one heredoc
    directory = match.group("dir")
    return match.group("body"), directory.strip("'\"") if directory else None


async def _codex_exec(ws: Workspace, a: dict[str, Any]) -> str:
    """Run to completion (no background session: ``yield_time_ms`` is not honored) and report the exit code."""
    cmd = _require(a, "cmd")
    workdir = _optional(a, "workdir", str)
    started = time.monotonic()
    patch = _heredoc_patch(cmd)
    if patch is not None:
        body, directory = patch
        root = ws.path(workdir or ".")
        changed = await ws.apply_codex_patch(body, posixpath.normpath(posixpath.join(root, directory or ".")))
        seconds = time.monotonic() - started
        body = "Success. Updated the following files:\n" + "\n".join(changed) + "\n"
        return f"Wall time: {seconds:.4f} seconds\nOutput:\nExit code: 0\nWall time: {int(seconds)} seconds\nOutput:\n{body}"
    out = await ws.shell(cmd, cwd=workdir)
    return _codex_frame(_truncate(_combined(out)), out.return_code, time.monotonic() - started)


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


def _oc_argument_error(name: str, message: str) -> str:
    detail = re.sub(r"missing required parameter '(\w+)'", r'Missing key\n  at ["\1"]', message)
    detail = re.sub(r"parameter '(\w+)' must be (\w+), got (\w+)", r'Expected \2, got \3\n  at ["\1"]', detail)
    return (
        f"The {name} tool was called with invalid arguments: SchemaError({detail}).\n"
        "Please rewrite the input so it satisfies the expected schema."
    )


async def _oc_bash(ws: Workspace, a: dict[str, Any]) -> str:
    command = _require(a, "command")
    _optional(a, "description", str)
    timeout_ms = _optional(a, "timeout", float)
    if timeout_ms is not None and timeout_ms < 0:
        raise ToolError(f"Invalid timeout value: {timeout_ms:g}. Timeout must be a positive number.")
    timeout_ms = timeout_ms or 120_000
    out = await ws.shell(command, cwd=_optional(a, "workdir", str), timeout_s=timeout_ms / 1000)
    text = _truncate(_combined(out)) or "(no output)"
    if out.return_code is None:
        text += (
            f"\n\n<shell_metadata>\nshell tool terminated command after exceeding timeout {timeout_ms:g} ms. If this "
            "command is expected to take longer and is not waiting for interactive input, retry with a larger timeout "
            "value in milliseconds.\n</shell_metadata>"
        )
    return text


async def _oc_read(ws: Workspace, a: dict[str, Any]) -> str:
    """OpenCode's limits: 2,000 lines from ``offset``, lines cut at 2,000 characters, at most 50 KB."""
    path = _require(a, "filePath")
    offset, limit = _optional(a, "offset", int) or 1, _optional(a, "limit", int) or 2000
    text = await ws.read_text(path)
    lines = _file_lines(text)
    if offset > len(lines) and not (offset == 1 and not lines):
        raise ToolError(f"Offset {offset} is out of range for this file ({len(lines)} lines)")
    shown, size = [], 0
    for line in lines[offset - 1 : offset - 1 + limit]:
        line = line if len(line) <= 2000 else line[:2000] + "... (line truncated to 2000 chars)"
        size += len(line.encode()) + 1
        if size > 50 * 1024:
            break
        shown.append(line)
    end = offset + len(shown) - 1
    if len(shown) < min(limit, len(lines) - offset + 1):
        footer = f"(Output capped at 50 KB. Showing lines {offset}-{end}. Use offset={end + 1} to continue.)"
    elif end < len(lines):
        footer = f"(Showing lines {offset}-{end} of {len(lines)}. Use offset={end + 1} to continue.)"
    else:
        footer = f"(End of file - total {len(lines)} lines)"
    body = _numbered(shown, offset, "{n}: {line}")
    return f"<path>{ws.path(path)}</path>\n<type>file</type>\n<content>\n{body}\n\n{footer}\n</content>"


async def _oc_edit(ws: Workspace, a: dict[str, Any]) -> str:
    path, old, new = _require(a, "filePath"), _require(a, "oldString"), _require(a, "newString")
    replace_all = bool(_optional(a, "replaceAll", bool))
    if old == new:
        raise ToolError("No changes to apply: oldString and newString are identical.")
    text = await ws.read_text(path)
    count = text.count(old) if old else 0
    if count == 0:
        raise ToolError(
            "Could not find oldString in the file. It must match exactly, including whitespace, indentation, and "
            "line endings."
        )
    if count > 1 and not replace_all:
        raise ToolError(
            "Found multiple matches for oldString. Provide more surrounding context to make the match unique."
        )
    await ws.write_text(path, text.replace(old, new) if replace_all else text.replace(old, new, 1))
    return "Edit applied successfully."


async def _oc_write(ws: Workspace, a: dict[str, Any]) -> str:
    path, content = _require(a, "filePath"), _require(a, "content")
    await ws.write_text(path, content)
    return "Wrote file successfully."


async def _oc_glob(ws: Workspace, a: dict[str, Any]) -> str:
    pattern, root = _require(a, "pattern"), ws.path(_optional(a, "path", str) or ".")
    if await ws.is_file(root):
        raise ToolError(f"glob path must be a directory: {root}")
    found, total = await _glob(ws, pattern, root, anywhere=True)
    if not found:
        return "No files found"
    note = (
        f"\n\n(Results are truncated: showing first {GLOB_LIMIT} results. Consider using a more specific path or "
        "pattern.)"
    )
    return "\n".join(found[:GLOB_LIMIT]) + (note if total >= GLOB_LIMIT else "")


async def _oc_grep(ws: Workspace, a: dict[str, Any]) -> str:
    """As OpenCode: a ``path`` that is a file searches the file's directory; at most 100 matches, each match's text
    still ending in its newline (so a blank line follows it)."""
    pattern, target = _require(a, "pattern"), ws.path(_optional(a, "path", str) or ".")
    if await ws.is_file(target):
        target = posixpath.dirname(target)
    hits = (await ws.grep(pattern, target, _optional(a, "include", str)))[:GLOB_LIMIT]
    if not hits:
        return "No files found"
    more = len(hits) == GLOB_LIMIT
    out, current = [f"Found {len(hits)} matches{' (more matches available)' if more else ''}"], ""
    for file, number, text in hits:
        if file != current:
            out += [""] if current else []
            out.append(f"{file}:")
            current = file
        out.append(f"  Line {number}: {text}\n")
    if more:
        out += ["", "(Results truncated. Consider using a more specific path or pattern.)"]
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
    tool_error=lambda name, message: message,
    argument_error=_oc_argument_error,
    case_repair=True,
    checks_types=True,
)


# ---- Pi: read / bash / edit (edits[]) / write ------------------------------------------------------------------------


async def _pi_read(ws: Workspace, a: dict[str, Any]) -> str:
    """Pi's limits: plain lines from ``offset``, at most 2,000 lines or 50 KB, with Pi's continuation notes."""
    path = _require(a, "path")
    offset, limit = _optional(a, "offset", int) or 1, _optional(a, "limit", int)
    text = await ws.read_text(path, missing="ENOENT: no such file or directory, access '{path}'")
    lines = text.split("\n")
    if offset > len(lines):
        raise ToolError(f"Offset {offset} is beyond end of file ({len(lines)} lines total)")
    wanted = min(len(lines), offset - 1 + limit) if limit and limit > 0 else len(lines)
    shown, size, cut = [], 0, None
    for index, line in enumerate(lines[offset - 1 : wanted]):
        if index == 2000:
            cut = "lines"
            break
        size += len(line.encode()) + (1 if index else 0)
        if size > 50 * 1024:
            cut = "bytes"
            break
        shown.append(line)
    if cut == "bytes" and not shown:
        kb = f"{len(lines[offset - 1].encode()) / 1024:.1f}KB"
        return f"[Line {offset} is {kb}, exceeds 50.0KB limit. Use bash: sed -n '{offset}p' {path} | head -c 51200]"
    end = offset + len(shown) - 1
    body = "\n".join(shown)
    if cut == "lines":
        body += f"\n\n[Showing lines {offset}-{end} of {len(lines)}. Use offset={end + 1} to continue.]"
    elif cut == "bytes":
        body += f"\n\n[Showing lines {offset}-{end} of {len(lines)} (50.0KB limit). Use offset={end + 1} to continue.]"
    elif wanted < len(lines):
        body += f"\n\n[{len(lines) - wanted} more lines in file. Use offset={wanted + 1} to continue.]"
    return body


async def _pi_bash(ws: Workspace, a: dict[str, Any]) -> str:
    command = _require(a, "command")
    timeout_s = _optional(a, "timeout", float)
    if timeout_s is not None and timeout_s <= 0:
        raise ToolError("Invalid timeout: must be a finite number of seconds")
    out = await ws.shell(command, timeout_s=timeout_s)
    text = _truncate(_combined(out))
    if out.return_code is None:
        status = f"Command timed out after {timeout_s or ws.timeout(None):g} seconds"
        return f"{text}\n\n{status}" if text else status
    text = text or "(no output)"
    return text if out.return_code == 0 else f"{text}\n\nCommand exited with code {out.return_code}"


def _pi_loose(text: str) -> str:
    """Pi's fuzzy view of a text: NFKC, no trailing whitespace per line, ASCII quotes, dashes and spaces."""
    text = "\n".join(line.rstrip() for line in unicodedata.normalize("NFKC", text).split("\n"))
    return text.translate(_PUNCTUATION)


def _lines_with_endings(text: str) -> list[str]:
    return re.findall(r"[^\n]*\n|[^\n]+", text)


def _pi_edits(content: str, edits: list[tuple[str, str]], path: str) -> str:
    """Apply ``edits`` (old, new; LF text) to ``content`` all at once, or raise ToolError with Pi's text."""
    many = len(edits) > 1
    for i, (old, _) in enumerate(edits):
        if not old:
            raise ToolError(
                f"edits[{i}].oldText must not be empty in {path}." if many else f"oldText must not be empty in {path}."
            )
    loose = any(old not in content and _pi_loose(old) in _pi_loose(content) for old, _ in edits)
    base = _pi_loose(content) if loose else content
    matched = []  # (start, length, new, edit index)
    for i, (old, new) in enumerate(edits):
        start, length = base.find(old), len(old)
        if start < 0:
            start, length = _pi_loose(base).find(_pi_loose(old)), len(_pi_loose(old))
        if start < 0:
            raise ToolError(
                f"Could not find edits[{i}] in {path}. The oldText must match exactly including all whitespace and "
                "newlines." if many else f"Could not find the exact text in {path}. The old text must match exactly "
                "including all whitespace and newlines."
            )  # fmt: skip
        found = _pi_loose(base).count(_pi_loose(old))
        if found > 1:
            raise ToolError(
                f"Found {found} occurrences of edits[{i}] in {path}. Each oldText must be unique. Please provide more "
                "context to make it unique." if many else f"Found {found} occurrences of the text in {path}. The text "
                "must be unique. Please provide more context to make it unique."
            )  # fmt: skip
        matched.append((start, length, new, i))
    matched.sort()
    for before, after in zip(matched, matched[1:]):
        if before[0] + before[1] > after[0]:
            raise ToolError(
                f"edits[{before[3]}] and edits[{after[3]}] overlap in {path}. Merge them into one edit or target "
                "disjoint regions."
            )
    if not loose:
        result = content
        for start, length, new, _ in reversed(matched):
            result = result[:start] + new + result[start + length :]
    else:  # lines the edits touch come from the normalized text, every other line keeps its bytes
        original, spans, at = _lines_with_endings(content), [], 0
        for line in _lines_with_endings(base):
            spans.append((at, at + len(line)))
            at += len(line)
        groups: list[list[Any]] = []  # [first line, end line, edits]
        for start, length, new, _ in matched:
            first = next(k for k, (s, e) in enumerate(spans) if s <= start < e)
            last = first
            while last < len(spans) and spans[last][1] < start + length:
                last += 1
            if groups and first < groups[-1][1]:
                groups[-1][1] = max(groups[-1][1], last + 1)
                groups[-1][2].append((start, length, new))
            else:
                groups.append([first, last + 1, [(start, length, new)]])
        result, line_at = "", 0
        for first, end, group in groups:
            result += "".join(original[line_at:first])
            chunk_start = spans[first][0]
            chunk = base[chunk_start : spans[end - 1][1]]
            for start, length, new in reversed(group):
                chunk = chunk[: start - chunk_start] + new + chunk[start - chunk_start + length :]
            result += chunk
            line_at = end
        result += "".join(original[line_at:])
    if result == content:
        raise ToolError(
            f"No changes made to {path}. The replacements produced identical content." if many else f"No changes made "
            f"to {path}. The replacement produced identical content. This might indicate an issue with special "
            "characters or the text not existing as expected."
        )  # fmt: skip
    return result


async def _pi_edit(ws: Workspace, a: dict[str, Any]) -> str:
    path = _require(a, "path")
    edits = a.get("edits")
    if isinstance(edits, str):  # Pi also takes the list as a JSON string
        try:
            edits = json.loads(edits)
        except json.JSONDecodeError:
            pass
    if edits is None and "oldText" in a:  # and the older single oldText / newText form
        edits = [{"oldText": a.get("oldText"), "newText": a.get("newText")}]
    edits = _typed("edits", edits, list) if edits is not None else _require(a, "edits", list)
    if not edits:
        raise ToolError("Edit tool input is invalid. edits must contain at least one replacement.")
    pairs = []
    for edit in edits:
        if not isinstance(edit, dict):
            raise ArgumentError("parameter 'edits' must be array of objects with oldText and newText")
        pairs.append((_require(edit, "oldText"), _require(edit, "newText")))
    raw = await ws.read_text(path, missing=f"Could not edit file: {path}. Error code: ENOENT.")
    bom = "\ufeff" if raw.startswith("\ufeff") else ""
    text = raw[len(bom) :]
    crlf = "\r\n" in text and text.index("\r\n") <= text.index("\n")

    def lf(value: str) -> str:
        return value.replace("\r\n", "\n").replace("\r", "\n")

    result = _pi_edits(lf(text), [(lf(old), lf(new)) for old, new in pairs], path)
    await ws.write_text(path, bom + (result.replace("\n", "\r\n") if crlf else result))
    return f"Successfully replaced {len(pairs)} block(s) in {path}."


async def _pi_write(ws: Workspace, a: dict[str, Any]) -> str:
    path, content = _require(a, "path"), _require(a, "content")
    await ws.write_text(path, content)
    return f"Successfully wrote {len(content.encode())} bytes to {path}"


PI = HarnessProfile(
    name="pi",
    handlers={"read": _pi_read, "bash": _pi_bash, "edit": _pi_edit, "write": _pi_write},
    unknown_tool=lambda name, offered: f"Tool {name} not found",
    tool_error=lambda name, message: message,
)


# ---- mini-SWE-agent: bash only (JSON observation) --------------------------------------------------------------------


async def _mini_bash(ws: Workspace, a: dict[str, Any]) -> str:
    """mini-SWE-agent's JSON observation; past 10,000 characters it keeps the first and last 5,000."""
    out = await ws.shell(_require(a, "command"))
    text = _combined(out) + _did_not_finish(out)
    observation: dict[str, Any] = {"returncode": out.return_code if out.return_code is not None else -1}
    if len(text) <= 10_000:
        observation["output"] = text
    else:
        observation |= {
            "output_head": text[:5000],
            "output_tail": text[-5000:],
            "elided_chars": len(text) - 10_000,
            "warning": "The output of your last command was too long.",
        }
    return json.dumps(observation, indent=2)


def _mini_error(name: str, message: str) -> str:
    return f"Tool call error:\n\n<error>\n{message}\n</error>"


MINI_SWE = HarnessProfile(
    name="mini_swe",
    handlers={"bash": _mini_bash},
    unknown_tool=lambda name, offered: _mini_error(name, f"Unknown tool '{name}'."),
    tool_error=_mini_error,
)


# ---- Hermes Agent: terminal (JSON) -----------------------------------------------------------------------------------


async def _hermes_terminal(ws: Workspace, a: dict[str, Any]) -> str:
    """The shell's directory carries over to the next call, except from a call that names its ``workdir``. Output
    past 50,000 characters keeps the first 40% and the last 60%, as Hermes does."""
    command = _require(a, "command")
    timeout_s = _optional(a, "timeout", float)
    if timeout_s is not None and timeout_s <= 0:
        raise ToolError(f"timeout must be a positive number of seconds (got {timeout_s:g}).")
    if _optional(a, "background", bool):
        raise ToolError("background processes are not available in this environment")
    timeout_s = ws.timeout(timeout_s or 180)
    workdir = _optional(a, "workdir", str)
    start = workdir or ws.shell_cwd
    out, cwd = await ws.tracked_shell(command, cwd=start, timeout_s=timeout_s)
    if out.error_type == "cwd_missing":
        missing = f"Command execution failed: FileNotFoundError: [Errno 2] No such file or directory: '{ws.path(start or '.')}'"
        return json.dumps({"output": "", "exit_code": -1, "error": missing})
    result: dict[str, Any] = {}
    if cwd is not None and not workdir and cwd != (ws.shell_cwd or ws.workdir):
        ws.shell_cwd = result["cwd"] = cwd
    text = _combined(out).strip()
    code = out.return_code
    if code is None:
        text, code = (text + "\n" if text else "") + f"[Command timed out after {timeout_s:g}s]", 124
    if len(text) > 50_000:
        head, tail = 20_000, 30_000
        text = (
            f"{text[:head]}\n\n... [OUTPUT TRUNCATED - {len(text) - head - tail:,} chars omitted out of "
            f"{len(text):,} total] ...\n\n{text[-tail:]}"
        )
    return json.dumps({"output": text, "exit_code": code, "error": None} | result)


HERMES = HarnessProfile(
    name="hermes",
    handlers={"terminal": _hermes_terminal},
    unknown_tool=lambda name, offered: f"Tool '{name}' does not exist. Available tools: {', '.join(offered)}",
    tool_error=lambda name, message: json.dumps({"error": message}),
)


PROFILES: dict[str, HarnessProfile] = {p.name: p for p in (CLAUDE_CODE, CODEX, OPENCODE, PI, MINI_SWE, HERMES)} | {
    "kilocode": OPENCODE
}
