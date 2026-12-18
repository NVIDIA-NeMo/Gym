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
"""Replay harness A's recorded tool calls into a fresh task sandbox, so a teacher prefix can end after A's edits.

``replay(ops, profile_a, a_calls, workdir)`` runs A's calls in order through A's own executor
(``harness_tools.PROFILES``) over any ``SandboxOps``. Calls that cannot change state (each profile's read, search and
plan tools, read-only shell pipelines, calls A's harness answered as unknown tools) are skipped; with ``skip_tests``
so are shell commands that only run tests or builds. Where the harness's shell keeps its directory between calls
(Claude Code, Hermes), the ``cd`` of a skipped command still runs.

Fidelity: each replayed call must succeed or fail as A's recorded output says. For a shell call that is the exit
status A's harness printed (Claude Code and Pi print one only on failure, so no status means 0); OpenCode prints none,
so a replayed command that fails matches only when it prints what A recorded. A replayed command that times out or
reports no exit status is a mismatch. A shell call A's harness refused before running it is skipped. What replay
cannot reproduce is a mismatch and runs nothing: arguments that are not a JSON object of the tool's types, a command
that timed out for A, ran in the background, was still running when A's history moved on, or was fed input; a Codex
call that changes files while an earlier command was still running; a skipped command whose ``cd`` may not have run or
may not last (a condition, a compound command, a pipeline); an offered tool A's profile cannot run; a history item
other than a function call. With ``checks``, A's later reads of files changed so far
(Read/read, or cat/sed/head/tail/nl/grep/git diff) run again and must give A's recorded text once line-number prefixes
and harness wrappers are removed. The policy still sees A's recorded outputs; replay outputs are only compared.
"""

from __future__ import annotations

import asyncio
import json
import posixpath
import re
import shlex
import time
from dataclasses import dataclass, field
from typing import Any

from resources_servers.swe_toolswap.harness_tools import (
    PROFILES,
    HarnessProfile,
    SandboxOps,
    Workspace,
    _heredoc_patch,
)


SHELL = {  # each profile's shell tool and its command argument
    "claude_code": ("Bash", "command"),
    "codex": ("exec_command", "cmd"),
    "opencode": ("bash", "command"),
    "kilocode": ("bash", "command"),
    "pi": ("bash", "command"),
    "mini_swe": ("bash", "command"),
    "hermes": ("terminal", "command"),
}
TIMEOUT_ARG = {  # the shell tool's timeout argument and its unit per second; replay gives each command its own ceiling
    "claude_code": ("timeout", 1000),
    "opencode": ("timeout", 1000),
    "kilocode": ("timeout", 1000),
    "pi": ("timeout", 1),
    "hermes": ("timeout", 1),
}
KEEPS_CWD = {"claude_code", "hermes"}  # their shell's directory carries over to the next call
_OPENCODE_NO_STATE = frozenset(
    {"read", "glob", "grep", "list", "todowrite", "todoread", "webfetch", "websearch", "codesearch", "skill",
     "question", "lsp", "plan_exit", "invalid", "kilo_local_recall"}
)  # fmt: skip
NO_STATE: dict[str, frozenset[str]] = {  # tools of each harness that change nothing in the sandbox
    "claude_code": frozenset(
        {
            "Read",
            "Glob",
            "Grep",
            "LS",
            "TodoWrite",
            "TodoRead",
            "WebFetch",
            "WebSearch",
            "BashOutput",
            "KillShell",
            "KillBash",
            "NotebookRead",
            "ExitPlanMode",
            "EnterPlanMode",
            "AskUserQuestion",
            "ListMcpResourcesTool",
            "ReadMcpResourceTool",
        }
    ),  # fmt: skip
    "codex": frozenset({"update_plan", "view_image", "request_user_input", "get_goal", "create_goal", "update_goal"}),
    "opencode": _OPENCODE_NO_STATE,
    "kilocode": _OPENCODE_NO_STATE,
    "pi": frozenset({"read", "grep", "find", "ls"}),
    "mini_swe": frozenset(),
    "hermes": frozenset(
        {
            "read_file",
            "search_files",
            "todo",
            "todo_list",
            "web_search",
            "web_extract",
            "vision_analyze",
            "skills_list",
            "skill_view",
            "session_search",
            "clarify",
            "manage_connections",
        }
    ),  # fmt: skip
}
PROCESS_READS = {"list", "poll", "log", "wait"}  # Hermes `process` / `process_manage` actions that change nothing
READ_ONLY = {
    "cat", "head", "tail", "nl", "wc", "ls", "pwd", "grep", "rg", "find", "echo", "printf", "sed", "awk", "git", "cd",
    "true", "false", ":", "sort", "uniq", "cut", "tr", "diff", "stat", "file", "which", "test", "[", "[[", "sleep",
    "tree", "read", "basename", "dirname", "realpath", "readlink", "du", "tac", "seq", "comm", "paste", "column",
}  # fmt: skip
CHECK = {"cat", "head", "tail", "nl", "sed", "grep", "git", "cd"}
GIT_READ = {
    "status", "diff", "log", "show", "grep", "ls-files", "rev-parse", "blame", "rev-list", "cat-file", "ls-tree",
    "describe", "shortlog", "merge-base", "for-each-ref", "name-rev", "check-ignore", "whatchanged", "count-objects",
}  # fmt: skip
GIT_LISTING = {  # subcommands that only list when given only these options
    "branch": {"-a", "-r", "-v", "-vv", "-l", "--all", "--remotes", "--list", "--show-current", "--no-color"},
    "tag": {"-l", "--list", "-n"},
    "remote": {"-v", "--verbose"},
    "stash": {"list"},
}
_KEYWORDS = {"do", "then", "else", "elif", "if", "while", "until", "!", "time", "{"}  # a command follows them
_CLOSERS = {"done", "fi", "esac", "}"}
_COMPOUND = _KEYWORDS | _CLOSERS | {"for", "case", "select"}
TESTS = re.compile(  # a command that only runs tests or builds (its writes, such as caches, are not replayed)
    r"([A-Za-z_]\w*=\S* )*((timeout|env) \S+ )?(\S*python\S* -m (pytest|unittest)|pytest|py\.test|tox|nox|\S*runtests\.py|go (test|vet|build)|"
    r"cargo (test|check|build)|(npm|yarn|pnpm)( run)? [\w:.-]*test[\w:.-]*|(npx |yarn |pnpm )?(jest|vitest|mocha)|"
    r"\S*mvnw?( \S+)* (test|verify)|\S*gradlew?( \S+)*[ :](test|check)|ctest|\S*phpunit|(bundle exec )?rspec)\b"
)
_TEST_WRITES = re.compile(  # options, goals and settings that make a test or build command rewrite files: snapshots,
    # golden files, formatting
    r"(?:^|\s)(?:-u|-{1,2}update[\w-]*|--snapshot-update|--force-regen|--regen-all|--bless|--inline-snapshot=\S+)"
    r"(?=[\s=]|$)|spotless(?::apply|Apply)|(?:^|\s)(?:\w*(?:UPDATE|BLESS|OVERWRITE|REGEN)\w*|TRYBUILD)="
)
_QUOTE = r"\\.|\$'(?:[^'\\]|\\.)*'|'[^']*'|\"(?:[^\"\\]|\\.)*\""  # an escaped character, or quoted text
_COMMENT = re.compile(_QUOTE + r"|(?<![^\s;&|(])(?<!\\\s)#[^\n]*")  # quoted text, or a comment
_QUOTED = re.compile(_QUOTE)
_REDIRECT = re.compile(r"(?:\d+|&)?>>?\|?\s*(&-|&\d+|\S+)?")  # on the command with quoted text blanked
_HARMLESS_TARGETS = {"/dev/null", "/dev/stdout", "/dev/stderr"}
_FIND_WRITES = {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}
_SED_WRITE = re.compile(r"(?:^|[;{}\n/0-9$!])\s*[wW]\s+\S")  # a `w file` command or `s///w file` flag
_SED_EXEC = re.compile(r"(?:^|[;{}\n/0-9$!])\s*e(?:$|[\s;}])")  # an `e` command (runs a shell command), `s///e`
_SED_FLAGS = re.compile(  # an `s` command whose flags hold `e` or `w`: `s/a/b/ge`, `s|a|b|gw out`
    r"(?:^|[;{}\n!0-9$/])\s*s([^\w\s\\])(?:\\.|(?!\1).)*\1(?:\\.|(?!\1).)*\1[0-9gpPiImM]*[ewW]", re.S
)
_CODEX_REFUSED = ("failed to parse function arguments", "exec_command failed: CreateProcess")  # before it ran
_CC_EXIT = re.compile(r"Exit code (-?\d+)(?:\n|$)")
_CODEX_EXIT = re.compile(r"^(?:Process exited with code|Exit code:) (-?\d+)$", re.M)
_CODEX_RUNNING = re.compile(r"^Process running with session ID (\d+)$", re.M)
_PI_STATUS = re.compile(
    r"(?:^|\n\n)(?:Command exited with code (-?\d+)|(Command timed out after \S+ seconds|Command aborted))\s*$"
)
_OC_TIMEOUT = re.compile(r"<shell_metadata>\s*\w+ tool terminated command after exceeding timeout")
_TOOL_SUCCESS = {  # the start of what each harness's file tools print on success (Claude Code: no <tool_use_error>)
    ("opencode", "edit"): "Edit applied successfully.",
    ("opencode", "write"): "Wrote file successfully.",
    ("kilocode", "edit"): "Edit applied successfully.",
    ("kilocode", "write"): "Wrote file successfully.",
    ("pi", "edit"): "Successfully replaced ",
    ("pi", "write"): "Successfully wrote ",
}


@dataclass
class RecordedCall:
    name: str
    arguments: str
    output: str | None = None  # None: the history has no output for the call
    problem: str | None = None  # why replay cannot run it (an item type or argument shape it does not handle)


@dataclass
class ReplayResult:
    ok: bool = True
    n_calls: int = 0
    n_replayed: int = 0
    n_checks: int = 0
    n_mismatch: int = 0
    first_mismatch: dict[str, Any] | None = None
    seconds: float = 0.0
    mismatches: list[dict[str, Any]] = field(default_factory=list)  # all; recorded/replayed text on the first 5
    steps: list[tuple[int, str, float]] = field(default_factory=list)  # (call index, "run" | "check" | "cd", seconds)

    def add(self, index: int, call: RecordedCall, kind: str, replayed: str = "") -> None:
        item: dict[str, Any] = {"index": index, "name": call.name, "kind": kind}
        if len(self.mismatches) < 5:
            item |= {"args": call.arguments[:300], "recorded": (call.output or "")[:400], "replayed": replayed[:400]}
        self.n_mismatch, self.first_mismatch = self.n_mismatch + 1, self.first_mismatch or item
        self.mismatches.append(item)


def calls_from_items(items: list[Any]) -> list[RecordedCall]:
    """A's calls in order with their recorded outputs, from Responses items or Chat Completions messages. A call that
    replay cannot run (another item type, arguments that are not a string) carries its ``problem``."""
    outputs: dict[Any, str] = {}
    order: list[tuple[Any, str, str, str | None]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        calls = (
            [item]
            if kind == "function_call"
            else item.get("tool_calls")
            if isinstance(item.get("tool_calls"), list)
            else []
        )
        for call in calls:
            fn = call.get("function", call) if isinstance(call, dict) else None
            if not isinstance(fn, dict):
                order.append((None, "", "", "bad_item"))
                continue
            arguments = fn.get("arguments")
            arguments = json.dumps(arguments) if isinstance(arguments, dict) else arguments
            problem = None if isinstance(arguments, str) or arguments is None else "bad_arguments"
            name = fn.get("name") if isinstance(fn.get("name"), str) else ""
            order.append(
                (call.get("call_id") or call.get("id"), name, arguments if isinstance(arguments, str) else "", problem)
            )
        if (
            isinstance(kind, str) and kind.endswith("_call") and kind != "function_call"
        ):  # custom_tool_call, shell_call...
            name = item.get("name") if isinstance(item.get("name"), str) else kind
            order.append((item.get("call_id") or item.get("id"), name, "{}", "unsupported_item"))
        if (isinstance(kind, str) and kind.endswith("_call_output")) or item.get("role") == "tool":
            out = item.get("output", item.get("content"))
            parts = out if isinstance(out, list) else [out]
            text = "".join(p.get("text", "") if isinstance(p, dict) else str(p or "") for p in parts)
            outputs[item.get("call_id") or item.get("tool_call_id")] = text
    return [RecordedCall(name, args or "{}", outputs.get(cid), problem) for cid, name, args, problem in order]


def _split(cmd: str) -> list[tuple[str, list[str]]] | None:
    """(the operator before it, its words) for each part of a shell list or pipeline, without comments; None when the
    text does not parse."""
    cmd = _COMMENT.sub(lambda m: "" if m.group().startswith("#") else m.group(), cmd)
    cmd = re.sub(r"\d*>&\d|&?\d*>\s*/dev/null", " ", cmd).replace("\n", ";")
    parts: list[tuple[str, list[str]]] = [("", [])]
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|")
        lex.whitespace_split, lex.commenters = True, ""
        for token in lex:
            if token and set(token) <= set(";&|"):
                parts.append((token, []))
            else:
                parts[-1][1].append(token)
    except ValueError:
        return None
    return parts


def _segments(cmd: str) -> list[list[str]] | None:
    """The words of each simple command of a shell list or pipeline, without the compound-command keywords around it
    (``for ... in ...; do cmd; done`` gives ``cmd``); None when the text does not parse."""
    parts = _split(cmd)
    if parts is None:
        return None
    commands = []
    for _, words in parts:
        if words:  # a subshell's parentheses
            words = [w for w in [words[0].lstrip("("), *words[1:-1], words[-1].rstrip(")")][: len(words)] if w]
        while words and words[0] in _KEYWORDS:
            words = words[1:]
        if words and words[0] != "for" and words[0] not in _CLOSERS:  # `for X in ...` is a header; a closer's
            commands.append(words)  # redirect is in the command text, which _writes reads
    return commands


def _segment_writes(words: list[str]) -> bool:
    """Whether a read-only command's own options make it write a file."""
    program, args = words[0], words[1:]
    if program == "sed":  # in place, a script file, or a script that writes a file or runs a command
        return any(
            re.match(r"-[a-zA-Z]*[if]|--in-place|--file", w) or _SED_WRITE.search(w) or _SED_EXEC.search(w)
            or _SED_FLAGS.search(w) for w in args
        )  # fmt: skip
    if program == "awk":
        return any(w in ("-i", "-f") or w.startswith("--file") or re.search(r">|\||system\s*\(", w) for w in args)
    if program == "rg":  # a preprocessor runs a command per file
        return any(w.startswith("--pre") for w in args)
    if program == "find":
        return any(w in _FIND_WRITES for w in args)
    if program == "sort":
        return any(re.match(r"-[a-zA-Z]*o|--output", w) for w in args)
    if program == "uniq":
        return len([w for w in args if not w.startswith("-")]) >= 2  # uniq INPUT OUTPUT
    if program == "tree":
        return any(w == "-o" or w.startswith("-o") for w in args)
    if program == "git":
        rest = list(args)
        while rest and rest[0].startswith("-"):  # git's own options; -C and -c take a value
            rest = rest[2:] if rest[0] in ("-C", "-c") else rest[1:]
        sub, options = (rest[0], rest[1:]) if rest else ("", [])
        if any(w.startswith("--output") for w in options):
            return True
        if sub in GIT_LISTING:  # `git stash` alone stashes; the others alone list
            return not set(options) <= GIT_LISTING[sub] or (sub == "stash" and not options)
        return sub not in GIT_READ
    return False


def _writes(cmd: str, segments: list[list[str]]) -> bool:
    unquoted = _QUOTED.sub("''", cmd)
    if re.search(r"\$\(|`|<\(", cmd) or re.search(r"\btee\b", unquoted) or "<<" in unquoted:
        return True
    for match in _REDIRECT.finditer(unquoted):
        target = match.group(1)
        if not target or (not target.startswith("&") and target not in _HARMLESS_TARGETS):
            return True
    return any(_segment_writes(words) for words in segments)


def _only(cmd: str, words: set[str], also: re.Pattern | None = None) -> bool:
    """Every command of the shell list/pipeline starts with one of ``words`` (or matches ``also``); no file writes."""
    segments = _segments(cmd)
    if not cmd.strip() or segments is None:
        return False
    kept = [s for s in segments if not (also and also.match(" ".join(s)))]
    return all(s[0] in words for s in kept) and not _writes(cmd, kept)


def _command_words(words: list[str]) -> list[str]:
    """A part's words from its command on, without the compound-command keywords before it."""
    while words and words[0] in _KEYWORDS:
        words = words[1:]
    return words


def _list_end(parts: list[tuple[str, list[str]]], index: int) -> str:
    """The operator that ends the and-or list of part ``index``: ``;``, ``&`` (the list ran in the background) or
    ``""`` (the end of the command)."""
    return next((op for op, _ in parts[index + 1 :] if op in (";", "&")), "")


def _cd_command(cmd: str, ok: bool = False) -> str | None:
    """The ``cd`` commands of a shell list, joined, to keep the shell's directory when the rest is skipped. None when
    there are none (a ``cd`` inside a subshell does not last). ``""`` when a ``cd`` may not have run or may not last:
    next to a subshell or a command substitution, inside a compound command, after another command's ``&&`` or after
    ``||``, in a pipeline or in a list that ran in the background. Where A's shell ended is then not known. ``ok``:
    A's command exited 0, so if its last list is joined only by ``&&``, every part of that list ran."""
    parts = _split(cmd) or []
    if not any(_command_words(words)[:1] == ["cd"] for _, words in parts):
        return None
    if "(" in _COMMENT.sub("", cmd) or any(words[:1] and words[0] in _COMPOUND for _, words in parts):
        return ""
    last = max(index for index, (op, _) in enumerate(parts) if op in ("", ";", "&"))
    sure = ok and all(op == "&&" for op, _ in parts[last + 1 :])
    cds, before_ok = [], True  # before_ok: the part before ran and succeeded, so a part after `&&` runs
    for index, (op, words) in enumerate(parts):
        runs = op in ("", ";", "&") or (op == "&&" and before_ok)
        if words[:1] == ["cd"]:
            after = parts[index + 1][0] if index + 1 < len(parts) else ""
            if not runs or after in ("|", "|&") or _list_end(parts, index) == "&":
                return ""
            cds.append(" ".join(shlex.quote(w) for w in words))
        # a replayed `cd` that fails stops the `&&` chain of replayed cds, so a `cd` counts as succeeded
        before_ok = runs and (words[:1] == ["cd"] or (sure and index >= last))
    return " && ".join(cds) or None


def _norm(text: str) -> str:
    text = text.split("\nOutput:\n", 1)[1] if "\nOutput:\n" in text[:400] else text  # Codex frame
    try:
        text = json.loads(text).get("output", text)  # mini-SWE / Hermes JSON
    except (ValueError, AttributeError):
        pass
    text = re.sub(  # Claude Code's notes, and this module's own note for a shell directory reset
        r"(?s)<system-reminder>.*?</system-reminder>|\n?Shell cwd was reset to \S+|\n?\[shell directory reset to \S+\]",
        "",
        str(text),
    )
    lines = (re.sub(r"^\s*\d+(?:\t|: |→)", "", line).rstrip() for line in text.splitlines())
    drop = r"</?(path|type|content)>|\(End of file|\((Bash completed with )?no output\)$|Warning: truncated output|Total output lines"
    return "\n".join(line for line in lines if line and not re.match(drop, line))


def _same(recorded: str, replayed: str) -> bool:
    a, b = _norm(recorded), _norm(replayed)
    if a == b or (bool(a and b) and (a in b or b in a)) or (len(a) > 400 and a[:200] in b and a[-200:] in b):
        return True
    return sorted(a.splitlines()) == sorted(b.splitlines())  # same lines, other order (grep -R, find)


def _code(code: int) -> str:
    return "ok" if code == 0 else "fail"


def shell_status(profile: str, output: str | None) -> str | None:
    """What A's recorded output of a shell call says: ``ok``, ``fail``, ``timeout`` (the command did not finish),
    ``running`` (Codex: still running when the call returned), ``refused`` (the harness ran nothing: its own argument
    or setup error) or None (the text does not say)."""
    if output is None:
        return None
    if profile == "claude_code":
        if output.lstrip().startswith("<tool_use_error>"):
            return "refused"
        if output.startswith("Command running in background with ID"):
            return "running"
        match = _CC_EXIT.match(output)
        if match and match.group(1) == "143" and output[match.end() :].startswith("Command timed out after"):
            return "timeout"
        return _code(int(match.group(1))) if match else "ok"
    if profile == "codex":
        if output.startswith(_CODEX_REFUSED):
            return "refused"
        if output and not output.startswith(("Chunk ID:", "Wall time:")):
            return "fail"  # Codex's own error after the command may have started (an abort, a sandbox denial)
        header = output.split("\nOutput:\n", 1)[0]
        match = _CODEX_EXIT.search(header)
        return _code(int(match.group(1))) if match else "running" if _CODEX_RUNNING.search(header) else None
    if profile in ("opencode", "kilocode"):
        if _OC_TIMEOUT.search(output[-600:]):
            return "timeout"
        return "refused" if output.startswith("The bash tool was called with invalid arguments") else None
    if profile == "pi":
        match = _PI_STATUS.search(output[-200:])
        return "ok" if match is None else "timeout" if match.group(2) else _code(int(match.group(1)))
    try:
        data = json.loads(output)
    except ValueError:
        return "refused" if output.startswith("Tool call error") else None
    if not isinstance(data, dict):
        return None
    if profile == "mini_swe":
        code = data.get("returncode")
        return None if not isinstance(code, int) else "timeout" if code == -1 else _code(code)
    if profile == "hermes":
        code, text = data.get("exit_code"), str(data.get("output") or "")
        if not isinstance(code, int) or data.get("error"):
            return "refused"  # bad arguments, a working directory that is gone
        if (code == 124 and "[Command timed out after" in text) or (code == 130 and "[Command interrupted]" in text):
            return "timeout"
        return _code(code)
    return None


def tool_status(profile: str, name: str, output: str | None, *, patch: bool = False) -> str | None:
    """``ok`` / ``fail`` of a recorded file-tool call, from the harness's success or error text; None if unknown."""
    if output is None:
        return None
    if patch:
        return "ok" if "Success. Updated the following files" in output else "fail"
    if profile == "claude_code":
        failed = output.lstrip().startswith(("<tool_use_error>", "File does not exist"))
        return "fail" if failed else "ok"
    success = _TOOL_SUCCESS.get((profile, name))
    return None if success is None else "ok" if output.startswith(success) else "fail"


def _json_object(arguments: str) -> dict[str, Any] | None:
    try:
        args = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        return None
    return args if isinstance(args, dict) else None


def _unknown_reply(profile: HarnessProfile, name: str, output: str | None) -> bool:
    """A's harness answered the call as an unknown tool, so it ran nothing."""
    reply = profile.unknown_tool(name, [])
    head = reply[: reply.index(name) + len(name)] if name and name in reply else reply
    return bool(output) and head in (output or "")


def _codex_sessions(calls: list[RecordedCall]) -> tuple[dict[int, int | None], set[int], dict[int, int]]:
    """Codex commands still running when exec_command returned: the exit code a later write_stdin reported (None if
    none did), the commands that write_stdin sent input to, and the call at which each command was seen to end."""
    owner, final, fed, ended = {}, {}, set(), {}
    for index, call in enumerate(calls):
        header = (call.output or "").split("\nOutput:\n", 1)[0]
        args = _json_object(call.arguments) or {}
        if call.name == "exec_command" and (running := _CODEX_RUNNING.search(header)):
            owner[running.group(1)], final[index] = index, None
        elif call.name == "write_stdin" and str(args.get("session_id")) in owner:
            started = owner[str(args.get("session_id"))]
            if args.get("chars"):
                fed.add(started)
            if exited := _CODEX_EXIT.search(header):
                final[started], ended[started] = int(exited.group(1)), index
    return final, fed, ended


async def replay(
    ops: SandboxOps, profile_a: str, a_calls: list[RecordedCall] | list[dict[str, Any]], workdir: str, *,
    timeout_s: float = 300.0, checks: bool = True, skip_tests: bool = False,
) -> ReplayResult:  # fmt: skip
    """Replay ``a_calls`` (RecordedCall list, or A's Responses items / chat messages) in ``workdir``; see module doc.
    Never raises for the history's content: what replay cannot reproduce is a mismatch."""
    calls = a_calls if all(isinstance(c, RecordedCall) for c in a_calls) else calls_from_items(a_calls)
    started, result = time.monotonic(), ReplayResult(n_calls=len(calls))
    if profile_a not in PROFILES:
        result.add(-1, RecordedCall(profile_a, "{}", None), "unknown_profile")
        result.ok = False
        return result
    profile, (shell_name, shell_arg) = PROFILES[profile_a], SHELL[profile_a]
    ws = Workspace(ops, workdir, command_timeout_s=timeout_s)
    offered = sorted({c.name for c in calls})
    final, fed, ended = _codex_sessions(calls) if profile_a == "codex" else ({}, set(), {})
    running: dict[int, int] = {}  # replayed Codex commands A's history saw end only at a later call: start -> end
    changed, dirty = None, False
    for index, call in enumerate(calls):
        args = _json_object(call.arguments)
        if call.problem or args is None:
            result.add(index, call, call.problem or "bad_arguments")
            continue
        name = call.name
        known = name in profile.handlers or name in NO_STATE[profile_a]
        if not known and _unknown_reply(profile, name, call.output):
            continue  # A's harness ran nothing
        cmd = args.get(shell_arg) if name == shell_name else None
        if name == shell_name and not isinstance(cmd, str):
            result.add(index, call, "bad_arguments")
            continue
        patch = name == "exec_command" and cmd is not None and _heredoc_patch(cmd) is not None  # what Codex intercepts
        shell = cmd is not None and not patch
        path = next((args[k] for k in ("file_path", "filePath", "path") if isinstance(args.get(k), str)), "")
        read = checks and (name in ("Read", "read") or (shell and _only(cmd, CHECK)))
        if dirty and read:  # the files changed so far, from git, refreshed once per run of changing calls
            out = await ws.shell("git status --porcelain --untracked-files=all", timeout_s=60)
            changed, dirty = {ws.path(ln[3:].split(" -> ")[-1]) for ln in out.stdout.splitlines()}, False
        check = bool(changed and read) and (
            ws.path(path) in changed if not shell else
            bool(re.search(r"\bgit diff\b", cmd)) or any(posixpath.basename(p) in cmd for p in changed)
        )  # fmt: skip
        want = (
            shell_status(profile_a, call.output) if shell else tool_status(profile_a, name, call.output, patch=patch)
        )
        cd_only = None
        if shell:
            if want == "refused":
                continue  # A's harness ran nothing
            effect = "read" if _only(cmd, READ_ONLY) else "write"
            if effect == "write" and TESTS.search(cmd) and _only(cmd, READ_ONLY, TESTS):
                effect = "write" if _TEST_WRITES.search(cmd) else "test"
            quiet = effect == "read" or (skip_tests and effect == "test")
            if quiet and profile_a in KEEPS_CWD and not args.get("workdir"):
                cd_only = _cd_command(cmd, ok=want == "ok")
                if cd_only == "" and not check:
                    result.add(index, call, "conditional_cd")
                    continue
            if not quiet and (args.get("run_in_background") or args.get("background")):
                result.add(index, call, "background")
                continue
            if not quiet and want == "running":  # Codex: the command was still running when exec_command returned
                kind = "interactive" if index in fed else "unfinished" if final.get(index) is None else None
                if kind:  # input A typed, or a run whose end A never saw
                    result.add(index, call, kind)
                    continue
                want, running[index] = _code(final[index]), ended[index]
            if not quiet and want == "timeout":  # A's command was cut off: what it left is not known
                result.add(index, call, "timeout")
                continue
        else:
            quiet = name in NO_STATE[profile_a] or name == "write_stdin"  # every replayed command ran to the end
            quiet |= name in ("process", "process_manage") and args.get("action") in PROCESS_READS
        if quiet and not check and not cd_only:
            continue
        if not quiet and any(start < index < end for start, end in running.items()):
            result.add(index, call, "overlapping")  # A ran it while an earlier command was still running
            continue
        run_args = dict(args)
        if shell and quiet and not check:
            run_args[shell_arg] = cd_only
        if shell and profile_a in TIMEOUT_ARG:
            key, per_second = TIMEOUT_ARG[profile_a]
            run_args[key] = timeout_s * per_second
        ws.last_exec, crashed = None, False
        step_started = time.monotonic()
        try:
            run = profile.call(ws, name, json.dumps(run_args), offered)
            text, status = await asyncio.wait_for(run, timeout_s + 60)
        except Exception as error:  # noqa: BLE001 - a sandbox failure fails this replay, reported per call
            text, status, crashed = f"{type(error).__name__}: {error}", "error", True
        step = "check" if check else "cd" if quiet else "run"
        result.steps.append((index, step, round(time.monotonic() - step_started, 2)))
        result.n_replayed, result.n_checks = result.n_replayed + (step == "run"), result.n_checks + check
        dirty |= step == "run"
        if shell:
            last = ws.last_exec
            got = "ok" if last is not None and last.return_code == 0 and last.error_type is None else "fail"
        else:
            got = "ok" if status == "ok" else "fail"
        if status in ("unsupported", "unknown_tool"):
            result.add(index, call, "unsupported", text)
        elif crashed or (shell and (last is None or last.return_code is None or last.error_type is not None)):
            result.add(index, call, "replay_error", text)  # timed out or no exit status: what it changed is unknown
        elif check:
            if not _same(call.output or "", text):
                result.add(index, call, "check", text)
        elif step == "cd":
            if got != "ok":
                result.add(index, call, "cd", text)
        elif want is not None and want != got:
            result.add(index, call, "status", text)
        elif want is None and got == "fail" and not (_norm(text) and _same(call.output or "", text)):
            result.add(index, call, "status_unknown", text)  # failed, and A's harness did not say it had
    result.ok, result.seconds = result.n_mismatch == 0, round(time.monotonic() - started, 2)
    return result
