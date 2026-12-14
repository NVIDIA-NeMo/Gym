# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay harness A's recorded tool calls into a fresh task sandbox, so a teacher prefix can end after A's edits.

``replay(ops, profile_a, a_calls, workdir)`` runs A's calls in order through A's own executor
(``harness_tools.PROFILES``) over any ``SandboxOps``. Calls that cannot change state (reads, plans, read-only shell
pipelines) are skipped; with ``skip_tests`` so are shell commands that only run tests or builds. Fidelity: each
replayed call must succeed or fail as A's recorded output did (exit code, edit applied or not), and, with ``checks``,
A's later reads of files changed so far (Read/read, or cat/sed/head/tail/nl/grep/git diff) run again and must give
A's recorded text once line-number prefixes and harness wrappers are removed. The policy still sees A's recorded
outputs; replay outputs are only compared. The wrappers are the harness text ``harness_tools.py`` imitates (sources in
its header).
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

from resources_servers.swe_toolswap.harness_tools import PROFILES, ExecOutcome, SandboxOps, Workspace, _heredoc_patch


SHELL_ARG = {"Bash": "command", "bash": "command", "exec_command": "cmd", "terminal": "command"}
NO_STATE = {"Read", "read", "Glob", "glob", "Grep", "grep", "update_plan", "todowrite"}
READ_ONLY = {
    "cat",
    "head",
    "tail",
    "nl",
    "wc",
    "ls",
    "pwd",
    "grep",
    "rg",
    "find",
    "echo",
    "printf",
    "sed",
    "awk",
    "git",
    "cd",
    "true",
    "sort",
    "uniq",
    "cut",
    "tr",
    "diff",
    "stat",
    "file",
    "which",
    "test",
    "[",
    "sleep",
    "tree",
}
CHECK = {"cat", "head", "tail", "nl", "sed", "grep", "git", "cd"}
GIT_READ = {"status", "diff", "log", "show", "grep", "ls-files", "rev-parse", "blame"}
TESTS = re.compile(r"(timeout \S+ )?(\S*python\S* -m (pytest|unittest)|pytest|py\.test|tox|nox|\S*runtests\.py|"
                   r"go (test|vet|build)|cargo (test|check|build)|(npm|yarn|pnpm) (test|run test)|mvn test|gradle test)\b")  # fmt: skip
_WRITES = re.compile(
    r"(?<![0-9&])>(?!&|\s*/dev/null)|<<|\btee\b|-delete|-exec|\bsed\b[^|;&]*\s-i|--in-place"
)  # unquoted
_QUOTED = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"")
_CODE = re.compile(r'(?:^Exit code:? |exited with code |"returncode": |"exit_code": )(-?\d+)', re.M)
_ERROR = re.compile(
    r"<tool_use_error>|^Error|Could not find|not found|No match|[Mm]ultiple matches|matches \d+ times|Failed to|must be unique"
)


@dataclass
class RecordedCall:
    name: str
    arguments: str
    output: str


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
    steps: list[tuple[int, str, float]] = field(default_factory=list)  # (call index, "run" | "check", seconds)


def calls_from_items(items: list[dict[str, Any]]) -> list[RecordedCall]:
    """A's calls in order with their recorded outputs, from Responses items or Chat Completions messages."""
    outputs, order = {}, []
    for it in items:
        for c in it.get("tool_calls") or ([it] if it.get("type") == "function_call" else []):
            fn = c.get("function", c)
            order.append((c.get("call_id") or c.get("id"), fn.get("name", ""), fn.get("arguments") or "{}"))
        if it.get("type") == "function_call_output" or it.get("role") == "tool":
            out = it.get("output", it.get("content"))
            parts = out if isinstance(out, list) else [out]
            text = "".join(p.get("text", "") if isinstance(p, dict) else str(p or "") for p in parts)
            outputs[it.get("call_id") or it.get("tool_call_id")] = text
    return [RecordedCall(name, args, outputs.get(cid, "")) for cid, name, args in order]


def _only(cmd: str, words: set[str], also: re.Pattern | None = None) -> bool:
    """Every command of the shell list/pipeline starts with one of ``words`` (or matches ``also``); no file writes."""
    cmd = re.sub(r"\d*>&\d|&?\d*>\s*/dev/null", " ", cmd).replace("\n", ";")
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|")
        lex.whitespace_split = True
        segments = [s.split() for s in " ".join("\n" if set(t) <= set(";&|") else t for t in lex).split("\n")]
    except ValueError:
        return False
    segments = [s for s in segments if s and not (also and also.match(" ".join(s)))]
    git_ok = all(s[0] != "git" or next((w for w in s[1:] if w[0] != "-"), "") in GIT_READ for s in segments)
    writes = _WRITES.search(_QUOTED.sub("''", cmd)) or re.search(r"\$\(|`", cmd)
    return bool(cmd.strip()) and not writes and git_ok and all(s[0] in words for s in segments)


def _norm(text: str) -> str:
    text = text.split("\nOutput:\n", 1)[1] if "\nOutput:\n" in text[:400] else text  # Codex frame
    try:
        text = json.loads(text).get("output", text)  # mini-SWE / Hermes JSON
    except (ValueError, AttributeError):
        pass
    text = re.sub(r"(?s)<system-reminder>.*?</system-reminder>|\n?Shell cwd was reset to \S+", "", str(text))
    lines = (re.sub(r"^\s*\d+(?:\t|: |→)", "", line).rstrip() for line in text.splitlines())
    drop = r"</?(path|type|content)>|\(End of file|\((Bash completed with )?no output\)$|Warning: truncated output|Total output lines"
    return "\n".join(line for line in lines if line and not re.match(drop, line))


def _same(recorded: str, replayed: str) -> bool:
    a, b = _norm(recorded), _norm(replayed)
    if a == b or (bool(a and b) and (a in b or b in a)) or (len(a) > 400 and a[:200] in b and a[-200:] in b):
        return True
    return sorted(a.splitlines()) == sorted(b.splitlines())  # same lines, other order (grep -R, find)


def _outcome(text: str, status: str, shell: bool) -> str | None:
    """ok / fail from an exit code in the text, else (non-shell tools) from error wording; None when unknown."""
    code = _CODE.search(text[:400]) or _CODE.search(text[-400:])
    if status != "ok" or code:
        return "ok" if status == "ok" and code.group(1) == "0" else "fail"
    return None if shell else ("fail" if _ERROR.search(text[:300]) else "ok")


class _CwdWorkspace(Workspace):
    """Claude Code keeps the shell's directory between Bash calls while it stays inside the project."""

    cwd: str | None = None

    async def shell(self, command: str, *, cwd: str | None = None, timeout_s: float | None = None) -> ExecOutcome:
        mark = "\n__REPLAY_CWD__"
        out = await super().shell(f"{command}\n__rc=$?\nprintf '{mark}%s' \"$PWD\"\nexit $__rc", cwd=cwd or self.cwd,
                                  timeout_s=timeout_s)  # fmt: skip
        stdout, found, new = out.stdout.rpartition(mark)
        if found:
            self.cwd = new if (new + "/").startswith(self.workdir.rstrip("/") + "/") else None
        return ExecOutcome(stdout if found else out.stdout, out.stderr, out.return_code, out.error_type)


async def replay(
    ops: SandboxOps, profile_a: str, a_calls: list[RecordedCall] | list[dict[str, Any]], workdir: str, *,
    timeout_s: float = 300.0, checks: bool = True, skip_tests: bool = False,
) -> ReplayResult:  # fmt: skip
    """Replay ``a_calls`` (RecordedCall list, or A's Responses items / chat messages) in ``workdir``; see module doc."""
    calls = a_calls if all(isinstance(c, RecordedCall) for c in a_calls) else calls_from_items(a_calls)
    started, changed, dirty = time.monotonic(), None, False
    ws = (_CwdWorkspace if profile_a == "claude_code" else Workspace)(ops, workdir, command_timeout_s=timeout_s)
    offered, result = sorted({c.name for c in calls}), ReplayResult(n_calls=len(calls))
    for index, call in enumerate(calls):
        args = json.loads(call.arguments or "{}")
        cmd = args.get(SHELL_ARG.get(call.name, "")) or ""
        path = next((args[k] for k in ("file_path", "filePath", "path") if isinstance(args.get(k), str)), "")
        patch = call.name == "exec_command" and _heredoc_patch(cmd) is not None  # what Codex intercepts
        read = checks and (call.name in ("Read", "read") or _only(cmd, CHECK))
        if dirty and read:  # the files changed so far, from git, refreshed once per run of changing calls
            out = await Workspace.shell(ws, "git status --porcelain --untracked-files=all", timeout_s=60)
            changed, dirty = {ws.path(ln[3:].split(" -> ")[-1]) for ln in out.stdout.splitlines()}, False
        check = bool(changed and read) and (
            ws.path(path) in changed if not cmd else
            bool(re.search(r"\bgit diff\b", cmd)) or any(posixpath.basename(p) in cmd for p in changed)
        )  # fmt: skip
        quiet = call.name in NO_STATE or _only(cmd, READ_ONLY) and not (profile_a == "claude_code" and "cd " in cmd)
        quiet |= skip_tests and bool(TESTS.search(cmd)) and _only(cmd, READ_ONLY, TESTS)
        quiet |= call.name == "write_stdin"  # every replayed command ran to the end: no session to write to
        quiet |= args.get("action") in ("poll", "log", "wait")
        if quiet and not check:
            continue
        if call.name == "exec_command":
            args["yield_time_ms"] = timeout_s * 1000  # run to completion, not to Codex's yield time
        step_started = time.monotonic()
        try:
            run = PROFILES[profile_a].call(ws, call.name, json.dumps(args), offered)
            text, status = await asyncio.wait_for(run, timeout_s + 60)
        except Exception as error:  # noqa: BLE001 - a sandbox failure fails this replay, reported per call
            text, status = f"{type(error).__name__}: {error}", "error"
        result.steps.append((index, "check" if check else "run", round(time.monotonic() - step_started, 2)))
        result.n_replayed, result.n_checks = result.n_replayed + (not quiet), result.n_checks + check
        shell = bool(cmd) and not patch
        want, got = _outcome(call.output, "ok", shell), _outcome(text, status, shell)
        problem = "unsupported" if status == "unsupported" else "check" if check and not _same(call.output, text) else (
            "status" if not check and want and got and want != got else None
        )  # fmt: skip
        dirty |= not quiet
        if problem:
            item = {"index": index, "name": call.name, "kind": problem}
            if len(result.mismatches) < 5:
                item |= {"args": call.arguments[:300], "recorded": call.output[:400], "replayed": text[:400]}
            result.n_mismatch, result.first_mismatch = result.n_mismatch + 1, result.first_mismatch or item
            result.mismatches.append(item)
    result.ok, result.seconds = result.n_mismatch == 0, round(time.monotonic() - started, 2)
    return result
