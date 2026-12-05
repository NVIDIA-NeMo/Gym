# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NOOA ShellTools whose shell and file operations run in a per-task OpenSandbox.

``SandboxBashSession`` implements the packaged ``BashSession`` interface used by
``ShellTools`` (start/run/run_with_timeout_flag/run_stream/reset/close/cwd).
Plain sandbox exec is stateless, so each call runs through a small bash runner
that restores and saves cwd and exported environment in a state directory.
``SandboxShellTools`` keeps the packaged result types and messages but reads
and writes files through the sandbox files API. ``SyncedGpuShell`` copies task
files to shared storage before every GPU request and back afterwards.

There is no
``create_task_shell`` (the sandbox is reached through the broker, ``osb_client.py``);
``SyncedGpuShell`` passes extra arguments to the Gym ``RemoteGpuShell``.
"""

from __future__ import annotations

import asyncio
import base64
import errno
import io
import json
import locale
import logging
import os
import secrets
import shlex
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

from nooa.agentdoc import hidden, spec
from nooa.tools.shell_tools import (
    _SAFE_TAIL_PIPE,
    _XARGS_GREP,
    FileWrite,
    Match,
    ShellResult,
    ShellTools,
)
from remote_gpu_shell import RemoteGpuShell
from sandbox_lifecycle import SandboxFatal, SandboxLost, TaskSandbox, file_missing
from sandbox_sync import SandboxSync


logger = logging.getLogger("nooa_bench.sandbox")

MAX_OUTPUT_CHARS = 30_000  # same as the packaged BashSession
INLINE_COMMAND_LIMIT = 90_000  # bash -c argv must stay below ~128 KiB

# Tested state wrapper: restore env/cwd, run the command file, save env/cwd on exit.
_RUNNER = r"""__st_dir="$1"; __st_tag="$2"; shift 2; set --
__st_save() {
  __st_rc=$?
  { pwd -P 2>/dev/null || echo "$PWD"; } > "$__st_dir/cwd.n" && mv -f "$__st_dir/cwd.n" "$__st_dir/cwd"
  export -p > "$__st_dir/env.n" && mv -f "$__st_dir/env.n" "$__st_dir/env"
  rm -f "$__st_dir/c.$__st_tag" "$__st_dir/i.$__st_tag"
  exit $__st_rc
}
if [ -f "$__st_dir/env" ]; then . "$__st_dir/env"; fi
cd "$(cat "$__st_dir/cwd" 2>/dev/null || echo "${HOME:-/}")" 2>/dev/null || { echo "[shell] previous cwd gone, using /" >&2; cd /; }
trap __st_save EXIT
if [ -f "$__st_dir/i.$__st_tag" ]; then . "$__st_dir/c.$__st_tag" < "$__st_dir/i.$__st_tag"
else . "$__st_dir/c.$__st_tag" < /dev/null; fi
"""
_RUNNER_B64 = base64.b64encode(_RUNNER.encode()).decode()


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8", "surrogateescape")).decode()


def _truncate(stdout: str, stderr: str) -> tuple[str, str]:
    if len(stdout) > MAX_OUTPUT_CHARS:
        stdout = stdout[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"
    if len(stderr) > MAX_OUTPUT_CHARS:
        stderr = stderr[:MAX_OUTPUT_CHARS] + "\n... (stderr truncated)"
    return stdout.strip(), stderr.strip()


class SandboxBashSession:
    """Persistent-looking bash session over stateless sandbox exec calls."""

    def __init__(
        self,
        cwd: str | Path = ".",
        init_command: str | None = None,
        *,
        sandbox: TaskSandbox,
    ) -> None:
        self._cwd = Path(os.path.normpath(cwd))
        self._init_command = init_command
        self._sandbox = sandbox
        self._started = False
        self._generation = 0
        self._state_dir = ""
        self._marker = f"__NOOA_CWD_{secrets.token_hex(8)}__"
        self._stale_tags: list[str] = []
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    @property
    def cwd(self) -> Path:
        return self._cwd

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        return self._lock

    async def start(self) -> None:
        if self._started:
            return
        async with self._get_lock():
            try:
                await self._initialise()
            except (SandboxLost, SandboxFatal) as exc:
                # Surfaced as a ShellResult error by the next run() instead.
                logger.warning("Sandbox shell start failed: %s", exc)

    async def _initialise(self) -> None:
        """Fresh state dir at the current cwd, then the one-time init command."""
        await self._sandbox.ensure()
        self._generation = self._sandbox.generation
        self._state_dir = f"/tmp/.nooa-shell/{secrets.token_hex(8)}"
        self._stale_tags = []
        directory = shlex.quote(self._state_dir)
        cwd = shlex.quote(str(self._cwd))
        result = await self._sandbox.exec(f"mkdir -p {directory} {cwd} && printf '%s\\n' {cwd} > {directory}/cwd", 60)
        if result.exit_code != 0:
            raise RuntimeError(f"sandbox shell state setup failed: {result.stderr[-500:]}")
        self._started = True
        if self._init_command:
            _out, err, code, _timed = await self._execute(self._init_command, 60.0)
            if code != 0:
                logger.warning("Sandbox shell init exited %s: %s", code, err[-500:])

    def _script(self, tag: str, command: str | None) -> str:
        directory = shlex.quote(self._state_dir)
        prepare = [f"mkdir -p {directory}", f"echo {_RUNNER_B64} | base64 -d > {directory}/run.sh"]
        if command is not None:
            prepare.append(f"echo {_b64(command)} | base64 -d > {directory}/c.{tag}")
        if self._stale_tags:
            stale = " ".join(f"{directory}/c.{old} {directory}/i.{old}" for old in self._stale_tags)
            prepare.append(f"rm -f {stale}")
        runner = f"bash --noprofile --norc {directory}/run.sh {directory} {tag}"
        return (
            f"{{ {' && '.join(prepare)}; }} || exit 125\n"
            f"ulimit -v {self._sandbox.settings.memory_guard_kib} 2>/dev/null\n"
            f"if [ -f {directory}/env ]; then env -i {runner}; else {runner}; fi\n"
            f"__nooa_rc=$?\n"
            f"printf '\\n%s%s\\n' {self._marker} \"$(cat {directory}/cwd 2>/dev/null)\"\n"
            f"exit $__nooa_rc\n"
        )

    async def _execute(self, command: str, timeout: float) -> tuple[str, str, int, bool]:
        tag = secrets.token_hex(6)
        inline = len(command) <= INLINE_COMMAND_LIMIT
        if not inline:
            await self._sandbox.write_bytes(f"{self._state_dir}/c.{tag}", command.encode("utf-8", "surrogateescape"))
        result = await self._sandbox.exec(self._script(tag, command if inline else None), timeout)
        self._stale_tags = []
        stdout = result.stdout
        position = stdout.rfind(self._marker)
        if position >= 0:
            candidate = stdout[position + len(self._marker) :].split("\n", 1)[0].strip()
            if candidate.startswith("/"):
                self._cwd = Path(candidate)
            stdout = stdout[:position]
        if result.timed_out:
            self._stale_tags.append(tag)
        stdout, stderr = _truncate(stdout, result.stderr)
        return stdout, stderr, (124 if result.timed_out else result.exit_code), result.timed_out

    async def run(self, command: str, timeout: float = 30.0) -> tuple[str, str, int]:
        stdout, stderr, code, _timed = await self.run_with_timeout_flag(command, timeout)
        return stdout, stderr, code

    async def run_with_timeout_flag(self, command: str, timeout: float = 30.0) -> tuple[str, str, int, bool]:
        if command.strip() == "pwd" and self._started:
            # ShellTools.run() calls this after every command; cwd is already known.
            return str(self._cwd), "", 0, False
        async with self._get_lock():
            return await self._run_unlocked(command, timeout)

    async def _run_unlocked(self, command: str, timeout: float) -> tuple[str, str, int, bool]:
        try:
            if not self._started or self._generation != self._sandbox.generation:
                await self._initialise()
            return await self._execute(command, timeout)
        except SandboxLost as exc:
            self._started = False
            return (
                "",
                f"[sandbox] the shell sandbox ended ({exc}) and was recreated from shared "
                "storage. Files changed since the last GPU call or turn checkpoint may be "
                "missing, and shell state (cwd, exports, background jobs) was reset.",
                -1,
                False,
            )
        except SandboxFatal as exc:
            return "", f"[sandbox] shell sandbox unavailable: {exc}", -1, False

    async def run_stream(self, command: str, timeout: float = 30.0) -> AsyncIterator[tuple[str, str]]:
        stdout, stderr, code, timed_out = await self.run_with_timeout_flag(command, timeout)
        if stdout:
            yield ("stdout", stdout)
        if stderr:
            yield ("stderr", stderr)
        yield ("__done__", f"{code},{1 if timed_out else 0}")

    async def reset(self) -> None:
        """Fresh shell state (env lost, cwd kept) and re-run the init command."""
        async with self._get_lock():
            self._started = False
            await self._initialise()

    async def close(self) -> None:
        """The sandbox itself is owned and released by SandboxShellTools.close()."""
        self._started = False


def _decode(data: bytes) -> str:
    # Same decoding and newline handling as the packaged Path.read_text().
    return io.TextIOWrapper(io.BytesIO(data), encoding="locale").read()


class SandboxShellTools(ShellTools):
    __doc__ = ShellTools.__doc__

    def __init__(
        self,
        cwd: str = ".",
        init_command: str | None = None,
        *,
        sandbox: TaskSandbox,
        sync: SandboxSync,
        final_sync_secs: float = 240.0,
        checkpoint_sync_secs: float = 120.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(cwd=cwd, init_command=init_command, **kwargs)
        self._sandbox = sandbox
        self._sync = sync
        self._final_sync_secs = final_sync_secs
        self._checkpoint_sync_secs = checkpoint_sync_secs
        self._session = SandboxBashSession(cwd=str(self.cwd), init_command=init_command, sandbox=sandbox)

    @property
    @hidden
    def fatal_error(self) -> str | None:
        return self._sandbox.fatal_error

    def _resolve_path(self, path: str) -> Path:
        """Lexical version of the packaged check: the file lives in the sandbox."""
        root = Path(os.path.normpath(self.cwd))
        resolved = Path(os.path.normpath(root / path))
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"path escapes ShellTools cwd: {path}") from exc
        return resolved

    async def _read_text(self, resolved: Path) -> str:
        try:
            data = await self._sandbox.read_bytes(str(resolved))
        except (SandboxLost, SandboxFatal) as exc:
            raise OSError(f"sandbox unavailable while reading {resolved}: {exc}") from None
        except Exception as exc:
            if file_missing(exc):
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(resolved)) from None
            raise OSError(f"cannot read {resolved} in sandbox: {exc}") from None
        return _decode(data)

    async def _write_text(self, resolved: Path, content: str) -> None:
        data = content.encode(locale.getpreferredencoding(False))
        try:
            await self._sandbox.write_bytes(str(resolved), data)
        except Exception as exc:
            raise OSError(f"cannot write {resolved} in sandbox: {exc}") from None

    async def read(
        self,
        path: Annotated[str, spec(description="File path (relative to cwd)")],
        lines: Annotated[
            tuple[int, int] | None,
            spec(description="(start, end) 1-indexed inclusive, or None for whole file"),
        ] = None,
    ) -> Match:
        resolved = self._resolve_path(path)
        content = await self._read_text(resolved)
        all_lines = content.splitlines(keepends=True)
        total = len(all_lines)
        if lines is not None:
            start, end = lines
            start = max(1, start)
            end = min(total, end)
            text = "".join(all_lines[start - 1 : end])
            return Match(str(path), start, end, text)
        return Match(str(path), 1, total, content)

    read.__doc__ = ShellTools.read.__doc__

    async def replace(
        self,
        target: Annotated[Any, spec(description="A Match (from read() or run().matches) or a file path string")],
        old_or_new: Annotated[
            str,
            spec(description="For Match: replacement text. For path: text to find (must be unique)"),
        ] = "",
        new: Annotated[str | None, spec(description="For path: replacement text. Leave None for Match.")] = None,
    ) -> FileWrite:
        if isinstance(target, Match):
            new_text = old_or_new
            resolved = self._resolve_path(target.path)
            content = await self._read_text(resolved)
            all_lines = content.splitlines(keepends=True)
            before = all_lines[: target.start - 1]
            after = all_lines[target.end :]
            if new_text and not new_text.endswith("\n") and after:
                new_text += "\n"
            new_content = "".join(before) + new_text + "".join(after)
            await self._write_text(resolved, new_content)
            diff = f"--- a/{target.path}\n+++ b/{target.path}\n"
            diff += f"@@ -{target.start},{target.end - target.start + 1} @@\n"
            return FileWrite(
                path=target.path,
                message=f"Edited {target.path} (replaced lines {target.start}-{target.end})",
                diff=diff,
            )
        elif isinstance(target, str):
            if new is None:
                raise ValueError(
                    "replace(path, old, new) requires 3 arguments. Did you mean replace(match, new_text)?"
                )
            old_text = old_or_new
            resolved = self._resolve_path(target)
            content = await self._read_text(resolved)
            count = content.count(old_text)
            if count == 0:
                raise ValueError(
                    f"old text not found in {target}. It must match exactly once — check whitespace and indentation."
                )
            if count > 1:
                raise ValueError(
                    f"old text matched {count} times in {target}. "
                    "It must match exactly once — add surrounding context to make it unique."
                )
            await self._write_text(resolved, content.replace(old_text, new, 1))
            return FileWrite(
                path=target,
                message=f"Edited {target}",
                diff=f"--- a/{target}\n+++ b/{target}",
            )
        else:
            raise TypeError(f"target must be a Match or file path str, got {type(target).__name__}")

    replace.__doc__ = ShellTools.replace.__doc__

    async def write_file(
        self,
        path: Annotated[str, spec(description="File path (relative to cwd)")],
        content: Annotated[str, spec(description="Full file content")],
    ) -> FileWrite:
        resolved = self._resolve_path(path)
        await self._write_text(resolved, content)  # the files API creates parent dirs
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return FileWrite(path=path, message=f"Created {path} ({line_count} lines)")

    write_file.__doc__ = ShellTools.write_file.__doc__

    async def _harvest_matches(self, command: str, displayed_stdout: str) -> list[Match] | None:
        """Packaged logic; only the final file reads go through the sandbox."""
        cmd = command.strip()
        if "&&" in cmd:
            cmd = cmd.split("&&")[-1].strip()
        cmd = _SAFE_TAIL_PIPE.sub("", cmd).strip()
        if _XARGS_GREP.search(cmd):
            xargs_idx = cmd.find("xargs grep")
            cmd = "grep" + cmd[xargs_idx + len("xargs grep") :]
        try:
            pattern, paths, ignore_case, fixed = self._parse_search(cmd)
        except Exception:
            return None
        if pattern is None:
            return None
        args = ["rg", "--json", "-n", "--no-ignore"]
        if ignore_case:
            args.append("-i")
        if fixed:
            args.append("-F")
        args += ["--", pattern, *(paths or ["."])]
        rg_cmd = " ".join(shlex.quote(a) for a in args)
        rg_cmd = "PATH=/opt/harbor/cpython312/bin:/opt/harbor/bin:$PATH " + rg_cmd
        session = await self._get_session()
        try:
            rg_out, _rg_err, rg_code, _timed = await session.run_with_timeout_flag(rg_cmd, timeout=30.0)
        except Exception:
            return None
        if rg_code not in (0, 1):
            return None
        anchors: list[tuple[str, int]] = []
        for raw in rg_out.splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                return None
            if d.get("type") != "match":
                continue
            data = d["data"]
            mpath = data["path"]["text"]
            if mpath.startswith("./"):
                mpath = mpath[2:]
            anchors.append((mpath, data["line_number"]))
        single_file = paths[0] if len(paths) == 1 and not paths[0].endswith("/") else None
        if single_file and single_file.startswith("./"):
            single_file = single_file[2:]
        displayed = self._displayed_anchor_lines(displayed_stdout, single_file=single_file)
        if displayed is None:
            return None
        anchor_set = {(p, n) for p, n in anchors}
        if bool(_SAFE_TAIL_PIPE.search(command.strip())):
            if not displayed <= anchor_set:
                return None
            keep = [(p, n) for (p, n) in anchors if (p, n) in displayed]
        elif anchor_set != displayed:
            return None
        else:
            keep = anchors
        file_cache: dict[str, list[str]] = {}
        out: list[Match] = []
        for mpath, line_no in keep:
            if mpath not in file_cache:
                try:
                    content = await self._read_text(self._resolve_path(mpath))
                    file_cache[mpath] = content.splitlines(keepends=True)
                except (OSError, ValueError):
                    return None
            lines = file_cache[mpath]
            if not (1 <= line_no <= len(lines)):
                return None
            out.append(Match(mpath, line_no, line_no, lines[line_no - 1]))
        return out

    # -- sync hooks used by the adapter (not part of the agent-facing API) --

    def _active(self) -> bool:
        return self._sandbox.sandbox_id is not None and not self._sandbox.killed

    @hidden
    async def sync_to_host(self) -> None:
        if self._active():
            stats = await self._sync.push()
            logger.info("Sandbox sync %s", stats)

    @hidden
    async def sync_from_host(self) -> None:
        if self._active():
            stats = await self._sync.pull()
            logger.info("Sandbox sync %s", stats)

    @hidden
    async def checkpoint_sync(self) -> None:
        """Bounded push at turn checkpoints; skipped while another sync runs."""
        if not self._active() or self._sync.lock().locked():
            return
        try:
            await asyncio.wait_for(self.sync_to_host(), self._checkpoint_sync_secs)
        except Exception as exc:
            logger.warning("Checkpoint sandbox sync failed: %s", exc)

    @hidden
    async def close(self) -> None:
        """Final bounded sync to shared storage, then release the sandbox."""
        if self._active() and not self._sandbox.fatal_error:
            try:
                await asyncio.wait_for(self.sync_to_host(), self._final_sync_secs)
            except Exception as exc:
                logger.warning("Final sandbox sync failed: %s", exc)
        await self._sandbox.kill()


class SyncedGpuShell(RemoteGpuShell):
    """RemoteGpuShell with sandbox -> shared sync before and shared -> sandbox after."""

    __doc__ = RemoteGpuShell.__doc__
    __nosnapshot__ = True

    def __init__(self, cwd: str | Path, shell: SandboxShellTools, **kwargs: Any) -> None:
        super().__init__(cwd, **kwargs)
        self._shell = shell

    async def run(self, command: str, *, stdin: str | None = None, timeout: float = 30.0):
        # Before the route check: it reads referenced scripts from shared storage.
        started = time.monotonic()
        try:
            await self._shell.sync_to_host()
        except Exception as exc:
            return ShellResult(
                stdout="",
                stderr=(
                    f"[sandbox] copying task files to shared storage failed: {exc}. The GPU request was not queued."
                ),
                returncode=125,
                matches=None,
            )
        result = await super().run(command, stdin=stdin, timeout=timeout)
        try:
            await self._shell.sync_from_host()
        except Exception as exc:
            return ShellResult(
                stdout=result.stdout,
                stderr=(
                    result.stderr + f"\n[sandbox] copying GPU outputs back into the shell sandbox failed: {exc}"
                ).strip(),
                returncode=result.returncode,
                matches=None,
            )
        logger.info("GPU call with sandbox sync took %.1fs", time.monotonic() - started)
        return result

    run.__doc__ = RemoteGpuShell.run.__doc__


__all__ = ["SandboxBashSession", "SandboxShellTools", "SyncedGpuShell"]
