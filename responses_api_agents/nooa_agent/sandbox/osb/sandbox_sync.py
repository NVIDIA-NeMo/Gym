# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Incremental file sync between a task's shared-filesystem run directory and its sandbox.

Both sides use the same absolute task-root path. A single manifest records the
state (type, size, whole-second mtime or link target) both sides last agreed
on, so each direction moves only changed entries as one tar delta. Tar keeps
mtimes, which keeps both listings comparable after a transfer.

The broker uploads the staged public task data itself.
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import os
import shlex
import tarfile
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


logger = logging.getLogger("nooa_bench.sandbox")

# Harness/controller-owned files never cross the boundary. ``data`` is uploaded separately.
EXCLUDES = (
    "data",
    "run_status.json",
    "artifact_validation.json",
    "logs/nooa-agent-state.*",
    "logs/traces",
    "logs/nooa-result.json",
    "logs/task_timing.json",
    "logs/nooa-mlebench.log",
)
REMOTE_TMP = "/tmp/.nooa-sync"

Key = tuple


def excluded(relative: str, extra: set[str] | frozenset[str] = frozenset()) -> bool:
    if relative in extra:
        return True
    for pattern in EXCLUDES:
        if relative == pattern or relative.startswith(pattern + "/"):
            return True
        if fnmatch.fnmatchcase(relative, pattern):
            return True
    return False


def host_manifest(root: Path, extra: set[str] | frozenset[str] = frozenset()) -> dict[str, Key]:
    """List files, symlinks and directories under ``root`` without following links."""
    manifest: dict[str, Key] = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            entries = list(os.scandir(directory))
        except FileNotFoundError:
            continue
        for entry in entries:
            relative = os.path.relpath(entry.path, root)
            if excluded(relative, extra):
                continue
            if entry.is_symlink():
                manifest[relative] = ("l", os.readlink(entry.path))
            elif entry.is_dir(follow_symlinks=False):
                manifest[relative] = ("d",)
                pending.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False):
                stat = entry.stat(follow_symlinks=False)
                manifest[relative] = ("f", stat.st_size, int(stat.st_mtime))
    return manifest


def sandbox_listing_command(root: str, output: str) -> str:
    """``find`` records: type, size, mtime, link target, relative path (NUL-separated)."""
    return (
        f"mkdir -p {REMOTE_TMP} && cd {shlex.quote(root)} && "
        f"find . -mindepth 1 -path ./data -prune -o "
        f"-printf '%y\\0%s\\0%T@\\0%l\\0%P\\0' > {shlex.quote(output)}"
    )


def parse_sandbox_listing(raw: bytes, extra: set[str] | frozenset[str] = frozenset()) -> dict[str, Key]:
    fields = raw.split(b"\0")
    manifest: dict[str, Key] = {}
    for index in range(0, len(fields) - 4, 5):
        kind, size, mtime, target, path = (
            item.decode("utf-8", "surrogateescape") for item in fields[index : index + 5]
        )
        if not path or excluded(path, extra):
            continue
        if kind == "l":
            manifest[path] = ("l", target)
        elif kind == "d":
            manifest[path] = ("d",)
        elif kind == "f":
            manifest[path] = ("f", int(size), int(float(mtime)))
    return manifest


def delta(current: dict[str, Key], synced: dict[str, Key]) -> tuple[list[str], list[str]]:
    """Entries to copy (new/changed) and files/links to delete (gone since last sync)."""
    copy = sorted(path for path, key in current.items() if synced.get(path) != key)
    delete = sorted(path for path, key in synced.items() if path not in current and key[0] != "d")
    return copy, delete


def write_host_tar(root: Path, paths: list[str], destination: str) -> None:
    with tarfile.open(destination, "w", format=tarfile.GNU_FORMAT) as archive:
        for relative in paths:
            info = archive.gettarinfo(str(root / relative), arcname=relative)
            info.mtime = int(info.mtime)
            if info.isreg():
                with open(root / relative, "rb") as handle:
                    archive.addfile(info, handle)
            else:
                archive.addfile(info)


def extract_host_tar(source: str, root: Path) -> list[str]:
    """Extract sandbox output safely; returns members refused by the ``data`` filter."""
    rejected: list[str] = []
    with tarfile.open(source, "r") as archive:
        safe = []
        for member in archive.getmembers():
            try:
                tarfile.data_filter(member, str(root))
            except tarfile.FilterError as exc:
                logger.warning("Not syncing %s to shared storage: %s", member.name, exc)
                rejected.append(member.name)
                continue
            target = root / member.name
            # Never write through an existing link; never leave a file where a dir goes.
            if target.is_symlink() and not member.issym():
                target.unlink()
            elif member.isdir() and target.exists() and not target.is_dir():
                target.unlink()
            safe.append(member)
        archive.extractall(root, members=safe, filter="data")
    return rejected


@dataclass
class SyncStats:
    direction: str
    copied: int = 0
    deleted: int = 0
    bytes: int = 0
    seconds: float = 0.0

    def __str__(self) -> str:
        return (
            f"{self.direction}: {self.copied} copied, {self.deleted} deleted, "
            f"{self.bytes / 1e6:.1f} MB in {self.seconds:.1f}s"
        )


class SandboxSync:
    """Manifest-based tar deltas between ``root`` on the host and in the sandbox."""

    def __init__(self, sandbox: Any, root: Path, scratch_dir: Path | None = None) -> None:
        self.sandbox = sandbox
        self.root = Path(root)
        self.scratch_dir = Path(scratch_dir or tempfile.gettempdir())
        self.synced: dict[str, Key] = {}
        self.ignored: set[str] = set()
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        return self._lock

    def reset(self) -> None:
        """Forget agreed state (fresh sandbox): the next pull rehydrates everything."""
        self.synced = {}

    async def _run(self, script: str, timeout: float = 3600.0) -> None:
        result = await self.sandbox.exec(script, timeout)
        if result.exit_code != 0:
            raise RuntimeError(f"sandbox sync command failed ({result.exit_code}): {result.stderr[-2000:]}")

    def _scratch(self, suffix: str) -> str:
        return temp_path(self.scratch_dir, suffix)

    async def push(self) -> SyncStats:
        """Copy sandbox changes to shared storage (before GPU calls, at checkpoints)."""
        async with self.lock():
            return await self._push()

    async def pull(self) -> SyncStats:
        """Copy shared-storage changes into the sandbox (after GPU calls, on hydrate)."""
        async with self.lock():
            return await self._pull()

    async def _push(self) -> SyncStats:
        started = time.monotonic()
        stats = SyncStats("sandbox->shared")
        tag = uuid.uuid4().hex
        listing = f"{REMOTE_TMP}/list.{tag}"
        await self._run(sandbox_listing_command(str(self.root), listing), 600)
        try:
            raw = await self.sandbox.read_bytes(listing)
        finally:
            await self._run(f"rm -f {listing}", 60)
        current = parse_sandbox_listing(raw, self.ignored)
        copy, delete = delta(current, self.synced)
        if copy:
            names = f"{REMOTE_TMP}/names.{tag}"
            archive = f"{REMOTE_TMP}/out.{tag}.tar"
            await self.sandbox.write_bytes(names, b"\0".join(p.encode() for p in copy) + b"\0")
            await self._run(
                f"tar -cf {archive} -C {shlex.quote(str(self.root))} --no-recursion --null "
                f"-T {names}; rc=$?; rm -f {names}; exit $rc"
            )
            local = self._scratch(".tar")
            try:
                stats.bytes = await self.sandbox.download(archive, local)
                rejected = extract_host_tar(local, self.root)
            finally:
                os.unlink(local)
                await self._run(f"rm -f {archive}", 60)
            self.ignored.update(rejected)
            for path in copy:
                if path not in self.ignored:
                    self.synced[path] = current[path]
            stats.copied = len(copy) - len(rejected)
        for path in delete:
            target = self.root / path
            if target.is_symlink() or target.is_file():
                target.unlink()
            self.synced.pop(path, None)
        stats.deleted = len(delete)
        stats.seconds = time.monotonic() - started
        return stats

    async def _pull(self) -> SyncStats:
        started = time.monotonic()
        stats = SyncStats("shared->sandbox")
        current = await asyncio.to_thread(host_manifest, self.root, frozenset(self.ignored))
        copy, delete = delta(current, self.synced)
        tag = uuid.uuid4().hex
        root = shlex.quote(str(self.root))
        if copy:
            local = self._scratch(".tar")
            archive = f"{REMOTE_TMP}/in.{tag}.tar"
            try:
                await asyncio.to_thread(write_host_tar, self.root, copy, local)
                stats.bytes = os.path.getsize(local)
                with open(local, "rb") as handle:
                    await self.sandbox.write_bytes(archive, handle)
            finally:
                os.unlink(local)
            await self._run(
                f"mkdir -p {root} && tar -xf {archive} -C {root} --no-same-owner; rc=$?; rm -f {archive}; exit $rc"
            )
            stats.copied = len(copy)
        if delete:
            names = f"{REMOTE_TMP}/delete.{tag}"
            await self.sandbox.write_bytes(names, b"\0".join(p.encode() for p in delete) + b"\0")
            await self._run(f"cd {root} && xargs -0 rm -f -- < {names}; rm -f {names}")
            stats.deleted = len(delete)
        for path in copy:
            self.synced[path] = current[path]
        for path in delete:
            self.synced.pop(path, None)
        stats.seconds = time.monotonic() - started
        return stats


def temp_path(directory: Path | None, suffix: str) -> str:
    if directory is not None:
        Path(directory).mkdir(parents=True, exist_ok=True)
    handle, path = tempfile.mkstemp(suffix=suffix, dir=directory)
    os.close(handle)
    return path
