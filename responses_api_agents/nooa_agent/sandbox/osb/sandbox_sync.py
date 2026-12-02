# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Incremental file sync between a task's shared-filesystem run directory and its sandbox.

Both sides use the same absolute task-root path. A single manifest records the
state both sides last agreed on: type, link target, and for a file its size plus
its sha256 (files below ``HASH_LIMIT``) or its whole-second mtime (larger files,
which tar keeps). Each direction moves only changed entries as one tar delta. A
content hash catches a rewrite that keeps size and mtime; for files of
``HASH_LIMIT`` or more, only size and mtime are compared.

The broker uploads the staged public task data itself.
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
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
# Files below this size are compared by sha256 on both sides.
HASH_LIMIT = 64 << 20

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


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def file_key(size: int, mtime: float, sha256: str | None) -> Key:
    return ("f", size, f"sha256:{sha256}") if sha256 is not None else ("f", size, int(mtime))


def host_manifest(
    root: Path,
    extra: set[str] | frozenset[str] = frozenset(),
    cache: dict[str, tuple[tuple, str]] | None = None,
) -> dict[str, Key]:
    """List files, symlinks and directories under ``root`` without following links.

    ``cache`` (relative path -> (stat identity, sha256)) skips re-hashing an untouched file; the
    stat identity includes ctime, which a rewrite always changes.
    """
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
                sha256 = None
                if stat.st_size < HASH_LIMIT:
                    identity = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
                    cached = cache.get(relative) if cache is not None else None
                    if cached is not None and cached[0] == identity:
                        sha256 = cached[1]
                    else:
                        try:
                            sha256 = _sha256_file(entry.path)
                        except OSError:  # gone or replaced by a link meanwhile
                            continue
                        if cache is not None:
                            cache[relative] = (identity, sha256)
                manifest[relative] = file_key(stat.st_size, stat.st_mtime, sha256)
    return manifest


def sandbox_listing_script(root: str) -> str:
    """``find`` records on stdout: type, size, mtime, link target, relative path (NUL-separated)."""
    return f"cd {shlex.quote(root)} && find . -mindepth 1 -path ./data -prune -o -printf '%y\\0%s\\0%T@\\0%l\\0%P\\0'"


def sandbox_hash_script(root: str) -> str:
    """``sha256sum -z`` of every regular file below ``HASH_LIMIT`` on stdout."""
    return (
        f"cd {shlex.quote(root)} && find . -mindepth 1 -path ./data -prune -o "
        f"-type f -size -{HASH_LIMIT}c -print0 | xargs -0 -r sha256sum -z --"
    )


def sandbox_listing_command(root: str, output: str) -> str:
    """The listing to ``output`` and the hashes to ``output``.sum."""
    out = shlex.quote(output)
    sums = shlex.quote(output + ".sum")
    return (
        f"mkdir -p {REMOTE_TMP} && {{ {sandbox_listing_script(root)}; }} > {out} && "
        f"{{ {sandbox_hash_script(root)}; }} > {sums}"
    )


def parse_sandbox_hashes(raw: bytes) -> dict[str, str]:
    """``sha256sum -z`` output ("<hex>  ./<path>" records) -> relative path: hex."""
    hashes = {}
    for record in raw.split(b"\0"):
        if len(record) > 66:
            path = record[66:].decode("utf-8", "surrogateescape")
            hashes[path[2:] if path.startswith("./") else path] = record[:64].decode()
    return hashes


def parse_sandbox_listing(
    raw: bytes, extra: set[str] | frozenset[str] = frozenset(), sums: bytes = b""
) -> dict[str, Key]:
    hashes = parse_sandbox_hashes(sums)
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
            sha256 = hashes.get(path) if int(size) < HASH_LIMIT else None
            if int(size) < HASH_LIMIT and sha256 is None:
                continue  # appeared after the hash pass: the next sync sees it
            manifest[path] = file_key(int(size), float(mtime), sha256)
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
        self.host_hashes: dict[str, tuple[tuple, str]] = {}  # host_manifest's sha256 cache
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
            sums = await self.sandbox.read_bytes(listing + ".sum")
        finally:
            await self._run(f"rm -f {listing} {listing}.sum", 60)
        current = parse_sandbox_listing(raw, self.ignored, sums)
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
        current = await asyncio.to_thread(host_manifest, self.root, frozenset(self.ignored), self.host_hashes)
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
