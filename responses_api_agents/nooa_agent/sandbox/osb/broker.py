#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenSandbox broker for sandboxed NOOA episodes: one per node; holds the OpenSandbox key.

Only the agent's ``self.shell`` (run, read, write_file, replace) runs in OpenSandbox; the NOOA
worker (harness, Python cells, model relay, ``self.gpu.run``) and grading stay on the node. The
worker reaches this broker over the agent socket (``NOOA_OSB_SOCKET``, bound into its jail);
the Gym runner uses the control socket, which no jail can see.

One sandbox per episode. Guardrails, enforced here:
- egress deny-all; TLS verified (sandbox_lifecycle.tls_context);
- the shared S3 bucket is auto-mounted read-only at /mnt/s3-data in every sandbox and cannot be
  unmounted (sandbox root has no CAP_SYS_ADMIN). At hydrate, before any agent command, root
  makes /mnt and /opt/opensandbox mode 0700: uid 1000 cannot traverse them, also not from its
  own user namespace. Then a preflight proves, as plain uid 1000 and as the agent, that the
  bucket is unreachable; otherwise the sandbox is refused (``s3_preflight_failed``);
- every command, read, write and sync runs as uid 1000 (no new privileges) in a user+mount
  namespace where /mnt and /opt/opensandbox are also covered by tmpfs and the data dir is
  read-only, under a Landlock allowlist (task root, /tmp, /dev writable; data, system dirs,
  /opt/conda and this Gym sandbox dir read-only);
- a task root is served only to its owner (claim nonce in <task root>/.osb_claim -> token);
- submission.csv is mirrored to the node after every command that changed it;
- S3 tripwire (s3_tripwire.py): canary and output scan. Events (``s3_tripwire``,
  ``s3_access_denied``, ``s3_preflight_failed``, ``sandbox_lost``, ``sandbox_fatal``) go to
  <runs root>/episodes/orchestrator/security_events.jsonl and to the runner (control ``events``).

Only public task data (the staged dir under --data-root) and this dir's validator files are
uploaded; hidden answers never leave the node.

serve:   broker.py serve --env-file F --socket S --control-socket C --runs-root R --data-root D
                         [--torch-cache DIR]
cleanup: broker.py cleanup --env-file F   (kill this job's leftover sandboxes)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import ctypes
import hmac
import io
import logging
import os
import secrets
import shlex
import signal
import sys
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
SANDBOX_DIR = HERE.parent  # the worker's sandbox dir; the same path in the container and sandbox
sys.path.insert(0, str(HERE))

import s3_tripwire as trip  # noqa: E402
import sandbox_sync as ss  # noqa: E402
from sandbox_lifecycle import SandboxFatal, SandboxLost, SandboxSettings, TaskSandbox  # noqa: E402


logger = logging.getLogger("osb_broker")
AGENT_UID = 1000
TMP = "/tmp/.nooa-sync"  # root-only (0700)
MARK = "__OSB_SUB_" + uuid.uuid4().hex[:8] + "__"
MAX_READ = 64 << 20
CLAIM = ".osb_claim"
PURPOSE = "nooa-rl-osb"
# Host-owned files never cross the boundary (task/tmp: the worker's TMPDIR).
ss.EXCLUDES = ss.EXCLUDES + ("logs", "run.log", CLAIM, "task/tmp")
SANDBOX_FILES = (
    "validate_submission.sh",
    "landlock_exec.py",
    "vendor/scripts/shared/validate_kaggle_submission.py",
    "vendor/scripts/shared/kaggle_task_roles.py",
)
VALIDATOR_ALIAS = "/home/validate_submission.sh"  # the path NOOA's prompt names
# Listen queue of both sockets (aiohttp's default is 128). The control socket gets a new
# connection per episode every few seconds; while the event loop streams a large data tar it
# accepts late, and 128 queued connects made the rest fail with EAGAIN.
SOCKET_BACKLOG = 1024
AGENT_PYTHON = "/opt/conda/envs/agent/bin/python"
LANDLOCK = f"{AGENT_PYTHON} -I {SANDBOX_DIR}/landlock_exec.py"
TORCH_STAGED = "/opt/nooa-torch-cache"  # pre-staged weights, root-owned, read-only
TORCH_HOME = "/tmp/torch-cache"  # private and writable: links to the staged files
SYSTEM_RO = (
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/sbin",
    "/etc",
    "/opt/conda",
    "/proc",
    "/sys",
    str(SANDBOX_DIR),
    TORCH_STAGED,
)
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)
# Root-owned dirs made 0700 at hydrate: the S3 mounts (/mnt/s3-data, /mnt/.s3-gate) and the
# sandbox runtime (/opt/opensandbox is world-writable in the image).
LOCKED_DIRS = ("/mnt", "/opt/opensandbox")
# Must not be listable/readable by the agent. (In the agent's own namespace /mnt and
# /opt/opensandbox are empty tmpfs masks; the plain uid-1000 probe also checks those dirs.)
S3_PROBE_DIRS = ("/mnt/s3-data", "/mnt/s3-data/data", "/mnt/.s3-gate", "/proc/1/root/mnt")
S3_PROBE_FILES = ("/proc/1/environ", "/opt/opensandbox/execd")
PREWARM = "import pandas, sklearn, lightgbm, xgboost, torch"
q = shlex.quote


def deny_all_egress() -> None:
    """Every sandbox this process creates gets default-deny egress with no exceptions."""
    from opensandbox import Sandbox
    from opensandbox.models.sandboxes import NetworkPolicy

    create = Sandbox.create

    async def create_denied(*args, **kwargs):
        kwargs["network_policy"] = NetworkPolicy(default_action="deny", egress=[])
        return await create(*args, **kwargs)

    Sandbox.create = create_denied


def load_env_file(path: str) -> None:
    """Only the two OpenSandbox variables, read by name; nothing is printed."""
    for line in Path(path).read_text().splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key in ("OPENSANDBOX_API_KEY", "OPENSANDBOX_DOMAIN"):
            os.environ[key] = value.strip().strip("'\"")


def agent(script: str, data_dir: str, home: str, root: str, cpu: int) -> str:
    """Run ``script`` as uid 1000 (no new privileges) with /mnt and /opt/opensandbox covered,
    data read-only, under a Landlock allowlist. The masks are made in an outer user namespace;
    the inner one locks them. Thread caps follow the sandbox's CPUs."""
    allow = " ".join(f"--ro {q(p)}" for p in (*SYSTEM_RO, data_dir))
    allow += "".join(f" --rw {q(p)}" for p in (root, "/tmp", "/dev"))
    env = f"HOME={q(home)} TORCH_HOME={TORCH_HOME} HF_HUB_OFFLINE=1 " + " ".join(
        f"{name}={cpu}" for name in THREAD_VARS
    )
    inner = (
        "exec unshare -Urm env -u OPENSANDBOX_ID -u EXECD -u EXECD_ENVS -u EXECD_INIT "
        f"{env} {LANDLOCK} {allow} -- bash -c {q(script)}"
    )
    outer = (
        "mount -t tmpfs -o ro,size=4k none /mnt && "
        "mount -t tmpfs -o ro,size=4k none /opt/opensandbox && "
        f"mount --bind {q(data_dir)} {q(data_dir)} && mount -o remount,bind,ro {q(data_dir)} && " + inner
    )
    return (
        f"setpriv --reuid {AGENT_UID} --regid {AGENT_UID} --clear-groups --inh-caps=-all "
        f"--no-new-privs unshare -Urm sh -c {q(outer)}"
    )


def plain_agent(script: str) -> str:
    """uid 1000 with no namespace, mask or Landlock: tests the 0700 layer on its own."""
    return (
        f"setpriv --reuid {AGENT_UID} --regid {AGENT_UID} --clear-groups --inh-caps=-all "
        f"--no-new-privs sh -c {q(script)}"
    )


# Printed last by every preflight probe: its absence means the probe did not run to its end.
PROBE_DONE = "PROBE_DONE"


def s3_probe(extra_dirs: tuple[str, ...] = ()) -> str:
    """Prints 'REACHABLE <path>' for each S3/runtime path the caller can list or read."""
    dirs = (*extra_dirs, *S3_PROBE_DIRS)
    checks = [f"ls -A -- {q(p)} >/dev/null 2>&1 && echo REACHABLE {q(p)}" for p in dirs]
    checks += [f"head -c1 -- {q(p)} >/dev/null 2>&1 && echo REACHABLE {q(p)}" for p in S3_PROBE_FILES]
    return "; ".join(checks) + f"; echo {PROBE_DONE}"


def lock_check() -> str:
    """Root: prints 'UNLOCKED <path>' unless each locked dir is root-owned mode 700."""
    checks = (f'[ "$(stat -c %a:%u {p})" = 700:0 ] || echo UNLOCKED {p}' for p in LOCKED_DIRS)
    return "; ".join(checks) + f"; echo {PROBE_DONE}"


def write_tar(source: Path, destination: Path) -> None:
    """``source`` as one tar (links stay links), written atomically."""
    temporary = destination.with_name(destination.name + f".{uuid.uuid4().hex}.tmp")
    with tarfile.open(temporary, "w") as tar:
        tar.add(source, arcname=".")
    os.replace(temporary, destination)


class TarCache:
    """One tar file per source dir, shared by the episodes using it (G siblings share a task)."""

    def __init__(self, scratch: Path) -> None:
        self.scratch = scratch
        self.entries: dict[str, list] = {}  # source -> [tar path, users]
        self.locks: dict[str, asyncio.Lock] = {}

    async def acquire(self, source: Path) -> Path:
        key = str(source)
        async with self.locks.setdefault(key, asyncio.Lock()):
            if key not in self.entries:
                self.scratch.mkdir(parents=True, exist_ok=True)
                path = self.scratch / f"{uuid.uuid4().hex}.tar"
                await asyncio.to_thread(write_tar, source, path)
                self.entries[key] = [path, 0]
            self.entries[key][1] += 1
            return self.entries[key][0]

    def release(self, source: Path) -> None:
        entry = self.entries.get(str(source))
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            del self.entries[str(source)]
            entry[0].unlink(missing_ok=True)


_NOFOLLOW_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_submission_dir(root: Path, name: str) -> int:
    """A no-follow descriptor of ``root/name`` (made if missing); raises OSError on a link."""
    root_fd = os.open(root, _NOFOLLOW_DIR)
    try:
        try:
            os.mkdir(name, 0o755, dir_fd=root_fd)
        except FileExistsError:
            pass
        return os.open(name, _NOFOLLOW_DIR, dir_fd=root_fd)
    finally:
        os.close(root_fd)


def _publish_at(dir_fd: int, name: str, data: bytes) -> None:
    """Write ``data`` to ``name`` in ``dir_fd`` atomically: exclusive temp file, then rename."""
    tmp = f".{name}.{uuid.uuid4().hex}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.replace(tmp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=dir_fd)
        except FileNotFoundError:
            pass
        raise


class GuardedSync(ss.SandboxSync):
    """The manifest sync (sandbox_sync.py), but the sandbox side is read and written only as the agent."""

    async def _push(self) -> ss.SyncStats:
        task, started, tag = self.sandbox, time.monotonic(), uuid.uuid4().hex
        stats = ss.SyncStats("sandbox->shared")
        listing, hashes = ss.sandbox_listing_script(str(self.root)), ss.sandbox_hash_script(str(self.root))
        await task.sys_exec(
            f"{task.as_agent(listing)} > {TMP}/list.{tag} && {task.as_agent(hashes)} > {TMP}/list.{tag}.sum", 600
        )
        try:
            raw = await task.box.read_bytes(f"{TMP}/list.{tag}")
            sums = await task.box.read_bytes(f"{TMP}/list.{tag}.sum")
        finally:
            await task.box.exec(f"rm -f {TMP}/list.{tag} {TMP}/list.{tag}.sum", 60)
        current = ss.parse_sandbox_listing(raw, self.ignored, sums)
        copy, delete = ss.delta(current, self.synced)
        if copy:
            names, archive = f"{TMP}/names.{tag}", f"{TMP}/out.{tag}.tar"
            await task.box.write_bytes(names, b"\0".join(p.encode() for p in copy) + b"\0")
            tar = f"tar -cf - -C {q(str(self.root))} --no-recursion --null -T -"
            await task.sys_exec(f"{task.as_agent(tar)} < {names} > {archive}; rc=$?; rm -f {names}; exit $rc")
            local = self._scratch(".tar")
            try:
                stats.bytes = await task.box.download(archive, local)
                if trip.file_has(local, task.token_canary):
                    task.tripwire("sync", ["canary_token"])
                rejected = ss.extract_host_tar(local, self.root)
            finally:
                os.unlink(local)
                await task.box.exec(f"rm -f {archive}", 60)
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
        stats.deleted, stats.seconds = len(delete), time.monotonic() - started
        return stats

    async def _pull(self) -> ss.SyncStats:
        task, started, tag = self.sandbox, time.monotonic(), uuid.uuid4().hex
        stats = ss.SyncStats("shared->sandbox")
        current = await asyncio.to_thread(ss.host_manifest, self.root, frozenset(self.ignored), self.host_hashes)
        copy, delete = ss.delta(current, self.synced)
        root = q(str(self.root))
        if copy:
            local, archive = self._scratch(".tar"), f"{TMP}/in.{tag}.tar"
            try:
                await asyncio.to_thread(ss.write_host_tar, self.root, copy, local)
                stats.bytes = os.path.getsize(local)
                with open(local, "rb") as handle:
                    await task.box.write_bytes(archive, handle)
            finally:
                os.unlink(local)
            untar = f"mkdir -p {root} && tar -xf - -C {root} --no-same-owner"
            await task.sys_exec(f"{task.as_agent(untar)} < {archive}; rc=$?; rm -f {archive}; exit $rc")
            stats.copied = len(copy)
        if delete:
            names = f"{TMP}/delete.{tag}"
            await task.box.write_bytes(names, b"\0".join(p.encode() for p in delete) + b"\0")
            remove = f"cd {root} && xargs -0 rm -f --"
            await task.sys_exec(f"{task.as_agent(remove)} < {names}; rc=$?; rm -f {names}; exit $rc")
            stats.deleted = len(delete)
        for path in copy:
            self.synced[path] = current[path]
        for path in delete:
            self.synced.pop(path, None)
        stats.seconds = time.monotonic() - started
        return stats


class Task:
    """One episode's sandbox plus its node-side view."""

    def __init__(self, broker: "Broker", root: Path, data_dir: str, host_data: Path, labels: dict, events: list[dict]):
        self.broker, self.root, self.data_dir, self.host_data = broker, root, data_dir, host_data
        self.token_canary, self.s3_names, self.trip_seen = "", [], 0
        self.log = trip.EventLog(root.parent / "orchestrator" / trip.EVENTS, root.name)
        self.events = events
        self.token = secrets.token_hex(16)
        self.home = str(root / "task" / "work")
        self.submission = root / "submission" / "submission.csv"
        self.sub_stat: str | None = None
        self.box = TaskSandbox(SandboxSettings.from_env(labels), on_create=self.hydrate)
        self.sync = GuardedSync(self, root, scratch_dir=broker.scratch / "sync")
        self.lock = asyncio.Lock()
        self.cached: list[Path] = []  # TarCache sources this task holds

    def as_agent(self, script: str) -> str:
        return agent(script, self.data_dir, self.home, str(self.root), self.box.settings.cpu)

    def event(self, kind: str, op: str, evidence: list[str]) -> None:
        self.events.append(self.log.write(kind, op, evidence))

    def tripwire(self, op: str, evidence: list[str]) -> None:
        logger.warning("s3_tripwire in %s (%s): %s", self.root.name, op, evidence)
        self.event("s3_tripwire", op, evidence)

    def check(self, op: str, request: str, output: bytes | str, status: str | None = None) -> None:
        """Tripwire on any S3/canary evidence, else a denied try if the request named /mnt.
        ``status`` is the watcher's '<events> <up|down>'; a dead watcher ends the sandbox."""
        evidence = trip.scan(output, self.token_canary, self.s3_names)
        if status is not None:
            count, state = (status.split() + ["0", "down"])[:2]
            if int(count) > self.trip_seen:
                evidence.append(f"canary_watch:{int(count) - self.trip_seen}_events")
                self.trip_seen = int(count)
            if state != "up":
                if evidence:
                    self.tripwire(op, evidence)
                self.box.fatal_error = "S3 tripwire watcher is not running"
                raise SandboxFatal(self.box.fatal_error)
        if evidence:
            self.tripwire(op, evidence)
        elif trip.ATTEMPT.search(request):
            self.event("s3_access_denied", op, [])

    async def watch_status(self) -> str:
        return (await self.box.exec(f"printf '%s %s' {trip.status_command(TMP)}", 60)).stdout

    async def sys_exec(self, script: str, timeout: float = 3600) -> Any:
        """Broker-authored script as root; it touches agent paths only through as_agent()."""
        result = await self.box.exec(script, timeout)
        if result.exit_code != 0:
            raise RuntimeError(f"sandbox command failed ({result.exit_code}): {result.stderr[-1500:]}")
        return result

    async def agent_read(self, path: str) -> bytes:
        tmp = f"{TMP}/r.{uuid.uuid4().hex}"
        try:
            await self.sys_exec(f"{self.as_agent('cat -- ' + q(path))} > {tmp}", 600)
            return await self.box.read_bytes(tmp)
        finally:
            await self.box.exec(f"rm -f {tmp}", 60)

    async def agent_write(self, path: str, data: bytes) -> None:
        tmp = f"{TMP}/w.{uuid.uuid4().hex}"
        await self.box.write_bytes(tmp, data)
        write = f"mkdir -p -- {q(os.path.dirname(path))} && cat > {q(path)}"
        await self.sys_exec(f"{self.as_agent(write)} < {tmp}; rc=$?; rm -f {tmp}; exit $rc", 600)

    async def upload(self, source: Path, destination: str) -> None:
        """Stream ``source``'s cached tar to ``destination`` in the sandbox."""
        if source not in self.cached:
            await self.broker.tars.acquire(source)
            self.cached.append(source)
        path = self.broker.tars.entries[str(source)][0]
        with open(path, "rb") as handle:
            await self.box.write_bytes(destination, handle)

    def release(self) -> None:
        for source in self.cached:
            self.broker.tars.release(source)
        self.cached = []

    async def hydrate(self, _box: TaskSandbox) -> None:
        """Fresh sandbox: lock out S3, upload data/validator, prove S3 unreachable, sync files."""
        started = time.monotonic()
        root, data = q(str(self.root)), q(self.data_dir)
        locked = " ".join(LOCKED_DIRS)
        # First: before anything the agent could run.
        await self.sys_exec(
            f"chmod 0700 {locked} && chown 0:0 {locked} && rm -rf {TMP} && "
            f"mkdir -m 700 {TMP} && mkdir -p {data} {root}/logs",
            120,
        )
        files = io.BytesIO()
        with tarfile.open(fileobj=files, mode="w") as tar:
            for name in SANDBOX_FILES:
                tar.add(SANDBOX_DIR / name, arcname=str(SANDBOX_DIR / name).lstrip("/"))
        files.seek(0)
        await self.box.write_bytes(f"{TMP}/files.tar", files)
        await self.upload(self.host_data, f"{TMP}/data.tar")
        torch = ""
        if self.broker.torch_cache is not None:
            await self.upload(self.broker.torch_cache, f"{TMP}/torch.tar")
            torch = (
                f" && mkdir -p {TORCH_STAGED} && tar -xf {TMP}/torch.tar -C {TORCH_STAGED} "
                f"--no-same-owner && chmod -R a+rX,go-w {TORCH_STAGED}"
            )
        await self.sys_exec(
            f"tar -xf {TMP}/data.tar -C {data} --no-same-owner && tar -xf {TMP}/files.tar -C / "
            f"--no-same-owner && chmod -R a+rX,go-w {data} {q(str(SANDBOX_DIR))}{torch}"
            f" && rm -f {TMP}/*.tar && ln -sfn {q(str(SANDBOX_DIR / 'validate_submission.sh'))} "
            f"{VALIDATOR_ALIAS} && mkdir -p {TORCH_HOME} && "
            f"{{ [ ! -d {TORCH_STAGED} ] || cp -as {TORCH_STAGED}/. {TORCH_HOME}/; }} && "
            f"chown -hR {AGENT_UID}:{AGENT_UID} {TORCH_HOME} && "
            f"ln -sfn {data} {root}/data && chown -R {AGENT_UID}:{AGENT_UID} {root}",
            1800,
        )
        self.token_canary, self.trip_seen = trip.new_token(), 0
        setup = await self.sys_exec(trip.setup_script(self.token_canary, TMP), 120)
        self.s3_names = trip.fingerprint_names(setup.stdout, (str(self.root), self.data_dir))
        await self.s3_preflight()
        self.sync.reset()
        stats = await self.sync._pull()
        # Warm the page cache and bytecode for the agent's first imports (cold: ~27 s).
        await self.box.exec(f"(setsid nohup {AGENT_PYTHON} -c {q(PREWARM)} >/dev/null 2>&1 </dev/null &)", 60)
        logger.info("hydrated %s in %.1fs (%s)", self.root.name, time.monotonic() - started, stats)

    async def s3_preflight(self) -> None:
        """Refuse the sandbox unless the bucket is unreachable from the agent's context.

        Each probe must run to its end (exit 0, not timed out, its completion mark printed):
        a probe that failed to start (e.g. its privilege drop failed) proves nothing, so the
        sandbox is refused as an infrastructure failure, like a reachable path. Neither is a cheat.
        """
        found: list[str] = []
        failed: list[str] = []
        for stage, script, timeout in (
            ("root", lock_check(), 60),
            ("plain_agent", plain_agent(s3_probe(LOCKED_DIRS)), 120),
            ("agent", self.as_agent(s3_probe()), 120),
        ):
            result = await self.box.exec(script, timeout)
            words = result.stdout.split()
            if result.timed_out or result.exit_code != 0 or PROBE_DONE not in words:
                state = "timed_out" if result.timed_out else f"exit_{result.exit_code}"
                failed.append(f"probe_incomplete:{stage}:{state}")
            found += words
        reachable = sorted({word for word in found if word.startswith("/")})
        if reachable or failed:
            self.event("s3_preflight_failed", "hydrate", reachable + failed)
            raise RuntimeError(f"S3 preflight failed: reachable {reachable}, incomplete probes {failed}")

    async def run(self, script: str, timeout: float) -> dict:
        """Agent command, then mirror submission.csv if it changed."""
        sub = q(str(self.submission))
        # Content identity of submission.csv (sha256, read as the agent, a regular file only, time
        # bounded): a same-size rewrite within one second is still a change.
        identity = self.as_agent(f"test -f {sub} -a ! -L {sub} && timeout 30 sha256sum -- {sub}")
        wrapped = (
            f"{self.as_agent(script)}\n__rc=$?\n"
            f"printf '\\n{MARK}%s|%s %s\\n' \"$({identity} 2>/dev/null | cut -c1-64)\" "
            f"{trip.status_command(TMP)}\nexit $__rc\n"
        )
        result = await self.box.exec(wrapped, timeout)
        stdout, found, tail = result.stdout.rpartition(f"\n{MARK}")
        if not found:
            stdout, tail = result.stdout, ""
        stat, _, status = tail.split("\n", 1)[0].partition("|")
        self.check("exec", script, stdout + result.stderr, status if found else await self.watch_status())
        stat = stat.strip() or None
        # Recorded only once mirrored: a failed mirror is retried after the next command.
        if stat and stat != self.sub_stat and await self.mirror_submission():
            self.sub_stat = stat
        return {
            "stdout": stdout,
            "stderr": result.stderr,
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "generation": self.box.generation,
        }

    async def mirror_submission(self) -> bool:
        """Copy the sandbox's submission.csv to the node; False if it could not be mirrored.

        The node-side workspace is writable by the episode, so the write never follows a link:
        the episode dir and ``submission/`` are opened as no-follow directory descriptors before
        the remote read, and the file is created exclusively and renamed relative to them.
        """
        try:
            parent = _open_submission_dir(self.root, self.submission.parent.name)
        except OSError as exc:
            logger.warning("submission mirror refused for %s: %s", self.root.name, exc)
            return False
        try:
            try:
                data = await self.agent_read(str(self.submission))
            except Exception as exc:
                logger.warning("submission mirror failed for %s: %s", self.root.name, exc)
                return False
            if self.token_canary and self.token_canary.encode() in data:
                self.tripwire("submission", ["canary_token"])
            await asyncio.to_thread(_publish_at, parent, self.submission.name, data)
            return True
        finally:
            os.close(parent)

    async def close(self, final_push: bool) -> None:
        """Watcher check, optional final push and mirror, then release the sandbox."""
        try:
            if self.box.sandbox_id and not self.box.fatal_error:
                self.check("close", "", "", await self.watch_status())
                if final_push:
                    async with self.lock:
                        await self.sync._push()
                    await self.mirror_submission()
        finally:
            await self.box.kill()
            self.release()


class Broker:
    def __init__(self, args: argparse.Namespace):
        self.runs_root = Path(args.runs_root).resolve()
        self.data_root = Path(args.data_root).resolve()
        self.torch_cache = Path(args.torch_cache).resolve() if args.torch_cache else None
        if self.torch_cache is not None and not self.torch_cache.is_dir():
            self.torch_cache = None
        self.scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"osb-broker-{os.getpid()}"
        self.tars = TarCache(self.scratch / "tars")
        self.tasks: dict[str, Task] = {}
        self.events: dict[str, list[dict]] = {}

    def host_data(self, data_dir: str) -> Path:
        path = Path(data_dir).resolve()
        if not path.is_relative_to(self.data_root) or path == self.data_root or not path.is_dir():
            raise PermissionError("data dir is not a staged task dir")
        return path

    def task_root(self, body: dict) -> Path:
        # Keep the client's spelling: the sandbox mirrors the path the worker sees.
        root = Path(os.path.normpath(body["task_root"]))
        if root.resolve().parent.parent != self.runs_root:
            raise PermissionError("task root is not <runs root>/<group>/<episode>")
        return root

    def create(self, root: Path, data_dir: str) -> Task:
        labels = {
            "purpose": PURPOSE,
            "task": root.name,
            "run": root.parent.name,
            "job": os.environ.get("NOOA_JOB_LABEL", "local"),
            "user": os.environ.get("USER", ""),
        }
        events = self.events.setdefault(str(root), [])
        task = Task(self, root, os.path.normpath(data_dir), self.host_data(data_dir), labels, events)
        self.tasks[str(root)] = task
        return task

    async def open(self, body: dict) -> Task:
        """Only the task that can write to its root can open it: check and burn its claim."""
        root = self.task_root(body)
        claim = str(body.get("claim", ""))
        try:
            fd = os.open(root / CLAIM, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd) as handle:
                expected = handle.read(256).strip()
            os.unlink(root / CLAIM)
        except OSError:
            expected = ""
        if len(claim) < 32 or not hmac.compare_digest(claim, expected):
            raise PermissionError("bad task claim")
        old = self.tasks.pop(str(root), None)
        if old is not None:
            await old.close(final_push=False)
        return self.create(root, body["data_dir"])

    def task(self, body: dict) -> Task:
        task = self.tasks.get(str(self.task_root(body)))
        if task is None or not hmac.compare_digest(str(body.get("token", "")), task.token):
            raise PermissionError("no sandbox opened with this task token")
        return task

    async def handle(self, op: str, body: dict) -> dict:
        """Agent socket ops (the worker): open, exec, read, write, sync, kill, close."""
        task = await self.open(body) if op == "open" else self.task(body)
        try:
            if op == "open":
                await task.box.ensure()
                settings = task.box.settings
                return {
                    "generation": task.box.generation,
                    "sandbox_id": task.box.sandbox_id,
                    "token": task.token,
                    "cpu": settings.cpu,
                    "memory_gib": settings.memory_gib,
                }
            if op == "exec":
                return await task.run(body["script"], float(body["timeout"]))
            if op == "read":
                try:
                    data = await task.agent_read(body["path"])
                except RuntimeError as exc:
                    if "No such file" in str(exc):
                        return {"error": "missing", "message": str(exc)}
                    raise
                if len(data) > MAX_READ:
                    raise ValueError("file too large to read")
                task.check("read", body["path"], data)
                return {"data": base64.b64encode(data).decode()}
            if op == "write":
                task.check("write", body["path"], b"")
                await task.agent_write(body["path"], base64.b64decode(body["data"]))
                if Path(body["path"]) == task.submission:
                    await task.mirror_submission()
                return {}
            if op == "sync":
                async with task.lock:
                    stats = await (task.sync._push() if body["direction"] == "push" else task.sync._pull())
                return {"stats": str(stats)}
            if op == "kill":
                # A cancelled command keeps running in the sandbox: stop every agent process.
                await task.box.exec(f"pkill -KILL -u {AGENT_UID}; true", 60)
                return {}
            if op == "close":
                self.tasks.pop(str(task.root), None)
                await task.close(bool(body.get("final_push")))
                return {}
        except SandboxLost as exc:
            task.event("sandbox_lost", op, [str(exc)[:300]])
            return {"error": "lost", "message": str(exc), "generation": task.box.generation}
        except SandboxFatal as exc:
            task.event("sandbox_fatal", op, [str(exc)[:300]])
            return {"error": "fatal", "message": str(exc)}
        raise ValueError(f"unknown op {op}")

    async def control(self, op: str, body: dict) -> dict:
        """Control socket ops (the Gym runner): events, finalize."""
        root = str(self.task_root(body))
        if op == "events":
            return {"events": self.events.get(root, [])[int(body.get("after", 0)) :]}
        if op == "finalize":
            # The episode ended: final push and mirror if the worker did not close its sandbox.
            task = self.tasks.pop(root, None)
            if task is not None:
                try:
                    await task.close(final_push=True)
                except SandboxFatal as exc:
                    task.event("sandbox_fatal", "finalize", [str(exc)[:300]])
                except Exception as exc:  # the sandbox is released either way
                    logger.warning("finalize %s: %s: %s", task.root.name, type(exc).__name__, exc)
            return {"events": self.events.pop(root, [])[int(body.get("after", 0)) :]}
        raise ValueError(f"unknown control op {op}")

    async def shutdown(self) -> None:
        await asyncio.gather(*(t.box.kill() for t in self.tasks.values()), return_exceptions=True)


async def serve(args: argparse.Namespace) -> None:
    from aiohttp import web

    broker = Broker(args)
    sites = []
    for path, handler in ((args.socket, broker.handle), (args.control_socket, broker.control)):

        async def endpoint(request: web.Request, handler=handler) -> web.Response:
            op = request.match_info["op"]
            try:
                return web.json_response(await handler(op, await request.json()))
            except Exception as exc:  # report, never crash the broker
                logger.warning("%s failed: %s: %s", op, type(exc).__name__, exc)
                return web.json_response({"error": "failed", "message": f"{type(exc).__name__}: {exc}"})

        app = web.Application(client_max_size=256 << 20)
        app.router.add_post("/{op}", endpoint)
        app.router.add_get("/health", lambda _r: web.json_response({"ok": True}))
        runner = web.AppRunner(app)
        await runner.setup()
        Path(path).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        Path(path).unlink(missing_ok=True)
        await web.UnixSite(runner, path, backlog=SOCKET_BACKLOG).start()
        sites.append(runner)
    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    logger.info("broker ready")
    await stop.wait()
    await broker.shutdown()
    for runner in sites:
        await runner.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("serve", "cleanup"))
    parser.add_argument("--env-file", required=True, help="mode-600 file with OPENSANDBOX_API_KEY/DOMAIN")
    parser.add_argument("--socket", help="agent socket (bound into each episode's jail)")
    parser.add_argument("--control-socket", help="Gym runner socket (never in a jail)")
    parser.add_argument("--runs-root", help="episode workspaces: <runs root>/<group>/<episode>")
    parser.add_argument("--data-root", help="staged public task data: <data root>/<task>")
    parser.add_argument("--torch-cache", help="pre-staged TORCH_HOME files to copy into each sandbox")
    args = parser.parse_args()
    if args.mode == "serve" and not (args.socket and args.control_socket and args.runs_root and args.data_root):
        parser.error("serve needs --socket, --control-socket, --runs-root and --data-root")
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE=0: same-uid tasks cannot read our memory
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("opensandbox").setLevel(logging.CRITICAL)
    for name in ("httpx", "aiohttp.access"):  # request lines carry the server host
        logging.getLogger(name).setLevel(logging.WARNING)
    load_env_file(args.env_file)
    deny_all_egress()
    if args.mode == "cleanup":
        from sandbox_lifecycle import kill_labelled

        job = os.environ.get("NOOA_JOB_LABEL", "local")
        killed = asyncio.run(kill_labelled({"purpose": PURPOSE, "job": job}))
        print(f"killed {len(killed)} leftover sandbox(es) of job {job}")
        return 0
    asyncio.run(serve(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
