# NVIDIA first-party qualification extension; first committed with this Gym integration.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run trusted v1.1 verifier commands in new filesystems from pinned images."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


def _append(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as stream:
        stream.write(json.dumps(value) + "\n")


def _fault(reason: str) -> None:
    path = os.environ.get("SAAS_VERIFIER_RUNTIME_FAILURES")
    if path:
        _append(Path(path), {"failure_kind": "verifier_error", "reason": reason})


def _image_spec(reference: str) -> dict:
    root = Path(os.environ["SAAS_ENROOT_IMAGE_DIR"]).resolve(strict=True)
    manifest = json.loads((root / "image-map.json").read_text())
    matches = [s for s in manifest["images"] if reference in [s["image_id"], *s["tags"]]]
    if len(matches) != 1:
        raise ValueError("Verifier requested an image outside the pinned release")
    spec = dict(matches[0])
    image = (root / spec["sqsh"]).resolve(strict=True)
    admitted = os.environ.get("SAAS_VERIFIER_ENVIRONMENT_MANIFEST")
    if admitted:
        import hashlib

        binding = json.loads(Path(admitted).read_text())
        if (
            not root.samefile(binding["image_dir"])
            or hashlib.sha256((root / "image-map.json").read_bytes()).hexdigest() != binding["image_map_sha256"]
        ):
            raise ValueError("Pristine image map differs from admitted environment")
        stat = image.stat()
        if (
            not image.is_relative_to(root)
            or stat.st_size != spec["bytes"]
            or stat.st_mtime_ns != binding["image_mtime_ns"][spec["sqsh"]]
        ):
            raise ValueError("Pristine image changed after full checksum admission")
        spec["allow_pristine_verification"] = spec["sqsh"] in binding["pristine_verifier_images"]
        spec["resolved_sqsh"] = str(image)
        return spec
    if not image.is_relative_to(root) and not image.is_relative_to(Path(manifest["immutable_release_root"]).resolve()):
        raise ValueError("Pinned image resolves outside approved immutable releases")
    stat = image.stat()
    if stat.st_size != spec["bytes"] or stat.st_mtime_ns != spec["mtime_ns"] or stat.st_mode & 0o222:
        raise ValueError("Pinned image identity/permissions changed")
    spec["resolved_sqsh"] = str(image)
    return spec


def image_spec(reference: str) -> dict:
    """Keep image-admission faults observable even when a task catches exceptions."""
    try:
        return _image_spec(reference)
    except (OSError, ValueError, KeyError):
        _fault("pristine_image_admission_failed")
        raise


def container_image(container: str) -> str:
    state = Path(os.environ["SAAS_ENROOT_STATE_DIR"])
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", container):
        raise ValueError("Unsafe container name")
    binding = json.loads((state / (container + ".image.json")).read_text())
    spec = image_spec(binding["image_id"])
    if binding["sqsh"] != spec["sqsh"]:
        raise ValueError("Container image binding differs from pinned release")
    return spec["image_id"]


def _kill_owned(record: dict) -> None:
    pid = record.get("pid")
    for field in ("network_pid", "pid"):
        target = record.get(field)
        if type(target) is not int or target <= 1:
            continue
        try:
            command = Path(f"/proc/{target}/cmdline").read_bytes().split(b"\0")
            owned = (
                record["name"].encode() in command
                if field == "pid"
                else (command and Path(os.fsdecode(command[0])).name == "slirp4netns" and str(pid).encode() in command)
            )
            if owned:
                os.killpg(target, signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError):
            pass


def cleanup(directory: Path) -> list[dict]:
    journal = directory / "pristine-runs.jsonl"
    rows = [json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
    latest = {r["name"]: r for r in rows}
    for name, row in latest.items():
        if not re.fullmatch(r"saas-pristine-[0-9]+-[a-f0-9]{12}", name):
            raise ValueError("Invalid owned pristine container record")
        if not row.get("cleaned"):
            _kill_owned(row)
            subprocess.run(["enroot", "remove", "-f", name], capture_output=True, text=True, timeout=120)
            data = Path(os.environ["ENROOT_DATA_PATH"]) / name
            if data.exists():
                raise RuntimeError("Pristine container cleanup failed")
    return rows


@contextmanager
def pristine_scope(directory: str, evidence: Path):
    root = Path(directory)
    try:
        yield
    finally:
        rows = cleanup(root)
        if rows:
            evidence.write_text(json.dumps({"executions": rows, "actor_state_reused": False}, indent=2))


def run_pristine(reference: str, entrypoint: str, args: list[str]) -> int:
    from saas_bench.enroot_slot import (
        _SLIRP_BIN,
        _SLIRP_LIB,
        _ensure_created,
        _netns_interface_ready,
        _private_namespaces_ready,
        _uid_runtime_env_mounts,
    )

    spec = image_spec(reference)
    if not spec.get("allow_pristine_verification"):
        raise ValueError("Pristine commands are not enabled for this image")
    state = Path(os.environ["SAAS_VERIFIER_PRISTINE_STATE"])
    journal = state / "pristine-runs.jsonl"
    name = "saas-pristine-" + str(os.getpid()) + "-" + uuid.uuid4().hex[:12]
    record = {"name": name, "image_id": spec["image_id"], "sqsh_sha256": spec["sha256"], "started": time.time()}
    _append(journal, record)
    stage = Path(tempfile.mkdtemp(prefix=name + "-", dir=state))
    process = None
    network = None
    try:
        _ensure_created(name, Path(spec["resolved_sqsh"]))
        envs, mounts = _uid_runtime_env_mounts([])
        wd = spec.get("working_dir") or "/"
        import shlex

        rc = stage / "rc"
        rc.write_text(
            "if [ -s /etc/rc.local ]; then . /etc/rc.local; fi\ncd "
            + shlex.quote(wd)
            + ' || exit 1\nprintf ready > /saas-verifier-run/started\nexec "$@"\n'
        )
        mounts += [
            "-m",
            str(rc) + ":/etc/rc:none:x-create=file,bind,ro",
            "-m",
            str(stage) + ":/saas-verifier-run:none:x-create=dir,bind",
        ]
        resolver = stage / "resolv.conf"
        resolver.write_text("nameserver 10.0.2.3\noptions timeout:2 attempts:2\n")
        mounts += ["-m", str(resolver) + ":/etc/resolv.conf:none:x-create=file,bind,ro"]
        gate = stage / "network-ready"
        command = [
            "unshare",
            "--user",
            "--map-root-user",
            "--net",
            "--pid",
            "--fork",
            "--kill-child=SIGKILL",
            "--mount-proc",
            "bash",
            "-c",
            'ip link set lo up; ready="$1"; shift; while [ ! -e "$ready" ]; do sleep 0.05; done; exec "$@"',
            "saas-verifier-pristine",
            str(gate),
            "enroot",
            "start",
            "--root",
            "--rw",
            *envs,
            *mounts,
            name,
            entrypoint,
            *args,
        ]
        parent = os.getpid()

        def parent_death_signal():
            if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
                os._exit(125)
            if os.getppid() != parent:
                os._exit(125)

        env = dict(os.environ, ENROOT_MOUNT_HOME="n", ENROOT_LOGIN_SHELL="no")
        # Trusted command execution must not inherit model/judge credentials.
        for key in list(env):
            if key.endswith(("API_KEY", "TOKEN")) or key in {"LLM_BASE_URL", "JUDGE_BASE_URL", "MINDRA_BASE_URL"}:
                env.pop(key)
        process = subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            preexec_fn=parent_death_signal,
        )
        record = {**record, "pid": process.pid}
        _append(journal, record)
        deadline = time.monotonic() + 10
        while not _private_namespaces_ready(process.pid):
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("Pristine namespaces did not start")
            time.sleep(0.05)
        network_env = dict(env)
        network_env["LD_LIBRARY_PATH"] = str(_SLIRP_LIB) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        with (stage / "network.log").open("wb") as network_log:
            network = subprocess.Popen(
                [str(_SLIRP_BIN), "--configure", "--mtu=65520", "--disable-host-loopback", str(process.pid), "tap0"],
                env=network_env,
                stdout=network_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=parent_death_signal,
            )
        record["network_pid"] = network.pid
        _append(journal, record)
        deadline = time.monotonic() + 15
        while not _netns_interface_ready(process.pid, "tap0"):
            if process.poll() is not None or network.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("Pristine outbound network did not become ready")
            time.sleep(0.1)
        gate.touch()
        output, errors = process.communicate(timeout=300)
        import sys

        sys.stdout.buffer.write(output)
        sys.stderr.buffer.write(errors)
        if not (stage / "started").is_file():
            _fault("pristine_runtime_start_failed")
        record.update(returncode=process.returncode, command_started=(stage / "started").is_file())
        return process.returncode
    except BaseException:
        _fault("pristine_runtime_execution_failed")
        raise
    finally:
        if network is not None and network.poll() is None:
            network.terminate()
            try:
                network.wait(timeout=10)
            except subprocess.TimeoutExpired:
                network.kill()
                network.wait()
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        subprocess.run(["enroot", "remove", "-f", name], capture_output=True, text=True, timeout=120)
        data = Path(os.environ["ENROOT_DATA_PATH"]) / name
        record.update(cleaned=not data.exists(), completed=time.time())
        _append(journal, record)
        if data.exists():
            _fault("pristine_runtime_cleanup_failed")
        shutil.rmtree(stage)
