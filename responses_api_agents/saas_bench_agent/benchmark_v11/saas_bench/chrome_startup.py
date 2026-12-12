# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/chrome_startup.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/chrome_startup.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Opt-in local Chrome profiles, bounded startup and retained diagnostics."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


POLICY = "isolated_local_v1"
STDERR_LIMIT = 65536


def available_port() -> int:
    """Ask the kernel for a bindable port, including non-listening/TIME_WAIT use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _local_root(root: Path) -> Path:
    root = root.resolve(strict=True)
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        mount = Path(left.split()[4].replace("\\040", " "))
        if root.is_relative_to(mount):
            mounts.append((len(mount.parts), right.split()[0]))
    filesystem = max(mounts)[1] if mounts else "unknown"
    if filesystem not in {"tmpfs", "ext4", "xfs", "btrfs", "zfs", "overlay"}:
        raise ValueError("Chrome ephemeral root must be node-local, got " + filesystem)
    if root == Path("/") or root.is_relative_to("/root") or root.is_relative_to("/home"):
        raise ValueError("Forbidden Chrome ephemeral root")
    return root


def _write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _stderr_reader(pipe, path: Path) -> None:
    tail = b""
    try:
        while True:
            chunk = os.read(pipe.fileno(), 4096)
            if not chunk:
                break
            tail = (tail + chunk)[-STDERR_LIMIT:]
            path.write_bytes(tail)
    except (OSError, ValueError):
        pass
    finally:
        pipe.close()
        path.write_bytes(tail)


def stop(proc: subprocess.Popen, reader: threading.Thread | None = None) -> None:
    reader = reader or getattr(proc, "_saas_stderr_reader", None)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    finally:
        if reader is not None:
            reader.join(timeout=2)


def start_chrome(
    executable_path: str,
    port: int,
    initial_url: str = "about:blank",
    *,
    timeout: float = 45,
    attempts: int = 2,
    cancel_event=None,
) -> tuple[subprocess.Popen, str]:
    """Retry browser startup only, before any model request or task execution.

    Return the owned ephemeral session directory for the native actor's existing
    cleanup. Retained logs stay outside it; real home directories are untouched.
    """
    if not 0 < timeout <= 60 or attempts not in (1, 2):
        raise ValueError("Chrome startup must remain bounded to at most 2x60 seconds")
    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("Invalid Chrome CDP port")
    destination = os.environ.get("SAAS_CHROME_DIAGNOSTIC_DIR")
    if not destination or not Path(destination).is_absolute():
        raise ValueError("Explicit absolute SAAS_CHROME_DIAGNOSTIC_DIR required")
    logs = Path(destination).resolve()
    if logs == Path("/") or logs.is_relative_to("/root") or logs.is_relative_to("/home"):
        raise ValueError("Chrome diagnostics must be outside real homes")
    logs.mkdir(parents=True, exist_ok=True, mode=0o700)
    local = _local_root(Path(os.environ.get("SAAS_CHROME_LOCAL_ROOT", "/tmp")))
    errors = []
    for attempt in range(attempts):
        session = Path(tempfile.mkdtemp(prefix="saas-chrome-", dir=local))
        record = Path(tempfile.mkdtemp(prefix="startup-", dir=logs))
        profile, temporary, runtime = (session / name for name in ["profile", "tmp", "runtime"])
        for path in [profile, temporary, runtime]:
            path.mkdir(mode=0o700)
        state = {
            "policy": POLICY,
            "attempt": attempt,
            "port": port,
            "profile_is_node_local": True,
            "ephemeral_session": str(session),
            "stderr_path": str(record / "stderr.log"),
            "started_at": time.time(),
            "executable": executable_path,
            "status": "starting",
        }
        _write(record / "status.json", state)
        (record / "stderr.log").write_bytes(b"")
        proc = None
        reader = None
        started = time.monotonic()
        try:
            env = dict(os.environ, TMPDIR=str(temporary), XDG_RUNTIME_DIR=str(runtime))
            proc = subprocess.Popen(
                [
                    executable_path,
                    f"--remote-debugging-port={port}",
                    f"--user-data-dir={profile}",
                    "--headless",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    f"--window-size={os.environ.get('SAAS_CHROME_WINDOW_SIZE', '1280,720')}",
                    initial_url,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                start_new_session=True,
                env=env,
            )
            state["pid"] = proc.pid
            reader = threading.Thread(target=_stderr_reader, args=(proc.stderr, record / "stderr.log"), daemon=True)
            reader.start()
            proc._saas_stderr_reader = reader
            last_error = ""
            while time.monotonic() - started < timeout:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Chrome startup cancelled")
                if proc.poll() is not None:
                    raise RuntimeError(f"Chrome exited during startup: returncode={proc.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1) as response:
                        version = json.load(response)
                    websocket = urlparse(version.get("webSocketDebuggerUrl", ""))
                    if (
                        websocket.scheme != "ws"
                        or websocket.hostname not in ["127.0.0.1", "localhost", "::1"]
                        or websocket.port != port
                        or not websocket.path.startswith("/devtools/browser/")
                    ):
                        raise ValueError("Invalid Chrome CDP identity")
                    if proc.poll() is not None:
                        raise RuntimeError("Chrome exited before CDP admission")
                    state.update(
                        status="ready",
                        seconds=time.monotonic() - started,
                        browser=version.get("Browser"),
                        websocket_path=websocket.path,
                    )
                    _write(record / "status.json", state)
                    return proc, str(session)
                except (OSError, ValueError) as exc:
                    last_error = str(exc)[:300]
                time.sleep(0.2)
            raise TimeoutError(f"Chrome CDP port {port} not ready within {timeout}s: {last_error}")
        except BaseException as exc:
            state.update(
                status="failed" if isinstance(exc, Exception) else "interrupted",
                seconds=time.monotonic() - started,
                error_type=type(exc).__name__,
                error=str(exc)[:1200],
            )
            if proc is not None:
                try:
                    stop(proc, reader)
                except Exception as cleanup:
                    state["cleanup_error"] = str(cleanup)[:1000]
                    _write(record / "status.json", state)
                    raise RuntimeError("Chrome cleanup incomplete; no startup retry: " + str(record)) from exc
            state["returncode"] = proc.returncode if proc is not None else None
            _write(record / "status.json", state)
            errors.append(str(exc))
            shutil.rmtree(session)
            if not isinstance(exc, Exception) or cancel_event is not None and cancel_event.is_set():
                raise
    raise RuntimeError(
        "Chrome startup failed after bounded attempts; diagnostics: " + str(logs) + "; " + "; ".join(errors)
    )
