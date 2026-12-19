# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provision only the real author parser needed by this component's verifier fixtures.

This is test setup, not the gameplay/perception evaluator or server startup.
The downloaded MIT source is verified against Gym's existing source manifest.
"""

import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from benchmarks.vs_bench.reference_identity import AUTHOR_REVISION, validate_author_checkout


COMPONENT = Path(__file__).resolve().parent
LOCK = COMPONENT / "tests/runtime/requirements.lock"
BUILD_LOCK = COMPONENT / "tests/runtime/build-requirements.lock"
SOURCE_SHA256 = "5a64486d89463f653e6d5ed73217b10d7f5c4efe82db67e028caa6573b8f5e81"
PYTHON_VERSION = "3.10.19"


def runtime_cache() -> Path:
    """Use a provider-selected writable cache, or this checkout's ignored cache."""
    root = Path(os.environ.get("VS_BENCH_VERIFIER_CACHE", COMPONENT / ".cache/verifier"))
    identity = hashlib.sha256(
        LOCK.read_bytes() + BUILD_LOCK.read_bytes() + SOURCE_SHA256.encode() + PYTHON_VERSION.encode()
    ).hexdigest()
    return root.resolve() / identity


def verifier_paths() -> tuple[Path, Path]:
    """Read provisioned paths without network access; reject partial or stale setup."""
    source, python = os.environ.get("VS_BENCH_AUTHOR_ROOT"), os.environ.get("VS_BENCH_AUTHOR_PYTHON")
    if source is not None or python is not None:
        if not source or not python:
            raise ValueError("Set both VS_BENCH_AUTHOR_ROOT and VS_BENCH_AUTHOR_PYTHON, or neither")
    else:
        cache = runtime_cache()
        receipt = cache / "ready.json"
        if not receipt.is_file():
            raise RuntimeError("Run gym env test --resources-server vs_bench_reference to prepare verifier fixtures")
        record = json.loads(receipt.read_text())
        source, python = record["source"], record["python"]
        # uv's venv Python is a symlink to its managed interpreter outside this cache.
        if not Path(source).resolve().is_relative_to(cache) or not Path(python).parent.resolve().is_relative_to(cache):
            raise ValueError("Verifier runtime receipt points outside its cache")
    validate_author_checkout(str(source), str(python))
    return Path(source), Path(python)


def download_author_source(build: Path) -> Path:
    """Download and verify the pinned author archive before extracting it."""
    archive = build / "source.tar.gz"
    url = f"https://codeload.github.com/zelaix/VS-Bench/tar.gz/{AUTHOR_REVISION}"
    with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as output:
        shutil.copyfileobj(response, output)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("VS-Bench author archive checksum mismatch")
    with tarfile.open(archive) as source_tar:
        source_tar.extractall(build, filter="data")
    source = build / f"VS-Bench-{AUTHOR_REVISION}"
    return source


def prepare_verifier_runtime() -> tuple[Path, Path]:
    """Prepare once under a process lock; leave failed attempts without a ready receipt."""
    if "VS_BENCH_AUTHOR_ROOT" in os.environ or "VS_BENCH_AUTHOR_PYTHON" in os.environ:
        return verifier_paths()
    cache = runtime_cache()
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (cache / "ready.json").is_file():
            return verifier_paths()
        uv = shutil.which("uv")
        if uv is None:
            raise RuntimeError("uv is required to prepare VS-Bench verifier fixtures")
        build = Path(tempfile.mkdtemp(prefix="build-", dir=cache))
        source = download_author_source(build)
        # Venv paths stay fixed: relocating them breaks executable shebangs.
        python = build / "venv/bin/python"
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in {"VIRTUAL_ENV", "PYTHONPATH", "UV_OVERRIDE", "UV_CONSTRAINT", "UV_BUILD_CONSTRAINT"}
        }
        subprocess.run(
            [uv, "--no-config", "venv", "--python", PYTHON_VERSION, str(python.parent.parent)],
            check=True,
            env=env,
            cwd=build,
            timeout=300,
        )
        if platform.system() == "Linux" and platform.machine() == "aarch64":
            # OpenSpiel 1.4 has no ARM64 wheel. Use the evaluator's compatible
            # CMake and the system C++ compiler rather than assuming clang++.
            subprocess.run(
                [
                    uv,
                    "--no-config",
                    "pip",
                    "install",
                    "--python",
                    str(python),
                    "--require-hashes",
                    "-r",
                    str(BUILD_LOCK),
                ],
                check=True,
                env=env,
                timeout=300,
            )
            env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
            env.setdefault("CC", "cc")
            env.setdefault("CXX", "c++")
        subprocess.run(
            [uv, "--no-config", "pip", "install", "--python", str(python), "--require-hashes", "-r", str(LOCK)],
            check=True,
            env=env,
            timeout=600,
        )
        validate_author_checkout(str(source), str(python))
        probe = subprocess.run(
            [str(python), str(COMPONENT.parents[1] / "benchmarks/vs_bench/reference_reasoning.py"), str(source)],
            input=json.dumps(
                {
                    "game": "kuhn_poker",
                    "answer": '{"action":"<PASS>"}',
                    "legal_actions": {"0": "<PASS>"},
                    "next_action": [0],
                }
            ),
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        if json.loads(probe.stdout).get("correct") is not True:
            raise RuntimeError("Provisioned author parser failed its scoring probe")
        pending = cache / "ready.json.tmp"
        pending.write_text(json.dumps({"source": str(source), "python": str(python)}))
        pending.replace(cache / "ready.json")
        return verifier_paths()
