# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side helpers for running Hermes locally and building the runtime uploaded to task sandboxes."""

import ast
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import tomllib
from pathlib import Path

from nemo_gym import CACHE_DIR
from nemo_gym.config import CACHE_DIR_KEY_NAME, maybe_get_global_config_dict
from nemo_gym.sandbox import SandboxPlatform


# Wheel metadata reports 0.0.0 and wheels omit runtime assets.
with Path(__file__).with_name("pyproject.toml").open("rb") as metadata:
    _RUNTIME = tomllib.load(metadata)["tool"]["nemo-gym"]["hermes"]
HERMES_DEFAULT_SOURCE = _RUNTIME["source"]
HERMES_SOURCE = os.environ.get("HERMES_SPEC") or HERMES_DEFAULT_SOURCE
HERMES_PYTHON_VERSION = _RUNTIME["python-version"]
HERMES_COMMIT = HERMES_SOURCE.rsplit("@", 1)[1]
HERMES_EXCLUDED_PROGRAMS = tuple(sorted(_RUNTIME["excluded-programs"]))
# Hermes's own check runs each packed program in the sandbox. Without a program Hermes degrades silently, so setup fails.
PROGRAM_CHECK = """
import json, pathlib, sys
from pm.registry import get_package
from pm.store import current_target
programs = pathlib.Path(sys.prefix, "hermes-programs")
for name, program in json.loads((programs / "programs.json").read_text()).items():
    if reason := get_package(name).verify(programs / program["entry"], current_target()):
        sys.exit(f"Hermes cannot run its {name} in this sandbox: {reason}")
"""
PROGRAM_PACKER = Path(__file__).with_name("pack_programs.py")


@functools.cache
def source_checkout(source_spec: str = HERMES_SOURCE) -> Path:
    """Publish the verified checkout atomically in the host cache for local workers and sandbox bundle builds."""
    import fcntl

    cache = Path((maybe_get_global_config_dict() or {}).get(CACHE_DIR_KEY_NAME) or CACHE_DIR)
    repository, separator, revision = source_spec.removeprefix("git+").rpartition("@")
    if not separator or not repository.startswith("https://") or not revision or revision.startswith("-"):
        raise ValueError(f"Expected a git+https Hermes checkout with an explicit revision, got {source_spec!r}")
    cache_key = hashlib.sha256(source_spec.encode()).hexdigest()[:20]
    directory = cache / "hermes" / cache_key
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "source"
    with (directory / ".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not source.exists():
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                checkout = Path(temporary) / "source"
                subprocess.run(["git", "init", "-q", str(checkout)], check=True)
                subprocess.run(["git", "fetch", "--depth=1", repository, revision], cwd=checkout, check=True)
                subprocess.run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=checkout, check=True)
                checkout.rename(source)
        if (
            len(revision) == 40
            and subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip() != revision
        ):
            raise RuntimeError(f"Unexpected Hermes source revision in {source}")
    return source


HERMES_MIN_GLIBC_MINOR = 28
_HOST_PYTHON_LOCK = threading.Lock()


def host_python() -> Path:
    """Return the host interpreter used by the local worker.

    Reuse a prebuilt Hermes environment or run ``uv sync`` on the host with the upstream lock and MCP extra.
    Concurrent first calls (one per request thread) share one installation.
    """
    with _HOST_PYTHON_LOCK:
        return _host_python()


def _require_supported_glibc() -> None:
    """Refuse a task image whose glibc cannot load the portable runtime, as a session seed does."""
    try:
        name, _, version = (os.confstr("CS_GNU_LIBC_VERSION") or "").partition(" ")
    except (ValueError, OSError):
        name, version = "", ""
    if name != "glibc" or tuple(int(part) for part in version.split(".")[:2]) < (2, HERMES_MIN_GLIBC_MINOR):
        raise RuntimeError(
            f"Hermes requires glibc 2.{HERMES_MIN_GLIBC_MINOR} or newer for its locked wheels. "
            f"This image reports {name or 'no glibc'} {version}".rstrip()
        )


def bundled_host_source() -> str | None:
    """Return the validated source from the installed portable worker's manifest, when present."""
    manifest = Path(sys.prefix) / "hermes-runtime" / "hermes-source"
    if not manifest.is_file():
        return None
    recorded = json.loads(manifest.read_text())
    expected = os.environ.get("HERMES_SPEC") or recorded["source"]
    if recorded["default"] != HERMES_DEFAULT_SOURCE or recorded["source"] != expected:
        raise RuntimeError(f"Portable Hermes at {manifest.parent} was built from a different source")
    return recorded["source"]


@functools.cache
def _host_python() -> Path:
    if bundled_host_source() is not None:
        if sys.platform == "linux":
            _require_supported_glibc()
        prefix = Path(sys.prefix) / "hermes-runtime"
        python = prefix / "bin/python3"
        # Portable bundles bypass the sandbox installer. Check in the task image, where the binaries will run.
        # A bundle built before Gym packed programs has no such directory.
        if (prefix / "hermes-programs").is_dir():
            result = subprocess.run(
                [python, "-I", "-c", PROGRAM_CHECK], capture_output=True, text=True, errors="replace", timeout=120
            )
            if result.returncode:
                raise RuntimeError(f"Portable Hermes program check failed: {result.stderr[-2000:]}")
        return python
    source = source_checkout()
    env = os.environ.copy()
    environment = source.parent / f"venv-{HERMES_PYTHON_VERSION}"
    env["UV_PROJECT_ENVIRONMENT"] = str(environment)
    subprocess.run(
        ["uv", "sync", "--frozen", "--no-dev", "--extra", "mcp", "--python", HERMES_PYTHON_VERSION],
        check=True,
        cwd=source,
        env=env,
    )
    return environment / "bin/python"


@functools.cache
def builtin_toolsets() -> frozenset[str]:
    """Read the built-in toolset names from the pinned source, so the Agent Server can detect conflicting MCP grants.

    This parses ``toolsets.py`` instead of importing it, so a session that runs Hermes only in its sandbox does not
    install Hermes on the Agent Server host.
    """
    tree = ast.parse((source_checkout() / "toolsets.py").read_text())
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "TOOLSETS" for target in node.targets)
            and isinstance(node.value, ast.Dict)
            and all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in node.value.keys)
        ):
            return frozenset(key.value for key in node.value.keys)
    raise RuntimeError(f"Could not read the TOOLSETS literal from Hermes {HERMES_COMMIT} toolsets.py")


def stage_source(source: Path, site_packages: Path) -> None:
    """Copy the host checkout and its runtime assets into the bundle's local site-packages staging directory."""
    tree = site_packages / "hermes-source"
    skip = shutil.ignore_patterns(".git", ".venv", "__pycache__")

    def ignore(directory: str, names: list[str]) -> set[str]:
        # Upstream's tests, documentation site and desktop apps are not part of the runtime.
        top_level = {"tests", "website", "apps"} if Path(directory) == source else set()
        return set(skip(directory, names)) | (top_level & set(names))

    shutil.copytree(source, tree, symlinks=True, ignore=ignore)
    (site_packages / "hermes-source.pth").write_text("hermes-source\n")


def stage_programs(source: Path, destination: Path, *, platform: SandboxPlatform, excluded: tuple[str, ...]) -> None:
    """Pack the programs Hermes installs into ``destination``, built for ``platform``, with Hermes's own installer.

    Its downloads stay beside the source checkout in the host cache, so another build needs no network.
    """
    # Hermes's name for the platform: linux-x64, linux-arm64, or the same with -musl.
    architecture = {"x86_64": "x64", "aarch64": "arm64"}[platform.arch]
    target = f"linux-{architecture}" + ("-musl" if platform.libc == "musl" else "")
    destination.mkdir()
    with tempfile.TemporaryDirectory() as home:
        subprocess.run(
            [sys.executable, "-B", PROGRAM_PACKER, source, destination, target] + list(excluded),
            # Hermes installs into HERMES_RUNTIME_DIR and keeps partial downloads in HERMES_HOME.
            env={**os.environ, "HERMES_RUNTIME_DIR": str(source.parent / "programs"), "HERMES_HOME": home},
            check=True,
        )
