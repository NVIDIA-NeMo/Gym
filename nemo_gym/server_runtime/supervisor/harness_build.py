# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare commit-pinned CLI artifacts once, before starting the agent workers."""

import hashlib
import json
import logging
import os
import shlex
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from nemo_gym.config.global_config import CACHE_DIR_KEY_NAME, get_global_config_dict
from nemo_gym.config.harness_version import HarnessBuild
from nemo_gym.sandbox.api import Sandbox
from nemo_gym.sandbox.config import resolve_provider_config, resolve_provider_metadata
from nemo_gym.sandbox.providers.base import SandboxSpec
from nemo_gym.utils.install_lock import install_lock


LOG = logging.getLogger(__name__)
_BUILD_SCRIPT = Path(__file__).with_name("build_harness.sh")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _build_in_sandbox(name: str, repo: str, commit: str, destination: Path, provider: str | None) -> tuple[str, str]:
    global_config = get_global_config_dict()
    provider = "harness_build_sandbox" if "harness_build_sandbox" in global_config else provider or "sandbox"
    config = resolve_provider_config(provider, global_config)
    if "local" in config:
        raise ValueError("Use an isolated harness_build_sandbox to build a harness commit")
    # Some providers share /tmp with other builds, even across supervisors.
    root = f"/tmp/gym-harness-{uuid4().hex}"
    script = f"{root}.sh"
    spec = SandboxSpec(
        image="node:24.22.3-bookworm",
        ttl_s=3600,
        # OpenClaw's bundler allows a 12 GiB V8 heap. Leave room for native memory and child processes.
        resources={"memory_mib": 16 * 1024} if name == "openclaw" else {},
        files={script: _BUILD_SCRIPT.read_text()},
        metadata=resolve_provider_metadata(provider, global_config),
    )
    LOG.info("Building %s from %s@%s in a fresh sandbox", name, repo, commit)
    with Sandbox(config, spec) as sandbox:
        sandbox.start()
        try:
            result = sandbox.exec(shlex.join(["bash", script, name, repo, commit, root]), timeout_s=3300)
            if result.return_code != 0 or result.error_type is not None:
                raise ValueError(
                    f"Could not build {name} from {repo}@{commit} (exit {result.return_code}, error={result.error_type}). "
                    f"{(result.stderr or result.stdout or '')[-2000:]}"
                )
            sandbox.download(f"{root}/artifact", destination)
            sandbox.download(f"{root}/receipt", destination.parent / "receipt")
        finally:
            cleanup = sandbox.exec(shlex.join(["rm", "-rf", "--", root, script]), timeout_s=120)
            if cleanup.error_type is not None or cleanup.return_code != 0:
                LOG.warning("Failed to remove build directory %s: %s", root, cleanup.error_type or cleanup.stderr)
    version, digest = (destination.parent / "receipt").read_text().split()
    return version, digest


def build_harness(name: str, repo: str, commit: str, *, sandbox_provider: str | None) -> HarnessBuild:
    """Build once per source and check the selected artifact before each use."""
    # A resumed job gets a fresh checkout. Rebuilding the same commit can change the recorded digest.
    cache = os.environ.get("NEMO_GYM_BENCH_DIR") or get_global_config_dict()[CACHE_DIR_KEY_NAME]
    root = Path(cache) / "harness_builds" / name
    directory = root / hashlib.sha256(f"{repo}@{commit}".encode()).hexdigest()
    artifact = directory / ("opencode" if name == "opencode" else "openclaw.tgz")
    manifest = directory / "manifest.json"
    with install_lock(directory.with_suffix(".lock")):
        if not directory.exists():
            with tempfile.TemporaryDirectory(dir=root) as staging:
                target = Path(staging) / artifact.name
                # serve_benchmark can run inside an event loop, where the synchronous Sandbox cannot start.
                with ThreadPoolExecutor(max_workers=1) as worker:
                    version, digest = worker.submit(
                        _build_in_sandbox, name, repo, commit, target, sandbox_provider
                    ).result()
                build = HarnessBuild(repo=repo, commit=commit, version=version, sha256=digest, path=str(artifact))
                if digest != _digest(target):
                    raise ValueError(f"Downloaded {name} artifact digest mismatch for {repo}@{commit}")
                target.chmod(0o644)  # Uploads can preserve the mode but change the owner.
                (target.parent / manifest.name).write_text(build.model_dump_json(exclude={"path"}))
                try:
                    target.parent.rename(directory)
                    return build
                except OSError:
                    # install_lock can run unlocked on shared filesystems. Verify the winner below.
                    if not directory.exists():
                        raise
    build = HarnessBuild(**json.loads(manifest.read_text()), path=str(artifact))
    if (build.repo, build.commit, build.sha256) != (repo, commit, _digest(artifact)):
        raise ValueError(f"Cached {name} source or digest mismatch for {repo}@{commit}. Remove {directory} and retry.")
    return build
