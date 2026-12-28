# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare commit-pinned CLI artifacts once, before starting the agent workers."""

import hashlib
import json
import logging
import re
import shlex
import tempfile
from pathlib import Path
from uuid import uuid4

from omegaconf import DictConfig

from nemo_gym import CACHE_DIR
from nemo_gym.config.global_config import CACHE_DIR_KEY_NAME
from nemo_gym.config.harness_version import HarnessBuild
from nemo_gym.sandbox.api import Sandbox
from nemo_gym.sandbox.config import resolve_provider_config, resolve_provider_metadata
from nemo_gym.sandbox.providers.base import SandboxSpec


LOG = logging.getLogger(__name__)
_BUILD_SCRIPT = Path(__file__).with_name("build_harness.sh")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _build_in_sandbox(
    name: str, repo: str, commit: str, destination: Path, *, provider: str, global_config: DictConfig
) -> tuple[str, str]:
    config = resolve_provider_config(provider, global_config)
    if "local" in config:
        raise ValueError("Use an isolated harness_build_sandbox to build a harness commit")
    # Some providers share /tmp with other builds, even across supervisors.
    root = f"/tmp/gym-harness-{uuid4().hex}"
    script = f"{root}.sh"
    spec = SandboxSpec(
        image="node:24.22.3-bookworm",
        ttl_s=3600,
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
                    f"Check the revision, Git and Node.js installation and builder network access. "
                    f"{(result.stderr or result.stdout or '')[-2000:]}"
                )
            sandbox.download(f"{root}/artifact", destination)
            receipt = destination.parent / "receipt"
            sandbox.download(f"{root}/receipt", receipt)
        finally:
            cleanup = sandbox.exec(shlex.join(["rm", "-rf", "--", root, script]), timeout_s=120)
            if cleanup.error_type is not None or cleanup.return_code != 0:
                LOG.warning("Failed to remove build directory %s: %s", root, cleanup.error_type or cleanup.stderr)
    version, digest = receipt.read_text().split()
    receipt.unlink()
    return version, digest


def build_harness(
    name: str, repo: str, commit: str, *, settings: DictConfig, global_config: DictConfig
) -> HarnessBuild:
    """Publish a complete build atomically and verify its identity before every reuse."""
    root = Path(global_config.get(CACHE_DIR_KEY_NAME) or CACHE_DIR).resolve() / "harness_builds" / name
    directory = root / hashlib.sha256(f"{repo}@{commit}".encode()).hexdigest()
    artifact = directory / ("opencode" if name == "opencode" else "openclaw.tgz")
    if not directory.exists():
        root.mkdir(parents=True, exist_ok=True)
        provider = settings.get("sandbox_provider") or "sandbox"
        if "harness_build_sandbox" in global_config:
            provider = "harness_build_sandbox"
        with tempfile.TemporaryDirectory(dir=root) as staging:
            target = Path(staging) / artifact.name
            version, digest = _build_in_sandbox(
                name, repo, commit, target, provider=provider, global_config=global_config
            )
            if digest != _digest(target):
                raise ValueError(f"Downloaded {name} artifact digest mismatch for {repo}@{commit}")
            # Providers can copy the host mode but change ownership to root on upload.
            if name == "opencode":
                target.chmod(0o644)
            manifest = {"repo": repo, "commit": commit, "version": version, "sha256": digest}
            (target.parent / "manifest.json").write_text(json.dumps(manifest))
            try:
                target.parent.rename(directory)
            except OSError:
                # Another supervisor may have published first. Validate its actual bytes below.
                if not directory.exists():
                    raise
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("repo") != repo or manifest.get("commit") != commit or manifest.get("sha256") != _digest(artifact):
        raise ValueError(f"Cached {name} source or digest mismatch for {repo}@{commit}. Remove {directory} and retry.")
    version = manifest["version"]
    pattern = r"\d+\.\d+\.\d+" if name == "opencode" else r"\d+\.\d+\.\d+(?:-\d+)?"
    if not re.fullmatch(pattern, version):
        raise ValueError(f"Unsupported {name} package version {version!r} at {repo}@{commit}")
    return HarnessBuild(**manifest, path=str(artifact))
