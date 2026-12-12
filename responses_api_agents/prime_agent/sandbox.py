# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prime Agent runtime, input staging and artifact capture over Gym's shared sandbox lifecycle."""

import asyncio
import base64
import hashlib
import io
import json
import logging
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from shlex import quote

from nemo_gym.agents import (
    HARNESS_RUNNER_FILE,
    HARNESS_RUNNER_SCRIPT,
    AgentSeedRejectedError,
    AgentSessionState,
    SandboxCommand,
    SandboxSession,
    shell_assignments,
)
from nemo_gym.agents.utils.release_assets import release_checksums
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import read_text, upload_text
from nemo_gym.trajectory import AgentObservationBundle
from responses_api_agents.prime_agent.runtime_lock import stage_runtime_inputs


LOG = logging.getLogger(__name__)

PRIME_AGENT_VERSION = "0.7.0"
# The GitHub release package; its sha256 matches the SHA256SUMS published with the release on Prime's download host.
PRIME_AGENT_PACKAGE_URL = (
    "https://github.com/PrimeIntellect-ai/prime-agent/releases/download/v0.7.0/prime-agent-0.7.0.tgz"
)
PRIME_AGENT_PACKAGE_SHA256 = (
    "88b6578518c72cd51a825bc80f28e0fef9a64c67de4a7d6fd7afd7ca1b34da0b"  # pragma: allowlist secret
)
# Release dependencies use an R2 host in their manifests. Fetch the identical, pinned GitHub release assets and
# rewrite only those URLs to uploaded local archives, including the core package's transitive AI dependency.
# The sha256 values match the GitHub release asset digests and the release's SHA256SUMS.
PRIME_RELEASE_PACKAGES = {
    "prime-agent": PRIME_AGENT_PACKAGE_SHA256,
    "prime-agent-ai": "7cdbb3e835f48dd103325f7a351ce540b27af4d161aeb9c7b9bdcc12fe7909af",  # pragma: allowlist secret
    "prime-agent-core": "0313373089831d9a2ce06e874fab8b9c05762c0094ff9fc202908cf7db7f99cd",  # pragma: allowlist secret
    "prime-agent-tui": "3225f7f92e87db80fe2c9005d1f7770735ae625c32935ef2283688fc9bd33951",  # pragma: allowlist secret
}
PRIME_RELEASE_URL = PRIME_AGENT_PACKAGE_URL.rsplit("/", 1)[0]
PRIME_DEPENDENCY_URL = f"https://pub-728493de92a943e2a9b2d17b4719f318.r2.dev/releases/v{PRIME_AGENT_VERSION}"
# The manifest fields npm installs from.
DEPENDENCY_FIELDS = ("dependencies", "optionalDependencies", "peerDependencies")


NODE_VERSION = "22.23.2"
# sha256 of the official Node.js builds, from https://nodejs.org/dist/v22.23.2/SHASUMS256.txt, keyed by `uname -m`.
NODE_SHA256 = {
    "x86_64": "b294a556e639d64338823920e5866c21c02741742d2e1529ee1a225c1ec9252a",  # pragma: allowlist secret
    "aarch64": "013b59cfd2819703a6f4a14ab891fc46fc2a4e3f5bcd92de3fb4929b43e35b30",  # pragma: allowlist secret
}
NODE_ARCH = {"x86_64": "x64", "aarch64": "arm64"}
# Official GitHub release asset digests for the shared bootstrap's uv 0.10.12 archives.
UV_VERSION = "0.10.12"
UV_SHA256 = {
    "aarch64": "55bd1c1c10ec8b95a8c184f5e18b566703c6ab105f0fc118aaa4d748aabf28e4",  # pragma: allowlist secret - public release checksum
    "x86_64": "adccf40b5d1939a5e0093081ec2307ea24235adf7c2d96b122c561fa37711c46",  # pragma: allowlist secret - public release checksum
}
CLI = "lib/node_modules/prime-agent/dist/bundle/cli.js"
SESSION_ROOT = "/tmp/nemo-gym-prime-sessions"
RUNTIME_ROOT = "/tmp/nemo-gym-prime-runtime"
INSTALLER = "install_prime_runtime.sh"
# Bounds the stderr tail copied back to the agent server.
STDERR_TAIL_BYTES = 1024 * 1024


def _localize_release_package(source: Path, target: Path, replacements: dict[str, str]) -> str:
    """Copy a verified release archive to `target` with `replacements` applied to its manifest's dependency URLs.

    Members are streamed, never extracted, and the download cache is left unchanged. An archive whose manifest still
    names a remote dependency is refused, so npm in the sandbox never fetches an unverified tarball. Returns the
    sha256 of `target`, which the sandbox checks before npm reads it.
    """
    found_manifest = False
    # Every seed repacks the archives: level 6 keeps level 9's size at under half its CPU time.
    with tarfile.open(source, "r:gz") as original, tarfile.open(target, "w:gz", compresslevel=6) as localized:
        for member in original:
            data = original.extractfile(member) if member.isfile() else None
            if member.name == "package/package.json":
                if data is None:
                    raise ValueError(f"{source.name}: package/package.json must be a regular file")
                manifest = json.load(data)
                for field in DEPENDENCY_FIELDS:
                    dependencies = manifest.get(field) or {}
                    for name, value in dependencies.items():
                        dependencies[name] = replacements.get(value, value)
                        if "://" in dependencies[name]:
                            raise ValueError(f"{source.name}: {field} {name} still points at {value}")
                content = json.dumps(manifest).encode()
                member.size = len(content)
                data = io.BytesIO(content)
                found_manifest = True
            localized.addfile(member, data)
    if not found_manifest:
        raise ValueError(f"{source.name}: no package/package.json")
    return hashlib.sha256(target.read_bytes()).hexdigest()


@dataclass(frozen=True)
class PrimeArtifacts:
    """Prime Agent output copied before the sandbox connection is released, including partial runs."""

    stdout: str
    stderr: str


@dataclass
class PrimeSession(AgentSessionState):
    """Per-episode Prime Agent state; SandboxSession owns supervision, termination and release."""

    session: SandboxSession[PrimeArtifacts]
    provider_name: str
    sandbox_id: str | None
    runtime: str = ""

    task: asyncio.Task[NeMoGymResponse] | None = None
    activation_request: NeMoGymResponseCreateParamsNonStreaming | None = None
    observations: AgentObservationBundle | None = None

    version: str = PRIME_AGENT_VERSION
    native_release: bool = False

    def __post_init__(self) -> None:
        if not self.runtime:
            self.runtime = f"{RUNTIME_ROOT}-{self.version}-node-{NODE_VERSION}"

    @property
    def agent_dir(self) -> str:
        """PRIME_AGENT_CODING_AGENT_DIR: models, tools and state, outside the task repository and home."""
        return f"{self.session.session_dir}/agent"

    async def install(self, *, timeout: float) -> None:
        """Create the session directory and install (or reuse) Node.js and the pinned Prime Agent package.

        The agent server verifies Node, Python, uv and all four Prime release archives, then stages the shared
        dependency locks. npm ci verifies every registry artifact's locked integrity; uv constrains runtime and
        isolated build dependencies to tested versions. A recipe fingerprint prevents reuse of an older runtime.
        """
        # Shared host-side download cache for pinned sandbox assets.
        from responses_api_agents.miniswe_sandboxed_agent.bootstrap import (
            PYTHON_SHA256,
            bootstrap_assets,
            cached_download,
        )

        sandbox, directory = self.session.sandbox, self.session.session_dir
        prepared = await sandbox.exec(
            f"test -d {quote(self.session.workdir)} && umask 077 && mkdir -p {quote(self.agent_dir)}",
            cwd="/",
            timeout_s=timeout,
        )
        if prepared.return_code != 0 or prepared.error_type:
            raise RuntimeError(
                f"Cannot prepare the Prime Agent session directory: {prepared.stderr or prepared.stdout}"
            )
        await sandbox.upload(HARNESS_RUNNER_SCRIPT, f"{directory}/{HARNESS_RUNNER_FILE}")
        await sandbox.upload(Path(__file__).with_name(INSTALLER), f"{directory}/{INSTALLER}")
        arch = await sandbox.exec("uname -m", cwd="/", timeout_s=60)
        arch_name = {"amd64": "x86_64", "arm64": "aarch64"}.get(
            (arch.stdout or "").strip(), (arch.stdout or "").strip()
        )
        if arch_name not in NODE_SHA256:
            raise RuntimeError(f"No Node.js {NODE_VERSION} build for sandbox architecture {arch_name!r}")
        release_url = f"https://github.com/PrimeIntellect-ai/prime-agent/releases/download/v{self.version}"
        digests = {}
        if self.version != PRIME_AGENT_VERSION:
            digests = await release_checksums("PrimeIntellect-ai/prime-agent", self.version)
        native = f"prime-agent-{self.version}-linux-{NODE_ARCH[arch_name]}.tar.gz"
        self.native_release = native in digests
        checksum_pairs = []
        integrities = {} if self.version == PRIME_AGENT_VERSION else None
        if not self.native_release:
            packages = PRIME_RELEASE_PACKAGES
            if self.version != PRIME_AGENT_VERSION:
                packages = {}
                for package in PRIME_RELEASE_PACKAGES:
                    archive = f"{package}-{self.version}.tgz"
                    if archive not in digests:
                        raise AgentSeedRejectedError(
                            f"No published checksum for {native} or the npm package {archive} at {self.version}"
                        )
                    packages[package] = digests[archive]
            name = f"node-v{NODE_VERSION}-linux-{NODE_ARCH[arch_name]}.tar.gz"
            node = await cached_download(
                f"https://nodejs.org/dist/v{NODE_VERSION}/{name}", sha256=NODE_SHA256[arch_name], timeout=timeout
            )
        # The installer requires glibc, so the kernel uses the glibc Python build.
        uv, python = await bootstrap_assets(arch_name, "gnu")
        if hashlib.sha256(uv.read_bytes()).hexdigest() != UV_SHA256[arch_name]:
            raise RuntimeError(f"Prime bootstrap uv {UV_VERSION} checksum mismatch for {arch_name}")
        if self.native_release:
            digest = digests[native]
            packages = {native: digest}
            asset = await cached_download(f"{release_url}/{native}", sha256=digest, timeout=timeout)
            await sandbox.upload(asset, f"{directory}/{native}")
            package_args = ["native", "-", f"{directory}/{native}", digest]
        else:
            await sandbox.upload(node, f"{directory}/{name}")
            # Each release archive's sandbox path, which the rewritten manifests name as a `file:` dependency.
            dependency_url = PRIME_DEPENDENCY_URL.rsplit("/", 1)[0] + f"/v{self.version}"
            uploads = {release: f"{directory}/{release}.tgz" for release in packages}
            replacements = {
                f"{dependency_url}/{release}-{self.version}.tgz": f"file:{path}" for release, path in uploads.items()
            }
            checksums = {}
            with tempfile.TemporaryDirectory(prefix="gym-prime-release-") as temporary:
                for release, pinned in packages.items():
                    source = await cached_download(
                        f"{release_url}/{release}-{self.version}.tgz", sha256=pinned, timeout=timeout
                    )
                    localized = Path(temporary) / f"{release}.tgz"
                    checksums[release] = await asyncio.to_thread(
                        _localize_release_package, source, localized, replacements
                    )
                    if integrities is not None:
                        integrities[release] = "sha512-" + base64.b64encode(
                            hashlib.sha512(localized.read_bytes()).digest()
                        ).decode("ascii")
                    await sandbox.upload(localized, uploads[release])
            checksum_pairs.extend(
                (uploads[release], checksum) for release, checksum in checksums.items() if release != "prime-agent"
            )
            package_args = [
                f"{directory}/{name}",
                NODE_SHA256[arch_name],
                uploads["prime-agent"],
                checksums["prime-agent"],
            ]
        runtime_identity = json.dumps(
            {
                "prime_version": self.version,
                "release_sha256": packages,
                "architecture": arch_name,
                "node_version": NODE_VERSION,
                "node_sha256": NODE_SHA256[arch_name],
                "python_sha256": PYTHON_SHA256[arch_name, "gnu"],
                "uv_version": UV_VERSION,
                "uv_sha256": UV_SHA256[arch_name],
            },
            sort_keys=True,
        )
        runtime_inputs = stage_runtime_inputs(
            archive_directory=directory, archive_integrities=integrities, runtime_identity=runtime_identity
        )
        for filename, content in runtime_inputs.items():
            destination = f"{directory}/{filename}"
            await upload_text(sandbox, path=destination, text=content.decode("utf-8"))
            checksum_pairs.append((destination, hashlib.sha256(content).hexdigest()))
        checksum_pairs.append((f"{directory}/uv.tar.gz", UV_SHA256[arch_name]))
        dependency_checks = " ".join(f"{quote(path)} {quote(checksum)}" for path, checksum in checksum_pairs)
        if self.version != PRIME_AGENT_VERSION and not self.native_release:
            dependency_checks = f"--release-npm {dependency_checks}"
        await sandbox.upload(python, f"{directory}/python.tar.gz")
        await sandbox.upload(uv, f"{directory}/uv.tar.gz")
        result = await sandbox.exec(
            f"bash {quote(f'{directory}/{INSTALLER}')} {quote(self.runtime)} {quote(self.version)} "
            f"{' '.join(quote(arg) for arg in package_args)} "
            f"{quote(f'{directory}/python.tar.gz')} {quote(PYTHON_SHA256[arch_name, 'gnu'])} "
            f"{quote(f'{directory}/uv.tar.gz')} {dependency_checks}",
            cwd="/",
            timeout_s=timeout,
        )
        if result.return_code != 0 or result.error_type:
            details = "\n".join(part for part in (result.stderr, result.stdout) if part)
            raise RuntimeError(
                f"Prime Agent {self.version} installation failed (exit {result.return_code}, "
                f"error_type={result.error_type}): {details[-4096:]}"
            )

    async def stage(self, *, command: list[str], env: dict[str, str], models: str) -> SandboxCommand:
        """Upload Prime Agent's model configuration as a file and return the runner command."""
        directory = self.session.session_dir
        await upload_text(self.session.sandbox, path=f"{self.agent_dir}/models.json", text=models)
        params = {
            "cwd": self.session.workdir,
            "command": command,
            "env": env,
            # Task-image settings must not redirect Prime Agent's configuration or model calls.
            "unset_env": ["PRIME_AGENT_*", "PI_*", "OPENAI_*"],
            "stdin": "/dev/null",
            "stdout": f"{directory}/stdout.jsonl",
            "stderr": f"{directory}/stderr.log",
        }
        await upload_text(self.session.sandbox, path=f"{directory}/params.sh", text=shell_assignments(params))
        # The runner creates stdout only at exec, so a rollout stop that lands before then still leaves an empty file.
        await upload_text(self.session.sandbox, path=params["stdout"], text="")
        return SandboxCommand(argv=["bash", f"{directory}/{HARNESS_RUNNER_FILE}", f"{directory}/params.sh"])

    async def collect(self) -> PrimeArtifacts:
        """Copy stdout and the stderr tail after the supervisor confirms termination."""
        if self.session.expired_before_launch:
            return PrimeArtifacts(stdout="", stderr="")  # A rollout stop kept Prime Agent from starting.
        sandbox, directory = self.session.sandbox, self.session.session_dir
        # A failed stdout read must raise so the run is retried, not scored as an empty answer.
        stdout = await read_text(sandbox, path=f"{directory}/stdout.jsonl")
        # stderr is optional diagnostics: failing to fetch it must not discard a completed run's stdout.
        stderr = ""
        try:
            tail = await sandbox.exec(
                f"tail -c {STDERR_TAIL_BYTES} {quote(f'{directory}/stderr.log')} > {quote(f'{directory}/stderr.tail')}",
                cwd="/",
                timeout_s=30,
            )
            if tail.return_code == 0 and not tail.error_type:
                stderr = await read_text(sandbox, path=f"{directory}/stderr.tail")
        except Exception:
            LOG.warning("Prime Agent stderr unavailable", exc_info=True)
        return PrimeArtifacts(stdout=stdout, stderr=stderr)

    async def close(self, *, timeout: float) -> None:
        """Capture and release the sandbox before cancelling the shared activation task."""
        await self.session.close(timeout=timeout)
        if self.task is not None and not self.task.done() and not self.task.cancelling():
            self.task.cancel()
        if self.task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self.task), timeout=timeout)
            except asyncio.CancelledError:
                if not self.task.cancelled():
                    raise
            except Exception:
                if not self.task.done():
                    raise
                # The agent base replays the activation error independently of close.
