# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trusted runtime cache and read-only workload mounts.

The execution manifest contains local paths and hashes. Only this helper sees
the shared storage root. Workload sandboxes mount the immutable cached runtime
files read-only and receive their own per-session submission directory.
"""

import asyncio
import hashlib
import json
import tempfile
from pathlib import Path
from shlex import quote
from uuid import uuid4

from nemo_gym.sandbox import (
    PLACEMENT_GROUP_KEY,
    AsyncSandbox,
    SandboxResources,
    SandboxSpec,
    SupportsSandboxSharedStorage,
    create_provider,
)


RUNTIME_ROOT = "/opt/gym-runtime"
PYTHON = RUNTIME_ROOT + "/python/bin/python3"
STORAGE_ROOT = "/mnt/gym-runtime-storage"
CACHE = "gym-swet-runtime-cache"
SUBMISSION_ROOT = "/opt/gym-submission"
ROLES = {"candidate": ("python", "opencode", "rg"), "judge": ("python",)}


def load_runtime_manifest(path: Path) -> dict:
    """Validate every host artifact before allocating any workload sandbox."""
    manifest = json.loads(path.read_text())
    if manifest.get("version") != 1 or "python" not in manifest.get("artifacts", {}):
        raise ValueError("Runtime manifest must be version 1 and contain the task Python runtime")
    manifest["artifacts"] = {name: manifest["artifacts"][name] for name in ("python", "opencode", "rg")}
    for name, artifact in manifest["artifacts"].items():
        source = Path(artifact["path"])
        if not source.is_absolute():
            source = path.parent / source
        with source.open("rb") as binary:
            digest = hashlib.file_digest(binary, "sha256").hexdigest()
        if digest != artifact["sha256"]:
            raise ValueError(f"Runtime SHA-256 mismatch: {name}")
        if name == "python" and artifact.get("format") != "tar.gz":
            raise ValueError("Python runtime must contain the full tar.gz install-only archive")
        artifact["path"] = str(source.resolve())
    return manifest


class RuntimeProvisioner:
    """Mount one verified cache read-only while isolating each session's submission directories."""

    def __init__(self, *, provider_config: dict, manifest_path: Path, helper_image: str):
        self.manifest = load_runtime_manifest(manifest_path)
        self._provider_config = dict(provider_config)
        self.provider = create_provider(self._provider_config)
        if not isinstance(self.provider, SupportsSandboxSharedStorage):
            raise ValueError("SWE-Together requires provider shared storage for private runtime mounts")
        self.helper = AsyncSandbox(self.provider)
        self.helper_image = helper_image
        self._lock = asyncio.Lock()
        self._start_task: asyncio.Task | None = None
        self._bundles: dict[str, str] = {}
        self._owner = uuid4().hex
        self._worker = "/tmp/gym-swet-runtime-" + self._owner + ".py"

    async def _exec(self, action: str, *args: str):
        command = " ".join(quote(value) for value in ["python3", self._worker, action, *args])
        result = await self.helper.exec(command, timeout_s=600)
        if result.return_code or result.error_type:
            # Background OpenSandbox commands return the worker's traceback in stdout and
            # only the exit status in stderr, so keep both to retain the errno.
            details = "\n".join(part for part in (result.stderr, result.stdout) if part)
            raise RuntimeError(
                f"Trusted runtime preparation failed: {action} exited {result.return_code}"
                f" ({result.error_type or 'process'}): {details[-4000:]}"
            )
        return result

    async def _start(self):
        await self.helper.start(
            SandboxSpec(
                image=self.helper_image,
                entrypoint=["sh", "-c", "while :; do sleep 3600; done"],
                ttl_s=86400,
                ready_timeout_s=300,
                resources=SandboxResources(cpu=1, memory_mib=1024),
                provider_options=self.provider.shared_volume_options(None, STORAGE_ROOT)
                | {"network_policy": {"defaultAction": "deny", "egress": []}},
                metadata=self.metadata() | {"benchmark": "swe-together", "role": "runtime"},
            )
        )
        await self.helper.upload(Path(__file__).with_name("runtime_worker.py"), self._worker)
        await self._exec("init", STORAGE_ROOT + "/" + CACHE)
        for name, artifact in self.manifest["artifacts"].items():
            await self._cache(name, artifact)
        await self._exec("install", STORAGE_ROOT + "/" + CACHE + "/" + self.manifest["artifacts"]["python"]["sha256"])

    async def _cache(self, name: str, artifact: dict):
        target = STORAGE_ROOT + "/" + CACHE + "/" + artifact["sha256"]
        checked = await self._exec("verify", target, artifact["sha256"])
        if (checked.stdout or "").strip() == "1":
            return
        await self._publish(Path(artifact["path"]), target, artifact["sha256"])

    async def _publish(self, source: Path, target: str, sha256: str) -> None:
        # Filesystem API payloads are bounded. Upload in chunks,
        # then atomically publish after the helper independently checks bytes.
        staging = target + ".upload-" + self._owner
        with tempfile.TemporaryDirectory(prefix="gym-swet-upload-") as temp, source.open("rb") as stream:
            chunks = 0
            while block := stream.read(4 * 1024 * 1024):
                local = Path(temp) / "chunk"
                local.write_bytes(block)
                await self.helper.upload(local, staging + f".{chunks}")
                chunks += 1
        await self._exec("publish", target, staging, str(chunks), sha256)

    async def prepare(self, session_id: str) -> str:
        async with self._lock:
            if self._start_task is None:
                self._start_task = asyncio.create_task(self._start())
            try:
                await asyncio.shield(self._start_task)
            except Exception:
                # A failed install is retryable by a later episode. Release the
                # failed helper before allocating a replacement.
                await self.helper.stop()
                self.provider = create_provider(self._provider_config)
                self.helper = AsyncSandbox(self.provider)
                self._start_task = None
                raise
            if session_id in self._bundles:
                return self._bundles[session_id]
            relative = "gym-swet-runtime-" + self._owner + "/" + uuid4().hex
            # Record ownership before preparation so failed setup can remove it.
            self._bundles[session_id] = relative
            await self._exec("prepare", STORAGE_ROOT + "/" + relative, json.dumps(list(ROLES)))
            return relative

    def mount_options(self, session_id: str, role: str) -> dict:
        volumes = []
        for name in ROLES[role]:
            source = CACHE + "/" + self.manifest["artifacts"][name]["sha256"]
            if name == "python":
                source += ".python/python"
            volumes += self.provider.shared_volume_options(source, RUNTIME_ROOT + "/" + name, read_only=True)[
                "volumes"
            ]
        submission = self.provider.shared_volume_options(
            self._bundles[session_id] + "/submission-" + role, SUBMISSION_ROOT, read_only=role == "judge"
        )
        return {"volumes": volumes + submission["volumes"]}

    async def seal_submission(self, session_id: str, manifest: dict) -> None:
        """Copy the candidate archive into a separate read-only judge mount and verify its digest."""
        await self._exec("seal", STORAGE_ROOT + "/" + self._bundles[session_id], json.dumps(manifest))

    async def keep_submission(self, session_id: str, target: Path) -> None:
        """Copy the sealed archive out of shared storage, which is removed with the session."""
        await self.helper.download(
            STORAGE_ROOT + "/" + self._bundles[session_id] + "/submission-judge/state.tar.gz", target
        )

    async def restore_submission(self, session_id: str, archive: Path, manifest: dict) -> None:
        """Seal a kept archive into this session's judge mount, as a candidate's freeze would."""
        target = STORAGE_ROOT + "/" + self._bundles[session_id] + "/submission-candidate/state.tar.gz"
        await self._publish(archive, target, manifest["archive_sha256"])
        await self.seal_submission(session_id, manifest)

    async def retain_submission(self, session_id: str, artifact_dir: Path) -> dict:
        """Keep the sealed submission on durable host storage before session cleanup."""
        manifest = json.loads((artifact_dir / "manifest.json").read_text())
        archive = artifact_dir / "state.tar.gz"
        partial = archive.with_suffix(".gz.partial")
        remote = STORAGE_ROOT + "/" + self._bundles[session_id] + "/submission-judge/state.tar.gz"
        await self.helper.download(remote, partial)

        def verify() -> None:
            with partial.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if partial.stat().st_size != manifest["bytes"] or digest != manifest["archive_sha256"]:
                raise ValueError("Retained submission checksum or size differs from the sealed submission")
            partial.replace(archive)

        await asyncio.to_thread(verify)
        return {**manifest, "archive": "submission/state.tar.gz"}

    def metadata(self, overrides: dict[str, str] | None = None) -> dict[str, str]:
        """Keep every consumer on the cell owning this helper's cache and submissions."""
        return (
            self.provider.shared_volume_metadata() | (overrides or {}) | {PLACEMENT_GROUP_KEY: "swet-" + self._owner}
        )

    async def release(self, session_id: str):
        async with self._lock:
            if relative := self._bundles.get(session_id):
                await self._exec("release", STORAGE_ROOT + "/" + relative, "gym-swet-runtime-" + self._owner)
                self._bundles.pop(session_id)

    async def close(self):
        if self._bundles:
            raise RuntimeError("Runtime bundles remain owned by task sandboxes")
        if self._start_task is not None:
            try:
                await asyncio.shield(self._start_task)
            except Exception:
                pass
        await self.helper.stop()
