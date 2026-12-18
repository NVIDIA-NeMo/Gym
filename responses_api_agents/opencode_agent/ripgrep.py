# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The ripgrep that the agent server uploads when a sandbox has no working ``rg`` (``sandbox_ripgrep_upload``).

OpenCode's grep and glob tools run ``rg``. A sandbox without network cannot install or download one, so the agent
server downloads the release OpenCode itself would fetch on its own host, checks the archive against its pinned
SHA-256, caches it, and uploads the executable into the session's private cache.
"""

import asyncio
import hashlib
import os
import tarfile
from pathlib import Path
from uuid import uuid4

from aiohttp import ClientTimeout

from nemo_gym.client import request


RIPGREP_VERSION = "15.1.0"
# Per `uname -m`: the release target and the SHA-256 of its archive, as GitHub publishes it for the release asset.
# x86_64 is the static (musl) build OpenCode downloads; ripgrep publishes only a glibc build for aarch64.
RIPGREP_RELEASES = {
    "x86_64": (
        "x86_64-unknown-linux-musl",
        "1c9297be4a084eea7ecaedf93eb03d058d6faae29bbc57ecdaf5063921491599",  # pragma: allowlist secret
    ),
    "aarch64": (
        "aarch64-unknown-linux-gnu",
        "2b661c6ef508e902f388e9098d9c4c5aca72c87b55922d94abdba830b4dc885e",  # pragma: allowlist secret
    ),
}
RIPGREP_RELEASE_URL = (
    "https://github.com/BurntSushi/ripgrep/releases/download/{version}/ripgrep-{version}-{target}.tar.gz"
)
CACHE_DIR = Path.home() / ".cache" / "nemo_gym" / "opencode" / "ripgrep"
_LOCKS: dict[str, asyncio.Lock] = {}


class UnsupportedRipgrepPlatform(ValueError):
    """The sandbox's machine has no pinned ripgrep release."""


def _extract(archive: Path, target: str, destination: Path) -> str:
    """Write the archive's ``rg`` to ``destination`` atomically and return its SHA-256."""
    member = f"ripgrep-{RIPGREP_VERSION}-{target}/rg"
    with tarfile.open(archive, mode="r:gz") as tar:
        extracted = tar.extractfile(member)
        if extracted is None:
            raise ValueError(f"ripgrep archive {archive.name} has no file {member}")
        data = extracted.read()
    temporary = destination.with_name(f".rg-{uuid4().hex}")
    try:
        temporary.write_bytes(data)
        temporary.chmod(0o755)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


async def host_ripgrep(machine: str, *, cache_dir: Path | None = None) -> tuple[Path, str]:
    """Return a host path to the pinned ``rg`` for the sandbox machine ``machine`` and that executable's SHA-256.

    Downloads the release archive once per target into ``cache_dir`` (default CACHE_DIR), and uses it only while its
    SHA-256 matches the pin. Raises UnsupportedRipgrepPlatform for a machine without a pinned release.
    """
    if machine not in RIPGREP_RELEASES:
        raise UnsupportedRipgrepPlatform(
            f"No pinned ripgrep {RIPGREP_VERSION} for sandbox machine {machine!r} "
            f"(supported: {', '.join(sorted(RIPGREP_RELEASES))})"
        )
    target, archive_digest = RIPGREP_RELEASES[machine]
    directory = (cache_dir or CACHE_DIR) / RIPGREP_VERSION / target
    archive = directory / f"ripgrep-{RIPGREP_VERSION}-{target}.tar.gz"
    executable = directory / "rg"
    async with _LOCKS.setdefault(str(directory), asyncio.Lock()):
        await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
        if await asyncio.to_thread(_sha256, archive) != archive_digest:
            url = RIPGREP_RELEASE_URL.format(version=RIPGREP_VERSION, target=target)
            async with await request("GET", url, timeout=ClientTimeout(total=300)) as response:
                response.raise_for_status()
                data = await response.read()
            if (actual := hashlib.sha256(data).hexdigest()) != archive_digest:
                raise ValueError(f"ripgrep archive {url} has SHA-256 {actual}; expected {archive_digest}")
            temporary = archive.with_name(f".archive-{uuid4().hex}")
            try:
                await asyncio.to_thread(temporary.write_bytes, data)
                await asyncio.to_thread(os.replace, temporary, archive)
            finally:
                temporary.unlink(missing_ok=True)
        # Extract on every call: the archive is checked above, so the executable is always the archive's own rg.
        digest = await asyncio.to_thread(_extract, archive, target, executable)
    return executable, digest
