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

"""File and directory transfer through Gym sandbox operations."""

import asyncio
import hashlib
import shlex
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from uuid import uuid4


async def upload_file(sandbox, source, target):
    await sandbox.exec(f"mkdir -p {shlex.quote(str(PurePosixPath(target).parent))}", timeout_s=60)
    await sandbox.upload(Path(source), target)


async def upload_dir(sandbox, source, target):
    source = Path(source)
    remote = f"/tmp/.nemo-gym-upload-{uuid4().hex}.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "upload.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(source, arcname=".")
        await sandbox.upload(archive, remote)
    result = await sandbox.exec(
        f"mkdir -p {shlex.quote(target)} && tar -xzf {remote} -C {shlex.quote(target)}; "
        f"status=$?; rm -f {remote}; exit $status",
        timeout_s=600,
    )
    if result.return_code:
        for path in sorted(source.rglob("*")):
            destination = str(PurePosixPath(target) / path.relative_to(source).as_posix())
            if path.is_dir():
                await sandbox.exec(f"mkdir -p {shlex.quote(destination)}", timeout_s=60)
            elif path.is_file():
                await upload_file(sandbox, path, destination)


async def download_file(sandbox, source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    await sandbox.download(source, target)


def extract_safe_members(tar: tarfile.TarFile, target: Path) -> list[str]:
    """Extract with the ``data`` filter and skip each member it refuses, as Harbor sanitizes artifacts.

    Links that leave the target, FIFOs, sockets and device files are skipped one by one, and
    setuid/setgid bits are cleared, so one unsafe entry does not drop the rest of the directory.
    Returns why each skipped member was refused.
    """
    refused = []

    def safe(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo | None:
        try:
            return tarfile.data_filter(member, destination)
        except tarfile.FilterError as exc:
            refused.append(str(exc))
            return None

    # extractall, not a loop over extract: only extractall filters the member a hard link falls back to.
    tar.extractall(target, filter=safe)
    return refused


async def download_dir(
    sandbox,
    source,
    target,
    *,
    exclude=None,
    exec_command=None,
    shared_archive=None,
    deadline=None,
    refused: list[str] | None = None,
):
    def remaining(limit):
        if deadline is None:
            return limit
        value = deadline - asyncio.get_running_loop().time()
        if value <= 0:
            raise TimeoutError("The directory transfer deadline has expired")
        return min(limit, value)

    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    remote = shared_archive or f"/tmp/.nemo-gym-download-{uuid4().hex}.tar.gz"
    retained = False
    flags = " ".join(f"--exclude={shlex.quote(pattern)}" for pattern in (exclude or []))
    command = f"tar -czf {remote} {flags} -C {shlex.quote(source)} ."
    # The reference uses role shell/root for exclusions; plain directory
    # transfers use the provider's default execution user and shell.
    if exclude and exec_command:
        result = await exec_command(command, timeout_sec=remaining(600), user="root")
    else:
        result = await sandbox.exec(command, timeout_s=remaining(600))
    try:
        if result.return_code:
            if exclude:
                raise RuntimeError(f"Failed to archive {source}: {result.stderr}")
            listing = await sandbox.exec(f"find {shlex.quote(source)} -type f", timeout_s=remaining(120))
            if listing.return_code:
                raise RuntimeError(f"Failed to list {source}: {listing.stderr}")
            for line in (listing.stdout or "").splitlines():
                if line.strip():
                    relative = PurePosixPath(line.strip()).relative_to(PurePosixPath(source))
                    await download_file(sandbox, line.strip(), target / relative)
            return
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "download.tar.gz"
            await sandbox.download(remote, archive)
            with tarfile.open(archive, "r:gz") as tar:
                skipped = extract_safe_members(tar, target)
            if refused is not None:
                refused.extend(skipped)
            if shared_archive:
                with archive.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                retained = True
                return digest
    finally:
        if not retained and (deadline is None or asyncio.get_running_loop().time() < deadline):
            await sandbox.exec(f"rm -f {remote}", timeout_s=remaining(60))


async def prepare_directory(environment, path, *, empty=False):
    quoted = shlex.quote(path)
    commands = []
    if empty:
        commands.append(f"if [ -L {quoted} ] || {{ [ -e {quoted} ] && [ ! -d {quoted} ]; }}; then rm -rf {quoted}; fi")
    commands.append(f"mkdir -p {quoted}")
    if empty:
        commands.append(f"find {quoted} -mindepth 1 -maxdepth 1 -exec rm -rf -- {{}} +")
    commands.append(f"chmod 777 {quoted}")
    # Reference preparation is best effort; the following transfer/test detects
    # an unusable directory and retains the provider's concrete error.
    await environment.exec(" && ".join(commands), user="root")
