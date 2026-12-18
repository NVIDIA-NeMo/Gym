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
"""Stage files that the sandbox owner pins by SHA-256 into OpenCode's private session storage.

The sandbox needs only a POSIX shell and coreutils: it checks the SHA-256 of a private copy, so the verified bytes are
the ones used, and runs an executable's ``--version``. An archive's members are checked here, on the agent server, in
a download of the verified copy, before the sandbox unpacks it with tar.
"""

import hashlib
import posixpath
import tarfile
from pathlib import Path


# Exit status of a step whose pinned bytes are unusable (a SHA-256 mismatch, a failed health check): retrying cannot
# help. A missing file or tool exits 1 instead, so the setup stays retryable.
REJECTED = 3

# Copies the pinned file "$1" to "$3" and keeps the copy only if its SHA-256 is "$2".
COPY_PINNED = f"""[ -f "$1" ] || {{ echo "Pinned file $1 is missing" >&2; exit 1; }}
command -v sha256sum >/dev/null 2>&1 || {{ echo 'Checking a pinned file requires sha256sum' >&2; exit 1; }}
mkdir -p -- "${{3%/*}}" && cp -- "$1" "$3" || exit 1
digest=$(sha256sum <"$3") || exit 1
digest=${{digest%% *}}
if [ "$digest" != "$2" ]; then
    rm -f -- "$3"
    echo "SHA-256 mismatch: expected $2, found $digest in $1" >&2
    exit {REJECTED}
fi
"""

# After COPY_PINNED, installs the copy "$3" as the executable "$4" once it answers --version. Bytes that cannot run in
# this image are rejected, whatever the shell reports for them (bash 126, dash 2) or, for a missing interpreter, 126 or
# 127 (shells differ), and so is a failing probe. Only a signal (above 128) may pass on a retry.
STAGE_EXECUTABLE = (
    COPY_PINNED
    + f"""chmod 755 "$3" || exit 1
output=$("$3" --version 2>&1 </dev/null)
status=$?
if [ "$status" -ne 0 ]; then
    rm -f -- "$3"
    printf '%s --version exited %s: %.1000s\\n' "$1" "$status" "$output" >&2
    if [ "$status" -gt 128 ]; then exit 1; fi
    exit {REJECTED}
fi
mv -f -- "$3" "$4"
"""
)

# Unpacks the checked archive copy "$1" into the folder "$2" without the archive's owners, then removes the copy.
UNPACK_ARCHIVE = """command -v tar >/dev/null 2>&1 || { echo 'Unpacking a pinned archive requires tar' >&2; exit 1; }
mkdir -p -- "$2" && tar -x -o -f "$1" -C "$2" && rm -f -- "$1"
"""

# As UNPACK_ARCHIVE, for an npm package tarball: its one top folder (npm's ``package/``) becomes the folder "$2".
UNPACK_PACKAGE = """command -v tar >/dev/null 2>&1 || { echo 'Unpacking a pinned archive requires tar' >&2; exit 1; }
mkdir -p -- "$2" && tar -x -o -f "$1" -C "$2" --strip-components=1 && rm -f -- "$1"
"""


def _archive_path(folder: str, path: str, links: frozenset[str]) -> str:
    """Where ``path``, read from the archive folder ``folder``, leads in the extraction directory.

    The walk is lexical, so it is exact only while no folder on the way is a link: a path that passes through one of
    ``links`` goes wherever that link points. Raises ValueError for such a path and for one that leaves.
    """
    if posixpath.isabs(path):
        raise ValueError("leaves the target directory")
    parts = [part for part in folder.split("/") if part]
    for component in path.split("/"):
        if component in ("", "."):
            continue
        if "/".join(parts) in links:
            raise ValueError(f"passes through the link {'/'.join(parts)!r}")
        if component != "..":
            parts.append(component)
        elif parts:
            parts.pop()
        else:
            raise ValueError("leaves the target directory")
    return "/".join(parts)


def check_archive(path: Path, digest: str) -> None:
    """Raise ValueError unless the tar archive at ``path`` unpacks only files, folders and links inside its target.

    Nothing is unpacked here, so no member path or link target may pass through a link member, wherever that link
    points, and no member may carry setuid, setgid or sticky bits, which tar keeps. ``path`` is a download of the copy
    the sandbox verified: a SHA-256 other than ``digest`` faults the download (RuntimeError), not the pinned file.
    """
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != digest:
        raise RuntimeError(f"Downloaded archive has SHA-256 {actual}, not the pinned {digest}")
    try:
        with tarfile.open(path) as archive:
            members = archive.getmembers()
    except tarfile.TarError as error:
        raise ValueError(f"not a usable tar archive: {error}") from error
    links = frozenset(posixpath.normpath(member.name) for member in members if member.issym() or member.islnk())
    for member in members:
        if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
            raise ValueError(f"unsupported archive member {member.name!r}")
        if member.mode & 0o7000:
            raise ValueError(f"archive member {member.name!r} has setuid, setgid or sticky bits")
        try:
            name = _archive_path("", member.name, links)
        except ValueError as error:
            raise ValueError(f"archive member {member.name!r} {error}") from None
        if member.issym() or member.islnk():
            # A symbolic link is relative to its own folder; a hard link names another member.
            folder = posixpath.dirname(name) if member.issym() else ""
            try:
                _archive_path(folder, member.linkname, links)
            except ValueError as error:
                raise ValueError(f"archive member {member.name!r} -> {member.linkname!r} {error}") from None


def check_package(path: Path, digest: str) -> None:
    """As :func:`check_archive`, for an npm package tarball that UNPACK_PACKAGE unpacks without its top folder.

    Stripping that folder moves every member up one level, so the tarball may hold only files and folders under one
    top folder, with no ``..`` in any path. npm packs packages that way.
    """
    check_archive(path, digest)
    with tarfile.open(path) as archive:
        members = archive.getmembers()
    tops = set()
    for member in members:
        parts = [part for part in member.name.split("/") if part not in ("", ".")]
        if not (member.isfile() or member.isdir()) or ".." in parts or not parts:
            raise ValueError(f"package member {member.name!r} is not a file or folder inside the package")
        tops.add(parts[0])
    if len(tops) != 1:
        raise ValueError(f"package has {len(tops)} top folders, not one")
