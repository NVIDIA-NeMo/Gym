# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unpack a harness runtime from an archive that the sandbox owner pins by SHA-256.

A sandbox without network cannot download a harness runtime. A runtime archive (a .tar.gz of a runtime directory)
that is already visible in the sandbox, for example on a read-only shared mount, can take the download's place. Setup
copies the archive into the sandbox, checks the SHA-256 of that copy, so the checked bytes are the ones unpacked, and
unpacks it into the runtime directory once. Unlike a runtime directory kept on an object store mount, the archive keeps
the symbolic links and file modes that a Node.js harness runs through.
"""

import shlex
from uuid import uuid4

from nemo_gym.agents.base_responses_api_agent import AgentSeedRejectedError
from nemo_gym.sandbox.api import AsyncSandbox


# Marks a runtime directory that this module unpacked. It is created before the directory gets its name, so a
# directory with the marker is complete.
UNPACKED_MARKER = ".nemo-gym-unpacked"

# Exit status of an archive that cannot work: another SHA-256, or a target this module did not unpack. Retrying cannot
# help. A missing archive or tool, or a failed copy or unpack, exits 1, so another attempt can pass, for example when a
# mount shows a file late.
_REJECTED = 3

# sh: unpack the archive "$1" with the SHA-256 "$2" into the directory "$3", using "$4" to name private files beside it.
_UNPACK = f"""archive=$1 digest=$2 target=$3
copy=$target.$4.tar.gz part=$target.$4.part
[ -f "$target/{UNPACKED_MARKER}" ] && exit 0
if [ -e "$target" ]; then
    echo "$target exists and was not unpacked from a runtime archive" >&2
    exit {_REJECTED}
fi
[ -f "$archive" ] || {{ echo "Runtime archive $archive is missing" >&2; exit 1; }}
for tool in sha256sum tar gzip; do
    command -v "$tool" >/dev/null 2>&1 || {{ echo "Unpacking a runtime archive requires $tool" >&2; exit 1; }}
done
trap 'rm -rf -- "$copy" "$part"' EXIT
mkdir -p -- "$(dirname -- "$target")" && cp -- "$archive" "$copy" || exit 1
found=$(sha256sum <"$copy") || exit 1
found=${{found%% *}}
if [ "$found" != "$digest" ]; then
    echo "SHA-256 mismatch: expected $digest, found $found in $archive" >&2
    exit {_REJECTED}
fi
mkdir -p -- "$part" && tar -x -o -z -f "$copy" -C "$part" && touch -- "$part/{UNPACKED_MARKER}" || exit 1
[ -e "$target" ] || mv -- "$part" "$target" || exit 1
"""


def runtime_archive_dir(harness: str, sha256: str) -> str:
    """The runtime directory for an archive when the config names none: private, under /tmp, named after the SHA-256."""
    return f"/tmp/nemo-gym-{harness}-runtime-{sha256.lower()[:16]}"


async def unpack_runtime_archive(
    sandbox: AsyncSandbox, archive: str, *, sha256: str, target: str, timeout_s: float, harness: str
) -> None:
    """Unpack the runtime archive ``archive`` into ``target`` once, after checking the SHA-256 of a private copy.

    A target that an earlier call unpacked is kept as it is. Raises AgentSeedRejectedError when the archive cannot
    work (another SHA-256, or a ``target`` that exists but was not unpacked here) and RuntimeError when another attempt
    can pass: a transport failure or timeout, a missing archive or tool, or a failed copy or unpack.
    """
    arguments = ["sh", "-c", _UNPACK, "unpack-runtime-archive", archive, sha256.lower(), target, uuid4().hex]
    result = await sandbox.exec(shlex.join(arguments), cwd="/", timeout_s=timeout_s)
    if result.return_code == 0 and not result.error_type:
        return
    details = "\n".join(part for part in (result.stderr, result.stdout) if part)[-16000:]
    message = (
        f"{harness} could not unpack its runtime archive {archive} into {target} "
        f"(exit {result.return_code}, error_type={result.error_type}): {details}"
    )
    if result.return_code == _REJECTED and not result.error_type:
        raise AgentSeedRejectedError(message)
    raise RuntimeError(message)
