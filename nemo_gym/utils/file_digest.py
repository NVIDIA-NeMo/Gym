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
"""The SHA-256 of a run file, read once per process while the file stays unchanged."""

import hashlib
import os
import time
from typing import BinaryIO


# A file modified more recently than this may still change without its recorded times moving, on a filesystem that
# keeps coarse timestamps, so its digest is not reused.
_SETTLED_NS = 2_000_000_000

_Identity = tuple[int, int, int, int, int]
_DIGESTS: dict[tuple[int, int], tuple[_Identity, str]] = {}


def file_identity(stat: os.stat_result) -> _Identity:
    """Device, inode, size and modification and change times: any write to the file changes at least one."""
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def sha256_hexdigest(source: BinaryIO) -> str:
    """The hex SHA-256 of an open file's content.

    A file this process already hashed is not read again while its identity is unchanged and its last write is older
    than a few seconds, so repeated checks of a large, finished run file cost one read.
    """
    identity = file_identity(os.fstat(source.fileno()))
    cached = _DIGESTS.get(identity[:2])
    if cached is not None and cached[0] == identity:
        return cached[1]
    # Aged before the read starts: a rewrite during a long read must still move the coarse timestamps.
    settled = time.time_ns() - max(identity[3], identity[4]) > _SETTLED_NS
    digest = hashlib.file_digest(source, "sha256").hexdigest()
    if settled and file_identity(os.fstat(source.fileno())) == identity:
        _DIGESTS[identity[:2]] = (identity, digest)
    return digest
