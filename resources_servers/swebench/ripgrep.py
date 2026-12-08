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
"""The pinned ripgrep that the SWE-bench resources server copies into the agent's sandbox.

OpenCode's grep and glob tools run ``rg``, and opencode_agent fails session setup without one. The SWE-bench images
ship none, and the agent's sandbox may have no network to install one, so a benchmark prepares this static build on
the host and the resources server uploads it when it starts the task sandbox (``agent_ripgrep_path``).
"""

import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
NEMO_GYM_ROOT = PACKAGE_DIR.parents[1]

# ripgrep 15.1.0 for x86_64 Linux, statically linked (musl), the build OpenCode 1.17.11 downloads for itself.
RIPGREP_URL = (
    "https://github.com/BurntSushi/ripgrep/releases/download/15.1.0/ripgrep-15.1.0-x86_64-unknown-linux-musl.tar.gz"
)
RIPGREP_ARCHIVE_SHA256 = "1c9297be4a084eea7ecaedf93eb03d058d6faae29bbc57ecdaf5063921491599"  # pragma: allowlist secret
RIPGREP_MEMBER = "ripgrep-15.1.0-x86_64-unknown-linux-musl/rg"
RIPGREP_SHA256 = "ebeaf56f8a25e102e9419933423738b3a2a613a444fd749d695e15eba53f71f2"  # pragma: allowlist secret
DEFAULT_RIPGREP_PATH = PACKAGE_DIR / "data" / "cache" / "opencode-runtime" / "rg"

# Where the server publishes the copy in the agent's sandbox, outside the task repository, so it never reaches the
# captured patch. The agent pins this path and RIPGREP_SHA256 (sandbox_ripgrep_path, sandbox_ripgrep_sha256).
AGENT_RUNTIME_DIR = "/tmp/nemo-gym-swebench"
AGENT_RIPGREP = f"{AGENT_RUNTIME_DIR}/rg"


def ensure_ripgrep(path: str | Path | None = None, *, allow_download: bool = True) -> Path:
    """Return the pinned ripgrep at ``path`` (default DEFAULT_RIPGREP_PATH), downloading and checking it first if it
    is missing or differs."""
    path = Path(path if path is not None else DEFAULT_RIPGREP_PATH).expanduser().resolve()
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == RIPGREP_SHA256:
        return path
    if not allow_download:
        raise FileNotFoundError(f"Pinned ripgrep is missing or differs from {RIPGREP_SHA256}: {path}")
    with urllib.request.urlopen(RIPGREP_URL, timeout=300) as response:
        archive = response.read()
    if (actual := hashlib.sha256(archive).hexdigest()) != RIPGREP_ARCHIVE_SHA256:
        raise ValueError(f"ripgrep archive {RIPGREP_URL} has SHA-256 {actual}; expected {RIPGREP_ARCHIVE_SHA256}")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        member = tar.extractfile(RIPGREP_MEMBER)
        if member is None:
            raise ValueError(f"ripgrep archive {RIPGREP_URL} has no file {RIPGREP_MEMBER}")
        executable = member.read()
    if (actual := hashlib.sha256(executable).hexdigest()) != RIPGREP_SHA256:
        raise ValueError(f"{RIPGREP_MEMBER} has SHA-256 {actual}; expected {RIPGREP_SHA256}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(executable)
    temporary.chmod(0o755)
    temporary.replace(path)
    return path


def resolve_repo_path(path: Path) -> Path:
    """``path``, or for a relative path, the same path under the Gym root."""
    expanded = path.expanduser()
    if expanded.is_absolute():
        return expanded.resolve()
    return (NEMO_GYM_ROOT / expanded).resolve()
